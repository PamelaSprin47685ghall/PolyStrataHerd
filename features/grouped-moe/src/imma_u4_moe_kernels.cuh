// ============================================================================
// 4. Wave F/F2 MoE Decode Kernels (Full-Width 128T Contig64 + Inline 2 KiB h_buf quant)
// ============================================================================

#if defined(__MUSA_BUILD__)
// 1 wave (128 threads) per 16-row sub-tile x assignment (a): ZERO SMEM, compact h_u32!
__global__ void __launch_bounds__(128)
imma_u4_moe_decode_down_compact_kernel(const void* const* __restrict__ d_slots_layer,
                                       const int32_t* __restrict__ d_ids,
                                       const uint32_t* __restrict__ h_u32,
                                       const float* __restrict__ h_scales,
                                       const uint32_t* __restrict__ h_sums,
                                       float* __restrict__ d_buf,
                                       size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                       int n_ff, int n_embd) {
    const int sub_global = int(blockIdx.x); // 0 .. n_embd/16 - 1
    const int b64 = sub_global >> 2;
    const int sub = sub_global & 3;
    const int a = int(blockIdx.y); // 0 .. rr - 1
    const int eid = d_ids[a];
    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int lane = int(threadIdx.x);

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

    const int k128 = n_ff >> 7;
    const int k_u32 = n_ff >> 2;
    const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane);
    const uint32_t* h_row = h_u32 + size_t(a) * size_t(k_u32);

    int32_t acc = 0;

    uint4 wd;
    uint4 b0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    uint4 b1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    if (lane < 64) wd = wd_u4[w_base];
    if (lane < 4) {
        b0 = make_uint4(h_row[lane + 0], h_row[lane + 4], h_row[lane + 8], h_row[lane + 12]);
        b1 = make_uint4(h_row[lane + 16], h_row[lane + 20], h_row[lane + 24], h_row[lane + 28]);
    }

    for (int kt = 0; kt < k128; ++kt) {
        uint4 nwd;
        uint4 nb0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        uint4 nb1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (kt + 1 < k128) {
            if (lane < 64) nwd = wd_u4[w_base + size_t(kt + 1) * 256u];
            if (lane < 4) {
                const uint32_t* nh = h_row + size_t(kt + 1) * 32u + size_t(lane);
                nb0 = make_uint4(nh[0], nh[4], nh[8], nh[12]);
                nb1 = make_uint4(nh[16], nh[20], nh[24], nh[28]);
            }
        }

        imma_u8_m16n8k16(wd.x & 0x0F0F0F0Fu, b0.x, acc); imma_u8_m16n8k16((wd.x >> 4) & 0x0F0F0F0Fu, b0.y, acc);
        imma_u8_m16n8k16(wd.y & 0x0F0F0F0Fu, b0.z, acc); imma_u8_m16n8k16((wd.y >> 4) & 0x0F0F0F0Fu, b0.w, acc);
        imma_u8_m16n8k16(wd.z & 0x0F0F0F0Fu, b1.x, acc); imma_u8_m16n8k16((wd.z >> 4) & 0x0F0F0F0Fu, b1.y, acc);
        imma_u8_m16n8k16(wd.w & 0x0F0F0F0Fu, b1.z, acc); imma_u8_m16n8k16((wd.w >> 4) & 0x0F0F0F0Fu, b1.w, acc);

        wd = nwd; b0 = nb0; b1 = nb1;
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const float hs = h_scales[a];
    const uint32_t hsu = h_sums[a];
    const uint32_t bias_k = uint32_t(n_ff) << 10;
    const int row = sub_global * 16 + r16;

    const int32_t sd = int32_t(uint32_t(acc) - (wd_sum[row] << 7) - (hsu << 3) + bias_k);
    const float res = float(sd) * (wd_sc[row] * hs);

    if (col8 == 0) {
        d_buf[size_t(a) * size_t(n_embd) + size_t(row)] = res;
    }
}
#else
// ROCm / 0-IMMA pure udot4 fallback for imma_u4_moe_decode when n_ff != 512 or h_buf unaligned.
__global__ void __launch_bounds__(128, 8)
imma_u4_moe_decode_down_fw128_prequant_kernel(const void* const* __restrict__ d_slots_layer,
                                              const int32_t* __restrict__ d_ids,
                                              const uint32_t* __restrict__ h_u32,
                                              const float* __restrict__ h_scales,
                                              const uint32_t* __restrict__ h_sums,
                                              float* __restrict__ d_buf,
                                              size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                              int n_ff, int n_embd) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int a = int(blockIdx.y);
    const int eid = d_ids[a];
    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_ff >> 7;
    const int k_u32 = n_ff >> 2;
    const int k4 = tid & 3;

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);
    const uint32_t* hx = h_u32 + size_t(a) * size_t(k_u32);

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    unsigned int acc = 0u;
    uint4 w_cur = wd_u4[w_base];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wd_u4[w_base + size_t(kt + 1) * 256u];
        const uint32_t* hp = hx + kt * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, hp[0], acc);
        acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, hp[4], acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, hp[8], acc);
        acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, hp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, hp[16], acc);
        acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, hp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, hp[24], acc);
        acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, hp[28], acc);
        w_cur = w_nxt;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int row = b32 * 32 + (tid >> 2);
        const uint32_t bias_k = uint32_t(n_ff) << 10;
        const int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (h_sums[a] << 3) + bias_k);
        d_buf[size_t(a) * size_t(n_embd) + size_t(row)] = float(sd) * (wd_sc[row] * h_scales[a]);
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave F2/F4: Full-Width 128T Contig64 Routed (+ optional Shared) MoE Gate+Up+SwiGLU!
// When HAS_SHARED=true, blockIdx.y in [rr .. rr + n - 1] computes the Shared Expert into sh_h_buf!
template <bool HAS_SHARED, bool SMEM_X512 = true>
__global__ void __launch_bounds__(128, 8)
imma_u4_moe_decode_gu_fw128_kernel(const void* const* __restrict__ d_slots_layer,
                                   const int32_t* __restrict__ d_ids,
                                   const uint32_t* __restrict__ x_u32,
                                   const float* __restrict__ x_scales,
                                   const uint32_t* __restrict__ x_sums,
                                   float* __restrict__ h_buf,
                                   size_t gate_off, size_t up_off,
                                   size_t gu_scales_off, size_t gu_wsums_off,
                                   int n_embd, int n_ff, int n_used, int rr, float clamp_limit,
                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x); // 0 .. n_ff/32 - 1
    const int b64 = b32 >> 1;
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    int tok = 0;
    const uint8_t* g_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    size_t g_sc_off = gu_scales_off, g_su_off = gu_wsums_off;
    size_t u_sc_off = gu_scales_off, u_su_off = gu_wsums_off;
    float g_oscale = 1.0f, u_oscale = 1.0f, cl = clamp_limit;
    float* out_row_ptr = nullptr;

    if (is_sh) {
        tok = a - rr;
        g_ptr = sh_gate_base;
        u_ptr = sh_up_base;
        g_sc_off = sh_g_sc_off; g_su_off = sh_g_su_off;
        u_sc_off = sh_u_sc_off; u_su_off = sh_u_su_off;
        g_oscale = sh_g_scale; u_oscale = sh_u_scale; cl = sh_clamp;
        out_row_ptr = sh_h_buf + size_t(tok) * size_t(n_ff);
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        tok = a / n_used;
        g_ptr = exp_base + gate_off;
        u_ptr = exp_base + up_off;
        out_row_ptr = h_buf + size_t(a) * size_t(n_ff);
    }

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_embd >> 7;
    const int k_u32 = n_embd >> 2;
    const int k4 = tid & 3;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const uint32_t* x_row = x_u32 + size_t(tok) * size_t(k_u32);

    // Wave G2: Cache 2 KiB x_row in SMEM (1 coalesced uint4/thread!) -> cuts 48.17 us -> 35.52 us on L2=0 mp_21!
    __shared__ uint32_t sx[SMEM_X512 ? 512 : 1];
    if constexpr (SMEM_X512) {
        reinterpret_cast<uint4*>(sx)[tid] = reinterpret_cast<const uint4*>(x_row)[tid];
        __syncthreads();
    }
    const uint32_t* x_src = SMEM_X512 ? sx : x_row;

    unsigned int ag = 0u, au = 0u;
    uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 g_nxt, u_nxt;
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
        }
        const uint32_t* xp = x_src + size_t(kt) * 32u + size_t(k4);
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
        ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
        ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
        ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
        au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
        au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
        au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
        au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        g_cur = g_nxt; u_cur = u_nxt;
    }

    __shared__ unsigned int sg[128], su[128];
    sg[tid] = ag; su[tid] = au;
    __syncthreads();
    if (tid < 32) {
        const int row = b32 * 32 + tid;
        const uint32_t dg = sg[tid * 4] + sg[tid * 4 + 1] + sg[tid * 4 + 2] + sg[tid * 4 + 3];
        const uint32_t du = su[tid * 4] + su[tid * 4 + 1] + su[tid * 4 + 2] + su[tid * 4 + 3];
        const uint32_t bias_k = uint32_t(n_embd) << 10;
        const uint32_t xsu = x_sums[tok];
        const float xs = x_scales[tok];
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (xsu << 3) + bias_k);
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (xsu << 3) + bias_k);
        float gv = float(sg_i) * (wg_sc[row] * g_oscale * xs);
        float uv = float(su_i) * (wu_sc[row] * u_oscale * xs);
        if (cl > 0.0f) {
            gv = fminf(gv, cl);
            uv = fminf(fmaxf(uv, -cl), cl);
        }
        out_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// Wave F2/F4/G2: Inline 2 KiB K=512 h_buf quant (warp-shuffle) + Full-Width 128T Contig64 Routed (+ Shared) MoE Down!
template <bool HAS_SHARED>
__global__ void __launch_bounds__(128, 6)
imma_u4_moe_decode_down_fw128_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                 const int32_t* __restrict__ d_ids,
                                                 const float* __restrict__ h_buf,
                                                 float* __restrict__ d_buf,
                                                 size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                 int n_embd, int rr,
                                                 const uint8_t* __restrict__ sh_down_base,
                                                 size_t sh_d_sc_off, size_t sh_d_su_off,
                                                 const float* __restrict__ sh_h_buf,
                                                 float* __restrict__ sh_out, float sh_d_scale) {
    const int b32 = int(blockIdx.x); // 0 .. n_embd/32 - 1 (64 CTAs x (rr+n)!)
    const int b64 = b32 >> 1;
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    size_t sc_off = d_scales_off, su_off = d_wsums_off;
    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    float d_oscale = 1.0f;

    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        sc_off = sh_d_sc_off; su_off = sh_d_su_off;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
        d_oscale = sh_d_scale;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];

    // 128 threads x 1 float4 = 512 floats (2 KiB)
    const float4 v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
    const float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    const float row_amax = u4_block_max_128_shfl(am, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        sh[tid] = u4_pack4_u8(v0, hinv, lsum);
    } else {
        sh[tid] = 0x80808080u;
        lsum = 4u * 128u;
    }
    const uint32_t hsu = u4_block_sum_128_shfl(lsum, s_wsum);

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
    const uint4* wp = wd_u4 + size_t(b64) * 4u * 256u + size_t(lane_off);

    unsigned int acc = 0u;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t* xp = sh + kt * 32 + k4;
        acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
    }

    __shared__ unsigned int sred[128];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 32) {
        const int row = b32 * 32 + tid;
        const uint32_t dot_u = sred[tid * 4] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
        const int32_t sd = int32_t(dot_u - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
        out_row_ptr[row] = float(sd) * (wd_sc[row] * d_oscale * hsc);
    }
}

// ============================================================================
// 4b. Wave H1a: Fused Inline-Top8 + Split-K=2 256T MoE Gate+Up+SwiGLU (16x(rr+n)x256T)
//     & 8x(rr+n)x512T (256 rows/CTA, 8x fewer h_buf reads) MoE Down!
//     Eliminates ALL 40x standalone 1-CTA musa_route_top8 launches (61.25 -> 33.05 us,
//     -28.20 us/layer = -1.13 ms/tok!) with 4-lane shuffle epilogues and 0 LMEM!
// ============================================================================
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off,
                                     size_t gu_scales_off, size_t gu_wsums_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                     int parity_rank = -1,
                                     int sh_n_ff = 512) {
    // Requires n_embd == 2048 (k128 == 16), n_ff == 512 (grid.x == 16), n_used == 8.
    const int b32 = int(blockIdx.x); // 0..15 (32 rows/CTA)
    const int a = int(blockIdx.y);   // 0..rr-1 routed, rr..rr+n-1 shared
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ union {
        struct {
            uint64_t sk[128];
            float s_tv[8];
            float s_e[8];
            int32_t s_ti[8];
        } top8;
        uint32_t sx[512];
        struct {
            unsigned int sp_g[32];
            unsigned int sp_u[32];
        } red;
    } sm;
    __shared__ int32_t s_eid;

    if constexpr (INLINE_TOP8) {
        // Wave M3 (O-09c): Union mutually-exclusive top8 / sx / sp_g,sp_u -> 3,428 B -> 2,052 B <= 3 KiB S80 cliff!
        if (!is_sh) {
            const float* lg = rl + size_t(tok) * size_t(n_expert);
#if defined(__HIP_DEVICE_COMPILE__)
            // Wave R3-C (gfx1030): Single Warp-0 Wave32 register-resident Top-8 + ds_swizzle_b32 (40 barriers -> 1!).
            if (tid < 32) {
                float vals[8];
                uint64_t keys[8];
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int id = tid + s * 32;
                    if (id < n_expert) {
                        vals[s] = lg[id];
                        keys[s] = (uint64_t(u4_route_float_to_sortable_u32(vals[s])) << 32) | uint32_t(255 - id);
                    } else {
                        vals[s] = -3.4e38f;
                        keys[s] = 0ULL;
                    }
                }
                int32_t my_id = 0;
                float my_v = -3.4e38f;
                float top0_v = -3.4e38f;
                for (int j = 0; j < 8; ++j) {
                    uint64_t bk = keys[0];
                    float bv = vals[0];
#pragma unroll
                    for (int s = 1; s < 8; ++s) {
                        if (keys[s] > bk) {
                            bk = keys[s];
                            bv = vals[s];
                        }
                    }
                    uint32_t b_hi = static_cast<uint32_t>(bk >> 32);
                    uint32_t b_lo = static_cast<uint32_t>(bk & 0xffffffffu);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, b_hi, off);
                        const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, b_lo, off);
                        const float p_v = __shfl_xor_sync(0xffffffffu, bv, off);
                        if (p_hi > b_hi || (p_hi == b_hi && p_lo > b_lo)) {
                            b_hi = p_hi;
                            b_lo = p_lo;
                            bv = p_v;
                        }
                    }
                    const int win_id = 255 - int(b_lo & 0xFFu);
                    if (j == 0) top0_v = bv;
                    if (tid == j) {
                        my_id = win_id;
                        my_v = bv;
                    }
                    if ((win_id & 31) == tid) {
                        const int win_s = win_id >> 5;
#pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            if (s == win_s) keys[s] = 0ULL;
                        }
                    }
                }
                if (b32 == 0 && slot == 0) {
                    const float ev = (tid < 8) ? __expf(my_v - top0_v) : 0.0f;
                    float sum = ev;
                    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                    if (tid < 8) {
                        const float denom = fmaxf(sum, 6.103515625e-5f);
                        int32_t out_id = my_id;
                        float out_w = ev / denom;
                        if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
                            out_id = -1;
                            out_w = 0.0f;
                        }
                        d_ids[size_t(tok) * 8u + size_t(tid)] = out_id;
                        d_wts[size_t(tok) * 8u + size_t(tid)] = out_w;
                    }
                }
                if (tid == slot) {
                    s_eid = (parity_rank >= 0 && ((my_id & 1) != parity_rank)) ? -1 : my_id;
                }
            }
            __syncthreads();
#else
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = lg[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = lg[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sm.top8.sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sm.top8.sk[tid] = mx2(mx2(sm.top8.sk[tid], sm.top8.sk[tid + 32]), mx2(sm.top8.sk[tid + 64], sm.top8.sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sm.top8.sk[tid] = mx2(mx2(sm.top8.sk[tid], sm.top8.sk[tid + 8]),  mx2(sm.top8.sk[tid + 16], sm.top8.sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sm.top8.sk[tid] = mx2(mx2(sm.top8.sk[tid], sm.top8.sk[tid + 2]),  mx2(sm.top8.sk[tid + 4],  sm.top8.sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sm.top8.sk[0], sm.top8.sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) sm.top8.s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { sm.top8.s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { sm.top8.s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (b32 == 0 && slot == 0) {
                if (tid < 8) sm.top8.s_e[tid] = __expf(sm.top8.s_tv[tid] - sm.top8.s_tv[0]);
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((sm.top8.s_e[0] + sm.top8.s_e[1]) + (sm.top8.s_e[2] + sm.top8.s_e[3])) +
                                      ((sm.top8.s_e[4] + sm.top8.s_e[5]) + (sm.top8.s_e[6] + sm.top8.s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    int32_t out_id = sm.top8.s_ti[tid];
                    float out_w = sm.top8.s_e[tid] / denom;
                    if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
                        out_id = -1;
                        out_w = 0.0f;
                    }
                    d_ids[size_t(tok) * 8u + size_t(tid)] = out_id;
                    d_wts[size_t(tok) * 8u + size_t(tid)] = out_w;
                }
            }
            if (tid == 0) {
                const int32_t raw_eid = sm.top8.s_ti[slot];
                s_eid = (parity_rank >= 0 && ((raw_eid & 1) != parity_rank)) ? -1 : raw_eid;
            }
            __syncthreads();
#endif
        } else {
            __syncthreads();
        }
    } else {
        if (!is_sh && tid == 0) s_eid = d_ids[a];
        __syncthreads();
    }

    // Wave M2 (O-09b): Keep ONLY wg_u4 & wu_u4 live across K-loop; sink ALL 12 epilogue pointers/scalars
    // into `if (half == 0 && k4 == 0)` below to drop VGPRs from 54 -> <=48 (restoring 4 CTA/MP, 0 B LMEM!).
    HERD_GLOBAL_PTR(const uint4) wg_u4 = nullptr;
    HERD_GLOBAL_PTR(const uint4) wu_u4 = nullptr;
    if (is_sh) {
        wg_u4 = HERD_AS_GLOBAL(const uint4, sh_gate_base);
        wu_u4 = HERD_AS_GLOBAL(const uint4, sh_up_base);
    } else {
        if (s_eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        if (!exp_base) return;
        wg_u4 = HERD_AS_GLOBAL(const uint4, exp_base + gate_off);
        wu_u4 = HERD_AS_GLOBAL(const uint4, exp_base + up_off);
    }

    // Load sx[512] strictly AFTER top8 completion and uniform !exp_base early exit (zero aliasing, saves 2 KiB on miss).
    uint32_t* const sx = sm.sx;
    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    reinterpret_cast<uint2*>(sx)[tid] = reinterpret_cast<const uint2*>(x_row)[tid];
    __syncthreads();

    const int half = tid >> 7; // 0..1 (Split-K=2: 8 tiles each)
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;

    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);

    // Wave M1 (O-09): 0-extra-VGPR (-6 VGPR!) Gate/Up ping-pong 2-deep prefetch (regs<=47, 0 B LMEM!).
    // Pre-loads initial `g`, overlaps `wu_u4[o]` with `ag` and next-iter `wg_u4[o+256]` with `au`,
    // avoiding both 8x pinned `x0..x7` VGPRs and a 3rd `uint4` (`g_nxt`) to stay under mp_21 48-reg cliff.
    unsigned int ag = 0u, au = 0u;
    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
#pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const size_t o = w_base + size_t(kt) * 256u;
        const uint4 u = wu_u4[o];
        const uint32_t* xp = sx + kt * 32 + k4;
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (kt + 1 < kt_end) g = wg_u4[o + 256u];
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    // Barrier before aliasing sm.sx with sm.red.sp_g/sp_u so no warp still reads sm.sx!
    __syncthreads();
    if (half == 1 && k4 == 0) {
        sm.red.sp_g[lt >> 2] = ag;
        sm.red.sp_u[lt >> 2] = au;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int e_b32 = int(blockIdx.x);
        const int e_a = int(blockIdx.y);
        const bool e_is_sh = HAS_SHARED && (e_a >= rr);
        const int e_tok = e_is_sh ? (e_a - rr) : (e_a >> 3);
        const int col = lt >> 2;
        const int row = e_b32 * 32 + col;
        const uint32_t dg = ag + sm.red.sp_g[col];
        const uint32_t du = au + sm.red.sp_u[col];
        const uint32_t xsu = x_sums[e_tok];
        const float xs = x_scales[e_tok];
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float g_oscale, u_oscale, cl;
        float* out_row_ptr;
        if (e_is_sh) {
            wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
            wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
            wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
            wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
            g_oscale = sh_g_scale;
            u_oscale = sh_u_scale;
            cl = sh_clamp;
            out_row_ptr = sh_h_buf + size_t(e_tok) * size_t(sh_n_ff);
        } else {
            const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
            const uint8_t* g_ptr = exp_base + gate_off;
            const uint8_t* u_ptr = exp_base + up_off;
            wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
            wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
            wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
            wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);
            g_oscale = 1.0f;
            u_oscale = 1.0f;
            cl = clamp_limit;
            out_row_ptr = h_buf + size_t(e_a) * 512u;
        }
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
        float gv = float(sg_i) * (wg_sc[row] * g_oscale * xs);
        float uv = float(su_i) * (wu_sc[row] * u_oscale * xs);
        if (cl > 0.0f) {
            gv = fminf(gv, cl);
            uv = fminf(fmaxf(uv, -cl), cl);
        }
        out_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(512, 2)
imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                      const int32_t* __restrict__ d_ids,
                                                      const float* __restrict__ h_buf,
                                                      float* __restrict__ d_buf,
                                                      size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                      int n_embd, int rr,
                                                      const uint8_t* __restrict__ sh_down_base,
                                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                                      const float* __restrict__ sh_h_buf,
                                                      float* __restrict__ sh_out, float sh_d_scale) {
    // Grid: (n_embd / 256, y_cnt), Block: 512. Cuts h_buf reads by 8x (576 -> 72 CTAs) + 4-lane shfl epilogue!
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    size_t sc_off = d_scales_off, su_off = d_wsums_off;
    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    float d_oscale = 1.0f;

    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        sc_off = sh_d_sc_off; su_off = sh_d_su_off;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
        d_oscale = sh_d_scale;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    const int tid = int(threadIdx.x);
    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
#if defined(__MUSA_ARCH__)
    __shared__ U4Red256Smem s_red;
#endif

    float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
        am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    }
#if defined(__MUSA_ARCH__)
    const float row_amax = u4_block_max_512_smem(am, s_red, s_wmax);
    __syncthreads();
#else
    const float row_amax = u4_block_max_512_shfl(am, s_wmax);
#endif
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (tid < 128) {
        if (row_amax > 0.0f) {
            sh[tid] = u4_pack4_u8(v0, hinv, lsum);
        } else {
            sh[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
    }
#if defined(__MUSA_ARCH__)
    const uint32_t hsu = u4_block_sum_512_smem(lsum, s_red, s_wsum);
    __syncthreads();
#else
    const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);
#endif

    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    const int b64_0 = bx * 4 + half * 2;
    const int b64_1 = b64_0 + 1;

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
    const uint4* wp0 = wd_u4 + size_t(b64_0) * 4u * 256u + size_t(l256);
    const uint4* wp1 = wd_u4 + size_t(b64_1) * 4u * 256u + size_t(l256);

    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w0_cur = wp0[0];
    uint4 w1_cur = wp1[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w0_nxt{};
        uint4 w1_nxt{};
        if (kt + 1 < 4) {
            const size_t ko_nxt = size_t(kt + 1) * 256u;
            w0_nxt = wp0[ko_nxt];
            w1_nxt = wp1[ko_nxt];
        }
        const uint32_t* xp = sh + kt * 32 + k4;
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        acc0 = __dp4a(w0_cur.x & 0x0F0F0F0Fu, x0, acc0); acc0 = __dp4a((w0_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc0);
        acc0 = __dp4a(w0_cur.y & 0x0F0F0F0Fu, x2, acc0); acc0 = __dp4a((w0_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc0);
        acc0 = __dp4a(w0_cur.z & 0x0F0F0F0Fu, x4, acc0); acc0 = __dp4a((w0_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc0);
        acc0 = __dp4a(w0_cur.w & 0x0F0F0F0Fu, x6, acc0); acc0 = __dp4a((w0_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc0);
        acc1 = __dp4a(w1_cur.x & 0x0F0F0F0Fu, x0, acc1); acc1 = __dp4a((w1_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc1);
        acc1 = __dp4a(w1_cur.y & 0x0F0F0F0Fu, x2, acc1); acc1 = __dp4a((w1_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc1);
        acc1 = __dp4a(w1_cur.z & 0x0F0F0F0Fu, x4, acc1); acc1 = __dp4a((w1_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc1);
        acc1 = __dp4a(w1_cur.w & 0x0F0F0F0Fu, x6, acc1); acc1 = __dp4a((w1_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc1);
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }

#if defined(__MUSA_ARCH__)
    auto red4_u32 = [&](unsigned int& v) {
        if ((tid & 1) == 0) s_red.u[tid >> 1] = v;
        __syncthreads();
        if ((tid & 1) == 1) s_red.u[tid >> 1] += v;
        __syncthreads();
        if ((tid & 3) == 0) v = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
        __syncthreads();
    };
    red4_u32(acc0);
    red4_u32(acc1);
#else
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
#endif
    if (k4 == 0) {
        const int r0 = b64_0 * 64 + (l256 >> 2);
        const int r1 = b64_1 * 64 + (l256 >> 2);
        const int32_t sd0 = int32_t(acc0 - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10));
        const int32_t sd1 = int32_t(acc1 - (wd_sum[r1] << 7) - (hsu << 3) + (512u << 10));
        out_row_ptr[r0] = float(sd0) * (wd_sc[r0] * d_oscale * hsc);
        out_row_ptr[r1] = float(sd1) * (wd_sc[r1] * d_oscale * hsc);
    }
}

// ============================================================================
// Wave L4D-Down: 144-CTA x 256T Ping-Pong 2-Deep MoE Down (8 VGPR vs 16 VGPR,
//   targets <= 48 VGPR / 3-4 CTAs/MP, 256T full float2 h_buf quant, 0 B LMEM!)
//   + optional 288-CTA x 256T (64 rows/CTA) A/B variant.
// ============================================================================
inline int imma_musa_moe_down_mode() noexcept { return 1; }

inline bool imma_musa_moe_dedup_enabled() noexcept { return true; }

// Wave X17-B: Fail-closed opt-in toggle for 0-barrier SLC-direct perhead128 GDN wo kernel (R=2/4/8).
// S80 ELF/bench verdict: slc<2/4/8> V=62 (drops R=2 4-Cluster V=48 -> 2-Cluster, -4% b2 / -6.4% b8) vs orig V=48/53/54.
// Default OFF (opt-in via "1"): unset/""/"0" -> false, "1" -> true, any other value aborts (refuse to guess).
#if defined(__MUSA_BUILD__)
inline bool imma_musa_wo_slc_direct_enabled() noexcept { return false; }
#endif

// Wave X43: Fail-closed opt-in toggle for the native-IMMA PerHead128 WO kernel
// (imma_u4_c64_perhead128_souter_imma_n8_kernel). Default OFF (unset/""/"0" -> false,
// "1" -> true, any other value aborts) because its whole-segment fmaf accumulation can
// differ from the dp4a kernels by a few ULP; turn on only after S80 A/B.
inline bool imma_musa_wo_perhead128_imma_enabled() noexcept { return false; }

// Wave X99 (O-24): Fail-closed opt-in mode for the decoupled GDN-wo PerHead128 exact-R2 chain.
// 0 (default, unset/""/"0"): legacy paths unchanged. 1: (a) perhead128 rows<=2 dispatch uses
// the exact-R2 256-CTA consumer instead of the hardcoded R=4, and (b) the generic dense decode
// 4096 prequant site first tries a standalone per-head quantize kernel feeding that consumer.
// Any other value aborts (refuse to guess). Numeric semantics differ from the row-quantized
// legacy chain (per-head scales + R2 reduction tree), so this stays opt-in pending KL gating.
inline bool imma_musa_gdn_wo_ph128_r2_enabled() noexcept { return false; }

// Wave X138 (O-24): opt-in standalone GDN-wo PerHead128 exact-R3 chain ([collapsed-switch],
// default OFF, fail-closed on invalid values).
inline bool imma_musa_gdn_wo_ph128_r3_enabled() noexcept { return false; }

__device__ __forceinline__ void u4_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* __restrict__ sh,
                                                   float* __restrict__ s_wmax,
                                                   uint32_t* __restrict__ s_wsum,
                                                   int tid,
                                                   float& out_hsc,
                                                   uint32_t& out_hsu) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u4_block_max_256_shfl(am, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 2u * 128u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
        int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if ((tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
    out_hsu = u4_block_sum_256_shfl(lsum, s_wsum);
}

// Wave X2: Zero-shuffle 256-thread float2 quantizer for 512-element h_buf row (0-ULP bit-exact, 512 B scratch).
__device__ __forceinline__ void u4_quant_h512_256t_smem128(const float* __restrict__ h_row_ptr,
                                                           uint32_t* __restrict__ sh,
                                                           float* s_wmax,
                                                           uint32_t* s_wsum,
                                                           U4Red128Smem& s_red,
                                                           int tid,
                                                           float& out_hsc,
                                                           uint32_t& out_hsu) {
    const float2 v2 = HERD_AS_GLOBAL(const float2, h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 2u * 128u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
        int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if ((tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
#else
    s_red.u16[tid] = static_cast<uint16_t>(pair16);
    __syncthreads();
    if ((tid & 1) == 0) {
        sh[tid >> 1] = uint32_t(s_red.u16[tid]) | (uint32_t(s_red.u16[tid + 1]) << 16);
    }
    __syncthreads();
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    __syncthreads();
#endif
}

// Wave R10-A3: 256-thread float2 inline quantizer for 256-element TP2 shared h_buf row (zero OOB read!).
__device__ __forceinline__ void u4_quant_h256_256t_smem128(const float* __restrict__ h_row_ptr,
                                                           uint32_t* __restrict__ sh,
                                                           float* s_wmax,
                                                           uint32_t* s_wsum,
                                                           U4Red128Smem& s_red,
                                                           int tid,
                                                           float& out_hsc,
                                                           uint32_t& out_hsu) {
    float2 v2 = make_float2(0.0f, 0.0f);
    float am = 0.0f;
    if (tid < 128) {
        v2 = HERD_AS_GLOBAL(const float2, h_row_ptr)[tid];
        am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    }
    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 0u;
    if (tid < 128) {
        if (row_amax > 0.0f) {
            int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
            int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
            const uint32_t u0 = uint32_t(q0 + 128);
            const uint32_t u1 = uint32_t(q1 + 128);
            pair16 = u0 | (u1 << 8);
            lsum = u0 + u1;
        } else {
            lsum = 2u * 128u;
        }
    }
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if (tid < 128 && (tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
#else
    s_red.u16[tid] = static_cast<uint16_t>(pair16);
    __syncthreads();
    if (tid < 128 && (tid & 1) == 0) {
        sh[tid >> 1] = uint32_t(s_red.u16[tid]) | (uint32_t(s_red.u16[tid + 1]) << 16);
    }
    __syncthreads();
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    __syncthreads();
#endif
}

// Wave M10-B2B + Wave M10-M3: 256-thread float2 inline quantizer for 512-element h_buf row.
// Computes per-256-group sums (out_shs0 = K[0..255], out_shs1 = K[256..511]) for U3_g256 down
// (pad65=true -> 130-word bank-conflict-free layout) or U4 shared down (pad65=false -> 128 words,
// hsu = out_shs0 + out_shs1). s_wmax and s_wsum MUST be separate non-aliased shared arrays (never
// union members under __restrict__, which caused C99 §6.7.3.1 NoAlias UB under mcc -O3 reading
// float bit-patterns into shs0/shs1); keep convergent WAR barriers after u4_block_max_256_shfl
// and after reading s_wsum[7].
// Wave X4-B (CF-06): 0-shfl +0 B SMEM row-512 quantization reusing sh[0..127] before final pack.
__device__ __forceinline__ void u3_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* sh,
                                                   float* s_wmax,
                                                   uint32_t* s_wsum,
                                                   int tid,
                                                   bool pad65,
                                                   float& out_hsc,
                                                   uint32_t& out_shs0,
                                                   uint32_t& out_shs1) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
#if defined(__HIP_DEVICE_COMPILE__)
    float wm = am;
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 16));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 8));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = wm;
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                 fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 2u * 128u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
        int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
    uint32_t ws = lsum;
    ws += __shfl_xor_sync(0xffffffffu, ws, 16);
    ws += __shfl_xor_sync(0xffffffffu, ws, 8);
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = ws;
    __syncthreads();
    out_shs0 = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    if (pad65) {
        const int dst_half = (tid >> 7) * 65;
        reinterpret_cast<uint16_t*>(sh + dst_half)[tid & 127] = static_cast<uint16_t>(pair16);
    } else {
        const int word_idx = tid >> 1;
        reinterpret_cast<uint16_t*>(sh)[(word_idx << 1) | (tid & 1)] = static_cast<uint16_t>(pair16);
    }
    __syncthreads();
#else
    float* rf = reinterpret_cast<float*>(sh);
    if (tid < 128) rf[tid] = am;
    __syncthreads();
    if (tid >= 128) {
        const int i = tid - 128;
        rf[i] = fmaxf(rf[i], am);
    }
    __syncthreads();
    if (tid < 4) {
        const float* p = rf + tid * 32;
        float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        }
        s_wmax[tid] = m0;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    // Convergent WAR barrier: all warps finish reading s_wmax/sh before writing s_wsum/sh.
    __syncthreads();
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 2u * 128u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
        int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
    if (tid < 128) sh[tid] = lsum;
    __syncthreads();
    if (tid < 4) {
        uint32_t* p = sh + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        s_wsum[tid] = sum;
    }
    __syncthreads();
    if (tid >= 128) sh[tid - 128] = lsum;
    __syncthreads();
    if (tid < 4) {
        uint32_t* p = sh + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        s_wsum[4 + tid] = sum;
    }
    __syncthreads();
    out_shs0 = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    // Convergent WAR barrier: all reads of sh/s_wsum done before publishing packed uint16 pairs.
    __syncthreads();
    if (pad65) {
        const int dst_half = (tid >> 7) * 65;
        reinterpret_cast<uint16_t*>(sh + dst_half)[tid & 127] = static_cast<uint16_t>(pair16);
    } else {
        const int word_idx = tid >> 1;
        reinterpret_cast<uint16_t*>(sh)[(word_idx << 1) | (tid & 1)] = static_cast<uint16_t>(pair16);
    }
    __syncthreads();
#endif
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                      const int32_t* __restrict__ d_ids,
                                                      const float* __restrict__ h_buf,
                                                      float* __restrict__ d_buf,
                                                      size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                      int n_embd, int rr,
                                                      const uint8_t* __restrict__ sh_down_base,
                                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                                      const float* __restrict__ sh_h_buf,
                                                      float* __restrict__ sh_out, float sh_d_scale,
                                                      int sh_n_ff = 512) {
    // Grid: (n_embd / 128, y_cnt), Block: 256. 144 CTAs for B=1 (vs 72 CTAs in fw512),
    // ping-pong 2-deep uses ONLY 2x uint4 (8 VGPR) + midpoint w0 reload hiding GDDR6 latency behind w1,
    // with epilogue pointers sunk into k4 == 0; 0 B LMEM!
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

    const uint8_t* d_ptr = nullptr;
    const float* h_row_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * size_t(sh_n_ff);
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
    }

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float hsc = 0.0f;
    uint32_t hsu = 0u;
    if (k128 == 2) {
        float2 v2 = make_float2(0.0f, 0.0f);
        float am = 0.0f;
        if (tid < 128) {
            v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
            am = fmaxf(fabsf(v2.x), fabsf(v2.y));
        }
        const float row_amax = u4_block_max_256_shfl(am, s_wmax);
        hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t pair16 = 0x8080u;
        uint32_t lsum = 0u;
        if (tid < 128) {
            if (row_amax > 0.0f) {
                int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
                int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
                const uint32_t u0 = uint32_t(q0 + 128);
                const uint32_t u1 = uint32_t(q1 + 128);
                pair16 = u0 | (u1 << 8);
                lsum = u0 + u1;
            } else {
                lsum = 2u * 128u;
            }
        }
        const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
        if (tid < 128 && (tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
        hsu = u4_block_sum_256_shfl(lsum, s_wsum);
    } else {
        u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const int b64_1 = b64_0 + 1;

    HERD_GLOBAL_PTR(const uint4) wd_u4 = HERD_AS_GLOBAL(const uint4, d_ptr);
    HERD_GLOBAL_PTR(const uint4) wp0 = wd_u4 + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);
    HERD_GLOBAL_PTR(const uint4) wp1 = wd_u4 + size_t(b64_1) * size_t(k128) * 256u + size_t(tid);

    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w0 = wp0[0];
    uint4 w1 = wp1[0];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        const uint32_t* xp = sh + kt * 32 + k4;
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, x0, acc0); acc0 = __dp4a((w0.x >> 4) & 0x0F0F0F0Fu, x1, acc0);
        acc0 = __dp4a(w0.y & 0x0F0F0F0Fu, x2, acc0); acc0 = __dp4a((w0.y >> 4) & 0x0F0F0F0Fu, x3, acc0);
        acc0 = __dp4a(w0.z & 0x0F0F0F0Fu, x4, acc0); acc0 = __dp4a((w0.z >> 4) & 0x0F0F0F0Fu, x5, acc0);
        acc0 = __dp4a(w0.w & 0x0F0F0F0Fu, x6, acc0); acc0 = __dp4a((w0.w >> 4) & 0x0F0F0F0Fu, x7, acc0);
        if (kt + 1 < k128) w0 = wp0[size_t(kt + 1) * 256u];
        acc1 = __dp4a(w1.x & 0x0F0F0F0Fu, x0, acc1); acc1 = __dp4a((w1.x >> 4) & 0x0F0F0F0Fu, x1, acc1);
        acc1 = __dp4a(w1.y & 0x0F0F0F0Fu, x2, acc1); acc1 = __dp4a((w1.y >> 4) & 0x0F0F0F0Fu, x3, acc1);
        acc1 = __dp4a(w1.z & 0x0F0F0F0Fu, x4, acc1); acc1 = __dp4a((w1.z >> 4) & 0x0F0F0F0Fu, x5, acc1);
        acc1 = __dp4a(w1.w & 0x0F0F0F0Fu, x6, acc1); acc1 = __dp4a((w1.w >> 4) & 0x0F0F0F0Fu, x7, acc1);
        if (kt + 1 < k128) w1 = wp1[size_t(kt + 1) * 256u];
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
        const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
        float* out_row_ptr = is_sh ? (sh_out + size_t(a - rr) * size_t(n_embd))
                                   : (d_buf + size_t(a) * size_t(n_embd));
        const float d_oscale = is_sh ? sh_d_scale : 1.0f;
        const uint32_t bias_k = uint32_t(k128) << 17;
        const int r0 = b64_0 * 64 + (tid >> 2);
        const int r1 = b64_1 * 64 + (tid >> 2);
        const int32_t sd0 = int32_t(acc0 - (wd_sum[r0] << 7) - (hsu << 3) + bias_k);
        const int32_t sd1 = int32_t(acc1 - (wd_sum[r1] << 7) - (hsu << 3) + bias_k);
        out_row_ptr[r0] = float(sd0) * (wd_sc[r0] * d_oscale * hsc);
        out_row_ptr[r1] = float(sd1) * (wd_sc[r1] * d_oscale * hsc);
    }
}

// Quantize once per expert. A lane reads eight words of one K stripe.
__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_batch_kernel(const float* __restrict__ sh_h_buf,
                                const float* __restrict__ h_buf,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out) {
    __shared__ float maxima[4];
    __shared__ uint32_t sums[4];
    __shared__ U4Red128Smem s_red;
    const int slot = int(blockIdx.x);
    const int row = slot / 9;
    const int e = slot % 9;
    const int tid = int(threadIdx.x);
    const float* src = e ? h_buf + (row * 8 + e - 1) * 512 : sh_h_buf + row * 512;
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float amax = u4_block_max_128_smem(
        fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))), s_red, maxima);
    uint32_t sum = 0;
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    const uint32_t packed = u4_pack4_u8(v, inv, sum);
    const int stripe = (tid >> 5) * 4 + (tid & 3);
    h_u32_out[slot * 128 + stripe * 8 + ((tid >> 2) & 7)] = packed;
    const uint32_t total = u4_block_sum_128_smem(sum, s_red, sums);
    if (tid == 0) {
        h_sc_out[slot] = amax * (1.f / 127.f);
        h_su_out[slot] = total;
    }
}

// A warp owns two columns. Bit 2 selects the column; the other four
// lane bits select the sixteen disjoint 32-element stripes of its dot.
// Wave X2 (CF-06): 0-shfl convergent SMEM reduction (eliminates 4x cluster mutex per call).
__device__ __forceinline__ uint32_t u4_down_warp_dot(uint4 w, const uint4* x,
                                                     uint32_t* s_dot, int tid) {
    const uint4 lo = x[0];
    const uint4 hi = x[1];
    constexpr uint32_t mask = 0x0f0f0f0fu;
    uint32_t a = __dp4a(w.x & mask, lo.x, 0u);
    a = __dp4a((w.x >> 4) & mask, lo.y, a);
    a = __dp4a(w.y & mask, lo.z, a);
    a = __dp4a((w.y >> 4) & mask, lo.w, a);
    a = __dp4a(w.z & mask, hi.x, a);
    a = __dp4a((w.z >> 4) & mask, hi.y, a);
    a = __dp4a(w.w & mask, hi.z, a);
    a = __dp4a((w.w >> 4) & mask, hi.w, a);
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s_dot;
    (void)tid;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 8);
    a += __shfl_xor_sync(0xffffffffu, a, 16);
    return a;
#else
    s_dot[tid] = a;
    __syncthreads();
    uint32_t res = 0u;
    if ((tid & 27) == 0) {
        const int base = (tid & ~31) + (tid & 4);
        const uint32_t s0 = (s_dot[base + 0] + s_dot[base + 1]) + (s_dot[base + 2] + s_dot[base + 3]);
        const uint32_t s1 = (s_dot[base + 8] + s_dot[base + 9]) + (s_dot[base + 10] + s_dot[base + 11]);
        const uint32_t s2 = (s_dot[base + 16] + s_dot[base + 17]) + (s_dot[base + 18] + s_dot[base + 19]);
        const uint32_t s3 = (s_dot[base + 24] + s_dot[base + 25]) + (s_dot[base + 26] + s_dot[base + 27]);
        res = (s0 + s1) + (s2 + s3);
    }
    __syncthreads();
    return res;
#endif
}

template <int Rows>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_zerosync_combine_kernel(
    const void* const* __restrict__ d_slots_layer, const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ h_u32, const float* __restrict__ h_sc, const uint32_t* __restrict__ h_su,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    const uint8_t* __restrict__ sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off, float sh_d_scale,
    float* __restrict__ r_io, const float* __restrict__ sg, const float* __restrict__ d_wts,
    const float* __restrict__ prev_inj) {
    static_assert(Rows == 1 || Rows == 2);
    const int tid = int(threadIdx.x);
    const int bx = int(blockIdx.x);
    const int kt = (tid >> 3) & 3;
    const int k4 = tid & 3;
    const int local = (tid >> 5) * 2 + ((tid >> 2) & 1);
    const int col = bx * 16 + local;
    const int wi = ((bx & ~3) + kt) * 256 + ((bx & 3) * 16 + local) * 4 + k4;
    const int xi = (kt * 4 + k4) * 2;
    const auto* x = reinterpret_cast<const uint4*>(h_u32) + xi;
    const bool writer = kt == 0 && k4 == 0;
    __shared__ const uint8_t* weights[Rows * 8];
    __shared__ float shared_gate[Rows];
    __shared__ float inject[Rows * 4];
    __shared__ int match[8];
    __shared__ unsigned used;
    __shared__ float saved[8][16];
    __shared__ uint32_t s_dot[256]; // 1,024 B (total static 1,740 B; -512 B reclaimed shfl -> ELF ~1,760 B <= 3,072 B)
    if (tid < Rows * 8) {
        const int id = d_ids[tid];
        const auto* p = id < 0 ? nullptr : static_cast<const uint8_t*>(d_slots_layer[id]);
        weights[tid] = p ? p + down_off : nullptr;
    }
    if (tid < Rows) shared_gate[tid] = 1.0f / (1.0f + expf(-sg[tid]));
    if (tid < Rows * 4) inject[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inj[tid] * 0.25f))));
    if constexpr (Rows == 2) {
        // Match slots, not probabilities: overlapping routes can have different
        // activations and must be accumulated in the second row's own order.
        if (tid == 0) {
            unsigned mask = 0;
            for (int i = 0; i < 8; ++i) {
                int peer = -1;
                for (int j = 0; j < 8; ++j) {
                    if (!(mask & (1u << j)) && d_ids[i] >= 0 && d_ids[i] == d_ids[8 + j]) {
                        peer = j;
                        mask |= 1u << j;
                        break;
                    }
                }
                match[i] = peer;
            }
            used = mask;
        }
    }
    __syncthreads();

    auto dequant = [&](uint32_t dot, uint32_t wsum, float scale, int slot) {
        const int32_t centered = int32_t(dot - (wsum << 7) - (h_su[slot] << 3) + (512u << 10));
        return float(centered) * (scale * h_sc[slot]);
    };
    float comb0 = 0.f, comb1 = 0.f;
    HERD_GLOBAL_PTR(const uint4) sh_u4 = HERD_AS_GLOBAL(const uint4, sh_down_base);
    const uint4 shared = sh_u4[wi];
    const unsigned sh0 = u4_down_warp_dot(shared, x, s_dot, tid);
    unsigned sh1 = 0;
    if constexpr (Rows == 2) sh1 = u4_down_warp_dot(shared, x + 9 * 32, s_dot, tid);
    if (writer) {
        const uint32_t sum = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off)[col];
        const float sc = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off)[col] * sh_d_scale;
        comb0 = shared_gate[0] * dequant(sh0, sum, sc, 0);
        if constexpr (Rows == 2) comb1 = shared_gate[1] * dequant(sh1, sum, sc, 9);
    }
    // Each saved element has one writer, which also consumes it.
    // All weights[k] / used / match[k] conditions are CTA-uniform -> 0-shfl s_dot stays strictly convergent.
#pragma unroll 1
    for (int k = 0; k < Rows * 8; ++k) {
        const uint8_t* dp = weights[k];
        if (!dp) continue;
        if constexpr (Rows == 2) {
            if (k >= 8 && (used & (1u << (k - 8)))) {
                if (writer) comb1 = fmaf(d_wts[k], saved[k - 8][local], comb1);
                continue;
            }
        }
        const int slot = k + 1 + (k >> 3);
        HERD_GLOBAL_PTR(const uint4) dp_u4 = HERD_AS_GLOBAL(const uint4, dp);
        const uint4 w = dp_u4[wi];
        const uint32_t dot = u4_down_warp_dot(w, x + slot * 32, s_dot, tid);
        int peer = -1;
        uint32_t other = 0;
        if constexpr (Rows == 2) {
            if (k < 8) peer = match[k];
            if (peer >= 0) other = u4_down_warp_dot(w, x + (10 + peer) * 32, s_dot, tid);
        }
        if (writer) {
            const uint32_t sum = reinterpret_cast<const uint32_t*>(dp + d_wsums_off)[col];
            const float sc = reinterpret_cast<const float*>(dp + d_scales_off)[col];
            const float value = dequant(dot, sum, sc, slot);
            if (k < 8) comb0 = fmaf(d_wts[k], value, comb0);
            else comb1 = fmaf(d_wts[k], value, comb1);
            if constexpr (Rows == 2) {
                if (peer >= 0) saved[peer][local] = dequant(other, sum, sc, 10 + peer);
            }
        }
    }
    if (writer) {
#pragma unroll
        for (int c = 0; c < Rows * 4; ++c) {
            const int pos = c * 2048 + col;
            r_io[pos] = fmaf(c < 4 ? comb0 : comb1, inject[c], r_io[pos]);
        }
    }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                     const int32_t* __restrict__ d_ids,
                                                     const float* __restrict__ h_buf,
                                                     float* __restrict__ d_buf,
                                                     size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                     int n_embd, int rr,
                                                     const uint8_t* __restrict__ sh_down_base,
                                                     size_t sh_d_sc_off, size_t sh_d_su_off,
                                                     const float* __restrict__ sh_h_buf,
                                                     float* __restrict__ sh_out, float sh_d_scale) {
    // Grid: (n_embd / 64, y_cnt), Block: 256. 288 CTAs (9.0 exact waves on 32 MPs), 2-deep 8 VGPR, 0 B LMEM.
    const int b64 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    size_t sc_off = d_scales_off, su_off = d_wsums_off;
    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    float d_oscale = 1.0f;

    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        sc_off = sh_d_sc_off; su_off = sh_d_su_off;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
        d_oscale = sh_d_scale;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float hsc = 0.0f;
    uint32_t hsu = 0u;
    u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);

    const int k4 = tid & 3;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
    const uint4* wp = wd_u4 + size_t(b64) * 4u * 256u + size_t(tid);

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt = w_cur;
        if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sh + kt * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0], acc);  acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4], acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8], acc);  acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1); acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int r0 = b64 * 64 + (tid >> 2);
        const int32_t sd0 = int32_t(acc - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10));
        out_row_ptr[r0] = float(sd0) * (wd_sc[r0] * d_oscale * hsc);
    }
}

// ============================================================================
// Wave L5: Lightweight Pre-Route Top-8 Kernel for Dedup MoE (n CTAs x 256T, 0 B LMEM)
//   - Runs BEFORE dedup_gu (launched with INLINE_TOP8 = false) so 272..528 CTAs skip
//     16x __syncthreads() + Top-8 VGPR pressure and duplicate CTAs early-exit after 64B read!
//   - Bit-identical tie-breaking (`u4_route_float_to_sortable_u32` + `255 - tid`) and
//     softmax normalization (`6.103515625e-5f` floor) to inline Top-8.
// ============================================================================
// Wave X7-A: 3-barrier 256T full-parallel 32-bit Rank-Count + 8T parallel SFU Softmax
// (0-shfl, 0-ballot, 0-atomic, 0-LMEM, 0 64-bit math, 0 Stage-3 global reload, 1,120 B SMEM <= 1,536 B).
// Exact 0-ULP equivalence on all 2^32 IEEE-754 float32 bit patterns & n_expert in [1..256]:
//   For tid < n_expert, sortable u32 key u0 = u4_route_float_to_sortable_u32(v0) preserves total float
//   bit-order (+0.0 > -0.0, +qNaN > +Inf > ... > -Inf > -qNaN); ties break strictly toward smaller index:
//     j < tid  ==> K(j) > K(tid) iff s_u[j] >= u0
//     j > tid  ==> K(j) > K(tid) iff s_u[j] >  u0  (OOB j >= n_expert has s_u[j] == 0u, and 0u > u0 is always false!)
//   Hence rank(tid) is a strict bijection on [0, n_expert) with zero ties and zero WAW races.
__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_batch_kernel(const float* __restrict__ rl, int n_expert,
                                int32_t* __restrict__ d_ids, float* __restrict__ d_wts, int max_k = 8, float prob_thresh = 0.0f) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* lg = rl + size_t(tok) * size_t(n_expert);

    __shared__ uint32_t s_u[256];     // 1,024 B: 32-bit sortable keys
    __shared__ int32_t  s_top_id[8];  //    32 B
    __shared__ float    s_top_val[8]; //    32 B
    __shared__ float    s_e[8];       //    32 B (1,120 B total static SMEM)

    // Phase 1: Coalesced load of raw float32 value & 32-bit sortable key (OOB slots initialized to 0u).
    float v0 = -3.4e38f;
    uint32_t u0 = 0u;
    if (tid < n_expert) {
        v0 = lg[tid];
        u0 = u4_route_float_to_sortable_u32(v0);
    }
    s_u[tid] = u0;
    __syncthreads(); // Barrier #1: all 256 sortable keys ready in s_u[0..255].

    // Phase 2: 256-thread full-parallel 32-bit rank count with warp-uniform 32-element tiling & early exit.
    int rank = 0;
    if (tid < n_expert) {
        const int warp_base = tid & ~31;
#pragma unroll 1
        for (int b = 0; b < 256; b += 32) {
            if (rank >= 8) break;
            if (b < warp_base) {
#pragma unroll 1
                for (int k = 0; k < 32; k += 4) {
                    rank += int(s_u[b + k + 0] >= u0)
                          + int(s_u[b + k + 1] >= u0)
                          + int(s_u[b + k + 2] >= u0)
                          + int(s_u[b + k + 3] >= u0);
                }
            } else if (b > warp_base) {
#pragma unroll 1
                for (int k = 0; k < 32; k += 4) {
                    rank += int(s_u[b + k + 0] > u0)
                          + int(s_u[b + k + 1] > u0)
                          + int(s_u[b + k + 2] > u0)
                          + int(s_u[b + k + 3] > u0);
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < 32; k += 4) {
                    const uint32_t a0 = s_u[b + k + 0];
                    const uint32_t a1 = s_u[b + k + 1];
                    const uint32_t a2 = s_u[b + k + 2];
                    const uint32_t a3 = s_u[b + k + 3];
                    rank += int((a0 > u0) || (a0 == u0 && (b + k + 0) < tid))
                          + int((a1 > u0) || (a1 == u0 && (b + k + 1) < tid))
                          + int((a2 > u0) || (a2 == u0 && (b + k + 2) < tid))
                          + int((a3 > u0) || (a3 == u0 && (b + k + 3) < tid));
                }
            }
        }
        if (rank < 8) {
            s_top_id[rank] = tid;
            s_top_val[rank] = v0;
        }
    } else if (tid < 8) {
        // Fallback for n_expert < 8: matches reference sentinel (id=255, val=-3.4e38f), zero uninit SMEM reads.
        s_top_id[tid] = 255;
        s_top_val[tid] = -3.4e38f;
    }
    __syncthreads(); // Barrier #2: exact Top-8 indices & raw float32 values ready (0 global reload).

    // Phase 3: 8-thread parallel SFU softmax with exact 6.103515625e-5f floor & 0-ULP addition tree.
    if (tid < 8) {
#if defined(__MUSA_ARCH__)
        s_e[tid] = herd::musa_math::expf_fast(s_top_val[tid] - s_top_val[0]);
#else
        s_e[tid] = expf(s_top_val[tid] - s_top_val[0]);
#endif
    }
    __syncthreads(); // Barrier #3: all 8 exponentials ready.

    const bool do_prune = (max_k < 8 || prob_thresh > 0.0f);
    if (tid < 8) {
        const float denom = fmaxf(((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) + ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7])), 6.103515625e-5f);
        const size_t base_out = size_t(tok) * 8u;
        if (!do_prune) { d_ids[base_out + size_t(tid)] = s_top_id[tid]; d_wts[base_out + size_t(tid)] = s_e[tid] / denom; }
        else { const bool keep = (tid == 0) || (tid < max_k && (s_e[tid] / denom) >= prob_thresh); s_e[tid] = keep ? s_e[tid] : 0.0f; s_top_id[tid] = keep ? s_top_id[tid] : -1; }
    }
    if (do_prune) { __syncthreads(); if (tid < 8) { const float kd = fmaxf(((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) + ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7])), 6.103515625e-5f); const size_t bo = size_t(tok) * 8u; const int32_t oid = s_top_id[tid]; d_ids[bo + size_t(tid)] = oid; d_wts[bo + size_t(tid)] = (oid >= 0) ? (s_e[tid] / kd) : 0.0f; } }
}

// ============================================================================
// Wave X12-B2: Fused Top-8 + Compact LPT Deduplication Plan (0 extra VRAM, 0 extra launch)
//   - Placed at tail 1,536 B (offset 64,000 B) of 64 KiB imma_moe_h_preq_scratch (disjoint from
//     37,440 B subr2 prequant and 46,080 B per32 scratch).
//   - Sorts active unique experts descending by cnt (ties broken by original slot ascending),
//     packing all empty duplicate expert slots to the tail with cnt==0 for 1-instruction 0-SMEM/
//     0-barrier early exit in GU/DOWN consumers.
// ============================================================================
struct alignas(16) ImmaCompactDedupPlan {
    int32_t  eid[64];
    int32_t  cnt[64];
    uint64_t dst_pack[64];
    uint64_t tok_pack[64];
};
static_assert(sizeof(ImmaCompactDedupPlan) == 1536u, "ImmaCompactDedupPlan must stay exact 1536 B");
static constexpr size_t kImmaCompactDedupPlanOffset = (size_t(64) << 10) - sizeof(ImmaCompactDedupPlan); // 64000 B

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_and_compact_dedup_kernel(const float* __restrict__ rl,
                                            int n_expert, int n,
                                            int32_t* __restrict__ d_ids,
                                            float* __restrict__ d_wts,
                                            ImmaCompactDedupPlan* __restrict__ plan, int max_k = 8, float prob_thresh = 0.0f) {
    const int tid = int(threadIdx.x);
    const int rr = n * 8;

    alignas(8) __shared__ union {
        struct {
            uint32_t s_u[256];
            int32_t  s_top_id[8];
            float    s_top_val[8];
            float    s_e[8];
        } rt;
        struct {
            uint64_t dst_pack[64];
            uint64_t tok_pack[64];
        } pl;
    } sm;
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_u_eid[64];
    __shared__ int32_t s_u_cnt[64];
    __shared__ int32_t s_out_slot[64];

    // Phase 1: Exact 0-ULP Top-8 + SFU softmax for tok in [0..n-1], caching ids in s_ids[0..rr-1].
#pragma unroll 1
    for (int tok = 0; tok < n; ++tok) {
        const float* lg = rl + size_t(tok) * size_t(n_expert);
        float v0 = -3.4e38f;
        uint32_t u0 = 0u;
        if (tid < n_expert) {
            v0 = lg[tid];
            u0 = u4_route_float_to_sortable_u32(v0);
        }
        sm.rt.s_u[tid] = u0;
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
                        rank += int(sm.rt.s_u[b + k + 0] >= u0)
                              + int(sm.rt.s_u[b + k + 1] >= u0)
                              + int(sm.rt.s_u[b + k + 2] >= u0)
                              + int(sm.rt.s_u[b + k + 3] >= u0);
                    }
                } else if (b > warp_base) {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        rank += int(sm.rt.s_u[b + k + 0] > u0)
                              + int(sm.rt.s_u[b + k + 1] > u0)
                              + int(sm.rt.s_u[b + k + 2] > u0)
                              + int(sm.rt.s_u[b + k + 3] > u0);
                    }
                } else {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        const uint32_t a0 = sm.rt.s_u[b + k + 0];
                        const uint32_t a1 = sm.rt.s_u[b + k + 1];
                        const uint32_t a2 = sm.rt.s_u[b + k + 2];
                        const uint32_t a3 = sm.rt.s_u[b + k + 3];
                        rank += int((a0 > u0) || (a0 == u0 && (b + k + 0) < tid))
                              + int((a1 > u0) || (a1 == u0 && (b + k + 1) < tid))
                              + int((a2 > u0) || (a2 == u0 && (b + k + 2) < tid))
                              + int((a3 > u0) || (a3 == u0 && (b + k + 3) < tid));
                    }
                }
            }
            if (rank < 8) {
                sm.rt.s_top_id[rank] = tid;
                sm.rt.s_top_val[rank] = v0;
            }
        } else if (tid < 8) {
            sm.rt.s_top_id[tid] = 255;
            sm.rt.s_top_val[tid] = -3.4e38f;
        }
        __syncthreads();

        if (tid < 8) {
#if defined(__MUSA_ARCH__)
            sm.rt.s_e[tid] = herd::musa_math::expf_fast(sm.rt.s_top_val[tid] - sm.rt.s_top_val[0]);
#else
            sm.rt.s_e[tid] = expf(sm.rt.s_top_val[tid] - sm.rt.s_top_val[0]);
#endif
        }
        __syncthreads();

        const bool do_prune = (max_k < 8 || prob_thresh > 0.0f);
        if (tid < 8) {
            const float denom = fmaxf(((sm.rt.s_e[0] + sm.rt.s_e[1]) + (sm.rt.s_e[2] + sm.rt.s_e[3])) + ((sm.rt.s_e[4] + sm.rt.s_e[5]) + (sm.rt.s_e[6] + sm.rt.s_e[7])), 6.103515625e-5f);
            const size_t base_out = size_t(tok) * 8u;
            const int32_t chosen_id = sm.rt.s_top_id[tid];
            if (!do_prune) { d_ids[base_out + size_t(tid)] = chosen_id; d_wts[base_out + size_t(tid)] = sm.rt.s_e[tid] / denom; s_ids[tok * 8 + tid] = chosen_id; }
            else { const bool keep = (tid == 0) || (tid < max_k && (sm.rt.s_e[tid] / denom) >= prob_thresh); sm.rt.s_e[tid] = keep ? sm.rt.s_e[tid] : 0.0f; sm.rt.s_top_id[tid] = keep ? chosen_id : -1; }
        }
        if (do_prune) { __syncthreads(); if (tid < 8) { const float kd = fmaxf(((sm.rt.s_e[0] + sm.rt.s_e[1]) + (sm.rt.s_e[2] + sm.rt.s_e[3])) + ((sm.rt.s_e[4] + sm.rt.s_e[5]) + (sm.rt.s_e[6] + sm.rt.s_e[7])), 6.103515625e-5f); const size_t bo = size_t(tok) * 8u; const int32_t oid = sm.rt.s_top_id[tid]; d_ids[bo + size_t(tid)] = oid; d_wts[bo + size_t(tid)] = (oid >= 0) ? (sm.rt.s_e[tid] / kd) : 0.0f; s_ids[tok * 8 + tid] = oid; } }

        __syncthreads();
    }

    // Phase 2A: Parallel deduplication preserving exact first_in_tok semantics (supports cnt up to 8).
    if (tid < 64) {
        s_out_slot[tid] = -1;
    }
    if (tid < rr) {
        const int tok = tid >> 3;
        const int slot = tid & 7;
        const int eid = s_ids[tid];
        int c = 0;
        uint64_t dp = 0ULL;
        uint64_t tp = 0ULL;
        if (eid >= 0) {
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ids[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool seen_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ids[idx] == eid) {
                        seen_prev = true;
                        break;
                    }
                }
                if (!seen_prev) {
                    c = 1;
                    dp = uint64_t(tid);
                    tp = uint64_t(tok);
                    for (int tn = tok + 1; tn < n; ++tn) {
                        for (int s = 0; s < 8; ++s) {
                            if (s_ids[tn * 8 + s] == eid) {
                                const int da = tn * 8 + s;
                                dp |= uint64_t(da) << (c * 8);
                                tp |= uint64_t(tn) << (c * 8);
                                ++c;
                                break;
                            }
                        }
                    }
                }
            } else {
                c = 1;
                dp = uint64_t(tid);
                tp = uint64_t(tok);
            }
        }
        s_u_eid[tid] = (c > 0) ? eid : -1;
        s_u_cnt[tid] = c;
        sm.pl.dst_pack[tid] = dp;
        sm.pl.tok_pack[tid] = tp;
    }
    __syncthreads();

    // Phase 2B: Lock-free descending LPT rank-count (strict bijection [0..U-1], ties by slot ascending).
    if (tid < rr) {
        const int c = s_u_cnt[tid];
        if (c > 0) {
            int pos = 0;
#pragma unroll 1
            for (int b = 0; b < rr; ++b) {
                const int cb = s_u_cnt[b];
                if (cb > c || (cb == c && b < tid)) ++pos;
            }
            s_out_slot[pos] = tid;
        }
    }
    __syncthreads();

    // Phase 2C: Coalesced plan writeback (empty slots [U..63] zeroed with eid=-1, cnt=0).
    if (tid < 64) {
        const int src = (tid < rr) ? s_out_slot[tid] : -1;
        if (src >= 0) {
            plan->eid[tid] = s_u_eid[src];
            plan->cnt[tid] = s_u_cnt[src];
            plan->dst_pack[tid] = sm.pl.dst_pack[src];
            plan->tok_pack[tid] = sm.pl.tok_pack[src];
        } else {
            plan->eid[tid] = -1;
            plan->cnt[tid] = 0;
            plan->dst_pack[tid] = 0ULL;
            plan->tok_pack[tid] = 0ULL;
        }
    }
}

// ============================================================================
// Wave L4B + Wave L5 + Wave M4-E2: Static MUSA-Graph, 0-LMEM, 0-ULP-Diff, 2-Deep Ping-Pong
//   In-Place Global Physical Expert Deduplication + Shared Expert Merge for n in {2..8}
//   - Grid.y shrinks to rr + (HAS_SHARED ? 1 : 0): single Shared slot a == rr writes rows 0..n-1.
//   - Production path pre-routes via `imma_u4_route_top8_batch_kernel` then launches INLINE_TOP8=false;
//     INLINE_TOP8=true branch kept intact for R <= 4 (R=2: 2x128T k0..k1; R=4: 4x64T k0..k3).
//   - R == 8 lifts dedup to all 64 slots (`s_ti[R * 8]`, `uint64_t` dst/tok pack, 4-row chunking
//     with `m_sub` sub-row gating, SMEM union `sx` <-> `sp` <= 8,448 B <= 8,704 B, 0-atomic, 0-LMEM).
//   - CTA-uniform first_in_tok + earlier-token early-exit (0 weight DRAM traffic for duplicate CTAs).
//   - Ping-pong 2-deep weight prefetch (strictly 2x uint4 = 8 VGPR) + packed dst/tok -> <= 48 VGPR, 0 B LMEM!
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__)
#define HERD_MOE_SMEM_RO_REF(var, s) const auto& var = (s)
#define HERD_MOE_R16_SEL_REF(s) const auto& sel = (s)
#else
#define HERD_MOE_SMEM_RO_REF(var, s) const volatile auto& var = (s)
#define HERD_MOE_R16_SEL_REF(s) const volatile auto& sel = (s)
#endif

template <int R, bool HAS_SHARED, bool INLINE_TOP8, bool SPLIT_PROJ = false, bool LPT_2TILE = false, bool LOW_VGPR = false, bool FULL_SMEM = false, bool SPLIT_SP = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const float* __restrict__ rl, int n_expert,
                                              int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off,
                                              size_t gu_scales_off, size_t gu_wsums_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                              int sh_n_ff = 512, int y_total = 0) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    static_assert(!SPLIT_PROJ || R == 2);
    constexpr int kSubR = (R <= 3) ? 2 : 4;
    constexpr int kSxWords = (R == 4 && FULL_SMEM) ? 2048 : 512;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x); // 0..15 (32 rows/CTA)
    const int tid = int(threadIdx.x);
    const int y_eff = (LPT_2TILE && R == 2 && HAS_SHARED && y_total > 0) ? y_total : (int(blockIdx.y) + 1);
    const int by_step = LPT_2TILE ? int(gridDim.y) : 1;

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        // Wave M5-B2 + Wave X2: 0-shfl INLINE_TOP8 half-fold scratch inside sm union
        // (<= 1,664 B <= 2,048 B -> 0 B static SMEM increase; R==2 stays strictly 2,112 B!).
        struct {
            uint64_t kb[128];
            uint64_t wb8[16];
            float tv[kMaxSlots];
            float ew[kMaxSlots];
        } rt;
    } sm;
    __shared__ unsigned int sp_g_sep[SPLIT_SP ? (kSubR * 32) : 1];
    __shared__ unsigned int sp_u_sep[SPLIT_SP ? (kSubR * 32) : 1];
    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            float* out_base;
            uint32_t dt;
            int count;
            float g_oscale;
            float u_oscale;
            float clamp;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "GU routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;

    // Wave X68: When LPT_2TILE && y_eff > gridDim.y (e.g., 17 logical tiles on 16-row grid = 256 CTAs),
    // blockIdx.y == 0 handles Shared (by_tile == 0) first then Routed slot 15 (by_tile == 16).
    // When LPT_2TILE == false (default OFF), y_eff == blockIdx.y + 1 and by_step == 1 (compile-time single-trip, zero barrier overhead).
    for (int by_tile = int(blockIdx.y); by_tile < y_eff; by_tile += by_step) {
        const bool has_next_tile = LPT_2TILE && (by_tile + int(gridDim.y) < y_eff);
        const int a = HAS_SHARED ? ((by_tile == 0) ? rr : (by_tile - 1)) : by_tile; // 0..rr-1 routed, rr single merged shared slot
        const bool is_sh = HAS_SHARED && (by_tile == 0);
        if (is_sh && b32 >= (sh_n_ff >> 5)) {
            if constexpr (!LPT_2TILE) return;
            if (has_next_tile) __syncthreads();
            continue;
        }

    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            if constexpr (R <= 4) {
                if (tid < kMaxSlots) s_ti[tid] = -1;
                auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
                if constexpr (R == 2) {
                    const int grp = tid >> 7;
                    const int lt = tid & 127;
                    float v0 = -3.4e38f, v1 = -3.4e38f;
                    uint64_t k0 = 0ULL, k1 = 0ULL;
                    if (grp < n) {
                        const float* lg = rl + size_t(grp) * size_t(n_expert);
                        if (lt < n_expert) {
                            v0 = lg[lt];
                            k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - lt);
                        }
                        if (lt + 128 < n_expert) {
                            v1 = lg[lt + 128];
                            k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (lt + 128));
                        }
                    }
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        const uint64_t best = mx2(k0, k1);
                        if (lt < 64) sm.rt.kb[grp * 64 + lt] = best;
                        __syncthreads();
                        if (lt >= 64) {
                            const int p = grp * 64 + (lt - 64);
                            sm.rt.kb[p] = mx2(sm.rt.kb[p], best);
                        }
                        __syncthreads();
                        if (lt < 8) {
                            const int b = grp * 64 + lt * 8;
                            uint64_t m = mx2(mx2(sm.rt.kb[b + 0], sm.rt.kb[b + 1]), mx2(sm.rt.kb[b + 2], sm.rt.kb[b + 3]));
                            m = mx2(m, mx2(mx2(sm.rt.kb[b + 4], sm.rt.kb[b + 5]), mx2(sm.rt.kb[b + 6], sm.rt.kb[b + 7])));
                            sm.rt.wb8[grp * 8 + lt] = m;
                        }
                        __syncthreads();
                        if (grp < n) {
                            const uint64_t* wb = sm.rt.wb8 + grp * 8;
                            const uint64_t win = mx2(
                                mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3])),
                                mx2(mx2(wb[4], wb[5]), mx2(wb[6], wb[7])));
                            const int win_id = 255 - int(win & 0xFFu);
                            if (lt == 0) s_ti[grp * 8 + j] = win_id;
                            if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                            if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
                        }
                        __syncthreads();
                    }
                    if (b32 == 0 && a == 0) {
                        if (grp < n && lt < 8) {
                            sm.rt.ew[grp * 8 + lt] = herd::musa_math::expf_fast(
                                sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
                        }
                        __syncthreads();
                        if (grp < n && lt < 8) {
                            const float* ew = sm.rt.ew + grp * 8;
                            const float s = ((ew[0] + ew[1]) + (ew[2] + ew[3])) +
                                            ((ew[4] + ew[5]) + (ew[6] + ew[7]));
                            const float denom = fmaxf(s, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = ew[lt] / denom;
                        }
                        __syncthreads(); // Convergent WAR guard: finish sm.rt reads before writing sm.sx!
                    }
                } else {
                    const int grp = tid >> 6;
                    const int lt = tid & 63;
                    float v0 = -3.4e38f, v1 = -3.4e38f, v2 = -3.4e38f, v3 = -3.4e38f;
                    uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k3 = 0ULL;
                    if (grp < n) {
                        const float* lg = rl + size_t(grp) * size_t(n_expert);
                        if (lt < n_expert) {
                            v0 = lg[lt];
                            k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - lt);
                        }
                        if (lt + 64 < n_expert) {
                            v1 = lg[lt + 64];
                            k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (lt + 64));
                        }
                        if (lt + 128 < n_expert) {
                            v2 = lg[lt + 128];
                            k2 = (uint64_t(u4_route_float_to_sortable_u32(v2)) << 32) | uint32_t(255 - (lt + 128));
                        }
                        if (lt + 192 < n_expert) {
                            v3 = lg[lt + 192];
                            k3 = (uint64_t(u4_route_float_to_sortable_u32(v3)) << 32) | uint32_t(255 - (lt + 192));
                        }
                    }
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        const uint64_t best = mx2(mx2(k0, k1), mx2(k2, k3));
                        if (lt < 32) sm.rt.kb[grp * 32 + lt] = best;
                        __syncthreads();
                        if (lt >= 32) {
                            const int p = grp * 32 + (lt - 32);
                            sm.rt.kb[p] = mx2(sm.rt.kb[p], best);
                        }
                        __syncthreads();
                        if (lt < 4) {
                            const int b = grp * 32 + lt * 8;
                            uint64_t m = mx2(mx2(sm.rt.kb[b + 0], sm.rt.kb[b + 1]), mx2(sm.rt.kb[b + 2], sm.rt.kb[b + 3]));
                            m = mx2(m, mx2(mx2(sm.rt.kb[b + 4], sm.rt.kb[b + 5]), mx2(sm.rt.kb[b + 6], sm.rt.kb[b + 7])));
                            sm.rt.wb8[grp * 4 + lt] = m;
                        }
                        __syncthreads();
                        if (grp < n) {
                            const uint64_t* wb = sm.rt.wb8 + grp * 4;
                            const uint64_t win = mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3]));
                            const int win_id = 255 - int(win & 0xFFu);
                            if (lt == 0) s_ti[grp * 8 + j] = win_id;
                            if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                            if (lt + 64 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
                            if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v2; k2 = 0ULL; }
                            if (lt + 192 == win_id) { sm.rt.tv[grp * 8 + j] = v3; k3 = 0ULL; }
                        }
                        __syncthreads();
                    }
                    if (b32 == 0 && a == 0) {
                        if (grp < n && lt < 8) {
                            sm.rt.ew[grp * 8 + lt] = herd::musa_math::expf_fast(
                                sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
                        }
                        __syncthreads();
                        if (grp < n && lt < 8) {
                            const float* ew = sm.rt.ew + grp * 8;
                            const float s = ((ew[0] + ew[1]) + (ew[2] + ew[3])) +
                                            ((ew[4] + ew[5]) + (ew[6] + ew[7]));
                            const float denom = fmaxf(s, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = ew[lt] / denom;
                        }
                        __syncthreads(); // Convergent WAR guard: finish sm.rt reads before writing sm.sx!
                    }
                }
            }
        } else {
            if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
            __syncthreads();
        }
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
        tok_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool dup_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) { dup_prev = true; break; }
            }
            if (dup_prev) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    const int kt_beg = SPLIT_PROJ ? 0 : (R == 2 ? half * 4 : half * 8);
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half == 1 ? u_ptr0 : g_ptr0) + w_base;
    const uint4* wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(u_ptr0) + w_base;

    // Wave M7-A + Wave M10-O1: Per-uint32 in-place nibble unpack with single SMEM base pointer
    // (eliminates redundant xp1 pointer VGPR across K-loop -> all 4 R==2 instantiations <= 64 VGPR!).
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int m_sub,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (m_sub >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (m_sub >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (m_sub >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    // Wave M4-E2 + Wave M5-A2 + Wave M7-A + Wave M9-B2 + Wave X2 (0-shfl sm.sx reuse + SFU SiLU):
    //   - R == 2: Single-iteration Zero-Reload 2-Pass K-Half (eliminates outer loop + wgp1/wup1 + keeps
    //     packed dt_sub in 1 VGPR + sinks g_ptr/u_ptr/epilogue metadata inside `if (half == 0 && k4 == 0)`!)
    //   - R in {4, 8}: 4-row chunking + Zero-Reload 4-Pass Split-K=2 K-Quarter (kSxWords == 512 -> SMEM <= 2,304 B!),
    //     1 weight read for cnt<=4, ceil(cnt/4) for 5..8!
    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
        const uint32_t* x0 = x_u32 + size_t((dt_sub >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        const uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (m_sub >= 2) {
            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();
        // This barrier retires every ID read, including the tile leader's publication.
        // The pass swap publishes the descriptor before the epilogue reads it.
        if (tid == 0) {
            if constexpr (SPLIT_PROJ) {
                s_ti_u.selected = {
                    reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                    reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                    reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                    reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                    is_sh ? sh_h_buf : h_buf, dt_sub, m_sub,
                    is_sh ? sh_g_scale : 1.0f, is_sh ? sh_u_scale : 1.0f,
                    is_sh ? sh_clamp : clamp_limit,
                };
            } else {
                s_ti[0] = eid;
                s_ti[1] = int32_t(dt_sub);
                s_ti[2] = m_sub;
            }
        }

        const int ko_base = kt_beg * 32 + k4;
        unsigned int ag0 = 0u, ag1 = 0u;
        unsigned int au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
        // Each pass stages 1024 inputs. For split projections, each half scans all eight stripes.
        constexpr int stripes = SPLIT_PROJ ? 8 : 4;
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < stripes; ++k) {
                const int ko = ko_base + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, m_sub >= 2);
                if (k + 1 < stripes) { wgp += 256u; g = wgp[0]; }
                else if (pass == 0) { wgp += (9u - stripes) * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                if constexpr (!SPLIT_PROJ) {
                    const uint4 u = wup[0];
                    dp_u4_r2(u, sm.sx + ko, au0, au1, m_sub >= 2);
                    if (k + 1 < 4) { wup += 256u; }
                    else if (pass == 0) { wup += 5u * 256u; }
                }
            }
            if (pass == 0) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (m_sub >= 2) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }

        // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
            if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) sm.sp.sp_g[0 * 32 + col] = ag0;
                sm.sp.sp_u[0 * 32 + col] = SPLIT_PROJ ? ag0 : au0;
                if (m_sub >= 2) {
                    if constexpr (!SPLIT_PROJ) sm.sp.sp_g[1 * 32 + col] = ag1;
                    sm.sp.sp_u[1 * 32 + col] = SPLIT_PROJ ? ag1 : au1;
                }
            }
            __syncthreads();

            // Wave M5-A2 + Wave M7-A + Wave M8-A + Wave M10-O1 + Wave M10-P2: Sink epilogue pointers/scalars,
            // recompute ep_is_sh locally, and read back s_ti[0..2] with LICM barrier (all 4 R==2 <= 64 VGPR!).
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = b32 * 32 + col;
                const bool ep_is_sh = HAS_SHARED && (by_tile == 0);
                bool ep_has1;
                uint32_t ep_dt, wgs7, wus7;
                float wgs_c, wus_c, cl;
                float* out_base;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_has1 = sel.count >= 2;
                    ep_dt = sel.dt;
                    wgs7 = sel.wg_sum[row] << 7;
                    wus7 = sel.wu_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    cl = sel.clamp;
                    out_base = sel.out_base;
                } else {
                    ep_has1 = (s_ti[2] >= 2);
                    int ep_eid = s_ti[0];
                    HERD_KEEP_REG_1(ep_eid);
                    ep_dt = uint32_t(s_ti[1]);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    out_base = ep_is_sh ? sh_h_buf : h_buf;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums[tk];
                    const float xs = x_scales[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * size_t(ep_is_sh ? sh_n_ff : 512) + size_t(row)] =
                        (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                emit_row(int(ep_dt & 0xFFu), int((ep_dt >> 16) & 0xFFu),
                         ag0 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[0 * 32 + col]), au0 + sm.sp.sp_u[0 * 32 + col]);
                if (ep_has1) {
                    emit_row(int((ep_dt >> 8) & 0xFFu), int((ep_dt >> 24) & 0xFFu),
                             ag1 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[1 * 32 + col]), au1 + sm.sp.sp_u[1 * 32 + col]);
                }
            }
        }
    } else {
        const int qg = tid >> 6;
        const int l64 = tid & 63;
        const uint32_t* const sx_half = sm.sx + half * 256;
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const uint64_t d_sub = dst_pack >> (off * 8);
            const uint64_t t_sub = tok_pack >> (off * 8);

            // Wave M9-B2: Zero-Reload 4-Pass Split-K=2 K-Quarter (kSxWords == 512 -> <= 2,840 B SMEM <= 3 KiB!).
            // sm.sx[0..255] holds half==0 (K[0..1023], 4 rows x 64 words = seg p in 0..3),
            // sm.sx[256..511] holds half==1 (K[1024..2047], 4 rows x 64 words = seg 4+p in 4..7).
            // Four 64-thread groups (qg = tid >> 6, l64 = tid & 63) coalesce-load all 4 quarters once
            // into 8 explicit scalar VGPRs (0-LMEM), write Pass 0 directly, and swap Passes 1..3 convergently.
            unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
            unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
            if constexpr (FULL_SMEM && R == 4) {
                const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
                const int pq = qg * 64 + l64;
                uint32_t* const sx_w = sm.sx + qg * 512;
                sx_w[0 * 64 + l64] = xr0[pq];
                sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
                if (m_sub >= 2) {
                    const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
                    sx_w[1 * 64 + l64] = xr1[pq];
                    sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
                }
                if (m_sub >= 3) {
                    const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
                    sx_w[2 * 64 + l64] = xr2[pq];
                    sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
                }
                if (m_sub >= 4) {
                    const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
                    sx_w[3 * 64 + l64] = xr3[pq];
                    sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
                }
                __syncthreads();
                const uint4* wg_it = wgp;
                const uint4* wu_it = wup;
                uint4 g = wgp[0];
                uint4 u = wup[0];
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const uint32_t* const sx_ph = sm.sx + p * 512 + half * 256;
#pragma unroll 1
                    for (int k = 0; k < 2; ++k) {
                        const int ko = k * 32 + k4;
                        dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                        if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                        asm volatile("" ::: "memory");
                        dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                        if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
                    }
                }
            } else if constexpr (LOW_VGPR && R == 4) {
                const uint4* wg_it = wgp;
                const uint4* wu_it = wup;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    if (qg < m_sub) {
                        const uint32_t* const xrq = x_u32 + size_t((t_sub >> (qg * 8)) & 0xFFu) * 512u;
                        const int pq = p * 64 + l64;
                        sm.sx[qg * 64 + l64] = xrq[pq];
                        sm.sx[256 + qg * 64 + l64] = xrq[256 + pq];
                    }
                    __syncthreads();
#pragma unroll 1
                    for (int k = 0; k < 2; ++k) {
                        const int ko = k * 32 + k4;
                        const uint4 g = wg_it[0];
                        dp_u4_r4(g, sx_half, ko, m_sub, ag0, ag1, ag2, ag3);
                        if (k + 1 < 2 || p < 3) wg_it += 256u;
                        asm volatile("" ::: "memory");
                        const uint4 u = wu_it[0];
                        dp_u4_r4(u, sx_half, ko, m_sub, au0, au1, au2, au3);
                        if (k + 1 < 2 || p < 3) wu_it += 256u;
                    }
                    if (p < 3) __syncthreads();
                }
            } else {
            const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
            const uint32_t q0_0 = xr0[qg * 64 + l64];
            const uint32_t q1_0 = xr0[256 + qg * 64 + l64];
            uint32_t q0_1 = 0u, q1_1 = 0u;
            uint32_t q0_2 = 0u, q1_2 = 0u;
            uint32_t q0_3 = 0u, q1_3 = 0u;
            if (m_sub >= 2) {
                const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
                q0_1 = xr1[qg * 64 + l64];
                q1_1 = xr1[256 + qg * 64 + l64];
            }
            if (m_sub >= 3) {
                const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
                q0_2 = xr2[qg * 64 + l64];
                q1_2 = xr2[256 + qg * 64 + l64];
            }
            if (m_sub >= 4) {
                const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
                q0_3 = xr3[qg * 64 + l64];
                q1_3 = xr3[256 + qg * 64 + l64];
            }
            if (qg == 0) {
                sm.sx[0 * 64 + l64] = q0_0; sm.sx[256 + 0 * 64 + l64] = q1_0;
                if (m_sub >= 2) { sm.sx[1 * 64 + l64] = q0_1; sm.sx[256 + 1 * 64 + l64] = q1_1; }
                if (m_sub >= 3) { sm.sx[2 * 64 + l64] = q0_2; sm.sx[256 + 2 * 64 + l64] = q1_2; }
                if (m_sub >= 4) { sm.sx[3 * 64 + l64] = q0_3; sm.sx[256 + 3 * 64 + l64] = q1_3; }
            }
            __syncthreads();


            // Wave L5 + Wave M9-B2: Ping-pong 2-deep weight prefetch (strictly 2x uint4 = 8 VGPR)
            // with local advancing pointers (preserves outer wgp/wup across R==8 chunks) + g->u SMEM GVN break.
            const uint4* wg_it = wgp;
            const uint4* wu_it = wup;
            uint4 g = wgp[0];
            uint4 u = wup[0];
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
#pragma unroll 1
                for (int k = 0; k < 2; ++k) {
                    const int ko = k * 32 + k4;
                    dp_u4_r4(g, sx_half, ko, m_sub, ag0, ag1, ag2, ag3);
                    if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                    asm volatile("" ::: "memory");
                    dp_u4_r4(u, sx_half, ko, m_sub, au0, au1, au2, au3);
                    if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
                }
                if (p < 3) {
                    __syncthreads();
                    if (qg == p + 1) {
                        sm.sx[0 * 64 + l64] = q0_0; sm.sx[256 + 0 * 64 + l64] = q1_0;
                        if (m_sub >= 2) { sm.sx[1 * 64 + l64] = q0_1; sm.sx[256 + 1 * 64 + l64] = q1_1; }
                        if (m_sub >= 3) { sm.sx[2 * 64 + l64] = q0_2; sm.sx[256 + 2 * 64 + l64] = q1_2; }
                        if (m_sub >= 4) { sm.sx[3 * 64 + l64] = q0_3; sm.sx[256 + 3 * 64 + l64] = q1_3; }
                    }
                    __syncthreads();
                }
            }
            }

            // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
            if constexpr (!SPLIT_SP) { __syncthreads(); }
            u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
            if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
            if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sm.sx);
            if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sm.sx);

            unsigned int* spg_ptr = SPLIT_SP ? sp_g_sep : sm.sp.sp_g;
            unsigned int* spu_ptr = SPLIT_SP ? sp_u_sep : sm.sp.sp_u;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                spg_ptr[0 * 32 + col] = ag0; spu_ptr[0 * 32 + col] = au0;
                if (m_sub >= 2) { spg_ptr[1 * 32 + col] = ag1; spu_ptr[1 * 32 + col] = au1; }
                if (m_sub >= 3) { spg_ptr[2 * 32 + col] = ag2; spu_ptr[2 * 32 + col] = au2; }
                if (m_sub >= 4) { spg_ptr[3 * 32 + col] = ag3; spu_ptr[3 * 32 + col] = au3; }
            }
            __syncthreads();

            // Wave M5-A2 + Wave M7-A: Sink epilogue metadata pointers/scalars inside `if (half == 0 && k4 == 0)`!
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = b32 * 32 + col;
                const uint8_t* ep_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
                const uint8_t* g_ptr = is_sh ? sh_gate_base : (ep_base + gate_off);
                const uint8_t* u_ptr = is_sh ? sh_up_base : (ep_base + up_off);
                const size_t g_sc_off = is_sh ? sh_g_sc_off : gu_scales_off;
                const size_t g_su_off = is_sh ? sh_g_su_off : gu_wsums_off;
                const size_t u_sc_off = is_sh ? sh_u_sc_off : gu_scales_off;
                const size_t u_su_off = is_sh ? sh_u_su_off : gu_wsums_off;
                const float g_oscale = is_sh ? sh_g_scale : 1.0f;
                const float u_oscale = is_sh ? sh_u_scale : 1.0f;
                const float cl = is_sh ? sh_clamp : clamp_limit;
                float* const out_base = is_sh ? sh_h_buf : h_buf;
                const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                const uint32_t wgs7 = wg_sum[row] << 7;
                const uint32_t wus7 = wu_sum[row] << 7;
                const float wgs_c = wg_sc[row] * g_oscale;
                const float wus_c = wu_sc[row] * u_oscale;

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums[tk];
                    const float xs = x_scales[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * size_t(is_sh ? sh_n_ff : 512) + size_t(row)] =
                        (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                emit_row(int(d_sub & 0xFFu), int(t_sub & 0xFFu),
                         ag0 + spg_ptr[0 * 32 + col], au0 + spu_ptr[0 * 32 + col]);
                if (m_sub >= 2) {
                    emit_row(int((d_sub >> 8) & 0xFFu), int((t_sub >> 8) & 0xFFu),
                             ag1 + spg_ptr[1 * 32 + col], au1 + spu_ptr[1 * 32 + col]);
                }
                if (m_sub >= 3) {
                    emit_row(int((d_sub >> 16) & 0xFFu), int((t_sub >> 16) & 0xFFu),
                             ag2 + spg_ptr[2 * 32 + col], au2 + spu_ptr[2 * 32 + col]);
                }
                if (m_sub >= 4) {
                    emit_row(int((d_sub >> 24) & 0xFFu), int((t_sub >> 24) & 0xFFu),
                             ag3 + spg_ptr[3 * 32 + col], au3 + spu_ptr[3 * 32 + col]);
                }
            }
            // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
            if constexpr (!SPLIT_SP) { if (off + kSubR < cnt) __syncthreads(); }
        }
    }
        if constexpr (LPT_2TILE) { if (has_next_tile) __syncthreads(); }
    }
}


template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false, class Route>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const Route* __restrict__ routes,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int n, int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int sh_n_ff = 512) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sp_g_sep[128];
    __shared__ unsigned int sp_u_sep[128];
    __shared__ int32_t s_ti[32];

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
    } else if constexpr (std::is_same_v<Route, RocmRouteSlot>) {
        const RocmRouteSlot slot = routes[a];
        if (slot.count == 0 || slot.eid < 0) return;
        eid = slot.eid;
        cnt = slot.count;
        d_sub = slot.dst_pack;
        t_sub = slot.tok_pack;
    } else {
        if (tid < 32) s_ti[tid] = (tid < rr) ? routes[tid] : -1;
        __syncthreads();
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();
    if (tid == 0) {
        s_ti[0] = eid;
        s_ti[1] = int32_t(d_sub);
        s_ti[2] = int32_t(t_sub);
        s_ti[3] = m_sub;
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + lt) + size_t(half * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (half == 0 && k4 == 0) {
            const int row_pf = b32 * 32 + (lt >> 2);
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    u4_reduce4_u32_pair_smem(ag0, au0, sx);
    if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sx);
    if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sx);
    if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sx);

    if (half == 1 && k4 == 0) {
        const int col = lt >> 2;
        sp_g_sep[0 * 32 + col] = ag0; sp_u_sep[0 * 32 + col] = au0;
        if (m_sub >= 2) { sp_g_sep[1 * 32 + col] = ag1; sp_u_sep[1 * 32 + col] = au1; }
        if (m_sub >= 3) { sp_g_sep[2 * 32 + col] = ag2; sp_u_sep[2 * 32 + col] = au2; }
        if (m_sub >= 4) { sp_g_sep[3 * 32 + col] = ag3; sp_u_sep[3 * 32 + col] = au3; }
    }
    __syncthreads();

    if (half == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = s_ti[0];
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = uint32_t(s_ti[1]);
        const uint32_t ep_t = uint32_t(s_ti[2]);
        const int ep_m = s_ti[3];
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const uint32_t wgs7 = PF_META ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = PF_META ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = PF_META ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = PF_META ? wus_c_pf : (wu_sc[row] * u_oscale);

        auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = x_sums[tk];
            const float xs = x_scales[tk];
            const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wgs_c * xs);
            float uv = float(su_i) * (wus_c * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            out_base[size_t(slot_idx) * size_t(ep_is_sh ? sh_n_ff : 512) + size_t(row)] =
                (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
        };

        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                 ag0 + sp_g_sep[0 * 32 + col], au0 + sp_u_sep[0 * 32 + col]);
        if (ep_m >= 2) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                     ag1 + sp_g_sep[1 * 32 + col], au1 + sp_u_sep[1 * 32 + col]);
        }
        if (ep_m >= 3) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                     ag2 + sp_g_sep[2 * 32 + col], au2 + sp_u_sep[2 * 32 + col]);
        }
        if (ep_m >= 4) {
            emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                     ag3 + sp_g_sep[3 * 32 + col], au3 + sp_u_sep[3 * 32 + col]);
        }
    }
}

// [collapsed-switch]: two adjacent 32-row output blocks share one
// route/dedup pass and one sx activation load. Each tile recalculates its
// weight pointers and PF_META registers, clears accumulators, and executes
// the original main loop, shuffle reduction, split-K exchange, tail
// barrier, and float epilogue verbatim (strictly 0-ULP on HIP).
template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_mt2_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const int32_t* __restrict__ d_ids,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int n, int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int sh_n_ff = 512) {
    const int b32_base = int(blockIdx.x) * 2;
    const int b32 = b32_base;
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= 16) return;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sp_g_sep[128];
    __shared__ unsigned int sp_u_sep[128];
    __shared__ int32_t s_ti[32];

    if (!is_sh) {
        if (tid < 32) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();
    if (tid == 0) {
        s_ti[0] = eid;
        s_ti[1] = int32_t(d_sub);
        s_ti[2] = int32_t(t_sub);
        s_ti[3] = m_sub;
    }

#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
    const int b32 = b32_base + tile;
    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + lt) + size_t(half * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (half == 0 && k4 == 0) {
            const int row_pf = b32 * 32 + (lt >> 2);
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    u4_reduce4_u32_pair_smem(ag0, au0, sx);
    if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sx);
    if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sx);
    if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sx);

    if (half == 1 && k4 == 0) {
        const int col = lt >> 2;
        sp_g_sep[0 * 32 + col] = ag0; sp_u_sep[0 * 32 + col] = au0;
        if (m_sub >= 2) { sp_g_sep[1 * 32 + col] = ag1; sp_u_sep[1 * 32 + col] = au1; }
        if (m_sub >= 3) { sp_g_sep[2 * 32 + col] = ag2; sp_u_sep[2 * 32 + col] = au2; }
        if (m_sub >= 4) { sp_g_sep[3 * 32 + col] = ag3; sp_u_sep[3 * 32 + col] = au3; }
    }
    __syncthreads();

    if (half == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = s_ti[0];
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = uint32_t(s_ti[1]);
        const uint32_t ep_t = uint32_t(s_ti[2]);
        const int ep_m = s_ti[3];
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const uint32_t wgs7 = PF_META ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = PF_META ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = PF_META ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = PF_META ? wus_c_pf : (wu_sc[row] * u_oscale);

        auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = x_sums[tk];
            const float xs = x_scales[tk];
            const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wgs_c * xs);
            float uv = float(su_i) * (wus_c * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            out_base[size_t(slot_idx) * size_t(ep_is_sh ? sh_n_ff : 512) + size_t(row)] =
                (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
        };

        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                 ag0 + sp_g_sep[0 * 32 + col], au0 + sp_u_sep[0 * 32 + col]);
        if (ep_m >= 2) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                     ag1 + sp_g_sep[1 * 32 + col], au1 + sp_u_sep[1 * 32 + col]);
        }
        if (ep_m >= 3) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                     ag2 + sp_g_sep[2 * 32 + col], au2 + sp_u_sep[2 * 32 + col]);
        }
        if (ep_m >= 4) {
            emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                     ag3 + sp_g_sep[3 * 32 + col], au3 + sp_u_sep[3 * 32 + col]);
        }
    }
    __syncthreads();
    }
}

// [collapsed-switch]: dual-lane epilogue for the LV64 GU kernel.
// On HIP, k4=0 and k4=1 both hold the complete shuffled half partials,
// so they emit even/odd routed rows in parallel. Non-HIP falls back to
// the single k4==0 lane. All arithmetic and output indices are verbatim.
template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_epi2_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const int32_t* __restrict__ d_ids,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int n, int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int sh_n_ff = 512) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sp_g_sep[128];
    __shared__ unsigned int sp_u_sep[128];
    __shared__ int32_t s_ti[32];

    if (!is_sh) {
        if (tid < 32) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();
    if (tid == 0) {
        s_ti[0] = eid;
        s_ti[1] = int32_t(d_sub);
        s_ti[2] = int32_t(t_sub);
        s_ti[3] = m_sub;
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + lt) + size_t(half * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (half == 0 && k4 == 0) {
            const int row_pf = b32 * 32 + (lt >> 2);
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    u4_reduce4_u32_pair_smem(ag0, au0, sx);
    if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sx);
    if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sx);
    if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sx);

    if (half == 1 && k4 == 0) {
        const int col = lt >> 2;
        sp_g_sep[0 * 32 + col] = ag0; sp_u_sep[0 * 32 + col] = au0;
        if (m_sub >= 2) { sp_g_sep[1 * 32 + col] = ag1; sp_u_sep[1 * 32 + col] = au1; }
        if (m_sub >= 3) { sp_g_sep[2 * 32 + col] = ag2; sp_u_sep[2 * 32 + col] = au2; }
        if (m_sub >= 4) { sp_g_sep[3 * 32 + col] = ag3; sp_u_sep[3 * 32 + col] = au3; }
    }
    __syncthreads();

#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kEpiLanes = 2;
#else
    constexpr int kEpiLanes = 1;
#endif
    if (half == 0 && k4 < kEpiLanes) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = s_ti[0];
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = uint32_t(s_ti[1]);
        const uint32_t ep_t = uint32_t(s_ti[2]);
        const int ep_m = s_ti[3];
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const bool use_pf = PF_META && (k4 == 0);
        const uint32_t wgs7 = use_pf ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = use_pf ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = use_pf ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = use_pf ? wus_c_pf : (wu_sc[row] * u_oscale);

        auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = x_sums[tk];
            const float xs = x_scales[tk];
            const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wgs_c * xs);
            float uv = float(su_i) * (wus_c * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            out_base[size_t(slot_idx) * size_t(ep_is_sh ? sh_n_ff : 512) + size_t(row)] =
                (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
        };

        if (k4 == 0) {
            emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                     ag0 + sp_g_sep[0 * 32 + col], au0 + sp_u_sep[0 * 32 + col]);
            if (ep_m >= 3) {
                emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                         ag2 + sp_g_sep[2 * 32 + col], au2 + sp_u_sep[2 * 32 + col]);
            }
        } else {
            if (ep_m >= 2) {
                emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                         ag1 + sp_g_sep[1 * 32 + col], au1 + sp_u_sep[1 * 32 + col]);
            }
            if (ep_m >= 4) {
                emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                         ag3 + sp_g_sep[3 * 32 + col], au3 + sp_u_sep[3 * 32 + col]);
            }
        }
    }
}

// [collapsed-switch]: row-repartitioned LV64 GU kernel. Each 128-thread
// half owns 16 disjoint output rows over the full K (8 lanes/row), eliminating
// the split-K sp_g_sep/sp_u_sep SMEM exchange and the tail __syncthreads.
// Strictly 0-ULP: identical __dp4a product set per output element, uint32
// modulo addition is associative/commutative, float epilogue verbatim.
template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const int32_t* __restrict__ d_ids,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int n, int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int sh_n_ff = 512) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;

    __shared__ uint32_t sx[2048];
    __shared__ int32_t s_ti[32];

    if (!is_sh) {
        if (tid < 32) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int lr = lt >> 3;
    const int lane8 = lt & 7;
    const int k4 = lane8 & 3;
    const int kh = lane8 >> 2;
    const int col = half * 16 + lr;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + col * 4 + k4) + size_t(kh * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (lane8 == 0) {
            const int row_pf = b32 * 32 + col;
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + kh * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + kh * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + kh * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    auto reduce8_pair = [&](unsigned int& a, unsigned int& b, uint32_t* s) {
#if defined(__HIP_DEVICE_COMPILE__)
        (void)s;
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        b += __shfl_xor_sync(0xffffffffu, b, 1);
        b += __shfl_xor_sync(0xffffffffu, b, 2);
        b += __shfl_xor_sync(0xffffffffu, b, 4);
#else
        s[tid] = a;
        s[256 + tid] = b;
        __syncthreads();
        if (lane8 == 0) {
            unsigned int sa = 0u, sb = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) { sa += s[tid + i]; sb += s[256 + tid + i]; }
            a = sa; b = sb;
        }
        __syncthreads();
#endif
    };
    reduce8_pair(ag0, au0, sx);
    if (m_sub >= 2) reduce8_pair(ag1, au1, sx);
    if (m_sub >= 3) reduce8_pair(ag2, au2, sx);
    if (m_sub >= 4) reduce8_pair(ag3, au3, sx);

    if (lane8 == 0) {
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = eid;
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = d_sub;
        const uint32_t ep_t = t_sub;
        const int ep_m = m_sub;
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const uint32_t wgs7 = PF_META ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = PF_META ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = PF_META ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = PF_META ? wus_c_pf : (wu_sc[row] * u_oscale);

        auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = x_sums[tk];
            const float xs = x_scales[tk];
            const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wgs_c * xs);
            float uv = float(su_i) * (wus_c * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            out_base[size_t(slot_idx) * size_t(ep_is_sh ? sh_n_ff : 512) + size_t(row)] =
                (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
        };

        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                 ag0, au0);
        if (ep_m >= 2) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                     ag1, au1);
        }
        if (ep_m >= 3) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                     ag2, au2);
        }
        if (ep_m >= 4) {
            emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                     ag3, au3);
        }
    }
}

// Wave CDM-8A + Wave X8-B1: 1-CTA-per-row (128T float4, 0-shfl) batch pre-quantizer for MoE h_buf + sh_h_buf.
// 128-bit coalesced float4 load + direct linear u4_pack4_u8 writeback eliminates sh_tmp[128], cuts 9 -> 4
// barriers, and removes 36-CTA tail wave via __launch_bounds__(128, 8) (0-ULP bit-identical!).
__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_batch_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int n_sh,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out,
                                int sh_n_ff = 512,
                                const int32_t* __restrict__ d_ids = nullptr) {
    (void)n_sh;
    const int b = int(blockIdx.x);
    if (b < rr && d_ids && HERD_AS_GLOBAL(const int32_t, d_ids)[b] < 0) return;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const int row_elems = is_sh ? sh_n_ff : 512;
    const int active_v4 = row_elems >> 2;
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * size_t(row_elems)) : (h_buf + size_t(b) * 512u);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (tid < active_v4) {
        v = reinterpret_cast<const float4*>(src)[tid];
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (tid < active_v4) {
        if (row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            packed = u4_pack4_u8(v, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    const uint32_t hsu = u4_block_sum_128_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_su_out[b] = hsu;
    }
}

// Wave X93 Campaign 1: Standalone O-24 slot-range h512 pre-quantizer (b = b_offset + blockIdx.x).
// Strictly 0-ULP replica of imma_u4_quant_h512_batch_kernel so Shared slots [16..17] (2x128T) and
// Routed slots [0..15] (16x128T) can run in separate CDM-overlapped batches without touching the
// legacy batch kernel.
__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_range_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int b_offset,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out,
                                int sh_n_ff = 512,
                                const int32_t* __restrict__ d_ids = nullptr) {
    const int b = b_offset + int(blockIdx.x);
    if (b < rr && d_ids && HERD_AS_GLOBAL(const int32_t, d_ids)[b] < 0) return;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const int row_elems = is_sh ? sh_n_ff : 512;
    const int active_v4 = row_elems >> 2;
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * size_t(row_elems)) : (h_buf + size_t(b) * 512u);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (tid < active_v4) {
        v = reinterpret_cast<const float4*>(src)[tid];
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (tid < active_v4) {
        if (row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            packed = u4_pack4_u8(v, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    const uint32_t hsu = u4_block_sum_128_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_su_out[b] = hsu;
    }
}

// Wave X30-A: 1-CTA-per-row (128T float4, 0-shfl) batch pre-quantizer for U3_g256 MoE DOWN + Shared U4 DOWN.
// Emits flat128 packed uint32_t + row scale + two g256 half-row sums (shs0 = [0..255], shs1 = [256..511]),
// matching u3_quant_h512_256t bit-for-bit (0-ULP) while eliminating 16x redundant 10-barrier in-kernel quant.
__global__ void __launch_bounds__(128, 8)
imma_u3_quant_h512_batch_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int n_sh,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_shs_out) {
    (void)n_sh;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * 512u) : (h_buf + size_t(b) * 512u);
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_amax > 0.0f) {
        const float hinv = 127.0f / row_amax;
        packed = u4_pack4_u8(v, hinv, lsum);
    } else {
        lsum = 4u * 128u;
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    s_red.u[tid] = lsum;
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = s_red.u + tid * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        s_wsum[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_shs_out[size_t(b) * 2u + 0u] = s_wsum[0] + s_wsum[1];
        h_shs_out[size_t(b) * 2u + 1u] = s_wsum[2] + s_wsum[3];
    }
}

static void* g_moe_h_preq_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static void* g_gdn_scale_cx_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static void* g_u3_r8_16row_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
constexpr size_t kU3R8_16RowScratchBytes = size_t(2) << 20;

static uint8_t* imma_moe_h_preq_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_moe_h_preq_buf[dev]) return static_cast<uint8_t*>(g_moe_h_preq_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    // Wave X18-A + Wave R5-B: 128 KiB scratch (was 64 KiB) so R=16 dedup prequant (tot_h=144 -> 74,880 B) fits safely;
    // kImmaCompactDedupPlanOffset (64,000 B, tail 1,536 B for R=4/8 compact LUT) remains inside the allocation.
    if (cudaMalloc(&p, size_t(128) << 10) == cudaSuccess && p) {
        g_moe_h_preq_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static uint8_t* imma_u3_r8_16row_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_u3_r8_16row_buf[dev]) return static_cast<uint8_t*>(g_u3_r8_16row_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, kU3R8_16RowScratchBytes) == cudaSuccess && p) {
        g_u3_r8_16row_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static inline bool imma_musa_moe_down_prequant_enabled() noexcept { return true; }

static inline bool imma_musa_moe_down_prequant_r2_enabled() noexcept { return true; }

// Wave X30-A: Fail-closed toggle enabling external 128T batch h512 pre-quantization for U3_g256 MoE DOWN
// (+ Shared U4 DOWN), eliminating 16x redundant 10-barrier u3_quant_h512_256t calls per expert (0-ULP, default ON).
static inline bool imma_musa_u3_down_prequant_enabled() noexcept { return true; }

// Wave X65-D1: Fail-closed toggle enabling DEFER_LOAD=true in U3_g256 MoE GU dedup kernel
// (single live uint4 weight vector at a time, targeting <=48 VGPR for 4-CTA/MP). Default OFF until S80 A/B verified.
static inline bool imma_musa_u3_gu_defer_load_enabled() noexcept { return false; }

// Wave X10-B1: Fail-closed toggle for PerGroup32 MoE gu -> down fusion (eliminates 40x/beat quant_h512_batch,
// 0 weight repack, 0 extra VRAM via 64 KiB imma_moe_h_preq_scratch). Default OFF until S80 A/B verified.
static inline bool imma_musa_moe_per32_h_enabled() noexcept { return false; }

// Wave X12-B1: Fail-closed toggle for 32-CTA/expert single-64-row-tile PerGroup32 MoE down kernel
// (eliminates SERIAL_TILE 2-tile loop, halves epilogue barriers, drops VGPR <= 44-48V, eliminates b2 272-CTA half-wave).
static inline bool imma_musa_moe_per32_down_r64_enabled() noexcept { return false; }

// Wave X12-B2: Fail-closed toggle for compact LPT deduplication plan (subr2 backend, R in {4, 8}).
static inline bool imma_musa_moe_compact_dedup_enabled() noexcept { return false; }

// Wave X67: Fail-closed toggle to route n == 3 through the R=4 MoE dedup path
// (unlocks compact_dedup<4>, per32<4>, and down_r64<4> for wlen=3 beats). Default OFF.
static inline bool imma_musa_moe_r3_use_r4_enabled() noexcept { return false; }

// Wave X68: Fail-closed toggle to compact B=2 (y_total == 17) MoE GU/DOWN grids
// from dim3(16, 17) (272 CTAs, 8.5-wave tail on 32-MP S80) to dim3(16, 16) (256 CTAs,
// 8 full waves) via a static 2-tile LPT loop on blockIdx.y == 0 covering Shared + slot 15.
// Default OFF; invalid values abort.
static inline bool imma_musa_moe_256cta_lpt_enabled() noexcept { return false; }

// Wave X138 (O-24): Fail-closed default-OFF toggle for R=3 256-CTA full-wave compact MoE
// (V2_union_cnt_v4 standalone GU/DOWN kernels when u <= 15 / total_slots <= 16, 0-ULP).
static inline bool imma_musa_moe_r3_compact_enabled() noexcept { return false; }

// Wave X84: Default-OFF fail-closed toggle for paired 4-lane epilogue reduction in MoE down
// (R==2, !SERIAL_TILE, PREQUANT_H, HAS_SHARED): adds 1,024 B SMEM (~2,136 B << 3,072 B cliff)
// to cut MUSA epilogue barriers from 8->4 (has1=true) / 4->2 (has1=false), strictly 0-ULP.
static inline bool imma_musa_moe_down_batch_red_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

template <bool ENABLED>
struct ImmaMoeDownSh2Buf {
    uint32_t a[1];
};
template <>
struct ImmaMoeDownSh2Buf<true> {
    uint32_t a[256];
};

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false, bool LPT_2TILE = false, bool BATCH_RED = false, bool PAR_Q4 = false, bool PF4 = false>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          size_t sh_d_sc_off, size_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale,
                                                          const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                          const float* __restrict__ h_sc_preq = nullptr,
                                                          const uint32_t* __restrict__ h_su_preq = nullptr,
                                                          int sh_n_ff = 512, int y_total = 0) {
    // Grid: (n_embd / 128, HAS_SHARED ? rr + 1 : rr), Block: 256.
    // Wave L5 + Wave M4-E2 + Wave M7-A: Ping-pong 2-deep (strictly 2x uint4 = 8 VGPR: w0/w1 across b64_0 & b64_1) +
    //   SMEM s_hsc/s_hsu + uint64_t dst_pack + 4-row chunking + epilogue pointer/scalar sinking +
    //   per-uint32 in-place nibble unpack + R==2 single-iteration path + __launch_bounds__(256, R==2 ? 4 : 3)!
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    static_assert(!SERIAL_TILE || R == 2);
    constexpr int kSubR = (R <= 3) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int y_eff = (LPT_2TILE && R == 2 && HAS_SHARED && y_total > 0) ? y_total : (int(blockIdx.y) + 1);
    const int by_step = LPT_2TILE ? int(gridDim.y) : 1;

    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            struct {
                const float* wd_sc;
                const uint32_t* wd_sum;
                float* out_base;
                uint32_t dst;
                bool has1;
                float d_oscale;
            } selected;
            float hsc[kSubR];
            uint32_t hsu[kSubR];
        } ep;
    } route;
    static_assert(sizeof(route) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    auto& s_ti = route.ids;
    // The first quantizer barrier retires the IDs before lane zero publishes
    // scales and sums. Keep them outside selected so its assignment preserves them.
    auto& s_ti_u = route.ep;
    auto& s_hsc = route.ep.hsc;
    auto& s_hsu = route.ep.hsu;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ ImmaMoeDownSh2Buf<BATCH_RED> sh2;
    __shared__ U4Red128Smem s_red;

    // Wave X68: When LPT_2TILE && y_eff > gridDim.y (e.g., 17 logical tiles on 16-row grid = 256 CTAs),
    // blockIdx.y == 0 handles Shared (by_tile == 0) first then Routed slot 15 (by_tile == 16).
    for (int by_tile = int(blockIdx.y); by_tile < y_eff; by_tile += by_step) {
        const bool has_next_tile = LPT_2TILE && (by_tile + int(gridDim.y) < y_eff);
        const int a = HAS_SHARED ? ((by_tile == 0) ? rr : (by_tile - 1)) : by_tile;
        const bool is_sh = HAS_SHARED && (by_tile == 0);
        const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool dup_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) { dup_prev = true; break; }
            }
            if (dup_prev) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);

    // Both rows share the same K index in the 128-word activation slabs.
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sh_base, int ko, int m_sub,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sh_base[0 * 128 + ko + off],     a0);
            a0 = __dp4a(hi, sh_base[0 * 128 + ko + off + 4], a0);
            if (m_sub >= 2) {
                a1 = __dp4a(lo, sh_base[1 * 128 + ko + off],     a1);
                a1 = __dp4a(hi, sh_base[1 * 128 + ko + off + 4], a1);
            }
            if (m_sub >= 3) {
                a2 = __dp4a(lo, sh_base[2 * 128 + ko + off],     a2);
                a2 = __dp4a(hi, sh_base[2 * 128 + ko + off + 4], a2);
            }
            if (m_sub >= 4) {
                a3 = __dp4a(lo, sh_base[3 * 128 + ko + off],     a3);
                a3 = __dp4a(hi, sh_base[3 * 128 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        if constexpr (PREQUANT_H) {
            const int base_off = is_sh ? rr : 0;
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = h_u32_preq[size_t(idx0) * 128u + size_t(tid)];
            } else if (m_sub >= 2) {
                sh[tid] = h_u32_preq[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            // Retire s_ti reads before tid0 publishes s_hsc/s_hsu below: route.ep
            // (hsc/hsu right after selected) overlaps ids[] in the route union, so
            // publishing scales before this barrier would clobber ids yet to be read
            // by the cnt scan (token0 CTAs still scanning token1 slots 2..5).
            __syncthreads();
            if (tid == 0) {
                s_hsc[0] = h_sc_preq[idx0];
                s_hsu[0] = h_su_preq[idx0];
                if (m_sub >= 2) {
                    s_hsc[1] = h_sc_preq[idx1];
                    s_hsu[1] = h_su_preq[idx1];
                }
            }
            // The barrier above already retired s_ti; this barrier publishes
            // s_hsc/s_hsu before the s_ti_u.selected write below reuses ids[].
            __syncthreads(); // Retire s_ti reads before s_ti_u.selected write below!
        } else {
            const float* h_base = is_sh ? sh_h_buf : h_buf;
            const size_t h_stride = size_t(k128) << 7;
            float hsc = 0.0f;
            uint32_t hsu = 0u;
            const float* p0 = h_base + size_t(d_sub & 0xFFu) * h_stride;
            if (k128 == 2) u4_quant_h256_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            else u4_quant_h512_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (m_sub >= 2) {
                const float* p1 = h_base + size_t((d_sub >> 8) & 0xFFu) * h_stride;
                if (k128 == 2) u4_quant_h256_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                else u4_quant_h512_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        // Resolve the epilogue once. The quantizer's reduction barrier retires
        // the routing table before it is reused, in both tile schedules.
        if (tid == 0) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
            };
        }
        __syncthreads();

        auto project = [&](int tile) {
            const bool has1 = s_ti_u.selected.has1;
            unsigned int a0_0 = 0u, a0_1 = 0u;
            unsigned int a1_0 = 0u, a1_1 = 0u;
            const uint4* wp = wp0 + size_t(tile) * size_t(k128) * 256u;
            uint4 w0 = wp[0];
            uint4 w1 = SERIAL_TILE ? uint4{} : wp[size_t(k128) * 256u];
#pragma unroll 1
            for (int step = 0; step < (SERIAL_TILE ? k128 : (2 * k128)); ++step) {
                const int kt = SERIAL_TILE ? step : (step >> 1);
                dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
                if constexpr (SERIAL_TILE) {
                    if (kt + 1 < k128) w0 = wp[size_t(kt + 1) * 256u];
                } else {
                    // Rotate weights and sums together. Even swap count (2*k128) restores
                    // column order. The last two stripes require no refill.
                    w0 = w1;
                    if (kt + 1 < k128) w1 = wp[(size_t(step & 1) * size_t(k128) + size_t(kt + 1)) * 256u];
                    const unsigned int sum0 = a0_0, sum1 = a0_1;
                    a0_0 = a1_0; a0_1 = a1_1;
                    a1_0 = sum0; a1_1 = sum1;
                }
            }

            if constexpr (!SERIAL_TILE) {
#if defined(__HIP_DEVICE_COMPILE__)
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                a1_0 = u4_reduce4_u32_smem128(a1_0, s_red);
                if (has1) {
                    a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                    a1_1 = u4_reduce4_u32_smem128(a1_1, s_red);
                }
#else
                if constexpr (BATCH_RED) {
                    // Wave X84: Paired 4-lane reduction into sh[256]+sh2.a[256] (0-ULP, 8->4 / 4->2 barriers).
                    __syncthreads();
                    sh[tid] = a0_0;
                    sh2.a[tid] = a1_0;
                    __syncthreads();
                    if ((tid & 3) == 0) {
                        a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                        a1_0 = (sh2.a[tid] + sh2.a[tid + 1]) + (sh2.a[tid + 2] + sh2.a[tid + 3]);
                    }
                    if (has1) {
                        __syncthreads();
                        sh[tid] = a0_1;
                        sh2.a[tid] = a1_1;
                        __syncthreads();
                        if ((tid & 3) == 0) {
                            a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                            a1_1 = (sh2.a[tid] + sh2.a[tid + 1]) + (sh2.a[tid + 2] + sh2.a[tid + 3]);
                        }
                    }
                } else {
                    // Single-pass project(0): sh[256] is retired after K-loop -> reuse 256-slot sh
                    // to cut 4-lane reductions from 6/12 barriers down to 3/7 barriers (0 extra SMEM, 0-ULP!).
                    __syncthreads();
                    sh[tid] = a0_0;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    __syncthreads();
                    sh[tid] = a1_0;
                    __syncthreads();
                    if ((tid & 3) == 0) a1_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        __syncthreads();
                        sh[tid] = a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                        __syncthreads();
                        sh[tid] = a1_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a1_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    }
                }
#endif
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
            }

            if (k4 == 0) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                const float* wd_sc = sel.wd_sc;
                const uint32_t* wd_sum = sel.wd_sum;
                float* out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                const uint32_t ep_d = sel.dst;
                const uint32_t bias_k = uint32_t(k128) << 17;
                // Stream one column's metadata at a time. Both weight tiles
                // remain in flight together in the dot-product loop above.
#pragma unroll 1
                for (int i = 0; i < (SERIAL_TILE ? 1 : 2); ++i) {
                    const int row = (b64_0 + tile + i) * 64 + (tid >> 2);
                    const uint32_t bias = wd_sum[row] << 7;
                    const float scale = wd_sc[row] * d_oscale;
                    auto emit = [&](int mi, unsigned int acc) {
                        const int dst = int((ep_d >> (8 * mi)) & 0xFFu);
                        const int32_t dot = int32_t(acc - bias - (s_hsu[mi] << 3) + bias_k);
                        out_base[size_t(dst) * size_t(n_embd) + row] = float(dot) * (scale * s_hsc[mi]);
                    };
                    emit(0, i == 0 ? a0_0 : a1_0);
                    if (has1) emit(1, i == 0 ? a0_1 : a1_1);
                }
            }
        };
        project(0);
        if constexpr (SERIAL_TILE) project(1);
    } else {
        const uint4* wp1 = wp0 + size_t(k128) * 256u;
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const uint64_t d_sub = dst_pack >> (off * 8);
            if constexpr (PAR_Q4 && R == 4) {
                const float* h_base = is_sh ? sh_h_buf : h_buf;
                if (k128 == 4) {
                    const int q_row = tid >> 6; // 0..3
                    const int q_lt  = tid & 63; // 0..63
                    const int lane  = tid & 31;
                    const int warp  = tid >> 5;
                    float4 v0{}, v1{};
                    float am = 0.0f;
                    if (q_row < m_sub) {
                        const int row_idx = int((d_sub >> (q_row * 8)) & 0xFFu);
                        const float4* h4 = reinterpret_cast<const float4*>(h_base + size_t(row_idx) * 512u);
                        v0 = h4[q_lt];
                        v1 = h4[64 + q_lt];
                        am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                    }
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    if (lane == 0) s_wmax[warp] = am;
                    __syncthreads();
                    const float row_amax = fmaxf(s_wmax[q_row * 2], s_wmax[q_row * 2 + 1]);
                    auto pack4 = [](const float4& v, float inv, uint32_t& acc_s) -> uint32_t {
                        int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                        int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                        int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
                        int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
                        uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
                        uint32_t u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
                        acc_s += u0 + u1 + u2 + u3;
                        return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                    };
                    uint32_t lsum = 0u;
                    if (q_row < m_sub && row_amax > 0.0f) {
                        const float hinv = 127.0f / row_amax;
                        sh[q_row * 128 + q_lt]      = pack4(v0, hinv, lsum);
                        sh[q_row * 128 + 64 + q_lt] = pack4(v1, hinv, lsum);
                    } else {
                        sh[q_row * 128 + q_lt]      = 0x80808080u;
                        sh[q_row * 128 + 64 + q_lt] = 0x80808080u;
                        lsum = (q_row < m_sub) ? (8u * 128u) : 0u;
                    }
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                    if (lane == 0) s_wsum[warp] = lsum;
                    __syncthreads();
                    if (q_lt == 0 && q_row < m_sub) {
                        s_hsc[q_row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
                        s_hsu[q_row] = s_wsum[q_row * 2] + s_wsum[q_row * 2 + 1];
                    }
                } else {
                    const size_t h_stride = size_t(k128) << 7;
                    auto quant_one = [&](int slot_local, int row_idx) {
                        float hsc = 0.0f; uint32_t hsu = 0u;
                        u4_quant_h256_256t_smem128(h_base + size_t(row_idx) * h_stride, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                        if (tid == 0) { s_hsc[slot_local] = hsc; s_hsu[slot_local] = hsu; }
                    };
                    quant_one(0, int(d_sub & 0xFFu));
                    if (m_sub >= 2) quant_one(1, int((d_sub >> 8) & 0xFFu));
                    if (m_sub >= 3) quant_one(2, int((d_sub >> 16) & 0xFFu));
                    if (m_sub >= 4) quant_one(3, int((d_sub >> 24) & 0xFFu));
                }
            } else {
                const float* h_base = is_sh ? sh_h_buf : h_buf;
                const size_t h_stride = size_t(k128) << 7;
                auto quant_one = [&](int slot_local, int row_idx) {
                    float hsc = 0.0f;
                    uint32_t hsu = 0u;
                    const float* ptr = h_base + size_t(row_idx) * h_stride;
                    if (k128 == 2) u4_quant_h256_256t_smem128(ptr, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    else u4_quant_h512_256t_smem128(ptr, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[slot_local] = hsc; s_hsu[slot_local] = hsu; }
                };
                quant_one(0, int(d_sub & 0xFFu));
                if (m_sub >= 2) quant_one(1, int((d_sub >> 8) & 0xFFu));
                if (m_sub >= 3) quant_one(2, int((d_sub >> 16) & 0xFFu));
                if (m_sub >= 4) quant_one(3, int((d_sub >> 24) & 0xFFu));
            }
            __syncthreads();

            unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
            unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            if constexpr (PF4 && R == 4) {
                if (k128 == 4) {
                    const uint4 w0_0 = wp0[0 * 256u];
                    const uint4 w0_1 = wp0[1 * 256u];
                    const uint4 w0_2 = wp0[2 * 256u];
                    const uint4 w0_3 = wp0[3 * 256u];
                    const uint4 w1_0 = wp1[0 * 256u];
                    const uint4 w1_1 = wp1[1 * 256u];
                    const uint4 w1_2 = wp1[2 * 256u];
                    const uint4 w1_3 = wp1[3 * 256u];
                    dp_u4_r4(w0_0, sh, 0 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_0, sh, 0 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                    dp_u4_r4(w0_1, sh, 1 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_1, sh, 1 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                    dp_u4_r4(w0_2, sh, 2 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_2, sh, 2 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                    dp_u4_r4(w0_3, sh, 3 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_3, sh, 3 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                } else {
                    uint4 w0 = wp0[0];
                    uint4 w1 = wp1[0];
#pragma unroll 1
                    for (int kt = 0; kt < k128; ++kt) {
                        const int ko = kt * 32 + k4;
                        dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
                        if (kt + 1 < k128) w0 = wp0[size_t(kt + 1) * 256u];
                        dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
                        if (kt + 1 < k128) w1 = wp1[size_t(kt + 1) * 256u];
                    }
                }
            } else {
            uint4 w0 = wp0[0];
            uint4 w1 = wp1[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const int ko = kt * 32 + k4;
                dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
                if (kt + 1 < k128) w0 = wp0[size_t(kt + 1) * 256u];

                dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
                if (kt + 1 < k128) w1 = wp1[size_t(kt + 1) * 256u];
            }
            }

            a0_0 = u4_reduce4_u32_smem128(a0_0, s_red); a1_0 = u4_reduce4_u32_smem128(a1_0, s_red);
            if (m_sub >= 2) { a0_1 = u4_reduce4_u32_smem128(a0_1, s_red); a1_1 = u4_reduce4_u32_smem128(a1_1, s_red); }
            if (m_sub >= 3) { a0_2 = u4_reduce4_u32_smem128(a0_2, s_red); a1_2 = u4_reduce4_u32_smem128(a1_2, s_red); }
            if (m_sub >= 4) { a0_3 = u4_reduce4_u32_smem128(a0_3, s_red); a1_3 = u4_reduce4_u32_smem128(a1_3, s_red); }

            if (k4 == 0) {
                const uint8_t* d_ptr = is_sh ? sh_down_base
                                             : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
                const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
                const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
                float* const out_base = is_sh ? sh_out : d_buf;
                const float d_oscale = is_sh ? sh_d_scale : 1.0f;
                const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                const uint32_t bias_k = uint32_t(k128) << 17;
                const int r0 = b64_0 * 64 + (tid >> 2);
                const int r1 = (b64_0 + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
                    const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
                    float* out_r = out_base + size_t(dst_idx) * size_t(n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    out_r[r1] = float(sd1) * (wds_c1 * hsc);
                };

                emit_pair(int(d_sub & 0xFFu), 0, a0_0, a1_0);
                if (m_sub >= 2) emit_pair(int((d_sub >> 8) & 0xFFu), 1, a0_1, a1_1);
                if (m_sub >= 3) emit_pair(int((d_sub >> 16) & 0xFFu), 2, a0_2, a1_2);
                if (m_sub >= 4) emit_pair(int((d_sub >> 24) & 0xFFu), 3, a0_3, a1_3);
            }
            // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
            if (off + kSubR < cnt) __syncthreads();
        }
    }
        if constexpr (LPT_2TILE) { if (has_next_tile) __syncthreads(); }
    }
}

// Wave X93 Campaign 1: Standalone O-24 16x256T Shared Expert Down Projection for rows == 2.
// Reads pre-quantized Shared slots h_preq[rr..rr+1] and emits sh_out[0..1] with identical
// BATCH_RED 4-lane SMEM reduction and float scale order to down_fw256 (0-ULP, <=48V, priv=0, atom=0).
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_down_fw256_r2_kernel(const uint8_t* __restrict__ sh_down_base,
                                    size_t sh_d_sc_off, size_t sh_d_su_off,
                                    const uint32_t* __restrict__ h_u32_preq,
                                    const float* __restrict__ h_sc_preq,
                                    const uint32_t* __restrict__ h_su_preq,
                                    float* __restrict__ sh_out,
                                    int rr, int n_embd, int sh_n_ff, float sh_d_scale) {
    const int tid = int(threadIdx.x);
    const int bx = int(blockIdx.x);
    const int k128 = sh_n_ff >> 7;
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;

    __shared__ uint32_t sh[256];
    __shared__ uint32_t sh2[256];
    __shared__ float s_hsc[2];
    __shared__ uint32_t s_hsu[2];

    if (tid < 128) {
        sh[tid] = h_u32_preq[size_t(rr) * 128u + size_t(tid)];
    } else {
        sh[tid] = h_u32_preq[size_t(rr + 1) * 128u + size_t(tid - 128)];
    }
    if (tid < 2) {
        s_hsc[tid] = h_sc_preq[rr + tid];
        s_hsu[tid] = h_su_preq[rr + tid];
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            a1 = __dp4a(lo, xp0[128 + off],     a1);
            a1 = __dp4a(hi, xp0[128 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    const auto* wd_sc = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off);
    const auto* wd_sum = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off);
    const uint32_t bias_k = uint32_t(k128) << 17;

    // Wave X98 Campaign 1 Steelman: sequential 2x b64 with 1x uint4 w + 2 accumulators
    // keeps VGPR <= 48 (4-Cluster cliff) while preserving 0-ULP identical accumulation order.
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        const uint4* wp = reinterpret_cast<const uint4*>(sh_down_base) +
                          size_t(b64_0 + i) * size_t(k128) * 256u + size_t(tid);
        unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const uint4 w = wp[size_t(kt) * 256u];
            dp_u4_r2(w, sh + kt * 32 + k4, a0, a1);
        }
        sh2[tid] = a0;
        __syncthreads();
        if (k4 == 0) {
            a0 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
        }
        __syncthreads();
        sh2[tid] = a1;
        __syncthreads();
        if (k4 == 0) {
            a1 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
            const int row = (b64_0 + i) * 64 + (tid >> 2);
            const uint32_t bias = wd_sum[row] << 7;
            const float scale = wd_sc[row] * sh_d_scale;
            const int32_t dot0 = int32_t(a0 - bias - (s_hsu[0] << 3) + bias_k);
            const int32_t dot1 = int32_t(a1 - bias - (s_hsu[1] << 3) + bias_k);
            sh_out[size_t(row)] = float(dot0) * (scale * s_hsc[0]);
            sh_out[size_t(n_embd) + size_t(row)] = float(dot1) * (scale * s_hsc[1]);
        }
        __syncthreads();
    }
}

// ============================================================================
template <bool HAS_SHARED, bool PREFETCH, bool PF_META = false, class Route>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const Route* __restrict__ routes,
                                                   const float* __restrict__ h_buf,
                                                   float* __restrict__ d_buf,
                                                   size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                   int n_embd, int n, int rr,
                                                   const uint8_t* __restrict__ sh_down_base,
                                                   size_t sh_d_sc_off, size_t sh_d_su_off,
                                                   const float* __restrict__ sh_h_buf,
                                                   float* __restrict__ sh_out, float sh_d_scale,
                                                   int sh_n_ff = 512) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            int32_t eid;
            uint32_t d_sub;
            int32_t m_sub;
            float hsc[4];
            uint32_t hsu[4];
        } ep;
    } route;
    __shared__ uint32_t sh[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ U4Red128Smem s_red;

    int cnt = 0;
    uint32_t d_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
    } else if constexpr (std::is_same_v<Route, RocmRouteSlot>) {
        const RocmRouteSlot slot = routes[a];
        if (slot.count == 0 || slot.eid < 0) return;
        eid = slot.eid;
        cnt = slot.count;
        d_sub = slot.dst_pack;
    } else {
        if (tid < 32) route.ids[tid] = (tid < rr) ? routes[tid] : -1;
        __syncthreads();
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = route.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (route.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (route.ids[idx] == eid) return;
            }
            cnt = 1;
            d_sub = uint32_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (route.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* d_ptr0 = is_sh ? sh_down_base : (exp_base + down_off);
    const int m_sub = min(4, cnt);

    // Quantize activations into sh[0..511]
    const float* h_base = is_sh ? sh_h_buf : h_buf;
    if (k128 == 4) {
        const int q_row = tid >> 6;
        const int q_lt  = tid & 63;
        const int lane  = tid & 31;
        const int warp  = tid >> 5;
        float4 v0{}, v1{};
        float am = 0.0f;
        if (q_row < m_sub) {
            const int row_idx = int((d_sub >> (q_row * 8)) & 0xFFu);
            const float4* h4 = reinterpret_cast<const float4*>(h_base + size_t(row_idx) * 512u);
            v0 = h4[q_lt];
            v1 = h4[64 + q_lt];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        if (tid == 0) {
            route.ep.eid = eid;
            route.ep.d_sub = d_sub;
            route.ep.m_sub = m_sub;
        }
        const float row_amax = fmaxf(s_wmax[q_row * 2], s_wmax[q_row * 2 + 1]);
        auto pack4 = [](const float4& v, float inv, uint32_t& acc_s) -> uint32_t {
            int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
            int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
            int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
            int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
            uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
            uint32_t u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
            acc_s += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        uint32_t lsum = 0u;
        if (q_row < m_sub && row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            sh[q_row * 128 + q_lt]      = pack4(v0, hinv, lsum);
            sh[q_row * 128 + 64 + q_lt] = pack4(v1, hinv, lsum);
        } else {
            sh[q_row * 128 + q_lt]      = 0x80808080u;
            sh[q_row * 128 + 64 + q_lt] = 0x80808080u;
            lsum = (q_row < m_sub) ? (8u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_wsum[warp] = lsum;
        __syncthreads();
        if (q_lt == 0 && q_row < m_sub) {
            route.ep.hsc[q_row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            route.ep.hsu[q_row] = s_wsum[q_row * 2] + s_wsum[q_row * 2 + 1];
        }
    } else {
        const size_t h_stride = size_t(k128) << 7;
        auto quant_one = [&](int slot_local, int row_idx) {
            float hsc = 0.0f; uint32_t hsu = 0u;
            u4_quant_h256_256t_smem128(h_base + size_t(row_idx) * h_stride, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            if (tid == 0) { route.ep.hsc[slot_local] = hsc; route.ep.hsu[slot_local] = hsu; }
        };
        quant_one(0, int(d_sub & 0xFFu));
        if (m_sub >= 2) quant_one(1, int((d_sub >> 8) & 0xFFu));
        if (m_sub >= 3) quant_one(2, int((d_sub >> 16) & 0xFFu));
        if (m_sub >= 4) quant_one(3, int((d_sub >> 24) & 0xFFu));
        if (tid == 0) {
            route.ep.eid = eid;
            route.ep.d_sub = d_sub;
            route.ep.m_sub = m_sub;
        }
    }
    __syncthreads();

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);
    const uint4* wp1 = wp0 + size_t(k128) * 256u;
    uint32_t wds7_0_pf = 0u, wds7_1_pf = 0u;
    float wds_c0_pf = 0.0f, wds_c1_pf = 0.0f;
    if constexpr (PF_META) {
        if (k4 == 0) {
            const size_t sc_off_pf = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off_pf = is_sh ? sh_d_su_off : d_wsums_off;
            const float d_oscale_pf = is_sh ? sh_d_scale : 1.0f;
            const float* wd_sc_pf = reinterpret_cast<const float*>(d_ptr0 + sc_off_pf);
            const uint32_t* wd_sum_pf = reinterpret_cast<const uint32_t*>(d_ptr0 + su_off_pf);
            const int r0_pf = b64_0 * 64 + (tid >> 2);
            const int r1_pf = (b64_0 + 1) * 64 + (tid >> 2);
            wds7_0_pf = wd_sum_pf[r0_pf] << 7;
            wds7_1_pf = wd_sum_pf[r1_pf] << 7;
            wds_c0_pf = wd_sc_pf[r0_pf] * d_oscale_pf;
            wds_c1_pf = wd_sc_pf[r1_pf] * d_oscale_pf;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sh_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sh_base[0 * 128 + ko + off],     a0);
            a0 = __dp4a(hi, sh_base[0 * 128 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sh_base[1 * 128 + ko + off],     a1);
                a1 = __dp4a(hi, sh_base[1 * 128 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sh_base[2 * 128 + ko + off],     a2);
                a2 = __dp4a(hi, sh_base[2 * 128 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sh_base[3 * 128 + ko + off],     a3);
                a3 = __dp4a(hi, sh_base[3 * 128 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    if constexpr (PREFETCH) {
        uint4 w0 = wp0[0];
        uint4 w1 = wp1[0];
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
            if (kt + 1 < k128) w0 = wp0[size_t(kt + 1) * 256u];
            dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
            if (kt + 1 < k128) w1 = wp1[size_t(kt + 1) * 256u];
        }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            const uint4 w0 = wp0[size_t(kt) * 256u];
            dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
            asm volatile("" ::: "memory");
            const uint4 w1 = wp1[size_t(kt) * 256u];
            dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
        }
    }

    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red); a1_0 = u4_reduce4_u32_smem128(a1_0, s_red);
    if (m_sub >= 2) { a0_1 = u4_reduce4_u32_smem128(a0_1, s_red); a1_1 = u4_reduce4_u32_smem128(a1_1, s_red); }
    if (m_sub >= 3) { a0_2 = u4_reduce4_u32_smem128(a0_2, s_red); a1_2 = u4_reduce4_u32_smem128(a1_2, s_red); }
    if (m_sub >= 4) { a0_3 = u4_reduce4_u32_smem128(a0_3, s_red); a1_3 = u4_reduce4_u32_smem128(a1_3, s_red); }

    if (k4 == 0) {
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = route.ep.eid;
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = route.ep.d_sub;
        const int ep_m = route.ep.m_sub;
        const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                        : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
        const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
        const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
        float* const out_base = ep_is_sh ? sh_out : d_buf;
        const float d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
        const uint32_t bias_k = uint32_t(ep_is_sh ? (sh_n_ff >> 7) : 4) << 17;
        const int r0 = b64_0 * 64 + (tid >> 2);
        const int r1 = (b64_0 + 1) * 64 + (tid >> 2);
        const uint32_t wds7_0 = PF_META ? wds7_0_pf : (wd_sum[r0] << 7);
        const uint32_t wds7_1 = PF_META ? wds7_1_pf : (wd_sum[r1] << 7);
        const float wds_c0 = PF_META ? wds_c0_pf : (wd_sc[r0] * d_oscale);
        const float wds_c1 = PF_META ? wds_c1_pf : (wd_sc[r1] * d_oscale);

        auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
            const uint32_t hsu = route.ep.hsu[mi];
            const float hsc = route.ep.hsc[mi];
            const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
            const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
            float* out_r = out_base + size_t(dst_idx) * size_t(n_embd);
            out_r[r0] = float(sd0) * (wds_c0 * hsc);
            out_r[r1] = float(sd1) * (wds_c1 * hsc);
        };

        emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1_0);
        if (ep_m >= 2) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1_1);
        if (ep_m >= 3) emit_pair(int((ep_d >> 16) & 0xFFu), 2, a0_2, a1_2);
        if (ep_m >= 4) emit_pair(int((ep_d >> 24) & 0xFFu), 3, a0_3, a1_3);
    }
}

// [collapsed-switch]: single-column LV64 down kernel. Each CTA owns one
// of the two independent 64-row blocks in the dual-column kernel; quantization,
// the dp4a product sequence, the integer reduction, and the float epilogue are
// verbatim, so every output remains strictly 0-ULP.
template <bool HAS_SHARED, bool PREFETCH, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const int32_t* __restrict__ d_ids,
                                                   const float* __restrict__ h_buf,
                                                   float* __restrict__ d_buf,
                                                   size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                   int n_embd, int n, int rr,
                                                   const uint8_t* __restrict__ sh_down_base,
                                                   size_t sh_d_sc_off, size_t sh_d_su_off,
                                                   const float* __restrict__ sh_h_buf,
                                                   float* __restrict__ sh_out, float sh_d_scale,
                                                   int sh_n_ff = 512) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            int32_t eid;
            uint32_t d_sub;
            int32_t m_sub;
            float hsc[4];
            uint32_t hsu[4];
        } ep;
    } route;
    __shared__ uint32_t sh[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < 32) route.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = route.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (route.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (route.ids[idx] == eid) return;
            }
            cnt = 1;
            d_sub = uint32_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (route.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* d_ptr0 = is_sh ? sh_down_base : (exp_base + down_off);
    const int m_sub = min(4, cnt);

    // Quantize activations into sh[0..511]
    const float* h_base = is_sh ? sh_h_buf : h_buf;
    if (k128 == 4) {
        const int q_row = tid >> 6;
        const int q_lt  = tid & 63;
        const int lane  = tid & 31;
        const int warp  = tid >> 5;
        float4 v0{}, v1{};
        float am = 0.0f;
        if (q_row < m_sub) {
            const int row_idx = int((d_sub >> (q_row * 8)) & 0xFFu);
            const float4* h4 = reinterpret_cast<const float4*>(h_base + size_t(row_idx) * 512u);
            v0 = h4[q_lt];
            v1 = h4[64 + q_lt];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        if (tid == 0) {
            route.ep.eid = eid;
            route.ep.d_sub = d_sub;
            route.ep.m_sub = m_sub;
        }
        const float row_amax = fmaxf(s_wmax[q_row * 2], s_wmax[q_row * 2 + 1]);
        auto pack4 = [](const float4& v, float inv, uint32_t& acc_s) -> uint32_t {
            int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
            int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
            int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
            int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
            uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
            uint32_t u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
            acc_s += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        uint32_t lsum = 0u;
        if (q_row < m_sub && row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            sh[q_row * 128 + q_lt]      = pack4(v0, hinv, lsum);
            sh[q_row * 128 + 64 + q_lt] = pack4(v1, hinv, lsum);
        } else {
            sh[q_row * 128 + q_lt]      = 0x80808080u;
            sh[q_row * 128 + 64 + q_lt] = 0x80808080u;
            lsum = (q_row < m_sub) ? (8u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_wsum[warp] = lsum;
        __syncthreads();
        if (q_lt == 0 && q_row < m_sub) {
            route.ep.hsc[q_row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            route.ep.hsu[q_row] = s_wsum[q_row * 2] + s_wsum[q_row * 2 + 1];
        }
    } else {
        const size_t h_stride = size_t(k128) << 7;
        auto quant_one = [&](int slot_local, int row_idx) {
            float hsc = 0.0f; uint32_t hsu = 0u;
            u4_quant_h256_256t_smem128(h_base + size_t(row_idx) * h_stride, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            if (tid == 0) { route.ep.hsc[slot_local] = hsc; route.ep.hsu[slot_local] = hsu; }
        };
        quant_one(0, int(d_sub & 0xFFu));
        if (m_sub >= 2) quant_one(1, int((d_sub >> 8) & 0xFFu));
        if (m_sub >= 3) quant_one(2, int((d_sub >> 16) & 0xFFu));
        if (m_sub >= 4) quant_one(3, int((d_sub >> 24) & 0xFFu));
        if (tid == 0) {
            route.ep.eid = eid;
            route.ep.d_sub = d_sub;
            route.ep.m_sub = m_sub;
        }
    }
    __syncthreads();

    const int k4 = tid & 3;
    const int b64 = bx;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    uint32_t wds7_pf = 0u;
    float wds_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (k4 == 0) {
            const size_t sc_off_pf = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off_pf = is_sh ? sh_d_su_off : d_wsums_off;
            const float d_oscale_pf = is_sh ? sh_d_scale : 1.0f;
            const float* wd_sc_pf = reinterpret_cast<const float*>(d_ptr0 + sc_off_pf);
            const uint32_t* wd_sum_pf = reinterpret_cast<const uint32_t*>(d_ptr0 + su_off_pf);
            const int r_pf = b64 * 64 + (tid >> 2);
            wds7_pf = wd_sum_pf[r_pf] << 7;
            wds_c_pf = wd_sc_pf[r_pf] * d_oscale_pf;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sh_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sh_base[0 * 128 + ko + off],     a0);
            a0 = __dp4a(hi, sh_base[0 * 128 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sh_base[1 * 128 + ko + off],     a1);
                a1 = __dp4a(hi, sh_base[1 * 128 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sh_base[2 * 128 + ko + off],     a2);
                a2 = __dp4a(hi, sh_base[2 * 128 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sh_base[3 * 128 + ko + off],     a3);
                a3 = __dp4a(hi, sh_base[3 * 128 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    if constexpr (PREFETCH) {
        uint4 w = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            dp_u4_r4(w, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
            if (kt + 1 < k128) w = wp[size_t(kt + 1) * 256u];
        }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            const uint4 w = wp[size_t(kt) * 256u];
            dp_u4_r4(w, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
        }
    }

    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
    if (m_sub >= 2) { a0_1 = u4_reduce4_u32_smem128(a0_1, s_red); }
    if (m_sub >= 3) { a0_2 = u4_reduce4_u32_smem128(a0_2, s_red); }
    if (m_sub >= 4) { a0_3 = u4_reduce4_u32_smem128(a0_3, s_red); }

    if (k4 == 0) {
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = route.ep.eid;
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = route.ep.d_sub;
        const int ep_m = route.ep.m_sub;
        const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                        : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
        const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
        const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
        float* const out_base = ep_is_sh ? sh_out : d_buf;
        const float d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
        const uint32_t bias_k = uint32_t(ep_is_sh ? (sh_n_ff >> 7) : 4) << 17;
        const int r = b64 * 64 + (tid >> 2);
        const uint32_t wds7 = PF_META ? wds7_pf : (wd_sum[r] << 7);
        const float wds_c = PF_META ? wds_c_pf : (wd_sc[r] * d_oscale);

        auto emit = [&](int dst_idx, int mi, unsigned int acc) {
            const uint32_t hsu = route.ep.hsu[mi];
            const float hsc = route.ep.hsc[mi];
            const int32_t sd = int32_t(acc - wds7 - (hsu << 3) + bias_k);
            float* out_r = out_base + size_t(dst_idx) * size_t(n_embd);
            out_r[r] = float(sd) * (wds_c * hsc);
        };

        emit(int(ep_d & 0xFFu), 0, a0_0);
        if (ep_m >= 2) emit(int((ep_d >> 8) & 0xFFu), 1, a0_1);
        if (ep_m >= 3) emit(int((ep_d >> 16) & 0xFFu), 2, a0_2);
        if (ep_m >= 4) emit(int((ep_d >> 24) & 0xFFu), 3, a0_3);
    }
}

// Wave M10-O2: Standalone SubR=2 U4 MoE Dedup Kernels for B=4/8 (R in {4, 8})
//   - On Qwen4 (256 experts, top-8), B=4/8 routed experts have mean cnt ~= 1.07..1.14
//     (>98% of routed CTAs have cnt <= 2). The kSubR=4 kernels hold 8 accumulators +
//     8 K-quarter staging VGPRs -> ~80+ VGPRs (1-Cluster on mp_21!).
//   - Keeping kSubR=2 strictly halves live accumulators & staging to <= 62 VGPR (2-Cluster!)
//     with <= 2,304 B static SMEM (<= 3 KiB 4-Cluster cliff), 0 LMEM, 0 atomics, and
//     0-ULP exact multi-chunk support for arbitrary cnt in 1..R via local wg_it/wu_it pointers!
//   - Zero changes to existing kSubR=4 kernels; opt-in via [collapsed-switch]=1 for S80 A/B.
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                    int sh_n_ff = 512) {
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kSubR = 2;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R19-B2b: 1-pass 4 KiB LDS (512 u32/row x 2 rows) eliminates 2x swap barriers per chunk on gfx1030.
    constexpr int kSxWords = 1024;
#else
    constexpr int kSxWords = 512;
#endif
    constexpr int kRowStride = kSxWords >> 1;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (b32 & 7) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R19-B2b: 0-LDS / 0-barrier scalar early exit for Sym-TP2 filtered slots (eid < 0).
    if (!is_sh && (a >= rr || d_ids[a] < 0)) return;
#endif

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    // R==3: selected is 120 B > ids[24] (96 B); pad ids to 30 words so union size stays exact.
    constexpr int kTiWords = (kMaxSlots > 30) ? kMaxSlots : 30;
    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            float* out_base;
            const uint32_t* x_u32;
            const float* x_scales;
            const uint32_t* x_sums;
            const uint8_t* g_ptr0;
            const uint8_t* u_ptr0;
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            int cnt;
            int out_stride;
            int b32_eff;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "GU routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32_eff >> 1;
    const int lane_off = (b32_eff & 1) * 128 + lt0;
    // In the split layout each half owns one projection, not half of K.
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp =
        HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup =
        SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    // Wait for all dedup reads before reusing the routing scratch.
    __syncthreads();
    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                is_sh ? sh_h_buf : h_buf,
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                cnt,
                is_sh ? sh_n_ff : 512,
                b32_eff,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[kRowStride + off],     a1);
                a1 = __dp4a(hi, xp[kRowStride + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        // Wave X9-A: In SPLIT_PROJ, defer high-half x_u32 loads until pass==0 swap (-2 VGPR: 49V -> <=46V, 0-ULP!).
        // Wave R19-B2b: On HIP (kSxWords==1024), load full 512 u32/row upfront to eliminate both swap barriers.
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (kSxWords == 1024) {
                sm.sx[256 + tid] = x0[256 + tid];
            } else if constexpr (!SPLIT_PROJ) {
                q0_hi = x0[256 + tid];
            }
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[kRowStride + tid] = x1[tid];
                if constexpr (kSxWords == 1024) {
                    sm.sx[kRowStride + 256 + tid] = x1[256 + tid];
                } else if constexpr (!SPLIT_PROJ) {
                    q1_hi = x1[256 + tid];
                }
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        // Start each chunk at the same weights.
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const int bx_it = sel.b32_eff;
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int pass_off = (kSxWords == 1024) ? (pass * 256) : 0;
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                const bool has_next_w = (k + 1 < kTiles) || (pass == 0);
                uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                if (has_next_w) {
                    wg_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                    g_next = wg_it[0];
                }
                dp_u4_r2(g, sm.sx + pass_off + ko, ag0, ag1, has1);
                g = g_next;
                if constexpr (!SPLIT_PROJ) {
                    uint4 u_next = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next_w) {
                        wu_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                        u_next = wu_it[0];
                    }
                    asm volatile("" ::: "memory");
                    dp_u4_r2(u, sm.sx + pass_off + ko, au.v0, au.v1, has1);
                    u = u_next;
                }
            }
            if constexpr (kSxWords == 512) {
                if (pass == 0) {
                    __syncthreads();
                    if constexpr (SPLIT_PROJ) {
                        const uint32_t t_sub = token_pair();
                        HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                        const uint32_t* x_cur = sel.x_u32;
                        const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                        sm.sx[tid] = x0[256 + tid];
                        if (has1) {
                            const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                            sm.sx[256 + tid] = x1[256 + tid];
                        }
                    } else {
                        sm.sx[tid] = q0_hi;
                        if (has1) sm.sx[256 + tid] = q1_hi;
                    }
                    __syncthreads();
                }
            }
        }

        // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                int row = 0;
                int out_stride = 512;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    row = sel.b32_eff * 32 + col;
                    out_stride = sel.out_stride;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = uint32_t((sel.dst_pack >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    // Keep the legacy metadata loads out of the K loop.
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
                    HERD_KEEP_REG_2(ep_eid, ep_a);
                    const int ep_sh_rps = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + ep_sh_rps - 1) / ep_sh_rps));
                    row = ((ep_is_sh && sh_n_ff == 256) ? (b32 & 7) : b32) * 32 + col;
                    out_stride = ep_is_sh ? sh_n_ff : 512;
                    const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    out_base = ep_is_sh ? sh_h_buf : h_buf;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                                const int32_t* __restrict__ d_ids,
                                                                const float* __restrict__ h_buf,
                                                                float* __restrict__ d_buf,
                                                                size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                                int n_embd, int n, int rr,
                                                                const uint8_t* __restrict__ sh_down_base,
                                                                size_t sh_d_sc_off, size_t sh_d_su_off,
                                                                const float* __restrict__ sh_h_buf,
                                                                float* __restrict__ sh_out, float sh_d_scale,
                                                                const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                                const float* __restrict__ h_sc_preq = nullptr,
                                                                const uint32_t* __restrict__ h_su_preq = nullptr,
                                                                int sh_n_ff = 512) {
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    // Wave M10-R1a (Shared-First LPT + 2-row Shared split): map Shared onto blockIdx.y in [0..sh_slots-1],
    // each owning <=2 rows [r0, r0+cnt) (<=1 chunk = identical work to 2-row routed dedup!); routed shifts by -sh_slots.
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int k128_init = is_sh ? (sh_n_ff >> 7) : 4;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R19-B2b: 0-LDS / 0-barrier scalar early exit for Sym-TP2 filtered slots (eid < 0).
    if (!is_sh && (a >= rr || d_ids[a] < 0)) return;
#endif

    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            const float* h_base;
            const float* wd_sc;
            const uint32_t* wd_sum;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_preq;
            const float* h_sc_preq;
            const uint32_t* h_su_preq;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
            int k128;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    HERD_GLOBAL_PTR(const uint4) const wp0 = SERIAL_TILE
        ? nullptr
        : (HERD_AS_GLOBAL(const uint4, d_ptr0) + size_t(b64_0) * size_t(k128_init) * 256u + size_t(tid));
    HERD_GLOBAL_PTR(const uint4) const wp1 = SERIAL_TILE ? nullptr : (wp0 + size_t(k128_init) * 256u);

    // Wait for all dedup reads before reusing the routing scratch.
    __syncthreads();
    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                is_sh ? sh_h_buf : h_buf,
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_preq,
                h_sc_preq,
                h_su_preq,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
                k128_init,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint64_t dp_cur;
            const float* h_base;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                dp_cur = sel.dst_pack;
                h_base = sel.h_base;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                h_base = q_is_sh ? sh_h_buf : h_buf;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            if constexpr (PREQUANT_H) {
                int base_off;
                const uint32_t* hu_p;
                const float* hs_p;
                const uint32_t* hsu_p;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    base_off = sel.base_off;
                    hu_p = sel.h_u32_preq;
                    hs_p = sel.h_sc_preq;
                    hsu_p = sel.h_su_preq;
                } else {
                    base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                    hu_p = h_u32_preq;
                    hs_p = h_sc_preq;
                    hsu_p = h_su_preq;
                }
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if (tid == 0) {
                    s_hsc[0] = hs_p[idx0];
                    s_hsu[0] = hsu_p[idx0];
                    if (has1) {
                        s_hsc[1] = hs_p[idx1];
                        s_hsu[1] = hsu_p[idx1];
                    }
                }
            } else {
                const int q_k128 = SERIAL_TILE ? s_ti_u.selected.k128 : k128_init;
                const size_t h_stride = size_t(q_k128) << 7;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                const float* p0 = h_base + size_t(d_sub & 0xFFu) * h_stride;
                if (q_k128 == 2) u4_quant_h256_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                else u4_quant_h512_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    const float* p1 = h_base + size_t((d_sub >> 8) & 0xFFu) * h_stride;
                    if (q_k128 == 2) u4_quant_h256_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    else u4_quant_h512_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                    return PairAcc{};
                }
            }();
            int k128_cur = k128_init;
            HERD_GLOBAL_PTR(const uint4) wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                k128_cur = sel.k128;
                wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * size_t(k128_cur) * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_cur + size_t(tile) * size_t(k128_cur) * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = wp1;
            const int k4 = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < k128_cur; ++kt) {
                const int ko = kt * 32 + k4;
                uint4 w0_next = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 1 < k128_cur) w0_next = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    uint4 w1_next = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 1 < k128_cur) w1_next = wp1_it[size_t(kt + 1) * 256u];
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1);
                    w1 = w1_next;
                }
            }

            if constexpr (SERIAL_TILE) {
#if defined(__HIP_DEVICE_COMPILE__)
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
#else
                if (tile == 1) {
                    // Wave X8-B1 + Wave X9-A: tile==1 is the final consumer of sh[256] in this kSubR chunk;
                    // retire sh[256] immediately after barrier #2 before completing s_red (a0_1) to cut
                    // concurrent sh/s_red live-range (49V -> <=46V, 6->3 / 3->2 barriers, +0 B SMEM, 0-ULP!).
                    __syncthreads();
                    sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                }
#endif
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
            }

            if (k4 == 0) {
                // Load the tile's scales and destination after its dot product.
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                const uint32_t* wd_sum;
                int ep_n_embd = n_embd;
                int ep_k128 = k128_cur;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    wd_sum = sel.wd_sum;
                    ep_n_embd = sel.n_embd;
                    ep_k128 = sel.k128;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
                    HERD_KEEP_REG_2(ep_eid, ep_a);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_k128 = ep_is_sh ? (sh_n_ff >> 7) : 4;
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = SERIAL_TILE ? d_ptr0 : (ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off));
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                    wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                }
                const uint32_t bias_k = uint32_t(ep_k128) << 17;
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
            // Both tiles reuse the already-quantized rows.
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
        if (off + kSubR < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave X18-A + Wave R5-B: Dedicated R=16 SubR=2 U4 MoE Dedup Kernels (n in [9..16], 128 routing slots)
//   - Zero modification to R=4/8 kernels (preserves VGPR=48 4-Cluster & existing audits).
//   - UB-free 128-bit (dst_lo/dst_hi, tok_lo/tok_hi) packing for up to 16 rows per expert.
//   - Sym-TP2 safe: explicitly skips eid < 0 before indexing d_slots_layer.
//   - ROCm gfx1030 safe: uses HERD_GLOBAL_PTR / HERD_AS_GLOBAL (0 flat_load_dwordx4) and HERD_KEEP_REG_1.
// ============================================================================
__device__ __forceinline__ void u4_r16_pack_put(uint64_t& lo, uint64_t& hi, int pos, uint32_t val) noexcept {
    if (pos < 8) lo |= uint64_t(val & 0xFFu) << (pos * 8);
    else hi |= uint64_t(val & 0xFFu) << ((pos - 8) * 8);
}

__device__ __forceinline__ uint32_t u4_r16_pack_get16(uint64_t lo, uint64_t hi, int off) noexcept {
    // off is always even (kSubR == 2), so the (off, off+1) pair never straddles the 64-bit split.
    if (off < 8) return uint32_t((lo >> (off * 8)) & 0xFFFFu);
    return uint32_t((hi >> ((off - 8) * 8)) & 0xFFFFu);
}

__device__ __forceinline__ uint32_t u4_r16_pack_get32(uint64_t lo, uint64_t hi, int off) noexcept {
    // off is always a multiple of 4 (kSubR == 4), so the 4-byte lane never straddles the 64-bit split.
    if (off < 8) return uint32_t((lo >> (off * 8)) & 0xFFFFFFFFu);
    return uint32_t((hi >> ((off - 8) * 8)) & 0xFFFFFFFFu);
}

// ============================================================================
// Wave X36-B: R=16 Fused Top-8 + 128-Slot Compact LPT Deduplication Plan (0 extra VRAM, 0 extra launch)
//   - Placed at tail 5,120 B (offset 125,952 B) of 128 KiB imma_moe_h_preq_scratch (disjoint from
//     74,880 B R=16 h512 prequant scratch, leaving 51,072 B safety margin; legacy 64-slot plan untouched).
//   - Compacts active unique experts descending by cnt into [0..n_u-1] and zeroes [n_u..127] with
//     eid=-1, cnt=0 so duplicate CTAs early-exit before any SMEM write or __syncthreads() (0-ULP).
// ============================================================================
struct alignas(16) ImmaCompactDedupPlan128 {
    int32_t  eid[128];
    int32_t  cnt[128];
    uint64_t dst_lo[128];
    uint64_t dst_hi[128];
    uint64_t tok_lo[128];
    uint64_t tok_hi[128];
};
static_assert(sizeof(ImmaCompactDedupPlan128) == 5120u,
              "ImmaCompactDedupPlan128 must stay exact 5120 B");
static constexpr size_t kImmaCompactDedupPlan128Offset =
    (size_t(128) << 10) - sizeof(ImmaCompactDedupPlan128); // 125,952 B

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_and_compact_dedup_r16_kernel(const float* __restrict__ rl,
                                                int n_expert, int n,
                                                int32_t* __restrict__ d_ids,
                                                float* __restrict__ d_wts,
                                                ImmaCompactDedupPlan128* __restrict__ plan, int max_k = 8, float prob_thresh = 0.0f) {
    const int tid = int(threadIdx.x);
    const int rr = n * 8;

    alignas(8) __shared__ struct {
        uint32_t s_u[256];
        int32_t  s_top_id[8];
        float    s_top_val[8];
        float    s_e[8];
    } sm;
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_u_cnt[128];
    static_assert(sizeof(sm) + sizeof(s_ids) + sizeof(s_u_cnt) <= 2560u,
                  "R16 compact dedup route SMEM must stay <= 2560 B (<3072 B 4-Cluster cliff)");

    // Phase 1: Exact 0-ULP Top-8 + SFU softmax for tok in [0..n-1], caching ids in s_ids[0..rr-1].
#pragma unroll 1
    for (int tok = 0; tok < n; ++tok) {
        const float* lg = rl + size_t(tok) * size_t(n_expert);
        float v0 = -3.4e38f;
        uint32_t u0 = 0u;
        if (tid < n_expert) {
            v0 = lg[tid];
            u0 = u4_route_float_to_sortable_u32(v0);
        }
        sm.s_u[tid] = u0;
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
                        rank += int(sm.s_u[b + k + 0] >= u0)
                              + int(sm.s_u[b + k + 1] >= u0)
                              + int(sm.s_u[b + k + 2] >= u0)
                              + int(sm.s_u[b + k + 3] >= u0);
                    }
                } else if (b > warp_base) {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        rank += int(sm.s_u[b + k + 0] > u0)
                              + int(sm.s_u[b + k + 1] > u0)
                              + int(sm.s_u[b + k + 2] > u0)
                              + int(sm.s_u[b + k + 3] > u0);
                    }
                } else {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        const uint32_t a0 = sm.s_u[b + k + 0];
                        const uint32_t a1 = sm.s_u[b + k + 1];
                        const uint32_t a2 = sm.s_u[b + k + 2];
                        const uint32_t a3 = sm.s_u[b + k + 3];
                        rank += int((a0 > u0) || (a0 == u0 && (b + k + 0) < tid))
                              + int((a1 > u0) || (a1 == u0 && (b + k + 1) < tid))
                              + int((a2 > u0) || (a2 == u0 && (b + k + 2) < tid))
                              + int((a3 > u0) || (a3 == u0 && (b + k + 3) < tid));
                    }
                }
            }
            if (rank < 8) {
                sm.s_top_id[rank] = tid;
                sm.s_top_val[rank] = v0;
            }
        } else if (tid < 8) {
            sm.s_top_id[tid] = 255;
            sm.s_top_val[tid] = -3.4e38f;
        }
        __syncthreads();

        if (tid < 8) {
#if defined(__MUSA_ARCH__)
            sm.s_e[tid] = herd::musa_math::expf_fast(sm.s_top_val[tid] - sm.s_top_val[0]);
#else
            sm.s_e[tid] = expf(sm.s_top_val[tid] - sm.s_top_val[0]);
#endif
        }
        __syncthreads();

        const bool do_prune = (max_k < 8 || prob_thresh > 0.0f);
        if (tid < 8) {
            const float denom = fmaxf(((sm.s_e[0] + sm.s_e[1]) + (sm.s_e[2] + sm.s_e[3])) + ((sm.s_e[4] + sm.s_e[5]) + (sm.s_e[6] + sm.s_e[7])), 6.103515625e-5f);
            const size_t base_out = size_t(tok) * 8u;
            const int32_t chosen_id = sm.s_top_id[tid];
            if (!do_prune) { d_ids[base_out + size_t(tid)] = chosen_id; d_wts[base_out + size_t(tid)] = sm.s_e[tid] / denom; s_ids[tok * 8 + tid] = chosen_id; }
            else { const bool keep = (tid == 0) || (tid < max_k && (sm.s_e[tid] / denom) >= prob_thresh); sm.s_e[tid] = keep ? sm.s_e[tid] : 0.0f; sm.s_top_id[tid] = keep ? chosen_id : -1; }
        }
        if (do_prune) { __syncthreads(); if (tid < 8) { const float kd = fmaxf(((sm.s_e[0] + sm.s_e[1]) + (sm.s_e[2] + sm.s_e[3])) + ((sm.s_e[4] + sm.s_e[5]) + (sm.s_e[6] + sm.s_e[7])), 6.103515625e-5f); const size_t bo = size_t(tok) * 8u; const int32_t oid = sm.s_top_id[tid]; d_ids[bo + size_t(tid)] = oid; d_wts[bo + size_t(tid)] = (oid >= 0) ? (sm.s_e[tid] / kd) : 0.0f; s_ids[tok * 8 + tid] = oid; } }

        __syncthreads();
    }

    // Phase 2A: Parallel deduplication preserving exact first_in_tok semantics (cnt up to 16 in registers).
    int32_t eid = -1;
    int c = 0;
    uint64_t dp_lo = 0ULL, dp_hi = 0ULL;
    uint64_t tp_lo = 0ULL, tp_hi = 0ULL;
    if (tid < rr) {
        const int tok = tid >> 3;
        const int slot = tid & 7;
        eid = s_ids[tid];
        if (eid >= 0) {
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ids[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool seen_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ids[idx] == eid) {
                        seen_prev = true;
                        break;
                    }
                }
                if (!seen_prev) {
                    c = 1;
                    u4_r16_pack_put(dp_lo, dp_hi, 0, uint32_t(tid));
                    u4_r16_pack_put(tp_lo, tp_hi, 0, uint32_t(tok));
                    for (int tn = tok + 1; tn < n; ++tn) {
                        for (int s = 0; s < 8; ++s) {
                            if (s_ids[tn * 8 + s] == eid) {
                                const int da = tn * 8 + s;
                                u4_r16_pack_put(dp_lo, dp_hi, c, uint32_t(da));
                                u4_r16_pack_put(tp_lo, tp_hi, c, uint32_t(tn));
                                ++c;
                                break;
                            }
                        }
                    }
                }
            } else {
                c = 1;
                u4_r16_pack_put(dp_lo, dp_hi, 0, uint32_t(tid));
                u4_r16_pack_put(tp_lo, tp_hi, 0, uint32_t(tok));
            }
        }
        s_u_cnt[tid] = c;
    }
    __syncthreads();

    // Phase 2B: Lock-free descending LPT rank-count bijection [0..n_u-1] + disjoint tail zeroing [n_u..127].
    if (tid < 128) {
        int n_u = 0;
        int pos = 0;
        const bool active = (tid < rr && c > 0);
#pragma unroll 1
        for (int b = 0; b < rr; ++b) {
            const int cb = s_u_cnt[b];
            if (cb > 0) {
                ++n_u;
                if (active && (cb > c || (cb == c && b < tid))) ++pos;
            }
        }
        if (active) {
            plan->eid[pos] = eid;
            plan->cnt[pos] = c;
            plan->dst_lo[pos] = dp_lo;
            plan->dst_hi[pos] = dp_hi;
            plan->tok_lo[pos] = tp_lo;
            plan->tok_hi[pos] = tp_hi;
        }
        if (tid >= n_u) {
            plan->eid[tid] = -1;
            plan->cnt[tid] = 0;
            plan->dst_lo[tid] = 0ULL;
            plan->dst_hi[tid] = 0ULL;
            plan->tok_lo[tid] = 0ULL;
            plan->tok_hi[tid] = 0ULL;
        }
    }
}

// Wave R13-B: Compile-time branchless U4 dot-product helper shared by R16 MoE GU (ROW_STRIDE=256)
// and Down (ROW_STRIDE=128). Specializing M in {1, 2, 4} outside the K-loop eliminates per-word
// has1/has2/has3 branches so AMDGCN schedules ds_read + v_dot4_u32_u8 without fragmenting blocks.
// FENCE_TAIL isolates back-to-back calls (!SPLIT_PROJ / !SERIAL_TILE) so ds_read VGPRs recycle.
template <int M, int ROW_STRIDE, bool FENCE_TAIL = false>
__device__ __forceinline__ void dp_u4_exact(const uint4& w, const uint32_t* xp,
                                            unsigned int& a0, unsigned int& a1,
                                            unsigned int& a2, unsigned int& a3) {
    static_assert(M == 1 || M == 2 || M == 4);
    auto fence_acc = [&]() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if constexpr (M == 1) {
            asm volatile("" : "+v"(a0) :: "memory");
        } else if constexpr (M == 2) {
            asm volatile("" : "+v"(a0), "+v"(a1) :: "memory");
        } else {
            asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3) :: "memory");
        }
#else
        asm volatile("" ::: "memory");
#endif
    };
    auto step_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        a0 = __dp4a(lo, xp[off], a0);
        a0 = __dp4a(hi, xp[off + 4], a0);
        if constexpr (M >= 2) {
            a1 = __dp4a(lo, xp[ROW_STRIDE + off], a1);
            a1 = __dp4a(hi, xp[ROW_STRIDE + off + 4], a1);
        }
        if constexpr (M >= 4) {
            a2 = __dp4a(lo, xp[2 * ROW_STRIDE + off], a2);
            a2 = __dp4a(hi, xp[2 * ROW_STRIDE + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * ROW_STRIDE + off], a3);
            a3 = __dp4a(hi, xp[3 * ROW_STRIDE + off + 4], a3);
        }
    };
    step_w(w.x, 0);
    step_w(w.y, 8);
    fence_acc();
    step_w(w.z, 16);
    step_w(w.w, 24);
    if constexpr (FENCE_TAIL) fence_acc();
}

template <bool HAS_SHARED, bool SPLIT_PROJ = true, int SUB_R = 2, bool PREFETCH_W = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                     const int32_t* __restrict__ d_ids,
                                                     const uint32_t* __restrict__ x_u32,
                                                     const float* __restrict__ x_scales,
                                                     const uint32_t* __restrict__ x_sums,
                                                     float* __restrict__ h_buf,
                                                     size_t gate_off, size_t up_off,
                                                     size_t gu_scales_off, size_t gu_wsums_off,
                                                     int n, int rr, float clamp_limit,
                                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                     int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    // Wave R20 hardware A/B on 2x RX 6800 (gfx1030): 1-pass 8 KiB sx for GU R16 SUB_R==4 regressed
    // B=8 verify by +358 us/beat (15.72 -> 16.07 ms, 799 -> 782 tok/s) due to lower CU concurrency &
    // full-unroll I-cache pressure; keep the faster 4 KiB 2-pass layout on both HIP and MUSA.
    constexpr bool kHipOnePass = false;
    constexpr int kSxRowStride = kHipOnePass ? 512 : 256;
    constexpr int kSxWords = SUB_R * kSxRowStride;
    constexpr int kMaxSlots = 128;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (b32 & 7) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        int32_t ids[kMaxSlots];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wg_sc;
        HERD_GLOBAL_PTR(const uint32_t) wg_sum;
        HERD_GLOBAL_PTR(const float) wu_sc;
        HERD_GLOBAL_PTR(const uint32_t) wu_sum;
        HERD_GLOBAL_PTR(float) out_base;
        HERD_GLOBAL_PTR(const uint32_t) x_u32;
        HERD_GLOBAL_PTR(const float) x_scales;
        HERD_GLOBAL_PTR(const uint32_t) x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
        int out_stride;
        int b32_eff;
    } s_sel;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static_assert(sizeof(sm) + sizeof(s_sel) <= (kHipOnePass ? 8704u : ((SUB_R == 2) ? 2240u : 4480u)),
                  "GU R16 SMEM must stay <= 2240 B (SUB_R=2) / <= 4480 B (SUB_R=4) / <= 8704 B (HIP 1-pass)");
#else
    static_assert(sizeof(sm) + sizeof(s_sel) <= ((SUB_R == 2) ? 2240u : 4480u),
                  "GU R16 SMEM must stay <= 2240 B (SUB_R=2) / <= 4480 B (SUB_R=4)");
#endif

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier (cuts 50%
    // eid < 0 empty Sym-TP2 CTAs at 0 LDS / 0 barrier, 100% 0-ULP bit-identical).
    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;

    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) {
            u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
            u4_r16_pack_put(tok_lo, tok_hi, i, uint32_t(r0 + i));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sm.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sm.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sm.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        u4_r16_pack_put(tok_lo, tok_hi, cnt, uint32_t(tn));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32_eff >> 1;
    const int lane_off = (b32_eff & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp =
        HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup =
        SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    // Wait for all dedup reads before reusing sm.ids as sm.sx and publishing s_sel.
    __syncthreads();
    if (tid == 0) {
        s_sel.wg_sc = HERD_AS_GLOBAL(const float, g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = HERD_AS_GLOBAL(const uint32_t, g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = HERD_AS_GLOBAL(const float, u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = HERD_AS_GLOBAL(const uint32_t, u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_h_buf : h_buf);
        s_sel.x_u32 = HERD_AS_GLOBAL(const uint32_t, x_u32);
        s_sel.x_scales = HERD_AS_GLOBAL(const float, x_scales);
        s_sel.x_sums = HERD_AS_GLOBAL(const uint32_t, x_sums);
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
        s_sel.out_stride = is_sh ? sh_n_ff : 512;
        s_sel.b32_eff = b32_eff;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        const bool has2 = (SUB_R == 4) && (off + 2 < cnt_cur);
        const bool has3 = (SUB_R == 4) && (off + 3 < cnt_cur);
        auto token_pair = [&](int sub_off) -> uint32_t {
            HERD_MOE_R16_SEL_REF(s_sel);
            return u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, sub_off);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u, q2_hi = 0u, q3_hi = 0u;
        {
            const uint32_t t_sub = token_pair(off);
            HERD_GLOBAL_PTR(const uint32_t) x_cur = HERD_AS_GLOBAL(const uint32_t, x_u32);
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_sel);
                x_cur = sel.x_u32;
            }
            HERD_GLOBAL_PTR(const uint32_t) x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[0 * kSxRowStride + tid] = x0[tid];
            if constexpr (kHipOnePass) sm.sx[0 * kSxRowStride + 256 + tid] = x0[256 + tid];
            else if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                HERD_GLOBAL_PTR(const uint32_t) x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[1 * kSxRowStride + tid] = x1[tid];
                if constexpr (kHipOnePass) sm.sx[1 * kSxRowStride + 256 + tid] = x1[256 + tid];
                else if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
            if constexpr (SUB_R == 4) {
                if (has2) {
                    const uint32_t t_sub2 = token_pair(off + 2);
                    HERD_GLOBAL_PTR(const uint32_t) x2 = x_cur + size_t(t_sub2 & 0xFFu) * 512u;
                    sm.sx[2 * kSxRowStride + tid] = x2[tid];
                    if constexpr (kHipOnePass) sm.sx[2 * kSxRowStride + 256 + tid] = x2[256 + tid];
                    else if constexpr (!SPLIT_PROJ) q2_hi = x2[256 + tid];
                    if (has3) {
                        HERD_GLOBAL_PTR(const uint32_t) x3 = x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u;
                        sm.sx[3 * kSxRowStride + tid] = x3[tid];
                        if constexpr (kHipOnePass) sm.sx[3 * kSxRowStride + 256 + tid] = x3[256 + tid];
                        else if constexpr (!SPLIT_PROJ) q3_hi = x3[256 + tid];
                    }
                }
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct QuadAcc { unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; };
                return QuadAcc{};
            }
        }();
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const int bx_it = sel.b32_eff;
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
        if constexpr (kHipOnePass) {
            auto run_k_1pass = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                auto dp_u4 = [&](const uint4& w, const uint32_t* xp,
                                 unsigned int& a0, unsigned int& a1,
                                 unsigned int& a2, unsigned int& a3) {
                    if constexpr (M == 1) dp_u4_exact<1, 512, false>(w, xp, a0, a1, a2, a3);
                    else if constexpr (M == 2) dp_u4_exact<2, 512, false>(w, xp, a0, a1, a2, a3);
                    else dp_u4_exact<4, 512, false>(w, xp, a0, a1, a2, a3);
                };
#pragma unroll 1
                for (int k = 0; k < 16; ++k) {
                    const int ko = (tid & 3) + k * 32;
                    uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                    if (k + 1 < 16) {
                        wg_it += 256u;
                        g_next = wg_it[0];
                    }
                    dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                    g = g_next;
                }
            };
            if (has2) run_k_1pass(Tag4{});
            else if (has1) run_k_1pass(Tag2{});
            else run_k_1pass(Tag1{});
        } else {
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                auto run_k = [&](auto m_tag) {
                    constexpr int M = decltype(m_tag)::value;
                    auto dp_u4 = [&](const uint4& w, const uint32_t* xp,
                                     unsigned int& a0, unsigned int& a1,
                                     unsigned int& a2, unsigned int& a3) {
                        if constexpr (M == 1) dp_u4_exact<1, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                        else if constexpr (M == 2) dp_u4_exact<2, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                        else dp_u4_exact<4, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                    };
#pragma unroll 1
                    for (int k = 0; k < kTiles; ++k) {
                        const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                        const bool has_next_w = (k + 1 < kTiles) || (pass == 0);
                        if constexpr (PREFETCH_W) {
                            uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                            if (has_next_w) {
                                wg_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                                g_next = wg_it[0];
                            }
                            dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                            g = g_next;
                            if constexpr (!SPLIT_PROJ) {
                                uint4 u_next = make_uint4(0u, 0u, 0u, 0u);
                                if (has_next_w) {
                                    wu_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                                    u_next = wu_it[0];
                                }
                                dp_u4(u, sm.sx + ko, au.v0, au.v1, au.v2, au.v3);
                                u = u_next;
                            }
                        } else {
                            dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                            if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                            else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                            if constexpr (!SPLIT_PROJ) {
                                dp_u4(u, sm.sx + ko, au.v0, au.v1, au.v2, au.v3);
                                if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                                else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                            }
                        }
                    }
                };
                if constexpr (SUB_R == 4) {
                    if (has2) run_k(Tag4{});
                    else if (has1) run_k(Tag2{});
                    else run_k(Tag1{});
                } else {
                    if (has1) run_k(Tag2{});
                    else run_k(Tag1{});
                }
                if (pass == 0) {
                    __syncthreads();
                    if constexpr (SPLIT_PROJ) {
                        const uint32_t t_sub = token_pair(off);
                        HERD_MOE_R16_SEL_REF(s_sel);
                        HERD_GLOBAL_PTR(const uint32_t) x_cur = sel.x_u32;
                        HERD_GLOBAL_PTR(const uint32_t) x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                        sm.sx[tid] = x0[256 + tid];
                        if (has1) {
                            HERD_GLOBAL_PTR(const uint32_t) x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                            sm.sx[256 + tid] = x1[256 + tid];
                        }
                        if constexpr (SUB_R == 4) {
                            if (has2) {
                                const uint32_t t_sub2 = token_pair(off + 2);
                                HERD_GLOBAL_PTR(const uint32_t) x2 = x_cur + size_t(t_sub2 & 0xFFu) * 512u;
                                sm.sx[512 + tid] = x2[256 + tid];
                                if (has3) {
                                    HERD_GLOBAL_PTR(const uint32_t) x3 = x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u;
                                    sm.sx[768 + tid] = x3[256 + tid];
                                }
                            }
                        }
                    } else {
                        sm.sx[tid] = q0_hi;
                        if (has1) sm.sx[256 + tid] = q1_hi;
                        if constexpr (SUB_R == 4) {
                            if (has2) sm.sx[512 + tid] = q2_hi;
                            if (has3) sm.sx[768 + tid] = q3_hi;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Retire K-loop sm.sx reads before reusing sm.sx as 4-lane reduction / sm.sp scratch.
        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            if constexpr (SUB_R == 4) {
                if (has2) u4_reduce4_u32_pair_smem(ag2, ag3, sm.sx);
            }
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
            if constexpr (SUB_R == 4) {
                if (has2) u4_reduce4_u32_pair_smem(ag2, au.v2, sm.sx);
                if (has3) u4_reduce4_u32_pair_smem(ag3, au.v3, sm.sx);
            }
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.sp.sp_g[64 + col] = ag2;
                            sm.sp.sp_u[64 + col] = au.v2;
                        } else {
                            sm.sp.sp_u[64 + col] = ag2;
                        }
                    }
                    if (has3) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.sp.sp_g[96 + col] = ag3;
                            sm.sp.sp_u[96 + col] = au.v3;
                        } else {
                            sm.sp.sp_u[96 + col] = ag3;
                        }
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                uint32_t wgs7, wus7, ep_d, ep_t;
                uint32_t ep_d2 = 0u, ep_t2 = 0u;
                float wgs_c, wus_c, cl;
                HERD_GLOBAL_PTR(float) out_base;
                int out_stride;
                int row;
                HERD_GLOBAL_PTR(const uint32_t) x_sums_ep = HERD_AS_GLOBAL(const uint32_t, x_sums);
                HERD_GLOBAL_PTR(const float) x_scales_ep = HERD_AS_GLOBAL(const float, x_scales);
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    row = sel.b32_eff * 32 + col;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                    ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            ep_d2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                            ep_t2 = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2);
                        }
                    }
                    cl = sel.cl;
                    out_base = sel.out_base;
                    out_stride = sel.out_stride;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] =
                        (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            emit_row(int(ep_d2 & 0xFFu), int(ep_t2 & 0xFFu), ag2, sm.sp.sp_u[64 + col]);
                        }
                        if (has3) {
                            emit_row(int((ep_d2 >> 8) & 0xFFu), int((ep_t2 >> 8) & 0xFFu), ag3, sm.sp.sp_u[96 + col]);
                        }
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            emit_row(int(ep_d2 & 0xFFu), int(ep_t2 & 0xFFu),
                                     ag2 + sm.sp.sp_g[64 + col], au.v2 + sm.sp.sp_u[64 + col]);
                        }
                        if (has3) {
                            emit_row(int((ep_d2 >> 8) & 0xFFu), int((ep_t2 >> 8) & 0xFFu),
                                     ag3 + sm.sp.sp_g[96 + col], au.v3 + sm.sp.sp_u[96 + col]);
                        }
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                                 const int32_t* __restrict__ d_ids,
                                                                 const float* __restrict__ h_buf,
                                                                 float* __restrict__ d_buf,
                                                                 size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                                 int n_embd, int n, int rr,
                                                                 const uint8_t* __restrict__ sh_down_base,
                                                                 size_t sh_d_sc_off, size_t sh_d_su_off,
                                                                 const float* __restrict__ sh_h_buf,
                                                                 float* __restrict__ sh_out, float sh_d_scale,
                                                                 const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                                 const float* __restrict__ h_sc_preq = nullptr,
                                                                 const uint32_t* __restrict__ h_su_preq = nullptr,
                                                                 int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kMaxSlots = 128;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + kSubR - 1) / kSubR) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int k128_init = is_sh ? (sh_n_ff >> 7) : 4;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 128];
        int32_t ids[kMaxSlots];
    } sh_u;
    alignas(8) __shared__ struct {
        const float* h_base;
        HERD_GLOBAL_PTR(const float) wd_sc;
        HERD_GLOBAL_PTR(const uint32_t) wd_sum;
        HERD_GLOBAL_PTR(float) out_base;
        const uint8_t* d_ptr0;
        HERD_GLOBAL_PTR(const uint32_t) h_u32_preq;
        HERD_GLOBAL_PTR(const float) h_sc_preq;
        HERD_GLOBAL_PTR(const uint32_t) h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
        int k128;
    } s_sel;
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh_u) + sizeof(s_sel) + 96u + sizeof(U4Red128Smem) <= ((SUB_R == 2) ? 1824u : 2880u),
                  "DOWN R16 SMEM must stay <= 1824 B (SUB_R=2) / <= 2880 B (SUB_R=4)");

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier (cuts 50%
    // eid < 0 empty Sym-TP2 CTAs at 0 LDS / 0 barrier, 100% 0-ULP bit-identical).
    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    if (is_sh) {
        const int r0 = by * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int b64_0 = bx * 2;
    HERD_GLOBAL_PTR(const uint4) const wp0 = SERIAL_TILE
        ? nullptr
        : (HERD_AS_GLOBAL(const uint4, d_ptr0) + size_t(b64_0) * size_t(k128_init) * 256u + size_t(tid));
    HERD_GLOBAL_PTR(const uint4) const wp1 = SERIAL_TILE ? nullptr : (wp0 + size_t(k128_init) * 256u);

    // Wait for all dedup reads before reusing sh_u.ids as sh_u.sh and publishing s_sel.
    __syncthreads();
    if (tid == 0) {
        s_sel.h_base = is_sh ? sh_h_buf : h_buf;
        s_sel.wd_sc = HERD_AS_GLOBAL(const float, d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = HERD_AS_GLOBAL(const uint32_t, d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_out : d_buf);
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = HERD_AS_GLOBAL(const uint32_t, h_u32_preq);
        s_sel.h_sc_preq = HERD_AS_GLOBAL(const float, h_sc_preq);
        s_sel.h_su_preq = HERD_AS_GLOBAL(const uint32_t, h_su_preq);
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
        s_sel.k128 = k128_init;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        int k128_cur = k128_init;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
            k128_cur = sel.k128;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        const bool has2 = (SUB_R == 4) && (m_sub >= 3);
        const bool has3 = (SUB_R == 4) && (m_sub >= 4);
        {
            uint32_t d_sub = 0u, d_sub2 = 0u;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                d_sub = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                if constexpr (SUB_R == 4) {
                    if (has2) d_sub2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                }
            }
            if constexpr (PREQUANT_H) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int base_off = sel.base_off;
                HERD_GLOBAL_PTR(const uint32_t) hu_p = sel.h_u32_preq;
                HERD_GLOBAL_PTR(const float) hs_p = sel.h_sc_preq;
                HERD_GLOBAL_PTR(const uint32_t) hsu_p = sel.h_su_preq;
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh_u.sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh_u.sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        const int idx2 = base_off + int(d_sub2 & 0xFFu);
                        const int idx3 = base_off + int((d_sub2 >> 8) & 0xFFu);
                        if (tid < 128) {
                            sh_u.sh[256 + tid] = hu_p[size_t(idx2) * 128u + size_t(tid)];
                        } else if (has3) {
                            sh_u.sh[256 + tid] = hu_p[size_t(idx3) * 128u + size_t(tid - 128)];
                        }
                        if (tid == 0) {
                            s_hsc[2] = hs_p[idx2];
                            s_hsu[2] = hsu_p[idx2];
                            if (has3) {
                                s_hsc[3] = hs_p[idx3];
                                s_hsu[3] = hsu_p[idx3];
                            }
                        }
                    }
                }
                if (tid == 0) {
                    s_hsc[0] = hs_p[idx0];
                    s_hsu[0] = hsu_p[idx0];
                    if (has1) {
                        s_hsc[1] = hs_p[idx1];
                        s_hsu[1] = hsu_p[idx1];
                    }
                }
            } else {
                HERD_MOE_R16_SEL_REF(s_sel);
                const float* h_base = sel.h_base;
                const size_t h_stride = size_t(k128_cur) << 7;
                auto quant_one = [&](int slot_local, int row_idx) {
                    float hsc = 0.0f;
                    uint32_t hsu = 0u;
                    const float* ptr = h_base + size_t(row_idx) * h_stride;
                    if (k128_cur == 2) {
                        u4_quant_h256_256t_smem128(ptr, sh_u.sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    } else {
                        u4_quant_h512_256t_smem128(ptr, sh_u.sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    }
                    if (tid == 0) { s_hsc[slot_local] = hsc; s_hsu[slot_local] = hsu; }
                };
                quant_one(0, int(d_sub & 0xFFu));
                if (has1) quant_one(1, int((d_sub >> 8) & 0xFFu));
                if constexpr (SUB_R == 4) {
                    if (has2) quant_one(2, int(d_sub2 & 0xFFu));
                    if (has3) quant_one(3, int((d_sub2 >> 8) & 0xFFu));
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct QuadAcc { unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; };
                    return QuadAcc{};
                }
            }();
            HERD_GLOBAL_PTR(const uint4) wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * size_t(k128_cur) * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_cur + size_t(tile) * size_t(k128_cur) * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = wp1;
            const int k4_l = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
            auto run_k = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                auto dp_u4 = [&](const uint4& w, const uint32_t* xp,
                                 unsigned int& a0, unsigned int& a1,
                                 unsigned int& a2, unsigned int& a3) {
                    if constexpr (M == 1) dp_u4_exact<1, 128, !SERIAL_TILE>(w, xp, a0, a1, a2, a3);
                    else if constexpr (M == 2) dp_u4_exact<2, 128, !SERIAL_TILE>(w, xp, a0, a1, a2, a3);
                    else dp_u4_exact<4, 128, !SERIAL_TILE>(w, xp, a0, a1, a2, a3);
                };
#pragma unroll 1
                for (int kt = 0; kt + 1 < k128_cur; ++kt) {
                    const int ko = kt * 32 + k4_l;
                    const uint4 w0_next = wp[size_t(kt + 1) * 256u];
                    uint4 w1_next;
                    if constexpr (!SERIAL_TILE) w1_next = wp1_it[size_t(kt + 1) * 256u];
                    dp_u4(w0, sh_u.sh + ko, a0_0, a0_1, a0_2, a0_3);
                    w0 = w0_next;
                    if constexpr (!SERIAL_TILE) {
                        dp_u4(w1, sh_u.sh + ko, a1.v0, a1.v1, a1.v2, a1.v3);
                        w1 = w1_next;
                    }
                }
                {
                    const int ko = (k128_cur - 1) * 32 + k4_l;
                    dp_u4(w0, sh_u.sh + ko, a0_0, a0_1, a0_2, a0_3);
                    if constexpr (!SERIAL_TILE) {
                        dp_u4(w1, sh_u.sh + ko, a1.v0, a1.v1, a1.v2, a1.v3);
                    }
                }
            };
            if constexpr (SUB_R == 4) {
                if (has2) run_k(Tag4{});
                else if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            } else {
                if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            }

            if constexpr (SERIAL_TILE) {
#if defined(__HIP_DEVICE_COMPILE__)
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                if constexpr (SUB_R == 4) {
                    if (has2) a0_2 = u4_reduce4_u32_smem128(a0_2, s_red);
                    if (has3) a0_3 = u4_reduce4_u32_smem128(a0_3, s_red);
                }
#else
                if (tile == 1 && SUB_R == 2) {
                    __syncthreads();
                    sh_u.sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh_u.sh[tid] + sh_u.sh[tid + 1]) + (sh_u.sh[tid + 2] + sh_u.sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                    if constexpr (SUB_R == 4) {
                        if (has2) a0_2 = u4_reduce4_u32_smem128(a0_2, s_red);
                        if (has3) a0_3 = u4_reduce4_u32_smem128(a0_3, s_red);
                    }
                }
#endif
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        a0_2 = u4_reduce4_u32_smem128(a0_2, s_red);
                        a1.v2 = u4_reduce4_u32_smem128(a1.v2, s_red);
                    }
                    if (has3) {
                        a0_3 = u4_reduce4_u32_smem128(a0_3, s_red);
                        a1.v3 = u4_reduce4_u32_smem128(a1.v3, s_red);
                    }
                }
            }

            if (k4_l == 0) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                uint32_t ep_d2 = 0u;
                if constexpr (SUB_R == 4) {
                    if (has2) ep_d2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                }
                HERD_GLOBAL_PTR(float) out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                HERD_GLOBAL_PTR(const float) wd_sc = sel.wd_sc;
                HERD_GLOBAL_PTR(const uint32_t) wd_sum = sel.wd_sum;
                const int ep_n_embd = sel.n_embd;
                const uint32_t bias_k = uint32_t(sel.k128) << 17;
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
                    HERD_GLOBAL_PTR(float) out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), 2, a0_2, 0u);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), 3, a0_3, 0u);
                    }
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), 2, a0_2, a1.v2);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), 3, a0_3, a1.v3);
                    }
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
        if (off + kSubR < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave X37-B: 4-Cluster kSubR=4 U4 MoE R=16 Backend (GU 4-pass + DOWN 2-pass K-half, strict 0-ULP)
//   - Uses 16-CTA parallel route_top8_batch (avoids 1-CTA serial route bottleneck) & halves sh_slots (8 -> 4).
//   - Halves weight reads for both shared experts (every batch) and cnt>=3 routed experts while keeping
//     V<=48 (4-Cluster), PRIV=0, 0 __shfl*, 0 local arrays, and strict 0-ULP parity vs subr2_r16.
// ============================================================================
template <bool HAS_SHARED, bool PREFETCH_W = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                     const int32_t* __restrict__ d_ids,
                                                     const uint32_t* __restrict__ x_u32,
                                                     const float* __restrict__ x_scales,
                                                     const uint32_t* __restrict__ x_sums,
                                                     float* __restrict__ h_buf,
                                                     size_t gate_off, size_t up_off,
                                                     size_t gu_scales_off, size_t gu_wsums_off,
                                                     int n, int rr, float clamp_limit,
                                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    constexpr int kSubR = 4;
    constexpr int kSxWords = 512; // 4 rows x 128 u32 (512 int8 elements per pass x 4 passes = 2048)
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        int32_t ids[kMaxSlots];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float* out_base;
        const uint32_t* x_u32;
        const float* x_scales;
        const uint32_t* x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
    } s_sel;
    static_assert(sizeof(sm) + sizeof(s_sel) <= 2240u,
                  "GU R16 SubR4 SMEM must stay <= 2240 B (<3072 B 4-Cluster cliff)");

    if (!is_sh) {
        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 4;
        cnt = min(4, n - r0);
        if (cnt <= 0) return;
        for (int j = 0; j < cnt; ++j) {
            u4_r16_pack_put(dst_lo, dst_hi, j, uint32_t(r0 + j));
            u4_r16_pack_put(tok_lo, tok_hi, j, uint32_t(r0 + j));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = sm.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sm.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sm.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sm.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        u4_r16_pack_put(tok_lo, tok_hi, cnt, uint32_t(tn));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    if (tid == 0) {
        s_sel.wg_sc = reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.out_base = is_sh ? sh_h_buf : h_buf;
        s_sel.x_u32 = x_u32;
        s_sel.x_scales = x_scales;
        s_sel.x_sums = x_sums;
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
    }
    __syncthreads();

    auto dp_u4_r1 = [](const uint4& w, const uint32_t* xp, unsigned int& a0) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 256 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 256 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 256 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 256 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r4 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1,
                       unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
            a2 = __dp4a(lo, xp[2 * 128 + off],     a2);
            a2 = __dp4a(hi, xp[2 * 128 + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * 128 + off],     a3);
            a3 = __dp4a(hi, xp[3 * 128 + off + 4], a3);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);

        if (m_sub <= 2) {
            // CTA-uniform fast path (m_sub in {1, 2}): 2 passes x 256 u32/row (2 barriers, 0 redundant dp4a).
            // Wave X38-1: Keep ag0/ag1 and wg_it branch-local so ag2/ag3 are never live across fast path (V<=48 4-Cluster).
            unsigned int ag0 = 0u, ag1 = 0u;
            const uint4* wg_it;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int bx_it = int(blockIdx.x);
                const int lane_it = (bx_it & 1) * 128 + (tid & 127);
                const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
                wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
            }
            auto load_sx_fast2 = [&](int pass_idx) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t t_sub = u4_r16_pack_get32(sel.tok_lo, sel.tok_hi, off);
                const uint32_t* x_cur = sel.x_u32;
                const uint32_t t0 = t_sub & 0xFFu;
                sm.sx[tid] = x_cur[size_t(t0) * 512u + size_t(pass_idx * 256 + tid)];
                if (m_sub == 2) {
                    const uint32_t t1 = (t_sub >> 8) & 0xFFu;
                    sm.sx[256 + tid] = x_cur[size_t(t1) * 512u + size_t(pass_idx * 256 + tid)];
                }
            };
            load_sx_fast2(0);
            __syncthreads();
            uint4 g = wg_it[0];
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
#if defined(__MUSA_ARCH__)
                // Wave X41-C1: Single-operand LICM fences cut subr4 GU VGPR from 52 -> <=48 (4-Cluster).
                asm volatile("" : "+R"(pass) :: "memory");
                asm volatile("" : "+R"(tid));
#endif
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(k) :: "memory");
#endif
                    const int ko = (tid & 3) + k * 32;
                    if constexpr (PREFETCH_W) {
                        uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                        if (k < 7 || pass == 0) {
                            wg_it += 256u;
                            g_next = wg_it[0];
                        }
                        if (m_sub == 1) dp_u4_r1(g, sm.sx + ko, ag0);
                        else dp_u4_r2(g, sm.sx + ko, ag0, ag1);
                        g = g_next;
                    } else {
                        if (m_sub == 1) dp_u4_r1(g, sm.sx + ko, ag0);
                        else dp_u4_r2(g, sm.sx + ko, ag0, ag1);
                        if (k < 7 || pass == 0) {
                            wg_it += 256u;
                            g = wg_it[0];
                        }
                    }
                }
                if (pass == 0) {
                    __syncthreads();
                    load_sx_fast2(1);
                    __syncthreads();
                }
            }
            __syncthreads();
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            {
                const int half = tid >> 7;
                const int lt = tid & 127;
                const int k4 = lt & 3;
                const int col = lt >> 2;
                if (k4 == 0) {
                    if (half == 0) {
                        sm.sp.sp_g[0 * 32 + col] = ag0;
                        if (m_sub == 2) sm.sp.sp_g[1 * 32 + col] = ag1;
                    } else {
                        sm.sp.sp_u[0 * 32 + col] = ag0;
                        if (m_sub == 2) sm.sp.sp_u[1 * 32 + col] = ag1;
                    }
                }
            }
        } else {
            // CTA-uniform SubR=4 path (m_sub in {3, 4}): 4 passes x 128 u32/row (2x weight bandwidth reduction).
            // Wave X41-C1: Single-buffered uint4 load (32x dp4a/step hides LDG.128 latency) + X32-A +R LICM fences
            // eliminate g_next 4-VGPR live range across m_sub in {3,4}, pulling subr4 GU to <=48 VGPR (4-Cluster).
            unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
            const uint4* wg_it;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int bx_it = int(blockIdx.x);
                const int lane_it = (bx_it & 1) * 128 + (tid & 127);
                const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
                wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
            }
            auto load_sx_pass = [&](int pass_idx) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t t_sub = u4_r16_pack_get32(sel.tok_lo, sel.tok_hi, off);
                const uint32_t* x_cur = sel.x_u32;
                const int ld_c = tid & 127;
                const int ld_r0 = (tid >> 7) * 2;
                const int ld_r1 = ld_r0 + 1;
                const uint32_t t0 = t_sub & 0xFFu;
                const uint32_t tr0 = (ld_r0 == 0) ? t0 : ((t_sub >> 16) & 0xFFu);
                const uint32_t tr1 = (ld_r0 == 0) ? ((t_sub >> 8) & 0xFFu)
                                                  : ((m_sub > 3) ? ((t_sub >> 24) & 0xFFu) : t0);
                sm.sx[ld_r0 * 128 + ld_c] = x_cur[size_t(tr0) * 512u + size_t(pass_idx * 128 + ld_c)];
                sm.sx[ld_r1 * 128 + ld_c] = x_cur[size_t(tr1) * 512u + size_t(pass_idx * 128 + ld_c)];
            };
            load_sx_pass(0);
            __syncthreads();
#pragma unroll 1
            for (int pass = 0; pass < 4; ++pass) {
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(pass) :: "memory");
                asm volatile("" : "+R"(tid));
#endif
#pragma unroll 1
                for (int k = 0; k < 4; ++k) {
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(k) :: "memory");
#endif
                    const int ko = (tid & 3) + k * 32;
                    const uint4 g = wg_it[0];
                    dp_u4_r4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                    if (k + 1 < 4 || pass < 3) {
                        wg_it += 256u;
                    }
                }
                if (pass < 3) {
                    __syncthreads();
                    load_sx_pass(pass + 1);
                    __syncthreads();
                }
            }
            __syncthreads();
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            u4_reduce4_u32_pair_smem(ag2, ag3, sm.sx);
            {
                const int half = tid >> 7;
                const int lt = tid & 127;
                const int k4 = lt & 3;
                const int col = lt >> 2;
                if (k4 == 0) {
                    if (half == 0) {
                        sm.sp.sp_g[0 * 32 + col] = ag0;
                        sm.sp.sp_g[1 * 32 + col] = ag1;
                        sm.sp.sp_g[2 * 32 + col] = ag2;
                        if (m_sub > 3) sm.sp.sp_g[3 * 32 + col] = ag3;
                    } else {
                        sm.sp.sp_u[0 * 32 + col] = ag0;
                        sm.sp.sp_u[1 * 32 + col] = ag1;
                        sm.sp.sp_u[2 * 32 + col] = ag2;
                        if (m_sub > 3) sm.sp.sp_u[3 * 32 + col] = ag3;
                    }
                }
            }
        }

        __syncthreads();

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            const int col = lt >> 2;
            if (half == 0 && k4 == 0) {
                const int row = int(blockIdx.x) * 32 + col;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep;
                const float* x_scales_ep;
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    ep_t = u4_r16_pack_get32(sel.tok_lo, sel.tok_hi, off);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                }

#pragma unroll 1
                for (int j = 0; j < m_sub; ++j) {
                    const int slot_idx = int((ep_d >> (j * 8)) & 0xFFu);
                    const int tk = int((ep_t >> (j * 8)) & 0xFFu);
                    const unsigned int dg = sm.sp.sp_g[j * 32 + col];
                    const unsigned int du = sm.sp.sp_u[j * 32 + col];
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] =
                        (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                }
            }
        }
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          float* __restrict__ d_buf,
                                                          size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          size_t sh_d_sc_off, size_t sh_d_su_off,
                                                          float* __restrict__ sh_out, float sh_d_scale,
                                                          const uint32_t* __restrict__ h_u32_preq,
                                                          const float* __restrict__ h_sc_preq,
                                                          const uint32_t* __restrict__ h_su_preq) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 64];       // 4 rows x 64 u32 = 1,024 B (2-pass K-half)
        int32_t ids[kMaxSlots];        // 512 B
        unsigned int ep_a[kSubR * 64]; // 4 rows x 64 cols = 1,024 B
    } sh_u;
    alignas(8) __shared__ struct {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        const uint32_t* h_u32_preq;
        const float* h_sc_preq;
        const uint32_t* h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
    } s_sel;
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh_u) + sizeof(s_sel) + sizeof(s_hsc) + sizeof(s_hsu) + sizeof(U4Red128Smem) <= 1800u,
                  "DOWN R16 SubR4 SMEM must stay <= 1800 B");

    if (!is_sh) {
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 4;
        cnt = min(4, n - r0);
        if (cnt <= 0) return;
        for (int j = 0; j < cnt; ++j) {
            u4_r16_pack_put(dst_lo, dst_hi, j, uint32_t(r0 + j));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = sh_u.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(tn * 8 + s));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    if (tid == 0) {
        s_sel.wd_sc = reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = is_sh ? sh_out : d_buf;
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = h_u32_preq;
        s_sel.h_sc_preq = h_sc_preq;
        s_sel.h_su_preq = h_su_preq;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
    }
    __syncthreads();

    auto dp_u4_r1 = [](const uint4& w, const uint32_t* xp, unsigned int& a0) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r4 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1,
                       unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 64 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 64 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 64 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 64 + off + 4], a1);
            a2 = __dp4a(lo, xp[2 * 64 + off],     a2);
            a2 = __dp4a(hi, xp[2 * 64 + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * 64 + off],     a3);
            a3 = __dp4a(hi, xp[3 * 64 + off + 4], a3);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);

        if (tid < m_sub) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int idx = sel.base_off + int((d_sub >> (tid * 8)) & 0xFFu);
            s_hsc[tid] = sel.h_sc_preq[idx];
            s_hsu[tid] = sel.h_su_preq[idx];
        }
        if (m_sub <= 2) {
            // CTA-uniform fast path (m_sub in {1, 2}): load full 512 int8 ONCE outside tile loop (0 HBM reloads!).
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int r_ld = tid >> 7;
            const int c_ld = tid & 127;
            if (r_ld == 0 || m_sub == 2) {
                const int row_idx = sel.base_off + int((d_sub >> (r_ld * 8)) & 0xFFu);
                sh_u.sh[tid] = sel.h_u32_preq[size_t(row_idx) * 128u + size_t(c_ld)];
            }
            __syncthreads();
        }

#pragma unroll 1
        for (int tile = 0; tile < 2; ++tile) {
            HERD_KEEP_REG_1(tile);
            const uint4* wp;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp = reinterpret_cast<const uint4*>(sel.d_ptr0)
                   + size_t(int(blockIdx.x) * 2 + tile) * 4u * 256u + size_t(tid);
            }
            const int k4_l = tid & 3;

            if (m_sub <= 2) {
                unsigned int a0 = 0u, a1 = 0u;
                uint4 w0 = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    const uint4 w0_next = (kt < 3) ? wp[size_t(kt + 1) * 256u]
                                                   : make_uint4(0u, 0u, 0u, 0u);
                    const int ko = kt * 32 + k4_l;
                    if (m_sub == 1) dp_u4_r1(w0, sh_u.sh + ko, a0);
                    else dp_u4_r2(w0, sh_u.sh + ko, a0, a1);
                    w0 = w0_next;
                }
                a0 = u4_reduce4_u32_smem128(a0, s_red);
                if (m_sub == 2) a1 = u4_reduce4_u32_smem128(a1, s_red);

                // Write directly from registers without clobbering sh_u.sh -> tile 1 reuses sh_u.sh with 0 barriers!
                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

                    const int dst0 = int(ep_d & 0xFFu);
                    const int32_t sd0 = int32_t(a0 - wds7_0 - (s_hsu[0] << 3) + (512u << 10));
                    out_base[size_t(dst0) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * s_hsc[0]);
                    if (m_sub == 2) {
                        const int dst1 = int((ep_d >> 8) & 0xFFu);
                        const int32_t sd1 = int32_t(a1 - wds7_0 - (s_hsu[1] << 3) + (512u << 10));
                        out_base[size_t(dst1) * size_t(ep_n_embd) + size_t(r0)] = float(sd1) * (wds_c0 * s_hsc[1]);
                    }
                }
            } else {
                unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
                for (int kp = 0; kp < 2; ++kp) {
                    {
                        HERD_MOE_R16_SEL_REF(s_sel);
                        const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                        const int r_ld = tid >> 6;
                        const int c_ld = tid & 63;
                        const int r_safe = (r_ld < m_sub) ? r_ld : 0;
                        const int row_idx = sel.base_off + int((d_sub >> (r_safe * 8)) & 0xFFu);
                        sh_u.sh[tid] = sel.h_u32_preq[size_t(row_idx) * 128u + size_t(kp * 64 + c_ld)];
                    }
                    __syncthreads();

                    uint4 w0 = wp[size_t(kp * 2) * 256u];
#pragma unroll 1
                    for (int kt = 0; kt < 2; ++kt) {
                        const uint4 w0_next = (kt == 0) ? wp[size_t(kp * 2 + 1) * 256u]
                                                        : make_uint4(0u, 0u, 0u, 0u);
                        const int ko = kt * 32 + k4_l;
                        dp_u4_r4(w0, sh_u.sh + ko, a0, a1, a2, a3);
                        w0 = w0_next;
                    }
                    if (kp == 0) __syncthreads();
                }

                a0 = u4_reduce4_u32_smem128(a0, s_red);
                a1 = u4_reduce4_u32_smem128(a1, s_red);
                a2 = u4_reduce4_u32_smem128(a2, s_red);
                if (m_sub > 3) a3 = u4_reduce4_u32_smem128(a3, s_red);

                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    sh_u.ep_a[0 * 64 + col64] = a0;
                    sh_u.ep_a[1 * 64 + col64] = a1;
                    sh_u.ep_a[2 * 64 + col64] = a2;
                    if (m_sub > 3) sh_u.ep_a[3 * 64 + col64] = a3;

                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

#pragma unroll 1
                    for (int j = 0; j < m_sub; ++j) {
                        const int dst_idx = int((ep_d >> (j * 8)) & 0xFFu);
                        const unsigned int acc = sh_u.ep_a[j * 64 + col64];
                        const uint32_t hsu = s_hsu[j];
                        const float hsc = s_hsc[j];
                        const int32_t sd0 = int32_t(acc - wds7_0 - (hsu << 3) + (512u << 10));
                        out_base[size_t(dst_idx) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
                    }
                }
                if (tile == 0) __syncthreads();
            }
        }
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu/ep_a before next chunk!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

// ============================================================================
// Wave X41-C1: Parallel 1-Pass R=16 SubR=4 Pre-Quantized U4 DOWN Kernel (0 HBM reloads, 2 barriers)
//   - Leaves legacy subr4 DOWN untouched to preserve x37b <=1800 B SMEM lock.
//   - Keeps sh_u.sh[4*128] (2,048 B) strictly disjoint from U4Red128Smem s_red (512 B);
//     total raw SMEM = 2,704 B <= 2,752 B (< 3,072 B 4-Cluster cliff), 0-shfl, 0-atomic, strict 0-ULP.
// ============================================================================
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel(const void* const* __restrict__ d_slots_layer,
                                                             const int32_t* __restrict__ d_ids,
                                                             float* __restrict__ d_buf,
                                                             size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                             int n_embd, int n, int rr,
                                                             const uint8_t* __restrict__ sh_down_base,
                                                             size_t sh_d_sc_off, size_t sh_d_su_off,
                                                             float* __restrict__ sh_out, float sh_d_scale,
                                                             const uint32_t* __restrict__ h_u32_preq,
                                                             const float* __restrict__ h_sc_preq,
                                                             const uint32_t* __restrict__ h_su_preq) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 128]; // 4 rows x 128 u32 = 2,048 B (1-pass full 512 int8!)
        int32_t ids[kMaxSlots];   // 512 B
    } sh_u;
    alignas(8) __shared__ struct {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        const uint32_t* h_u32_preq;
        const float* h_sc_preq;
        const uint32_t* h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
    } s_sel;
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh_u) + sizeof(s_sel) + sizeof(s_hsc) + sizeof(s_hsu) + sizeof(U4Red128Smem) <= 2752u,
                  "DOWN R16 SubR4 1-pass SMEM must stay <= 2752 B");

    if (!is_sh) {
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 4;
        cnt = min(4, n - r0);
        if (cnt <= 0) return;
        for (int j = 0; j < cnt; ++j) {
            u4_r16_pack_put(dst_lo, dst_hi, j, uint32_t(r0 + j));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = sh_u.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(tn * 8 + s));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    if (tid == 0) {
        s_sel.wd_sc = reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = is_sh ? sh_out : d_buf;
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = h_u32_preq;
        s_sel.h_sc_preq = h_sc_preq;
        s_sel.h_su_preq = h_su_preq;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
    }
    __syncthreads();

    auto dp_u4_r1 = [](const uint4& w, const uint32_t* xp, unsigned int& a0) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r4_128 = [](const uint4& w, const uint32_t* xp,
                           unsigned int& a0, unsigned int& a1,
                           unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
            a2 = __dp4a(lo, xp[2 * 128 + off],     a2);
            a2 = __dp4a(hi, xp[2 * 128 + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * 128 + off],     a3);
            a3 = __dp4a(hi, xp[3 * 128 + off + 4], a3);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);

        if (tid < m_sub) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int idx = sel.base_off + int((d_sub >> (tid * 8)) & 0xFFu);
            s_hsc[tid] = sel.h_sc_preq[idx];
            s_hsu[tid] = sel.h_su_preq[idx];
        }
        // 1-Pass full 512 int8 load ONCE outside tile loop for ALL m_sub in [1..4] (0 HBM reloads!).
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int r_ld = tid >> 7;
            const int c_ld = tid & 127;
            if (r_ld < m_sub) {
                const int row01 = sel.base_off + int((d_sub >> (r_ld * 8)) & 0xFFu);
                sh_u.sh[r_ld * 128 + c_ld] = sel.h_u32_preq[size_t(row01) * 128u + size_t(c_ld)];
            }
            if (r_ld + 2 < m_sub) {
                const int r23 = r_ld + 2;
                const int row23 = sel.base_off + int((d_sub >> (r23 * 8)) & 0xFFu);
                sh_u.sh[r23 * 128 + c_ld] = sel.h_u32_preq[size_t(row23) * 128u + size_t(c_ld)];
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
            HERD_KEEP_REG_1(tile);
            asm volatile("" : "+R"(tid));
#endif
            const uint4* wp;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp = reinterpret_cast<const uint4*>(sel.d_ptr0)
                   + size_t(int(blockIdx.x) * 2 + tile) * 4u * 256u + size_t(tid);
            }
            const int k4_l = tid & 3;

            if (m_sub <= 2) {
                unsigned int a0 = 0u, a1 = 0u;
                uint4 w0 = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    const uint4 w0_next = (kt < 3) ? wp[size_t(kt + 1) * 256u]
                                                   : make_uint4(0u, 0u, 0u, 0u);
                    const int ko = kt * 32 + k4_l;
                    if (m_sub == 1) dp_u4_r1(w0, sh_u.sh + ko, a0);
                    else dp_u4_r2(w0, sh_u.sh + ko, a0, a1);
                    w0 = w0_next;
                }
                a0 = u4_reduce4_u32_smem128(a0, s_red);
                if (m_sub == 2) a1 = u4_reduce4_u32_smem128(a1, s_red);

                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

                    const int dst0 = int(ep_d & 0xFFu);
                    const int32_t sd0 = int32_t(a0 - wds7_0 - (s_hsu[0] << 3) + (512u << 10));
                    out_base[size_t(dst0) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * s_hsc[0]);
                    if (m_sub == 2) {
                        const int dst1 = int((ep_d >> 8) & 0xFFu);
                        const int32_t sd1 = int32_t(a1 - wds7_0 - (s_hsu[1] << 3) + (512u << 10));
                        out_base[size_t(dst1) * size_t(ep_n_embd) + size_t(r0)] = float(sd1) * (wds_c0 * s_hsc[1]);
                    }
                }
            } else {
                unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(kt) :: "memory");
#endif
                    const uint4 w0 = wp[size_t(kt) * 256u];
                    const int ko = kt * 32 + k4_l;
                    dp_u4_r4_128(w0, sh_u.sh + ko, a0, a1, a2, a3);
                }

                a0 = u4_reduce4_u32_smem128(a0, s_red);
                a1 = u4_reduce4_u32_smem128(a1, s_red);
                a2 = u4_reduce4_u32_smem128(a2, s_red);
                if (m_sub > 3) a3 = u4_reduce4_u32_smem128(a3, s_red);

                // Direct register epilogue without touching sh_u.sh -> tile 1 reuses sh_u.sh with 0 reloads!
                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

                    const int dst0 = int(ep_d & 0xFFu);
                    const int32_t sd0 = int32_t(a0 - wds7_0 - (s_hsu[0] << 3) + (512u << 10));
                    out_base[size_t(dst0) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * s_hsc[0]);

                    const int dst1 = int((ep_d >> 8) & 0xFFu);
                    const int32_t sd1 = int32_t(a1 - wds7_0 - (s_hsu[1] << 3) + (512u << 10));
                    out_base[size_t(dst1) * size_t(ep_n_embd) + size_t(r0)] = float(sd1) * (wds_c0 * s_hsc[1]);

                    const int dst2 = int((ep_d >> 16) & 0xFFu);
                    const int32_t sd2 = int32_t(a2 - wds7_0 - (s_hsu[2] << 3) + (512u << 10));
                    out_base[size_t(dst2) * size_t(ep_n_embd) + size_t(r0)] = float(sd2) * (wds_c0 * s_hsc[2]);

                    if (m_sub > 3) {
                        const int dst3 = int((ep_d >> 24) & 0xFFu);
                        const int32_t sd3 = int32_t(a3 - wds7_0 - (s_hsu[3] << 3) + (512u << 10));
                        out_base[size_t(dst3) * size_t(ep_n_embd) + size_t(r0)] = float(sd3) * (wds_c0 * s_hsc[3]);
                    }
                }
            }
        }
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: finish reading sh_u.sh/s_hsc/s_hsu before next chunk loads!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

// ============================================================================
// Wave X36-B: Compact LPT Plan Consumers for R=16 SubR=2 Backend (n in [9..16], rr <= 128)
//   - Duplicate slots exit via `if (cnt <= 0) return;` BEFORE any SMEM write or __syncthreads().
//   - Active slots skip d_ids -> sm.ids copy + O(rr) scan + initial barrier; strict 0-ULP vs legacy R16.
// ============================================================================
template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const ImmaCompactDedupPlan128* __restrict__ plan,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        if (cnt <= 0) return;
        u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(r0));
        u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(r0));
        if (cnt >= 2) {
            u4_r16_pack_put(dst_lo, dst_hi, 1, uint32_t(r0 + 1));
            u4_r16_pack_put(tok_lo, tok_hi, 1, uint32_t(r0 + 1));
        }
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_lo = plan->dst_lo[a];
        dst_hi = plan->dst_hi[a];
        tok_lo = plan->tok_lo[a];
        tok_hi = plan->tok_hi[a];
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float* out_base;
        const uint32_t* x_u32;
        const float* x_scales;
        const uint32_t* x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
    } s_sel;
    static_assert(sizeof(sm) + sizeof(s_sel) <= 2240u,
                  "GU R16 Plan SMEM must stay <= 2240 B (<3072 B 4-Cluster cliff)");

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* const wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    const uint4* const wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    const int ko_base = kt_beg * 32 + k4_0;

    if (tid == 0) {
        s_sel.wg_sc = reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.out_base = is_sh ? sh_h_buf : h_buf;
        s_sel.x_u32 = x_u32;
        s_sel.x_scales = x_scales;
        s_sel.x_sums = x_sums;
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        if constexpr (PREFETCH_W && SPLIT_PROJ) {
            asm volatile("" ::: "memory");
        }
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&]() -> uint32_t {
            HERD_MOE_R16_SEL_REF(s_sel);
            return u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_sel);
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[tid];
                if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        const uint4* wg_it = wgp;
        const uint4* wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                if constexpr (PREFETCH_W && SPLIT_PROJ) {
                    uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                    if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }
                    else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }
                    dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                    g = g_next;
                } else {
                    dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                    if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                    else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                    if constexpr (!SPLIT_PROJ) {
                        asm volatile("" ::: "memory");
                        dp_u4_r2(u, sm.sx + ko, au.v0, au.v1, has1);
                        if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                        else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                    }
                }
            }
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t* x_cur = sel.x_u32;
                    const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                    sm.sx[tid] = x0[256 + tid];
                    if (has1) {
                        const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                        sm.sx[256 + tid] = x1[256 + tid];
                    }
                } else {
                    sm.sx[tid] = q0_hi;
                    if (has1) sm.sx[256 + tid] = q1_hi;
                }
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                    ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                                const ImmaCompactDedupPlan128* __restrict__ plan,
                                                                const float* __restrict__ h_buf,
                                                                float* __restrict__ d_buf,
                                                                size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                                int n_embd, int n, int rr,
                                                                const uint8_t* __restrict__ sh_down_base,
                                                                size_t sh_d_sc_off, size_t sh_d_su_off,
                                                                const float* __restrict__ sh_h_buf,
                                                                float* __restrict__ sh_out, float sh_d_scale,
                                                                const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                                const float* __restrict__ h_sc_preq = nullptr,
                                                                const uint32_t* __restrict__ h_su_preq = nullptr) {
    constexpr int kSubR = 2;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        if (cnt <= 0) return;
        u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(r0));
        if (cnt >= 2) u4_r16_pack_put(dst_lo, dst_hi, 1, uint32_t(r0 + 1));
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_lo = plan->dst_lo[a];
        dst_hi = plan->dst_hi[a];
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __shared__ uint32_t sh[kSubR * 128];
    alignas(8) __shared__ struct {
        const float* h_base;
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        const uint32_t* h_u32_preq;
        const float* h_sc_preq;
        const uint32_t* h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
    } s_sel;
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh) + sizeof(s_sel) + 80u + sizeof(U4Red128Smem) <= 1800u,
                  "DOWN R16 Plan SMEM must stay <= 1800 B");

    const int b64_0 = bx * 2;
    const uint4* const wp0 = SERIAL_TILE ? nullptr
                                         : (reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    const uint4* const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    if (tid == 0) {
        s_sel.h_base = is_sh ? sh_h_buf : h_buf;
        s_sel.wd_sc = reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = is_sh ? sh_out : d_buf;
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = h_u32_preq;
        s_sel.h_sc_preq = h_sc_preq;
        s_sel.h_su_preq = h_su_preq;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint32_t d_sub;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                d_sub = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
            }
            if constexpr (PREQUANT_H) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int base_off = sel.base_off;
                const uint32_t* hu_p = sel.h_u32_preq;
                const float* hs_p = sel.h_sc_preq;
                const uint32_t* hsu_p = sel.h_su_preq;
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if (tid == 0) {
                    s_hsc[0] = hs_p[idx0];
                    s_hsu[0] = hsu_p[idx0];
                    if (has1) {
                        s_hsc[1] = hs_p[idx1];
                        s_hsu[1] = hsu_p[idx1];
                    }
                }
            } else {
                HERD_MOE_R16_SEL_REF(s_sel);
                const float* h_base = sel.h_base;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t_smem128(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                    return PairAcc{};
                }
            }();
            const uint4* wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp_cur = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            const uint4* wp = wp_cur + size_t(tile) * 4u * 256u;
            const uint4* wp1_it = wp1;
            const int k4_l = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + k4_l;
                const uint4 w0_next = (kt + 1 < 4) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    const uint4 w1_next = (kt + 1 < 4) ? wp1_it[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1);
                    w1 = w1_next;
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    __syncthreads();
                    sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
            }

            if (k4_l == 0) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                float* out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                const float* wd_sc = sel.wd_sc;
                const uint32_t* wd_sum = sel.wd_sum;
                const int ep_n_embd = sel.n_embd;
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + (512u << 10));
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}


#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// ============================================================================
// Wave R16-B: HIP-Only R=16 PerGroup32 H Fused MoE Dedup Kernels (SUB_R in {2, 4}, sh_n_ff in {256, 512})
//   - GU R16 Per32 fuses Wave32 2-barrier per-32-dim quant directly into h_u32/h_sc/h_bi (0 extra LDS).
//   - Down R16 Per32 consumes per-32 quantized H with branchless Tag1/Tag2/Tag4 dp_u4_per32_exact<M>,
//     eliminating all 41x imma_u4_quant_h512_batch_kernel launches and 11.5 MiB/step h_buf FP32 traffic.
//   - Preserves Wave R15-B 0-LDS/0-barrier scalar eid<0 early-exit and HERD_GLOBAL_PTR 0-flat access.
// ============================================================================
template <bool HAS_SHARED, bool SPLIT_PROJ = false, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    uint32_t* __restrict__ h_u32_out,
    float* __restrict__ h_sc_out,
    int32_t* __restrict__ h_bi_out,
    size_t gate_off, size_t up_off,
    size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float sh_clamp, float sh_g_scale, float sh_u_scale,
    int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kSxWords = SUB_R * 256;
    constexpr int kMaxSlots = 128;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) >> ((sh_n_ff == 256) ? (kSubR == 4 ? 3 : 2) : (kSubR == 4 ? 2 : 1))) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = is_sh ? (sh_n_ff == 256 ? (b32 & 7) : b32) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        int32_t ids[kMaxSlots];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
            float hf[kSubR][32];
        } ep;
    } sm;
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wg_sc;
        HERD_GLOBAL_PTR(const uint32_t) wg_sum;
        HERD_GLOBAL_PTR(const float) wu_sc;
        HERD_GLOBAL_PTR(const uint32_t) wu_sum;
        HERD_GLOBAL_PTR(uint32_t) h_u32_out;
        HERD_GLOBAL_PTR(float) h_sc_out;
        HERD_GLOBAL_PTR(int32_t) h_bi_out;
        HERD_GLOBAL_PTR(const uint32_t) x_u32;
        HERD_GLOBAL_PTR(const float) x_scales;
        HERD_GLOBAL_PTR(const uint32_t) x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
        int base_off;
        int b32_eff;
    } s_sel;
    static_assert(sizeof(sm) + sizeof(s_sel) <= ((SUB_R == 2) ? 2304u : 4544u),
                  "GU R16 Per32 SMEM must stay <= 2304 B (SUB_R=2) / <= 4544 B (SUB_R=4)");

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier.
    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;

    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) {
            u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
            u4_r16_pack_put(tok_lo, tok_hi, i, uint32_t(r0 + i));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sm.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sm.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sm.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        u4_r16_pack_put(tok_lo, tok_hi, cnt, uint32_t(tn));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;

    __syncthreads();
    if (tid == 0) {
        s_sel.wg_sc = HERD_AS_GLOBAL(const float, g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = HERD_AS_GLOBAL(const uint32_t, g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = HERD_AS_GLOBAL(const float, u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = HERD_AS_GLOBAL(const uint32_t, u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.h_u32_out = HERD_AS_GLOBAL(uint32_t, h_u32_out);
        s_sel.h_sc_out = HERD_AS_GLOBAL(float, h_sc_out);
        s_sel.h_bi_out = HERD_AS_GLOBAL(int32_t, h_bi_out);
        s_sel.x_u32 = HERD_AS_GLOBAL(const uint32_t, x_u32);
        s_sel.x_scales = HERD_AS_GLOBAL(const float, x_scales);
        s_sel.x_sums = HERD_AS_GLOBAL(const uint32_t, x_sums);
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
        s_sel.base_off = is_sh ? rr : 0;
        s_sel.b32_eff = b32_eff;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        const bool has2 = (SUB_R == 4) && (m_sub >= 3);
        const bool has3 = (SUB_R == 4) && (m_sub >= 4);
        auto load_sx_half = [&](int x_off) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t t_sub = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
            HERD_GLOBAL_PTR(const uint32_t) x_cur = sel.x_u32;
            HERD_GLOBAL_PTR(const uint32_t) x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[x_off + tid];
            if (has1) {
                HERD_GLOBAL_PTR(const uint32_t) x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[x_off + tid];
            }
            if constexpr (SUB_R == 4) {
                if (has2) {
                    const uint32_t t_sub2 = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2);
                    HERD_GLOBAL_PTR(const uint32_t) x2 = x_cur + size_t(t_sub2 & 0xFFu) * 512u;
                    sm.sx[512 + tid] = x2[x_off + tid];
                    if (has3) {
                        HERD_GLOBAL_PTR(const uint32_t) x3 = x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u;
                        sm.sx[768 + tid] = x3[x_off + tid];
                    }
                }
            }
        };
        load_sx_half(0);
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct QuadAcc { unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; };
                return QuadAcc{};
            }
        }();
        HERD_GLOBAL_PTR(const uint4) wg_it;
        HERD_GLOBAL_PTR(const uint4) wu_it = nullptr;
        const int half_k = tid >> 7;
        const int kt_beg = SPLIT_PROJ ? 0 : (half_k * 4);
        const int ko_base = kt_beg * 32 + (tid & 3);
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            const int bx_it = sel.b32_eff;
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it) + size_t(kt_beg) * 256u;
            wg_it = HERD_AS_GLOBAL(const uint4, (SPLIT_PROJ && half_k == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
            if constexpr (!SPLIT_PROJ) {
                wu_it = HERD_AS_GLOBAL(const uint4, sel.u_ptr0) + wb_it;
            }
        }
        uint4 g = wg_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            auto run_k = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                auto dp_u4 = [&](const uint4& w, const uint32_t* xp,
                                 unsigned int& a0, unsigned int& a1,
                                 unsigned int& a2, unsigned int& a3) {
                    if constexpr (M == 1) dp_u4_exact<1, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                    else if constexpr (M == 2) dp_u4_exact<2, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                    else dp_u4_exact<4, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                };
#pragma unroll 1
                for (int k = 0; k < kTiles; ++k) {
                    const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                    const bool has_next_w = (k + 1 < kTiles) || (pass == 0);
                    const size_t w_step = (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                    if constexpr (SPLIT_PROJ) {
                        uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                        if (has_next_w) {
                            wg_it += w_step;
                            g_next = wg_it[0];
                        }
                        dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                        g = g_next;
                    } else {
                        // 1-deep G/U interleave: overlaps global_load_dwordx4 while keeping only 2 uint4s live.
                        const uint4 u = wu_it[0];
                        dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                        if (has_next_w) {
                            wg_it += w_step;
                            g = wg_it[0];
                            wu_it += w_step;
                        }
                        dp_u4(u, sm.sx + ko, au.v0, au.v1, au.v2, au.v3);
                    }
                }
            };
            if constexpr (SUB_R == 4) {
                if (has2) run_k(Tag4{});
                else if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            } else {
                if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            }
            if (pass == 0) {
                __syncthreads();
                load_sx_half(256);
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            if constexpr (SUB_R == 4) {
                if (has2) u4_reduce4_u32_pair_smem(ag2, ag3, sm.sx);
            }
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
            if constexpr (SUB_R == 4) {
                if (has2) u4_reduce4_u32_pair_smem(ag2, au.v2, sm.sx);
                if (has3) u4_reduce4_u32_pair_smem(ag3, au.v3, sm.sx);
            }
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.ep.sp_g[col] = ag0;
                    sm.ep.sp_u[col] = au.v0;
                } else {
                    sm.ep.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.ep.sp_g[32 + col] = ag1;
                        sm.ep.sp_u[32 + col] = au.v1;
                    } else {
                        sm.ep.sp_u[32 + col] = ag1;
                    }
                }
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.ep.sp_g[64 + col] = ag2;
                            sm.ep.sp_u[64 + col] = au.v2;
                        } else {
                            sm.ep.sp_u[64 + col] = ag2;
                        }
                    }
                    if (has3) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.ep.sp_g[96 + col] = ag3;
                            sm.ep.sp_u[96 + col] = au.v3;
                        } else {
                            sm.ep.sp_u[96 + col] = ag3;
                        }
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                uint32_t wgs7, wus7, ep_t;
                uint32_t ep_t2 = 0u;
                float wgs_c, wus_c, cl;
                int row;
                HERD_GLOBAL_PTR(const uint32_t) x_sums_ep;
                HERD_GLOBAL_PTR(const float) x_scales_ep;
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    row = sel.b32_eff * 32 + col;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
                    if constexpr (SUB_R == 4) {
                        if (has2) ep_t2 = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2);
                    }
                    cl = sel.cl;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                }

                auto eval_swiglu = [&](int tk, unsigned int dg, unsigned int du) -> float {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                // Disjoint sm.ep.hf write: 0 WAR vs sm.ep.sp_g/sp_u, saves 1 barrier & v0..v3 VGPRs.
                if constexpr (SPLIT_PROJ) {
                    sm.ep.hf[0][col] = eval_swiglu(int(ep_t & 0xFFu), ag0, sm.ep.sp_u[col]);
                    if (has1) sm.ep.hf[1][col] = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1, sm.ep.sp_u[32 + col]);
                    if constexpr (SUB_R == 4) {
                        if (has2) sm.ep.hf[2][col] = eval_swiglu(int(ep_t2 & 0xFFu), ag2, sm.ep.sp_u[64 + col]);
                        if (has3) sm.ep.hf[3][col] = eval_swiglu(int((ep_t2 >> 8) & 0xFFu), ag3, sm.ep.sp_u[96 + col]);
                    }
                } else {
                    sm.ep.hf[0][col] = eval_swiglu(int(ep_t & 0xFFu),
                                                   ag0 + sm.ep.sp_g[col], au.v0 + sm.ep.sp_u[col]);
                    if (has1) {
                        sm.ep.hf[1][col] = eval_swiglu(int((ep_t >> 8) & 0xFFu),
                                                       ag1 + sm.ep.sp_g[32 + col], au.v1 + sm.ep.sp_u[32 + col]);
                    }
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            sm.ep.hf[2][col] = eval_swiglu(int(ep_t2 & 0xFFu),
                                                           ag2 + sm.ep.sp_g[64 + col], au.v2 + sm.ep.sp_u[64 + col]);
                        }
                        if (has3) {
                            sm.ep.hf[3][col] = eval_swiglu(int((ep_t2 >> 8) & 0xFFu),
                                                           ag3 + sm.ep.sp_g[96 + col], au.v3 + sm.ep.sp_u[96 + col]);
                        }
                    }
                }
            }
            __syncthreads();

            if (tid < m_sub * 32) {
                const int mi = tid >> 5;
                const int lane = tid & 31;
                const float v = sm.ep.hf[mi][lane];
                float am = fabsf(v);
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

                uint32_t q = 128u;
                if (am > 0.0f) {
                    const int qi = max(-127, min(127, __float2int_rn(v * (127.0f / am))));
                    q = uint32_t(qi + 128);
                }
                const uint32_t b0 = q;
                const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
                const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
                const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b1, 2);

                uint32_t hsu_g = q;
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 1);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 2);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 4);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 8);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 16);

                HERD_MOE_R16_SEL_REF(s_sel);
                const int idx_abs = off + mi;
                const uint32_t pair16 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, idx_abs & ~1);
                const int dst_idx = int((pair16 >> ((idx_abs & 1) * 8)) & 0xFFu);
                const int slot = sel.base_off + dst_idx;
                const int g_idx = sel.b32_eff;
                if ((lane & 3) == 0) {
                    const uint32_t qword = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    sel.h_u32_out[size_t(slot) * 128u + size_t(g_idx) * 8u + size_t(lane >> 2)] = qword;
                }
                if (lane == 0) {
                    sel.h_sc_out[size_t(slot) * 16u + size_t(g_idx)] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    sel.h_bi_out[size_t(slot) * 16u + size_t(g_idx)] = int32_t(32768u - (hsu_g << 3));
                }
            }
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading sm.ep before next chunk writes sm.sx!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

// Wave R16-B: Compile-time branchless PerGroup32 U4 dot-product helper for R16 Down (0 memory clobbers).
// Branchless bi_mask avoids s_and_saveexec CFG splits; DUAL_TILE fuses w0/w1 per group (halving LDS reads)
// and __builtin_amdgcn_sched_barrier(0) recycles ds_read VGPRs immediately to hold <= 64 VGPR.
template <int M, int SUB_R, bool DUAL_TILE = false>
__device__ __forceinline__ void dp_u4_per32_exact(const uint4& w0, const uint4& w1,
                                                  const uint32_t* xp,
                                                  const float (&s_hsc)[SUB_R][16],
                                                  const int32_t (&s_hbi)[SUB_R][16],
                                                  int g_base, int lane_k4,
                                                  float& f0, float& f1, float& f2, float& f3,
                                                  float& g0, float& g1, float& g2, float& g3) {
    static_assert(M == 1 || M == 2 || M == 4);
    const uint32_t bi_mask = (lane_k4 == 0) ? 0xFFFFFFFFu : 0u;
    auto sched_fence = [&]() {
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    };
    auto step_w = [&](uint32_t ww0, uint32_t ww1, int off, int g) {
        const uint32_t lo0 = ww0 & 0x0F0F0F0Fu;
        const uint32_t hi0 = (ww0 >> 4) & 0x0F0F0F0Fu;
        uint32_t wsu_g0 = __dp4a(lo0, 0x01010101u, 0u);
        wsu_g0 = __dp4a(hi0, 0x01010101u, wsu_g0);
        const uint32_t wsu7_0 = wsu_g0 << 7;
        uint32_t lo1 = 0u, hi1 = 0u, wsu7_1 = 0u;
        if constexpr (DUAL_TILE) {
            lo1 = ww1 & 0x0F0F0F0Fu;
            hi1 = (ww1 >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g1 = __dp4a(lo1, 0x01010101u, 0u);
            wsu_g1 = __dp4a(hi1, 0x01010101u, wsu_g1);
            wsu7_1 = wsu_g1 << 7;
        }
        auto acc_row = [&](int row_idx, int row_off, float& dst0, float& dst1) {
            const uint32_t xlo = xp[row_off + off];
            const uint32_t xhi = xp[row_off + off + 4];
            const uint32_t bi = uint32_t(s_hbi[row_idx][g]) & bi_mask;
            const float hsc = s_hsc[row_idx][g];
            uint32_t d0 = __dp4a(lo0, xlo, 0u);
            d0 = __dp4a(hi0, xhi, d0);
            const int32_t c0 = int32_t((d0 - wsu7_0) + bi);
            dst0 = fmaf(float(c0), hsc, dst0);
            if constexpr (DUAL_TILE) {
                uint32_t d1 = __dp4a(lo1, xlo, 0u);
                d1 = __dp4a(hi1, xhi, d1);
                const int32_t c1 = int32_t((d1 - wsu7_1) + bi);
                dst1 = fmaf(float(c1), hsc, dst1);
            }
        };
        acc_row(0, 0, f0, g0);
        if constexpr (M >= 2) {
            acc_row(1, 128, f1, g1);
        }
        if constexpr (M >= 4) {
            sched_fence();
            acc_row(2, 256, f2, g2);
            acc_row(3, 384, f3, g3);
        }
        sched_fence();
    };
    if constexpr (DUAL_TILE) {
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const uint32_t ww0 = (s == 0) ? w0.x : ((s == 1) ? w0.y : ((s == 2) ? w0.z : w0.w));
            const uint32_t ww1 = (s == 0) ? w1.x : ((s == 1) ? w1.y : ((s == 2) ? w1.z : w1.w));
            step_w(ww0, ww1, s * 8, g_base + s);
        }
    } else {
        step_w(w0.x, 0u, 0, g_base + 0);
        step_w(w0.y, 0u, 8, g_base + 1);
        step_w(w0.z, 0u, 16, g_base + 2);
        step_w(w0.w, 0u, 24, g_base + 3);
    }
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ h_u32_in,
    const float* __restrict__ h_sc_in,
    const int32_t* __restrict__ h_bi_in,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base,
    size_t sh_d_sc_off,
    float* __restrict__ sh_out, float sh_d_scale,
    int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + kSubR - 1) / kSubR) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int k128_init = is_sh ? (sh_n_ff >> 7) : 4;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 128];
        int32_t ids[kMaxSlots];
    } sh_u;
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wd_sc;
        HERD_GLOBAL_PTR(float) out_base;
        const uint8_t* d_ptr0;
        HERD_GLOBAL_PTR(const uint32_t) h_u32_in;
        HERD_GLOBAL_PTR(const float) h_sc_in;
        HERD_GLOBAL_PTR(const int32_t) h_bi_in;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
        int k128;
    } s_sel;
    static_assert(sizeof(sh_u) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_sel) <= ((SUB_R == 2) ? 1408u : 2688u),
                  "DOWN R16 Per32 SMEM must stay <= 1408 B (SUB_R=2) / <= 2688 B (SUB_R=4)");

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier.
    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    if (is_sh) {
        const int r0 = by * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __syncthreads();
    if (tid == 0) {
        s_sel.wd_sc = HERD_AS_GLOBAL(const float, d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_out : d_buf);
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_in = HERD_AS_GLOBAL(const uint32_t, h_u32_in);
        s_sel.h_sc_in = HERD_AS_GLOBAL(const float, h_sc_in);
        s_sel.h_bi_in = HERD_AS_GLOBAL(const int32_t, h_bi_in);
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
        s_sel.k128 = k128_init;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };

    auto reduce4_f = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        int k128_cur = k128_init;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
            k128_cur = sel.k128;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        const bool has2 = (SUB_R == 4) && (m_sub >= 3);
        const bool has3 = (SUB_R == 4) && (m_sub >= 4);
        {
            uint32_t d_sub = 0u, d_sub2 = 0u;
            HERD_MOE_R16_SEL_REF(s_sel);
            d_sub = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
            if constexpr (SUB_R == 4) {
                if (has2) d_sub2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
            }
            const int base_off = sel.base_off;
            HERD_GLOBAL_PTR(const uint32_t) hu_p = sel.h_u32_in;
            HERD_GLOBAL_PTR(const float) hs_p = sel.h_sc_in;
            HERD_GLOBAL_PTR(const int32_t) hb_p = sel.h_bi_in;
            const int w_words = k128_cur * 32;
            const int n_groups = k128_cur * 4;
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < w_words) {
                sh_u.sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1 && tid >= 128 && tid < 128 + w_words) {
                sh_u.sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < n_groups) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid >= 16 && tid < 16 + n_groups) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
            if constexpr (SUB_R == 4) {
                if (has2) {
                    const int idx2 = base_off + int(d_sub2 & 0xFFu);
                    const int idx3 = base_off + int((d_sub2 >> 8) & 0xFFu);
                    if (tid < w_words) {
                        sh_u.sh[256 + tid] = hu_p[size_t(idx2) * 128u + size_t(tid)];
                    } else if (has3 && tid >= 128 && tid < 128 + w_words) {
                        sh_u.sh[256 + tid] = hu_p[size_t(idx3) * 128u + size_t(tid - 128)];
                    }
                    if (tid < n_groups) {
                        s_hsc[2][tid] = hs_p[size_t(idx2) * 16u + size_t(tid)];
                        s_hbi[2][tid] = hb_p[size_t(idx2) * 16u + size_t(tid)];
                    } else if (tid >= 16 && tid < 16 + n_groups) {
                        const int g = tid - 16;
                        s_hsc[3][g] = has3 ? hs_p[size_t(idx3) * 16u + size_t(g)] : 0.0f;
                        s_hbi[3][g] = has3 ? hb_p[size_t(idx3) * 16u + size_t(g)] : 0;
                    }
                    if (!has3 && tid >= 128 && tid < 128 + w_words) {
                        sh_u.sh[256 + tid] = 0x80808080u;
                    }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
            float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
            HERD_GLOBAL_PTR(const uint4) wp_base;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp_base = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                          size_t(int(blockIdx.x) * 2) * size_t(k128_cur) * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_base + size_t(tile) * size_t(k128_cur) * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = SERIAL_TILE ? nullptr : (wp_base + size_t(k128_cur) * 256u);
            const int lane_k4 = tid & 3;
            uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (SERIAL_TILE) w0 = wp[0];
            auto run_k = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                const uint4 zero_w = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
                for (int kt = 0; kt < k128_cur; ++kt) {
                    const int ko = kt * 32 + lane_k4;
                    const int g_base = kt * 4;
                    if constexpr (SERIAL_TILE) {
                        const int kt_next = (kt + 1 < k128_cur) ? (kt + 1) : kt;
                        const uint4 w0_next = wp[size_t(kt_next) * 256u];
                        dp_u4_per32_exact<M, SUB_R, false>(
                            w0, zero_w, sh_u.sh + ko, s_hsc, s_hbi, g_base, lane_k4,
                            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
                        w0 = w0_next;
                    } else {
                        const uint4 w0_c = wp[size_t(kt) * 256u];
                        const uint4 w1_c = wp1_it[size_t(kt) * 256u];
                        dp_u4_per32_exact<M, SUB_R, true>(
                            w0_c, w1_c, sh_u.sh + ko, s_hsc, s_hbi, g_base, lane_k4,
                            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
                    }
                }
            };
            if constexpr (SUB_R == 4) {
                if (has2) run_k(Tag4{});
                else if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            } else {
                if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            }

            f0_0 = reduce4_f(f0_0);
            if (has1) f0_1 = reduce4_f(f0_1);
            if constexpr (SUB_R == 4) {
                if (has2) f0_2 = reduce4_f(f0_2);
                if (has3) f0_3 = reduce4_f(f0_3);
            }
            if constexpr (!SERIAL_TILE) {
                f1_0 = reduce4_f(f1_0);
                if (has1) f1_1 = reduce4_f(f1_1);
                if constexpr (SUB_R == 4) {
                    if (has2) f1_2 = reduce4_f(f1_2);
                    if (has3) f1_3 = reduce4_f(f1_3);
                }
            }

            if (lane_k4 == 0) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                uint32_t ep_d2 = 0u;
                if constexpr (SUB_R == 4) {
                    if (has2) ep_d2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                }
                HERD_GLOBAL_PTR(float) out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                HERD_GLOBAL_PTR(const float) wd_sc = sel.wd_sc;
                const int ep_n_embd = sel.n_embd;
                const int b64_ep = int(blockIdx.x) * 2;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, float acc0, float acc1) {
                    HERD_GLOBAL_PTR(float) out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = acc0 * wds_c0;
                    if constexpr (!SERIAL_TILE) {
                        out_r[r1] = acc1 * wds_c1;
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), f0_0, 0.0f);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), f0_1, 0.0f);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), f0_2, 0.0f);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), f0_3, 0.0f);
                    }
                } else {
                    emit_pair(int(ep_d & 0xFFu), f0_0, f1_0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), f0_1, f1_1);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), f0_2, f1_2);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), f0_3, f1_3);
                    }
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: K-loop finishes reading sh/s_hsc/s_hbi before next chunk!
        if (off + kSubR < cnt) __syncthreads();
    }
}
#endif // defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

// ============================================================================
// Wave X12-B2: Compact LPT Plan Consumers for SubR=2 Backend (R in {4, 8})
//   - Empty duplicate slots exit via `if (cnt <= 0) return;` BEFORE any SMEM write or __syncthreads().
//   - Active slots skip d_ids -> s_ti copy + O(rr) scan + 2 initial barriers; 0-ULP vs legacy subr2.
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const ImmaCompactDedupPlan* __restrict__ plan,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int n, int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = plan->dst_pack[a];
        tok_pack = plan->tok_pack[a];
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            float* out_base;
            const uint32_t* x_u32;
            const float* x_scales;
            const uint32_t* x_sums;
            const uint8_t* g_ptr0;
            const uint8_t* u_ptr0;
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            int cnt;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 32u, "GU plan selected scratch must stay 128 B");
    auto& s_ti = s_ti_u.ids;

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp =
        HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup =
        SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                is_sh ? sh_h_buf : h_buf,
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                cnt,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[tid];
                if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                if constexpr (!SPLIT_PROJ) {
                    asm volatile("" ::: "memory");
                    dp_u4_r2(u, sm.sx + ko, au.v0, au.v1, has1);
                    if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                    else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                }
            }
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    const uint32_t* x_cur = sel.x_u32;
                    const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                    sm.sx[tid] = x0[256 + tid];
                    if (has1) {
                        const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                        sm.sx[256 + tid] = x1[256 + tid];
                    }
                } else {
                    sm.sx[tid] = q0_hi;
                    if (has1) sm.sx[256 + tid] = q1_hi;
                }
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = uint32_t((sel.dst_pack >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
#if defined(__MUSA_ARCH__)
                    HERD_KEEP_REG_2(ep_eid, ep_a);
#endif
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    out_base = ep_is_sh ? sh_h_buf : h_buf;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                               const ImmaCompactDedupPlan* __restrict__ plan,
                                                               const float* __restrict__ h_buf,
                                                               float* __restrict__ d_buf,
                                                               size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                               int n_embd, int n, int rr,
                                                               const uint8_t* __restrict__ sh_down_base,
                                                               size_t sh_d_sc_off, size_t sh_d_su_off,
                                                               const float* __restrict__ sh_h_buf,
                                                               float* __restrict__ sh_out, float sh_d_scale,
                                                               const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                               const float* __restrict__ h_sc_preq = nullptr,
                                                               const uint32_t* __restrict__ h_su_preq = nullptr) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = plan->dst_pack[a];
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            const float* h_base;
            const float* wd_sc;
            const uint32_t* wd_sum;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_preq;
            const float* h_sc_preq;
            const uint32_t* h_su_preq;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 32u, "DOWN plan selected scratch must stay 128 B");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;

    const int b64_0 = bx * 2;
    HERD_GLOBAL_PTR(const uint4) const wp0 = SERIAL_TILE
        ? nullptr
        : (HERD_AS_GLOBAL(const uint4, d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    HERD_GLOBAL_PTR(const uint4) const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                is_sh ? sh_h_buf : h_buf,
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_preq,
                h_sc_preq,
                h_su_preq,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint64_t dp_cur;
            const float* h_base;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                dp_cur = sel.dst_pack;
                h_base = sel.h_base;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                h_base = q_is_sh ? sh_h_buf : h_buf;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            if constexpr (PREQUANT_H) {
                int base_off;
                const uint32_t* hu_p;
                const float* hs_p;
                const uint32_t* hsu_p;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    base_off = sel.base_off;
                    hu_p = sel.h_u32_preq;
                    hs_p = sel.h_sc_preq;
                    hsu_p = sel.h_su_preq;
                } else {
                    base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                    hu_p = h_u32_preq;
                    hs_p = h_sc_preq;
                    hsu_p = h_su_preq;
                }
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if (tid == 0) {
                    s_hsc[0] = hs_p[idx0];
                    s_hsu[0] = hsu_p[idx0];
                    if (has1) {
                        s_hsc[1] = hs_p[idx1];
                        s_hsu[1] = hsu_p[idx1];
                    }
                }
            } else {
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t_smem128(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                    return PairAcc{};
                }
            }();
            HERD_GLOBAL_PTR(const uint4) wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_cur + size_t(tile) * 4u * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = wp1;
            const int k4 = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + k4;
                uint4 w0_next = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 1 < 4) w0_next = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    uint4 w1_next = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 1 < 4) w1_next = wp1_it[size_t(kt + 1) * 256u];
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1);
                    w1 = w1_next;
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    __syncthreads();
                    sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
            }

            if (k4 == 0) {
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                const uint32_t* wd_sum;
                int ep_n_embd = n_embd;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    wd_sum = sel.wd_sum;
                    ep_n_embd = sel.n_embd;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
#if defined(__MUSA_ARCH__)
                    HERD_KEEP_REG_2(ep_eid, ep_a);
#endif
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                    wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                }
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + (512u << 10));
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
                HERD_KEEP_REG_1(tile);
#endif
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave X10-B1: PerGroup32 MoE GU -> DOWN Fusion (R in {2, 4, 8}, 0 weight repack, 0 extra VRAM)
//   - GU emits 1 self-contained 32-elem group per CTA (b32 in [0..15]) directly into 64 KiB h_preq scratch:
//       h_u32[slot*128 + b32*8 + 0..7], h_sc[slot*16 + b32], h_bi[slot*16 + b32] = int32_t(32768 - (hsu_g << 3))
//     (+0 B SMEM via retired sm.p32 union, 0-shfl, 0-atomic, 0-LMEM, <=48 VGPR).
//   - DOWN aligns each step_w(w0.{x,y,z,w}) across k4 in [0..3] with exact 32-elem group g = kt*4 + {0..3},
//     computing on-the-fly wsu_g = __dp4a(lo/hi, 0x01010101u) without reading wd_sum, eliminating 40x/beat quant_h512_batch!
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    uint32_t* __restrict__ h_u32_out,
                                                    float* __restrict__ h_sc_out,
                                                    int32_t* __restrict__ h_bi_out,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            float hf[kSubR][32];
            float hm[kSubR][8];
            uint32_t hsu[kSubR][8];
        } p32;
    } sm;
    static_assert(sizeof(sm) == kSxWords * sizeof(uint32_t), "GU per32 sm union must stay 2048 B");

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            const uint32_t* x_u32;
            const float* x_scales;
            const uint32_t* x_sums;
            const uint8_t* g_ptr0;
            const uint8_t* u_ptr0;
            uint32_t* h_u32_out;
            float* h_sc_out;
            int32_t* h_bi_out;
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            uint32_t cnt_base;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "GU per32 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* const wgp = SPLIT_PROJ ? nullptr : (reinterpret_cast<const uint4*>(g_ptr0) + w_base);
    const uint4* const wup = SPLIT_PROJ ? nullptr : (reinterpret_cast<const uint4*>(u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    __syncthreads();
    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                h_u32_out,
                h_sc_out,
                h_bi_out,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                uint32_t(cnt) | (uint32_t(is_sh ? rr : 0) << 16),
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        asm volatile("" ::: "memory");
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = int(sel.cnt_base & 0xFFFFu);
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[tid];
                if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        const uint4* wg_it = wgp;
        const uint4* wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                if constexpr (!SPLIT_PROJ) {
                    asm volatile("" ::: "memory");
                    dp_u4_r2(u, sm.sx + ko, au.v0, au.v1, has1);
                    if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                    else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                }
            }
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    const uint32_t* x_cur = sel.x_u32;
                    const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                    sm.sx[tid] = x0[256 + tid];
                    if (has1) {
                        const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                        sm.sx[256 + tid] = x1[256 + tid];
                    }
                } else {
                    sm.sx[tid] = q0_hi;
                    if (has1) sm.sx[256 + tid] = q1_hi;
                }
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            float v0 = 0.0f;
            float v1 = 0.0f;
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_t;
                float wgs_c, wus_c, cl;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    const int ep_eid = s_ti[0];
                    const int ep_a = int(blockIdx.y);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto eval_swiglu = [&](int tk, unsigned int dg, unsigned int du) -> float {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    v0 = eval_swiglu(int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) v1 = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                } else {
                    v0 = eval_swiglu(int(ep_t & 0xFFu), ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) v1 = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                }
            }

            // Retire sm.sp reads before writing sm.p32 (same union, +0 B SMEM, 0 WAR!).
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                sm.p32.hf[0][col] = v0;
                if (has1) sm.p32.hf[1][col] = v1;
            }
            __syncthreads();

            const int n_q = has1 ? 16 : 8;
            if (tid < n_q) {
                const int mi = tid >> 3;
                const int w8 = tid & 7;
                const float* pf = &sm.p32.hf[mi][w8 * 4];
                sm.p32.hm[mi][w8] = fmaxf(fmaxf(fabsf(pf[0]), fabsf(pf[1])),
                                          fmaxf(fabsf(pf[2]), fabsf(pf[3])));
            }
            __syncthreads();

            if (tid < n_q) {
                const int mi = tid >> 3;
                const int w8 = tid & 7;
                const float* hm = sm.p32.hm[mi];
                const float amax = fmaxf(fmaxf(fmaxf(hm[0], hm[1]), fmaxf(hm[2], hm[3])),
                                         fmaxf(fmaxf(hm[4], hm[5]), fmaxf(hm[6], hm[7])));
                uint32_t qword = 0x80808080u;
                uint32_t lsum = 512u;
                if (amax > 0.0f) {
                    const float* pf = &sm.p32.hf[mi][w8 * 4];
                    lsum = 0u;
                    qword = u4_pack4_u8(float4{pf[0], pf[1], pf[2], pf[3]}, 127.0f / amax, lsum);
                }
                uint64_t dp_w;
                int base_w;
                uint32_t* hu_out = h_u32_out;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    dp_w = sel.dst_pack;
                    base_w = int(sel.cnt_base >> 16);
                    hu_out = sel.h_u32_out;
                } else {
                    dp_w = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    base_w = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                }
                const int slot = base_w + int((dp_w >> ((off + mi) * 8)) & 0xFFu);
                hu_out[size_t(slot) * 128u + size_t(int(blockIdx.x)) * 8u + size_t(w8)] = qword;
                sm.p32.hsu[mi][w8] = lsum;
            }
            __syncthreads();

            if (tid < (has1 ? 2 : 1)) {
                const int mi = tid;
                const float* hm = sm.p32.hm[mi];
                const float amax = fmaxf(fmaxf(fmaxf(hm[0], hm[1]), fmaxf(hm[2], hm[3])),
                                         fmaxf(fmaxf(hm[4], hm[5]), fmaxf(hm[6], hm[7])));
                const uint32_t* hs = sm.p32.hsu[mi];
                const uint32_t hsu_g = ((hs[0] + hs[1]) + (hs[2] + hs[3])) +
                                       ((hs[4] + hs[5]) + (hs[6] + hs[7]));
                uint64_t dp_w;
                int base_w;
                float* hsc_out = h_sc_out;
                int32_t* hbi_out = h_bi_out;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    dp_w = sel.dst_pack;
                    base_w = int(sel.cnt_base >> 16);
                    hsc_out = sel.h_sc_out;
                    hbi_out = sel.h_bi_out;
                } else {
                    dp_w = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    base_w = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                }
                const int slot = base_w + int((dp_w >> ((off + mi) * 8)) & 0xFFu);
                hsc_out[size_t(slot) * 16u + size_t(int(blockIdx.x))] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                hbi_out[size_t(slot) * 16u + size_t(int(blockIdx.x))] = int32_t(32768u - (hsu_g << 3));
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = int(sel.cnt_base & 0xFFFFu);
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading sm.p32 before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ h_u32_in,
                                                    const float* __restrict__ h_sc_in,
                                                    const int32_t* __restrict__ h_bi_in,
                                                    float* __restrict__ d_buf,
                                                    size_t down_off, size_t d_scales_off,
                                                    int n_embd, int n, int rr,
                                                    const uint8_t* __restrict__ sh_down_base,
                                                    size_t sh_d_sc_off,
                                                    float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wd_sc;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_in;
            const float* h_sc_in;
            const int32_t* h_bi_in;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "DOWN per32 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* const wp0 = SERIAL_TILE ? nullptr
                                         : (reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    const uint4* const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    __syncthreads();
    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_in,
                h_sc_in,
                h_bi_in,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_per32 = [&](const uint4& w, const uint32_t* xp, int g_base,
                           float& f0, float& f1, bool has1, int lane_k4) {
        auto step_w = [&](uint32_t ww, int off, int g) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g = __dp4a(lo, 0x01010101u, 0u);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t wsu7 = wsu_g << 7;
            uint32_t d0 = __dp4a(lo, xp[off], 0u);
            d0 = __dp4a(hi, xp[off + 4], d0);
            const int32_t c0 = int32_t(d0 - wsu7) + ((lane_k4 == 0) ? s_hbi[0][g] : 0);
            f0 = fmaf(float(c0), s_hsc[0][g], f0);
            if (has1) {
                uint32_t d1 = __dp4a(lo, xp[128 + off], 0u);
                d1 = __dp4a(hi, xp[128 + off + 4], d1);
                const int32_t c1 = int32_t(d1 - wsu7) + ((lane_k4 == 0) ? s_hbi[1][g] : 0);
                f1 = fmaf(float(c1), s_hsc[1][g], f1);
            }
        };
        step_w(w.x, 0, g_base + 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8, g_base + 1);
        asm volatile("" ::: "memory");
        step_w(w.z, 16, g_base + 2);
        asm volatile("" ::: "memory");
        step_w(w.w, 24, g_base + 3);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        {
            uint64_t dp_cur;
            int base_off;
            const uint32_t* hu_p;
            const float* hs_p;
            const int32_t* hb_p;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                dp_cur = sel.dst_pack;
                base_off = sel.base_off;
                hu_p = sel.h_u32_in;
                hs_p = sel.h_sc_in;
                hb_p = sel.h_bi_in;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                hu_p = h_u32_in;
                hs_p = h_sc_in;
                hb_p = h_bi_in;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1) {
                sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < 16) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid < 32) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            float a0_0 = 0.0f, a0_1 = 0.0f;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { float v0 = 0.0f, v1 = 0.0f; };
                    return PairAcc{};
                }
            }();
            const uint4* wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                wp_cur = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            const uint4* wp = wp_cur + size_t(tile) * 4u * 256u;
            const uint4* wp1_it = wp1;
            const int lane_k4 = tid & 3;
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + lane_k4;
                const int g_base = kt * 4;
                const uint4 w0 = wp[0];
                wp += 256u;
                dp_u4_per32(w0, sh + ko, g_base, a0_0, a0_1, has1, lane_k4);
                if constexpr (!SERIAL_TILE) {
                    const uint4 w1 = wp1_it[0];
                    wp1_it += 256u;
                    dp_u4_per32(w1, sh + ko, g_base, a1.v0, a1.v1, has1, lane_k4);
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    __syncthreads();
                    float* sh_f = reinterpret_cast<float*>(sh);
                    sh_f[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.f[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh_f[tid] + sh_f[tid + 1]) + (sh_f[tid + 2] + sh_f[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.f[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_f32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_f32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_f32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_f32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_f32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_f32_smem128(a1.v1, s_red);
            }

            if (lane_k4 == 0) {
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                int ep_n_embd = n_embd;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    ep_n_embd = sel.n_embd;
                } else {
                    const int ep_eid = s_ti[0];
                    const int ep_a = int(blockIdx.y);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                }
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, float acc0, float acc1) {
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = acc0 * wds_c0;
                    if constexpr (!SERIAL_TILE) {
                        out_r[r1] = acc1 * wds_c1;
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), a0_0, 0.0f);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), a0_1, 0.0f);
                } else {
                    emit_pair(int(ep_d & 0xFFu), a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
                HERD_KEEP_REG_1(tile);
#endif
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: K-loop/epilogue finishes reading sh/s_hsc/s_hbi before next chunk!
        if (off + kSubR < cnt) __syncthreads();
    }
}

// Wave X12-B1: 32-CTA/expert single-64-row-tile PerGroup32 MoE dedup Down kernel (0 SERIAL_TILE,
// 2 FP32 accumulators, 1,920/2,048 B SMEM, 0-shfl/0-atomic/0-LMEM, b2=544 CTAs=17.00 exact full waves).
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel(const void* const* __restrict__ d_slots_layer,
                                                  const int32_t* __restrict__ d_ids,
                                                  const uint32_t* __restrict__ h_u32_in,
                                                  const float* __restrict__ h_sc_in,
                                                  const int32_t* __restrict__ h_bi_in,
                                                  float* __restrict__ d_buf,
                                                  size_t down_off, size_t d_scales_off,
                                                  int n_embd, int n, int rr,
                                                  const uint8_t* __restrict__ sh_down_base,
                                                  size_t sh_d_sc_off,
                                                  float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int bx = int(blockIdx.x);
    const int b64 = bx;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wd_sc;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_in;
            const float* h_sc_in;
            const int32_t* h_bi_in;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "DOWN per32 r64 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __syncthreads();
    if (tid == 0) {
        s_ti_u.selected = {
            reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
            is_sh ? sh_out : d_buf,
            d_ptr0,
            h_u32_in,
            h_sc_in,
            h_bi_in,
            dst_pack,
            is_sh ? sh_d_scale : 1.0f,
            cnt,
            n_embd,
            is_sh ? rr : 0,
        };
    }
    __syncthreads();

    auto dp_u4_per32 = [&](const uint4& w, const uint32_t* xp, int g_base,
                           float& f0, float& f1, bool has1, int lane_k4) {
        auto step_w = [&](uint32_t ww, int off, int g) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g = __dp4a(lo, 0x01010101u, 0u);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t wsu7 = wsu_g << 7;
            uint32_t d0 = __dp4a(lo, xp[off], 0u);
            d0 = __dp4a(hi, xp[off + 4], d0);
            const int32_t c0 = int32_t(d0 - wsu7) + ((lane_k4 == 0) ? s_hbi[0][g] : 0);
            f0 = fmaf(float(c0), s_hsc[0][g], f0);
            if (has1) {
                uint32_t d1 = __dp4a(lo, xp[128 + off], 0u);
                d1 = __dp4a(hi, xp[128 + off + 4], d1);
                const int32_t c1 = int32_t(d1 - wsu7) + ((lane_k4 == 0) ? s_hbi[1][g] : 0);
                f1 = fmaf(float(c1), s_hsc[1][g], f1);
            }
        };
        step_w(w.x, 0, g_base + 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8, g_base + 1);
        asm volatile("" ::: "memory");
        step_w(w.z, 16, g_base + 2);
        asm volatile("" ::: "memory");
        step_w(w.w, 24, g_base + 3);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const uint64_t dp_cur = sel.dst_pack;
            const int base_off = sel.base_off;
            const uint32_t* hu_p = sel.h_u32_in;
            const float* hs_p = sel.h_sc_in;
            const int32_t* hb_p = sel.h_bi_in;
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1) {
                sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < 16) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid < 32) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
        }
        __syncthreads();

        float a0_0 = 0.0f, a0_1 = 0.0f;
        const uint4* wp;
        {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            wp = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                 size_t(b64) * 4u * 256u + size_t(tid);
        }
        const int lane_k4 = tid & 3;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int ko = kt * 32 + lane_k4;
            const int g_base = kt * 4;
            const uint4 w0 = wp[0];
            wp += 256u;
            dp_u4_per32(w0, sh + ko, g_base, a0_0, a0_1, has1, lane_k4);
        }

        __syncthreads();
        float* sh_f = reinterpret_cast<float*>(sh);
        sh_f[tid] = a0_0;
        if (has1 && (tid & 1) == 0) s_red.f[tid >> 1] = a0_1;
        __syncthreads();
        if ((tid & 3) == 0) a0_0 = (sh_f[tid] + sh_f[tid + 1]) + (sh_f[tid + 2] + sh_f[tid + 3]);
        if (has1) {
            if ((tid & 1) == 1) s_red.f[tid >> 1] += a0_1;
            __syncthreads();
            if ((tid & 3) == 0) a0_1 = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
        }

        if (lane_k4 == 0) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const uint64_t ep_dp = sel.dst_pack;
            float* const out_base = sel.out_base;
            const float d_oscale = sel.d_oscale;
            const float* const wd_sc = sel.wd_sc;
            const int ep_n_embd = sel.n_embd;
            const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
            const int r0 = b64 * 64 + (tid >> 2);
            const float wds_c0 = wd_sc[r0] * d_oscale;

            auto emit_row = [&](int dst_idx, float acc0) {
                float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                out_r[r0] = acc0 * wds_c0;
            };
            emit_row(int(ep_d & 0xFFu), a0_0);
            if (has1) emit_row(int((ep_d >> 8) & 0xFFu), a0_1);
        }
        // Note: When a next chunk exists (off + 2 < cnt_cur), has1 is strictly true and the convergent
        // __syncthreads() inside `if (has1)` already separates all sh/s_hsc/s_hbi reads from next chunk writes,
        // while s_red.f is separated by two syncs before its next write -> 0 WAR/RAW/WAW without an extra sync!
    }
}

// Wave M10-S3: Unified 64-row Full-Wave U4 MoE Dedup Down Kernel (R in {2, 4, 8}, 16 -> 32 CTAs/expert).
//   - Grid: (n_embd / 64, y_dn_r64) x 256T:
//       B=2 (n=2, rr=16, sh_slots=1): y=17 -> 32*17 =  544 CTAs = 17.00 exact waves (eliminates 17th-expert half-wave!)
//       B=4 (n=4, rr=32, sh_slots=2): y=34 -> 32*34 = 1088 CTAs = 34.00 exact waves
//       B=8 (n=8, rr=64, sh_slots=4): y=68 -> 32*68 = 2176 CTAs = 68.00 exact waves
//   - Single b64 = blockIdx.x (no wp1/a1_0/a1_1/r1), 2-deep weight ping-pong (w_cur/w_nxt),
//     Shared-First LPT + 2-row Shared split, kSubR=2, 0 B LMEM, 0 atomics, SMEM <= 1,360 B (+meta <= 1.9 KiB).
//   - R==2 takes single-pass fast path (targets <=48 VGPR, 4-Cluster full residency);
//     R==4/8 parks eid/cnt/dst_pack in retired s_ti[0..3] + "+R" anti-LICM barrier (targets <=64 VGPR).
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                        const int32_t* __restrict__ d_ids,
                                                        const float* __restrict__ h_buf,
                                                        float* __restrict__ d_buf,
                                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                        int n_embd, int n, int rr,
                                                        const uint8_t* __restrict__ sh_down_base,
                                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                                        const float* __restrict__ sh_h_buf,
                                                        float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0_sh = by * 2;
        cnt = min(2, n - r0_sh);
        if (cnt <= 0) return;
        dst_pack = uint64_t(r0_sh) | (uint64_t(r0_sh + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const uint4* const wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(bx) * 4u * 256u + size_t(tid);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };

    if constexpr (R == 2) {
        const int m_sub = min(kSubR, cnt);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        {
            const float* h_base = is_sh ? sh_h_buf : h_buf;
            float hsc = 0.0f;
            uint32_t hsu = 0u;
            u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (has1) {
                u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        __syncthreads();

        unsigned int a0_0 = 0u, a0_1 = 0u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w_cur = w_nxt;
        }

        a0_0 = shfl4(a0_0);
        if (has1) a0_1 = shfl4(a0_1);

        if (k4 == 0) {
            const uint8_t* d_ptr = is_sh ? sh_down_base
                                         : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
            const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
            float* const out_base = is_sh ? sh_out : d_buf;
            const float d_oscale = is_sh ? sh_d_scale : 1.0f;
            const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
            const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
            const int r0 = bx * 64 + (tid >> 2);
            const uint32_t wds7_0 = wd_sum[r0] << 7;
            const float wds_c0 = wd_sc[r0] * d_oscale;

            auto emit_one = [&](int dst_idx, int mi, unsigned int acc0) {
                const uint32_t hsu = s_hsu[mi];
                const float hsc = s_hsc[mi];
                const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                out_base[size_t(dst_idx) * size_t(n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
            };

            emit_one(int(d_sub & 0xFFu), 0, a0_0);
            if (has1) emit_one(int((d_sub >> 8) & 0xFFu), 1, a0_1);
        }
    } else {
        // Park CTA-uniform eid/cnt/dst_pack into retired s_ti[0..3] across multi-chunk loop.
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
        __syncthreads();

#pragma unroll 1
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const bool has1 = (m_sub >= 2);
            {
                const uint64_t dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                const float* h_base = q_is_sh ? sh_h_buf : h_buf;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
            __syncthreads();

            unsigned int a0_0 = 0u, a0_1 = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 w_nxt{};
                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
                w_cur = w_nxt;
            }

            a0_0 = shfl4(a0_0);
            if (has1) a0_1 = shfl4(a0_1);

            if (k4 == 0) {
                int ep_eid = s_ti[0];
                int ep_a = int(blockIdx.y);
                HERD_KEEP_REG_2(ep_eid, ep_a);
                const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                float* const out_base = ep_is_sh ? sh_out : d_buf;
                const float d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                const int r0 = bx * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;

                auto emit_one = [&](int dst_idx, int mi, unsigned int acc0) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    out_base[size_t(dst_idx) * size_t(n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
                };

                emit_one(int(ep_d & 0xFFu), 0, a0_0);
                if (has1) emit_one(int((ep_d >> 8) & 0xFFu), 1, a0_1);
            }
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

// Wave M10-S3: Full-wave 64-row MoE dedup Down toggle.
// 2x MTT S80 verified A/B (wm10s3_verified_ab.json): splitting 16->32 CTAs/expert doubles L2=0 h_buf cold reads
// & inline q512 quant (-0.79%..-2.08% across all 8 cases despite -17..-18 VGPR). Default OFF (opt-in via =1).
static inline bool imma_musa_moe_dedup_down_r64_enabled() noexcept { return false; }

// Wave M10-S3: Standalone 64-row MoE dedup Down dispatcher (kept outside imma_launch_moe_dedup_rN
// so legacy launch-set audits stay 100% undisturbed).
template <int R>
static inline bool imma_launch_moe_dedup_down_r64(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    const float* h_buf,
    float* d_buf,
    int n,
    int rr,
    cudaStream_t st) {
    static_assert(R == 2 || R == 4 || R == 8);
    if ((info.n_embd & 63) != 0 || info.n_embd <= 0) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || shared_append->w_down->n_in != 512)) return false;
    const int sh_slots = (n + 1) >> 1;
    const int y_dn_r64 = append_sh ? (rr + sh_slots) : rr;
    if (append_sh) {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, true>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
    } else {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, false>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
    }
    return true;
}

// Wave M10-O2 + M10-P2: SubR=2 U4 MoE dedup default ON for B=4/8 (proven +6.0%/+6.1% & 12/12 0-ULP EXACT on 2x S80!).
// Set [collapsed-switch]=0 to fall back to legacy kSubR=4 path.
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept { return true; }
#else
static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept { return false; }
#endif


static inline unsigned imma_musa_moe_subr2_layout() noexcept { return 3u; }

static inline unsigned imma_musa_moe_r2_layout() noexcept { return 1u; }

// Wave M10-O2: Standalone SubR=2 compute dispatcher (intentionally kept outside imma_launch_moe_dedup_rN
// so legacy launch-set audits on imma_launch_moe_dedup_rN stay 100% undisturbed).
template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    int y_gu,
    int y_dn,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    static_assert(R == 3 || R == 4 || R == 8);
    (void)y_gu;
    (void)y_dn;
    // Wave M10-R1a: Split Shared into (n+1)>>1 2-row slots placed first (blockIdx.y in [0, sh_slots)):
    //   B=4 (n=4, rr=32): y=34 -> 544 CTAs = exact 17.00 waves (0 tail, 0 2-round Shared straggler!)
    //   B=8 (n=8, rr=64): y=68 -> 1,088 CTAs = exact 34.00 waves (0 tail, 0 4-round Shared straggler!)
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int sh_rows_gu = (sh_n_ff == 256) ? 4 : 2;
    const int sh_slots_gu = (n + sh_rows_gu - 1) / sh_rows_gu;
    const int sh_slots_dn = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots_gu) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots_dn) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();
    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});
    // R==3: down_r64 kernel supports only R in {2,4,8}; skip via compile-time guard.
    if constexpr (R != 3) {
        if ((!append_sh || sh_n_ff == 512) && imma_musa_moe_dedup_down_r64_enabled() &&
            imma_launch_moe_dedup_down_r64<R>(
                d_slots_layer, info, ids_use, shared_append, append_sh,
                h_buf, d_buf, n, rr, st)) {
            return;
        }
    }
    int dev_preq = 0;
    uint8_t* h_preq_sb = (imma_musa_moe_down_prequant_enabled() && cudaGetDevice(&dev_preq) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (h_preq_sb) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
        h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
        h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
        imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
            h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff);
    }
    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff);
            } else {
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq, 512);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr, sh_n_ff);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr, 512);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
}

// Wave M5-B2: Opt-in inline Top-8 inside dedup_gu<R=2> (0 B SMEM increase via sm.rt union + double-buffered wb[2][8]).
// Default OFF to preserve Wave L5 pre-router baseline until A/B proven faster on 2x MTT S80!
static inline int imma_musa_moe_topk() noexcept { return 8; }
static inline float imma_musa_moe_prob_thresh() noexcept { return 0.0f; }
// Wave X88: Default-OFF fail-closed toggle for true 128-CTA persistent single-wave MoE gu_sk2 + down_fw256
// (272 -> 128 CTAs = 4 CTA/MP x 32 MP, eliminates 16-CTA tail wave [-175.8 us/beat] & cuts INLINE_TOP8 272->128!).
static inline bool imma_musa_moe_persist128_enabled() noexcept { return false; }

// Wave X90: Default-OFF fail-closed toggle for 136-CTA (dim3(8, 17), 2x adjacent bx tiles/CTA) MoE R==2.
// Eliminates 16x17=272 CTA 16-CTA tail wave (-23.6 us/L = -0.52 ms/beat microbench) while keeping <=48-56V
// (same expert eid/sx/sh/INLINE_TOP8 loaded ONCE per CTA; cuts INLINE_TOP8 272->136 CTAs, strictly 0-ULP!).
//   0 = off (legacy 16x17=272 CTAs)
//   1 = gu_sk2 2x-bx 136 CTA (supports both SPLIT_PROJ=true and false!)
//   2 = down_fw256 2x-bx 136 CTA
//   3 = both gu_sk2 + down_fw256 136 CTA
static inline int imma_musa_moe_2bx_136_mode() noexcept { return 0; }

// Wave X90: Standalone dim3(8, 17) = 136-CTA gu_sk2 (R==2, HAS_SHARED=true, INLINE_TOP8=true, SPLIT_PROJ=true|false).
// Same expert (by_tile) runs 2 adjacent b32 tiles (b32_base = blockIdx.x*2, +1), sharing b64=blockIdx.x,
// running INLINE_TOP8 + eid dedup ONCE per CTA, and keeping s_ptrs in SMEM to preserve <=48-56 VGPR.
template <bool SPLIT_PROJ>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_2bx136_kernel(
    const void* const* __restrict__ d_slots_layer,
    const float* __restrict__ rl, int n_expert,
    int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    float* __restrict__ h_buf,
    size_t gate_off, size_t up_off,
    size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float* __restrict__ sh_h_buf, float sh_clamp,
    float sh_g_scale, float sh_u_scale,
    int sh_n_ff) {
    const int b64 = int(blockIdx.x);        // 0..7
    const int b32_base = b64 * 2;           // 0, 2, ..., 14
    const int by_tile = int(blockIdx.y);    // 0 = shared, 1..16 = routed a=0..15
    const int tid = int(threadIdx.x);
    const bool is_sh = (by_tile == 0);
    const int a = is_sh ? rr : (by_tile - 1);
    if (is_sh && b32_base >= (sh_n_ff >> 5)) return;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sp_g[64];
            unsigned int sp_u[64];
        } sp;
        struct {
            uint64_t kb[128];
            uint64_t wb8[16];
            float tv[16];
            float ew[16];
        } rt;
    } sm;
    struct Gu2bxSel {
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float* out_base;
        uint32_t dt;
        int count;
        float g_oscale;
        float u_oscale;
        float clamp;
    };
    alignas(8) __shared__ union {
        int32_t ids[16];
        Gu2bxSel selected;
    } s_ti_u;
    __shared__ const uint8_t* s_ptrs[2]; // [0]=g_ptr0, [1]=u_ptr0 (16 B SMEM -> avoids 4 live ptr VGPRs!)
    struct Gu2bxCfg {
        size_t w_tile_off;
        int32_t b32_base;
        int32_t n_ff_tiles;
        int32_t row_stride;
        int32_t is_sh;
    };
    alignas(8) __shared__ Gu2bxCfg s_cfg; // +24 B SMEM (aligned 32 B max)
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 16, "GU 2bx routing scratch must stay 64 B");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if (tid < 16) s_ti[tid] = -1;
        auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
        const int grp = tid >> 7;
        const int lt = tid & 127;
        float v0 = -3.4e38f, v1 = -3.4e38f;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (grp < n) {
            const float* lg = rl + size_t(grp) * size_t(n_expert);
            if (lt < n_expert) {
                v0 = lg[lt];
                k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - lt);
            }
            if (lt + 128 < n_expert) {
                v1 = lg[lt + 128];
                k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (lt + 128));
            }
        }
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const uint64_t best = mx2(k0, k1);
            if (lt < 64) sm.rt.kb[grp * 64 + lt] = best;
            __syncthreads();
            if (lt >= 64) {
                const int p = grp * 64 + (lt - 64);
                sm.rt.kb[p] = mx2(sm.rt.kb[p], best);
            }
            __syncthreads();
            if (lt < 8) {
                const int b = grp * 64 + lt * 8;
                uint64_t m = mx2(mx2(sm.rt.kb[b + 0], sm.rt.kb[b + 1]), mx2(sm.rt.kb[b + 2], sm.rt.kb[b + 3]));
                m = mx2(m, mx2(mx2(sm.rt.kb[b + 4], sm.rt.kb[b + 5]), mx2(sm.rt.kb[b + 6], sm.rt.kb[b + 7])));
                sm.rt.wb8[grp * 8 + lt] = m;
            }
            __syncthreads();
            if (grp < n) {
                const uint64_t* wb = sm.rt.wb8 + grp * 8;
                const uint64_t win = mx2(
                    mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3])),
                    mx2(mx2(wb[4], wb[5]), mx2(wb[6], wb[7])));
                const int win_id = 255 - int(win & 0xFFu);
                if (lt == 0) s_ti[grp * 8 + j] = win_id;
                if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
            }
            __syncthreads();
        }
        if (b32_base == 0 && a == 0) {
            if (grp < n && lt < 8) {
                sm.rt.ew[grp * 8 + lt] = herd::musa_math::expf_fast(
                    sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
            }
            __syncthreads();
            if (grp < n && lt < 8) {
                const float* ew = sm.rt.ew + grp * 8;
                const float s = ((ew[0] + ew[1]) + (ew[2] + ew[3])) +
                                ((ew[4] + ew[5]) + (ew[6] + ew[7]));
                const float denom = fmaxf(s, 6.103515625e-5f);
                d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                d_wts[grp * 8 + lt] = ew[lt] / denom;
            }
            __syncthreads();
        }
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
        tok_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool dup_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) { dup_prev = true; break; }
            }
            if (dup_prev) return;
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int m_sub = min(2, cnt);
    const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
    __syncthreads(); // Retire all s_ti reads before publishing s_ti_u.selected + s_ptrs!
    if (tid == 0) {
        s_ptrs[0] = g_ptr0;
        s_ptrs[1] = u_ptr0;
        s_cfg = {
            size_t(b64) * 16u * 256u,
            b32_base,
            is_sh ? (sh_n_ff >> 5) : 16,
            is_sh ? sh_n_ff : 512,
            is_sh ? 1 : 0,
        };
        s_ti_u.selected = {
            reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
            reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
            reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
            reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
            is_sh ? sh_h_buf : h_buf, dt_sub, m_sub,
            is_sh ? sh_g_scale : 1.0f, is_sh ? sh_u_scale : 1.0f,
            is_sh ? sh_clamp : clamp_limit,
        };
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int kt_beg = SPLIT_PROJ ? 0 : (half * 4);
    constexpr int stripes = SPLIT_PROJ ? 8 : 4;

#pragma unroll 1
    for (int t2 = 0; t2 < 2; ++t2) {
        const int b32 = s_cfg.b32_base + t2;
        if (b32 >= s_cfg.n_ff_tiles) break;

        const int loc_m = s_ti_u.selected.count;
        const uint32_t loc_dt = s_ti_u.selected.dt;
        const uint32_t* x0 = x_u32 + size_t((loc_dt >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        if (loc_m >= 2) {
            const uint32_t* x1 = x_u32 + size_t((loc_dt >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
        }
        __syncthreads();

        const size_t w_base = s_cfg.w_tile_off + size_t(t2 * 128 + lt) + size_t(kt_beg) * 256u;
        const uint4* wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half == 1 ? s_ptrs[1] : s_ptrs[0]) + w_base;
        const uint4* wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(s_ptrs[1]) + w_base;

        unsigned int ag0 = 0u, ag1 = 0u;
        unsigned int au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < stripes; ++k) {
                const int ko = (SPLIT_PROJ ? k4 : (kt_beg * 32 + k4)) + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, loc_m >= 2);
                if (k + 1 < stripes) { wgp += 256u; g = wgp[0]; }
                else if (pass == 0) { wgp += (9u - stripes) * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                if constexpr (!SPLIT_PROJ) {
                    const uint4 u = wup[0];
                    dp_u4_r2(u, sm.sx + ko, au0, au1, loc_m >= 2);
                    if (k + 1 < 4) { wup += 256u; }
                    else if (pass == 0) { wup += 5u * 256u; }
                }
            }
            if (pass == 0) {
                const uint32_t hi_dt = s_ti_u.selected.dt;
                const uint32_t q0_hi = x_u32[size_t((hi_dt >> 16) & 0xFFu) * 512u + 256u + tid];
                uint32_t q1_hi = 0u;
                if (loc_m >= 2) {
                    q1_hi = x_u32[size_t((hi_dt >> 24) & 0xFFu) * 512u + 256u + tid];
                }
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (loc_m >= 2) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
            if (loc_m >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
        }

        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            if constexpr (!SPLIT_PROJ) sm.sp.sp_g[0 * 32 + col] = ag0;
            sm.sp.sp_u[0 * 32 + col] = SPLIT_PROJ ? ag0 : au0;
            if (loc_m >= 2) {
                if constexpr (!SPLIT_PROJ) sm.sp.sp_g[1 * 32 + col] = ag1;
                sm.sp.sp_u[1 * 32 + col] = SPLIT_PROJ ? ag1 : au1;
            }
        }
        __syncthreads();

        if (half == 0 && k4 == 0) {
            const int col = lt >> 2;
            const int row = (s_cfg.b32_base + t2) * 32 + col;
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const bool ep_has1 = sel.count >= 2;
            const uint32_t ep_dt = sel.dt;
            const uint32_t wgs7 = sel.wg_sum[row] << 7;
            const uint32_t wus7 = sel.wu_sum[row] << 7;
            const float wgs_c = sel.wg_sc[row] * sel.g_oscale;
            const float wus_c = sel.wu_sc[row] * sel.u_oscale;
            const float cl = sel.clamp;
            float* out_base = sel.out_base;
            const int row_stride = s_cfg.row_stride;

            auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                const uint32_t xsu = x_sums[tk];
                const float xs = x_scales[tk];
                const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (cl > 0.0f) {
                    gv = fminf(gv, cl);
                    uv = fminf(fmaxf(uv, -cl), cl);
                }
                out_base[size_t(slot_idx) * size_t(row_stride) + size_t(row)] =
                    (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
            };

            emit_row(int(ep_dt & 0xFFu), int((ep_dt >> 16) & 0xFFu),
                     ag0 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[0 * 32 + col]), au0 + sm.sp.sp_u[0 * 32 + col]);
            if (ep_has1) {
                emit_row(int((ep_dt >> 8) & 0xFFu), int((ep_dt >> 24) & 0xFFu),
                         ag1 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[1 * 32 + col]), au1 + sm.sp.sp_u[1 * 32 + col]);
            }
        }
        if (t2 == 0) __syncthreads();
    }
}

// Wave X90: Standalone dim3(8, 17) = 136-CTA down_fw256 (R==2, HAS_SHARED=true, PREQUANT_H=true, !SERIAL_TILE).
// Loads expert routing + h_u32[256] (1,024 B) ONCE per CTA, runs 2 adjacent bx tiles (bx_base = blockIdx.x*2, +1),
// keeps sh[256] intact across t2=0..1 using s_r0[256] (1,024 B) -> total SMEM ~2,140 B << 3,072 B, 0-ULP!
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_2bx136_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int n, int rr,
    const uint8_t* sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off,
    float* __restrict__ sh_out, float sh_d_scale,
    const uint32_t* __restrict__ h_u32_preq,
    const float* __restrict__ h_sc_preq,
    const uint32_t* __restrict__ h_su_preq,
    int sh_n_ff) {
    const int bx_base = int(blockIdx.x) * 2; // 0, 2, ..., 14 (covers 16 tiles of 128 cols = 2048)
    const int by_tile = int(blockIdx.y);     // 0 = shared, 1..16 = routed a=0..15
    const int tid = int(threadIdx.x);
    const bool is_sh = (by_tile == 0);
    const int a = is_sh ? rr : (by_tile - 1);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;
    const int k4 = tid & 3;

    struct Down2bxSel {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        uint32_t dst;
        bool has1;
        float d_oscale;
    };
    alignas(8) __shared__ union {
        int32_t ids[16];
        struct {
            Down2bxSel selected;
            float hsc[2];
            uint32_t hsu[2];
        } ep;
    } route;
    __shared__ uint32_t sh[256];    // 1,024 B: h_u32 preserved intact across t2=0..1!
    __shared__ uint32_t s_r0[256];  // 1,024 B: 4-lane reduction scratch (total raw SMEM ~2,120 B << 3,072 B!)
    struct Down2bxCfg {
        int32_t bx_base;
        int32_t k128;
        int32_t n_embd;
        int32_t has1;
    };
    __shared__ Down2bxCfg s_cfg; // +16 B SMEM

    if (!is_sh) {
        if (tid < 16) route.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = route.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (route.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool dup_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (route.ids[idx] == eid) { dup_prev = true; break; }
            }
            if (dup_prev) return;
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (route.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int m_sub = min(2, cnt);
    const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
    const int base_off = is_sh ? rr : 0;
    const int idx0 = base_off + int(d_sub & 0xFFu);
    const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
    if (tid < 128) {
        sh[tid] = h_u32_preq[size_t(idx0) * 128u + size_t(tid)];
    } else if (m_sub >= 2) {
        sh[tid] = h_u32_preq[size_t(idx1) * 128u + size_t(tid - 128)];
    }
    __syncthreads(); // Retire route.ids reads before publishing route.ep!
    if (tid == 0) {
        s_cfg = { bx_base, k128, n_embd, (m_sub >= 2) ? 1 : 0 };
        route.ep.hsc[0] = h_sc_preq[idx0];
        route.ep.hsu[0] = h_su_preq[idx0];
        if (m_sub >= 2) {
            route.ep.hsc[1] = h_sc_preq[idx1];
            route.ep.hsu[1] = h_su_preq[idx1];
        }
        route.ep.selected = {
            reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
            reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
            is_sh ? sh_out : d_buf, d_ptr0, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
        };
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int t2 = 0; t2 < 2; ++t2) {
        HERD_MOE_R16_SEL_REF(route.ep.selected);
        const bool has1 = sel.has1;
        const int loc_k128 = s_cfg.k128;
        const int b64_0 = (s_cfg.bx_base + t2) * 2;
        const uint4* wp = reinterpret_cast<const uint4*>(sel.d_ptr0)
                        + size_t(b64_0) * size_t(loc_k128) * 256u + size_t(tid);
        unsigned int a0_0 = 0u, a0_1 = 0u;
        unsigned int a1_0 = 0u, a1_1 = 0u;
        uint4 w0 = wp[0];
        uint4 w1 = wp[size_t(loc_k128) * 256u];
#pragma unroll 1
        for (int step = 0; step < 2 * loc_k128; ++step) {
            const int kt = step >> 1;
            dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w0 = w1;
            if (kt + 1 < loc_k128) w1 = wp[(size_t(step & 1) * size_t(loc_k128) + size_t(kt + 1)) * 256u];
            const unsigned int sum0 = a0_0, sum1 = a0_1;
            a0_0 = a1_0; a0_1 = a1_1;
            a1_0 = sum0; a1_1 = sum1;
        }
        // On t2==0 keep sh[256] intact for t2==1 (reduce via s_r0[256]); on t2==1 pair sh+s_r0!
        if (t2 == 0) {
            s_r0[tid] = a0_0;
            __syncthreads();
            if (k4 == 0) a0_0 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            __syncthreads();
            s_r0[tid] = a1_0;
            __syncthreads();
            if (k4 == 0) a1_0 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            if (has1) {
                __syncthreads();
                s_r0[tid] = a0_1;
                __syncthreads();
                if (k4 == 0) a0_1 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
                __syncthreads();
                s_r0[tid] = a1_1;
                __syncthreads();
                if (k4 == 0) a1_1 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            }
        } else {
            __syncthreads();
            sh[tid] = a0_0;
            s_r0[tid] = a1_0;
            __syncthreads();
            if (k4 == 0) {
                a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                a1_0 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            }
            if (has1) {
                __syncthreads();
                sh[tid] = a0_1;
                s_r0[tid] = a1_1;
                __syncthreads();
                if (k4 == 0) {
                    a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    a1_1 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
                }
            }
        }
        if (k4 == 0) {
            HERD_MOE_R16_SEL_REF(route.ep.selected);
            const float* wd_sc = sel.wd_sc;
            const uint32_t* wd_sum = sel.wd_sum;
            float* out_base = sel.out_base;
            const float d_oscale = sel.d_oscale;
            const uint32_t ep_d = sel.dst;
            const int ep_b64_0 = (s_cfg.bx_base + t2) * 2;
            const int ep_n_embd = s_cfg.n_embd;
            const uint32_t bias_k = uint32_t(s_cfg.k128) << 17;
#pragma unroll 1
            for (int i = 0; i < 2; ++i) {
                const int row = (ep_b64_0 + i) * 64 + (tid >> 2);
                const uint32_t bias = wd_sum[row] << 7;
                const float scale = wd_sc[row] * d_oscale;
                auto emit = [&](int mi, unsigned int acc) {
                    const int dst = int((ep_d >> (8 * mi)) & 0xFFu);
                    const int32_t dot = int32_t(acc - bias - (route.ep.hsu[mi] << 3) + bias_k);
                    out_base[size_t(dst) * size_t(ep_n_embd) + row] = float(dot) * (scale * route.ep.hsc[mi]);
                };
                emit(0, i == 0 ? a0_0 : a1_0);
                if (has1) emit(1, i == 0 ? a0_1 : a1_1);
            }
        }
        if (t2 == 0) __syncthreads();
    }
}

// Wave X88: Standalone 128-CTA persistent gu_sk2 (R==2, HAS_SHARED=true, INLINE_TOP8=true, y_total==17).
// Runs INLINE_TOP8 ONCE per CTA (128x instead of 272x!), caches Top-8 in s_ti_persist[16] (64 B),
// and loops tile_idx = blockIdx.x, +128 < 272 (b32 = tile_idx & 15, by_tile = tile_idx >> 4).
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_persist128_kernel(
    const void* const* __restrict__ d_slots_layer,
    const float* __restrict__ rl, int n_expert,
    int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    float* __restrict__ h_buf,
    size_t gate_off, size_t up_off,
    size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
    int sh_n_ff, int y_total) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = 16;
    const int tid = int(threadIdx.x);
    const int total_tiles = 16 * y_total;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            uint64_t kb[128];
            uint64_t wb8[16];
            float tv[kMaxSlots];
            float ew[kMaxSlots];
        } rt;
    } sm;
    __shared__ int32_t s_ti_persist[kMaxSlots]; // 64 B: preserved across ALL tiles!
    __shared__ int32_t s_ep[4];                 // 16 B: [0]=eid, [1]=dt_sub, [2]=m_sub

    // Run INLINE_TOP8 ONCE per CTA (128x vs 272x!); blockIdx.x == 16 handles tile_idx==16 (b32==0, a==0) writeback.
    {
        if (tid < kMaxSlots) s_ti_persist[tid] = -1;
        auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
        const int grp = tid >> 7;
        const int lt = tid & 127;
        float v0 = -3.4e38f, v1 = -3.4e38f;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (grp < n) {
            const float* lg = rl + size_t(grp) * size_t(n_expert);
            if (lt < n_expert) {
                v0 = lg[lt];
                k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - lt);
            }
            if (lt + 128 < n_expert) {
                v1 = lg[lt + 128];
                k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (lt + 128));
            }
        }
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const uint64_t best = mx2(k0, k1);
            if (lt < 64) sm.rt.kb[grp * 64 + lt] = best;
            __syncthreads();
            if (lt >= 64) {
                const int p = grp * 64 + (lt - 64);
                sm.rt.kb[p] = mx2(sm.rt.kb[p], best);
            }
            __syncthreads();
            if (lt < 8) {
                const int b = grp * 64 + lt * 8;
                uint64_t m = mx2(mx2(sm.rt.kb[b + 0], sm.rt.kb[b + 1]), mx2(sm.rt.kb[b + 2], sm.rt.kb[b + 3]));
                m = mx2(m, mx2(mx2(sm.rt.kb[b + 4], sm.rt.kb[b + 5]), mx2(sm.rt.kb[b + 6], sm.rt.kb[b + 7])));
                sm.rt.wb8[grp * 8 + lt] = m;
            }
            __syncthreads();
            if (grp < n) {
                const uint64_t* wb = sm.rt.wb8 + grp * 8;
                const uint64_t win = mx2(
                    mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3])),
                    mx2(mx2(wb[4], wb[5]), mx2(wb[6], wb[7])));
                const int win_id = 255 - int(win & 0xFFu);
                if (lt == 0) s_ti_persist[grp * 8 + j] = win_id;
                if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
            }
            __syncthreads();
        }
        if (int(blockIdx.x) == 16) {
            if (grp < n && lt < 8) {
                sm.rt.ew[grp * 8 + lt] = herd::musa_math::expf_fast(
                    sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
            }
            __syncthreads();
            if (grp < n && lt < 8) {
                const float* ew = sm.rt.ew + grp * 8;
                const float s = ((ew[0] + ew[1]) + (ew[2] + ew[3])) +
                                ((ew[4] + ew[5]) + (ew[6] + ew[7]));
                const float denom = fmaxf(s, 6.103515625e-5f);
                d_ids[grp * 8 + lt] = s_ti_persist[grp * 8 + lt];
                d_wts[grp * 8 + lt] = ew[lt] / denom;
            }
            __syncthreads();
        }
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int tile_idx = int(blockIdx.x); tile_idx < total_tiles; tile_idx += int(gridDim.x)) {
        const bool has_next_tile = (tile_idx + int(gridDim.x) < total_tiles);
        const int b32 = tile_idx & 15;
        const int by_tile = tile_idx >> 4;
        const bool is_sh = (by_tile == 0);
        const int a = is_sh ? rr : (by_tile - 1);
        if (is_sh && b32 >= (sh_n_ff >> 5)) {
            if (has_next_tile) __syncthreads();
            continue;
        }
        int cnt = 0;
        uint64_t dst_pack = 0ULL;
        uint64_t tok_pack = 0ULL;
        int eid = 0;
        if (is_sh) {
            cnt = n;
            dst_pack = 0x0706050403020100ULL;
            tok_pack = 0x0706050403020100ULL;
        } else {
            const int tok = a >> 3;
            const int slot = a & 7;
            eid = s_ti_persist[a];
            if (eid < 0) { if (has_next_tile) __syncthreads(); continue; }
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ti_persist[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool dup_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ti_persist[idx] == eid) { dup_prev = true; break; }
                }
                if (dup_prev) { if (has_next_tile) __syncthreads(); continue; }
                cnt = 1;
                dst_pack = uint64_t(a);
                tok_pack = uint64_t(tok);
                for (int tn = tok + 1; tn < n; ++tn) {
                    for (int s = 0; s < 8; ++s) {
                        if (s_ti_persist[tn * 8 + s] == eid) {
                            const int da = tn * 8 + s;
                            dst_pack |= uint64_t(da) << (cnt * 8);
                            tok_pack |= uint64_t(tn) << (cnt * 8);
                            ++cnt;
                            break;
                        }
                    }
                }
            } else {
                cnt = 1;
                dst_pack = uint64_t(a);
                tok_pack = uint64_t(tok);
            }
        }
        const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
        const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
        if (!is_sh) {
            const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
            if (!exp_base) { if (has_next_tile) __syncthreads(); continue; }
            g_ptr0 = exp_base + gate_off;
            u_ptr0 = exp_base + up_off;
        }
        const int b64 = b32 >> 1;
        const int lane_off = (b32 & 1) * 128 + lt;
        const int kt_beg = half * 4;
        const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
        const uint4* wgp = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
        const uint4* wup = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
        const int m_sub = cnt;
        const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
        const uint32_t* x0 = x_u32 + size_t((dt_sub >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        const uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (m_sub >= 2) {
            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();
        if (tid == 0) {
            s_ep[0] = eid;
            s_ep[1] = int32_t(dt_sub);
            s_ep[2] = m_sub;
        }
        const int ko_base = kt_beg * 32 + k4;
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int ko = ko_base + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, m_sub >= 2);
                if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }
                else if (pass == 0) { wgp += 5u * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                const uint4 u = wup[0];
                dp_u4_r2(u, sm.sx + ko, au0, au1, m_sub >= 2);
                if (k + 1 < 4) { wup += 256u; }
                else if (pass == 0) { wup += 5u * 256u; }
            }
            if (pass == 0) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (m_sub >= 2) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        __syncthreads();
        u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
        if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            sm.sp.sp_g[0 * 32 + col] = ag0;
            sm.sp.sp_u[0 * 32 + col] = au0;
            if (m_sub >= 2) {
                sm.sp.sp_g[1 * 32 + col] = ag1;
                sm.sp.sp_u[1 * 32 + col] = au1;
            }
        }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int col = lt >> 2;
            const int row = b32 * 32 + col;
            const bool ep_is_sh = (by_tile == 0);
            const bool ep_has1 = (s_ep[2] >= 2);
            int ep_eid = s_ep[0];
            HERD_KEEP_REG_1(ep_eid);
            const uint32_t ep_dt = uint32_t(s_ep[1]);
            const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
            const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
            const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
            const float* wg_sc = reinterpret_cast<const float*>(g_ptr + (ep_is_sh ? sh_g_sc_off : gu_scales_off));
            const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + (ep_is_sh ? sh_g_su_off : gu_wsums_off));
            const float* wu_sc = reinterpret_cast<const float*>(u_ptr + (ep_is_sh ? sh_u_sc_off : gu_scales_off));
            const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + (ep_is_sh ? sh_u_su_off : gu_wsums_off));
            const uint32_t wgs7 = wg_sum[row] << 7;
            const uint32_t wus7 = wu_sum[row] << 7;
            const float wgs_c = wg_sc[row] * (ep_is_sh ? sh_g_scale : 1.0f);
            const float wus_c = wu_sc[row] * (ep_is_sh ? sh_u_scale : 1.0f);
            const float cl = ep_is_sh ? sh_clamp : clamp_limit;
            float* out_base = ep_is_sh ? sh_h_buf : h_buf;
            auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                const uint32_t xsu = x_sums[tk];
                const float xs = x_scales[tk];
                const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (cl > 0.0f) {
                    gv = fminf(gv, cl);
                    uv = fminf(fmaxf(uv, -cl), cl);
                }
                out_base[size_t(slot_idx) * size_t(ep_is_sh ? sh_n_ff : 512) + size_t(row)] =
                    (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
            };
            emit_row(int(ep_dt & 0xFFu), int((ep_dt >> 16) & 0xFFu),
                     ag0 + sm.sp.sp_g[0 * 32 + col], au0 + sm.sp.sp_u[0 * 32 + col]);
            if (ep_has1) {
                emit_row(int((ep_dt >> 8) & 0xFFu), int((ep_dt >> 24) & 0xFFu),
                         ag1 + sm.sp.sp_g[1 * 32 + col], au1 + sm.sp.sp_u[1 * 32 + col]);
            }
        }
        if (has_next_tile) __syncthreads();
    }
}

// Wave X88: Standalone 128-CTA persistent down_fw256 (R==2, HAS_SHARED=true, !SERIAL_TILE, PREQUANT_H=true, BATCH_RED=true).
// Eliminates 16-CTA tail wave (272 -> 128 CTAs = 4 CTA/MP x 32 MP), keeps BATCH_RED sh2 paired reduction (strict 0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_persist128_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base,
    size_t sh_d_sc_off, size_t sh_d_su_off,
    float* __restrict__ sh_out, float sh_d_scale,
    const uint32_t* __restrict__ h_u32_preq,
    const float* __restrict__ h_sc_preq,
    const uint32_t* __restrict__ h_su_preq,
    int sh_n_ff, int y_total) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = 16;
    const int tid = int(threadIdx.x);
    const int grid_x = n_embd / 128; // 16
    const int total_tiles = grid_x * y_total;

    __shared__ int32_t s_ti_persist[kMaxSlots];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ uint32_t sh2[256];
    struct DownSelDesc {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        uint32_t dst;
        bool has1;
        float d_oscale;
    };
    __shared__ DownSelDesc sel;

    if (tid < kMaxSlots) s_ti_persist[tid] = (tid < rr) ? d_ids[tid] : -1;
    __syncthreads();

    const int k4 = tid & 3;
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int tile_idx = int(blockIdx.x); tile_idx < total_tiles; tile_idx += int(gridDim.x)) {
        const bool has_next_tile = (tile_idx + int(gridDim.x) < total_tiles);
        const int bx = tile_idx & (grid_x - 1);
        const int by_tile = tile_idx >> 4;
        const bool is_sh = (by_tile == 0);
        const int a = is_sh ? rr : (by_tile - 1);
        const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

        int cnt = 0;
        uint64_t dst_pack = 0ULL;
        int eid = 0;
        if (is_sh) {
            cnt = n;
            dst_pack = 0x0706050403020100ULL;
        } else {
            const int tok = a >> 3;
            const int slot = a & 7;
            eid = s_ti_persist[a];
            if (eid < 0) { if (has_next_tile) __syncthreads(); continue; }
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ti_persist[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool dup_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ti_persist[idx] == eid) { dup_prev = true; break; }
                }
                if (dup_prev) { if (has_next_tile) __syncthreads(); continue; }
                cnt = 1;
                dst_pack = uint64_t(a);
                for (int tn = tok + 1; tn < n; ++tn) {
                    for (int s = 0; s < 8; ++s) {
                        if (s_ti_persist[tn * 8 + s] == eid) {
                            const int da = tn * 8 + s;
                            dst_pack |= uint64_t(da) << (cnt * 8);
                            ++cnt;
                            break;
                        }
                    }
                }
            } else {
                cnt = 1;
                dst_pack = uint64_t(a);
            }
        }
        const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
        if (!is_sh) {
            const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
            if (!exp_base) { if (has_next_tile) __syncthreads(); continue; }
            d_ptr0 = exp_base + down_off;
        }
        const int b64_0 = bx * 2;
        const uint4* wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);
        const int m_sub = cnt;
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        const int s0_idx = is_sh ? rr : int(d_sub & 0xFFu);
        if (tid < 128) {
            sh[tid] = h_u32_preq[size_t(s0_idx) * 128u + size_t(tid)];
        } else if (m_sub >= 2) {
            const int s1_idx = is_sh ? (rr + 1) : int((d_sub >> 8) & 0xFFu);
            sh[tid] = h_u32_preq[size_t(s1_idx) * 128u + size_t(tid - 128)];
        }
        if (tid == 0) {
            s_hsc[0] = h_sc_preq[s0_idx];
            s_hsu[0] = h_su_preq[s0_idx];
            if (m_sub >= 2) {
                const int s1_idx = is_sh ? (rr + 1) : int((d_sub >> 8) & 0xFFu);
                s_hsc[1] = h_sc_preq[s1_idx];
                s_hsu[1] = h_su_preq[s1_idx];
            }
            sel = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
            };
        }
        __syncthreads();
        const bool has1 = sel.has1;
        unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
        const uint4* wp = wp0;
        uint4 w0 = wp[0];
        uint4 w1 = wp[size_t(k128) * 256u];
#pragma unroll 1
        for (int step = 0; step < 2 * k128; ++step) {
            const int kt = step >> 1;
            dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w0 = w1;
            if (kt + 1 < k128) w1 = wp[(size_t(step & 1) * size_t(k128) + size_t(kt + 1)) * 256u];
            const unsigned int sum0 = a0_0, sum1 = a0_1;
            a0_0 = a1_0; a0_1 = a1_1;
            a1_0 = sum0; a1_1 = sum1;
        }
        __syncthreads();
        sh[tid] = a0_0;
        sh2[tid] = a1_0;
        __syncthreads();
        if ((tid & 3) == 0) {
            a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
            a1_0 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
        }
        if (has1) {
            __syncthreads();
            sh[tid] = a0_1;
            sh2[tid] = a1_1;
            __syncthreads();
            if ((tid & 3) == 0) {
                a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                a1_1 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
            }
        }
        if (k4 == 0) {
            const float* wd_sc = sel.wd_sc;
            const uint32_t* wd_sum = sel.wd_sum;
            float* out_base = sel.out_base;
            const float d_oscale = sel.d_oscale;
            const uint32_t ep_d = sel.dst;
            const uint32_t bias_k = uint32_t(k128) << 17;
#pragma unroll 1
            for (int i = 0; i < 2; ++i) {
                const int row = (b64_0 + i) * 64 + (tid >> 2);
                const uint32_t bias = wd_sum[row] << 7;
                const float scale = wd_sc[row] * d_oscale;
                const int dst0 = int(ep_d & 0xFFu);
                const int32_t dot0 = int32_t((i == 0 ? a0_0 : a1_0) - bias - (s_hsu[0] << 3) + bias_k);
                out_base[size_t(dst0) * size_t(n_embd) + row] = float(dot0) * (scale * s_hsc[0]);
                if (has1) {
                    const int dst1 = int((ep_d >> 8) & 0xFFu);
                    const int32_t dot1 = int32_t((i == 0 ? a0_1 : a1_1) - bias - (s_hsu[1] << 3) + bias_k);
                    out_base[size_t(dst1) * size_t(n_embd) + row] = float(dot1) * (scale * s_hsc[1]);
                }
            }
        }
        if (has_next_tile) __syncthreads();
    }
}


static inline bool imma_musa_moe_dedup_inline_route_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

static inline void imma_launch_moe_dedup_gu_inline_r2(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const ImmaU4InlineRoute* inline_route,
    bool run_sh_gu,
    float* h_buf,
    int n, int rr, int y_gu, float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st,
    bool split_proj = false,
    int sh_n_ff = 512) {
    if (run_sh_gu && y_gu == 17 && (imma_musa_moe_2bx_136_mode() & 1)) {
        if (split_proj) {
            imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_2bx136_kernel<true><<<dim3(8, 17), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_2bx136_kernel<false><<<dim3(8, 17), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        }
        return;
    }
    if (!split_proj && run_sh_gu && y_gu == 17 && imma_musa_moe_persist128_enabled()) {
        imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_persist128_kernel<<<128u, 256, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, y_gu);
        return;
    }
    const bool use_256cta_lpt = imma_musa_moe_256cta_lpt_enabled();
    const int gy_gu = (use_256cta_lpt && run_sh_gu && y_gu == 17) ? 16 : y_gu;
    auto launch_inline = [&](auto tag) {
        constexpr bool sp = decltype(tag)::value;
        if (run_sh_gu) {
            if (gy_gu < y_gu) {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true, sp, true><<<dim3(16, gy_gu), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, y_gu);
            } else {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true, sp, false><<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, 0);
            }
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, sp><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512, y_gu);
        }
    };
    if (split_proj) launch_inline(std::true_type{});
    else launch_inline(std::false_type{});
}

static inline bool imma_musa_moe_down_fast_inline_r2_enabled() noexcept { return false; }

// Wave X107 (O-24): Standalone dual-half parallel 128T float4 self-quantizing MoE down kernel (R==2, HAS_SHARED=true).
// Eliminates the separate quant_h512_batch launch while matching its reduction tree bit-for-bit (0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r2_sh_fast_inline_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const float* __restrict__ h_buf,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base,
    size_t sh_d_sc_off, size_t sh_d_su_off,
    const float* __restrict__ sh_h_buf,
    float* __restrict__ sh_out, float sh_d_scale,
    int sh_n_ff) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = 16;
    const int bx = int(blockIdx.x);
    const int by_tile = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = (by_tile == 0);
    const int a = is_sh ? rr : (by_tile - 1);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ float s_hsc[kSubR];
    __shared__ float s_wmax[kSubR][4];
    __shared__ uint32_t s_wsum[kSubR][4];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ union {
        uint32_t sh2[256];
        float red_f[kSubR][128];
        uint32_t red_u[kSubR][128];
    } sm_aux;
    struct DownFastInlineSel {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        uint32_t dst;
        bool has1;
        float d_oscale;
    };
    __shared__ DownFastInlineSel sel;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int m_sub = (cnt < 2) ? cnt : 2;
    const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const bool row_valid = (half < m_sub);
    const int row_elems = is_sh ? sh_n_ff : 512;
    const int active_v4 = row_elems >> 2;
    const int slot_idx = (half == 0) ? int(d_sub & 0xFFu) : int((d_sub >> 8) & 0xFFu);
    const float* src_base = is_sh
        ? (sh_h_buf + size_t(slot_idx) * size_t(row_elems))
        : (h_buf + size_t(slot_idx) * 512u);

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (row_valid && l128 < active_v4) {
        v = reinterpret_cast<const float4*>(src_base)[l128];
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    sm_aux.red_f[half][l128] = am;
    if (tid == 0) {
        sel = {
            reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
            reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
            is_sh ? sh_out : d_buf, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
        };
    }
    __syncthreads();
    if (l128 < 4) {
        const float* p = sm_aux.red_f[half] + l128 * 32;
        float m = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            const float mj = fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24]));
            m = fmaxf(m, mj);
        }
        s_wmax[half][l128] = m;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[half][0], s_wmax[half][1]),
                                 fmaxf(s_wmax[half][2], s_wmax[half][3]));
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_valid && l128 < active_v4) {
        if (row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            packed = u4_pack4_u8(v, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
    }
    sh[half * 128 + l128] = packed;
    sm_aux.red_u[half][l128] = lsum;
    __syncthreads();
    if (l128 < 4 && row_valid) {
        const uint32_t* p = sm_aux.red_u[half] + l128 * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        s_wsum[half][l128] = s;
        if (l128 == 0) {
            s_hsc[half] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        }
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);
    const bool has1 = sel.has1;
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool h1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (h1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int a0_0 = 0u, a0_1 = 0u;
    unsigned int a1_0 = 0u, a1_1 = 0u;
    uint4 w0 = wp[0];
    uint4 w1 = wp[size_t(k128) * 256u];
#pragma unroll 1
    for (int step = 0; step < 2 * k128; ++step) {
        const int kt = step >> 1;
        dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
        w0 = w1;
        if (kt + 1 < k128) w1 = wp[(size_t(step & 1) * size_t(k128) + size_t(kt + 1)) * 256u];
        const unsigned int sum0 = a0_0, sum1 = a0_1;
        a0_0 = a1_0; a0_1 = a1_1;
        a1_0 = sum0; a1_1 = sum1;
    }
    __syncthreads();
    sh[tid] = a0_0;
    sm_aux.sh2[tid] = a1_0;
    __syncthreads();
    if ((tid & 3) == 0) {
        a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
        a1_0 = (sm_aux.sh2[tid] + sm_aux.sh2[tid + 1]) + (sm_aux.sh2[tid + 2] + sm_aux.sh2[tid + 3]);
    }
    if (has1) {
        __syncthreads();
        sh[tid] = a0_1;
        sm_aux.sh2[tid] = a1_1;
        __syncthreads();
        if ((tid & 3) == 0) {
            a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
            a1_1 = (sm_aux.sh2[tid] + sm_aux.sh2[tid + 1]) + (sm_aux.sh2[tid + 2] + sm_aux.sh2[tid + 3]);
        }
    }
    if (k4 == 0) {
        const float* wd_sc = sel.wd_sc;
        const uint32_t* wd_sum = sel.wd_sum;
        float* out_base = sel.out_base;
        const float d_oscale = sel.d_oscale;
        const uint32_t ep_d = sel.dst;
        const uint32_t bias_k = uint32_t(k128) << 17;
        const uint32_t hsu0 = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
        const uint32_t hsu1 = has1 ? ((s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3])) : 0u;
#pragma unroll 1
        for (int i = 0; i < 2; ++i) {
            const int row = (b64_0 + i) * 64 + (tid >> 2);
            const uint32_t bias = wd_sum[row] << 7;
            const float scale = wd_sc[row] * d_oscale;
            const int dst0 = int(ep_d & 0xFFu);
            const int32_t dot0 = int32_t((i == 0 ? a0_0 : a1_0) - bias - (hsu0 << 3) + bias_k);
            out_base[size_t(dst0) * size_t(n_embd) + row] = float(dot0) * (scale * s_hsc[0]);
            if (has1) {
                const int dst1 = int((ep_d >> 8) & 0xFFu);
                const int32_t dot1 = int32_t((i == 0 ? a0_1 : a1_1) - bias - (hsu1 << 3) + bias_k);
                out_base[size_t(dst1) * size_t(n_embd) + row] = float(dot1) * (scale * s_hsc[1]);
            }
        }
    }
}

static inline bool imma_try_launch_moe_dedup_down_fast_inline_r2(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    const float* h_buf,
    float* d_buf,
    int n, int rr, int y_dn, int sh_n_ff, unsigned r2_layout,
    cudaStream_t st) {
    if (!imma_musa_moe_down_fast_inline_r2_enabled()) return false;
    if (!append_sh || !shared_append || !shared_append->w_down) return false;
    if (y_dn != 17 || info.n_embd != 2048 || (sh_n_ff != 256 && sh_n_ff != 512)) return false;
    if (imma_musa_moe_256cta_lpt_enabled() || (imma_musa_moe_2bx_136_mode() & 2) ||
        imma_musa_moe_persist128_enabled() || (r2_layout & 2u)) {
        return false;
    }
    imma_u4_moe_decode_down_fw256_dedup_r2_sh_fast_inline_kernel<<<dim3(16, 17), 256, 0, st>>>(
        d_slots_layer, ids_use, h_buf, d_buf,
        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
        static_cast<const uint8_t*>(shared_append->w_down->base),
        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
        sh_n_ff);
    return true;
}

static inline bool imma_rocm_moe_r4_prequant_enabled() noexcept { return false; }

static inline bool imma_maybe_prequant_h512_r2(const float* h_buf, const ImmaU4SharedAppend* shared_append,
                                               bool append_sh, int n, int rr, cudaStream_t st,
                                               uint32_t** out_u32, float** out_sc, uint32_t** out_su) noexcept {
    int dev_preq_r2 = 0;
    uint8_t* h_preq_sb_r2 = (imma_musa_moe_down_prequant_r2_enabled() && cudaGetDevice(&dev_preq_r2) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq_r2, st) : nullptr;
    if (!h_preq_sb_r2) return false;
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int tot_h = rr + (append_sh ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    *out_u32 = reinterpret_cast<uint32_t*>(h_preq_sb_r2);
    *out_sc = reinterpret_cast<float*>(h_preq_sb_r2 + u32_b);
    *out_su = reinterpret_cast<uint32_t*>(h_preq_sb_r2 + u32_b + sc_b);
    imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
        h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
        *out_u32, *out_sc, *out_su, sh_n_ff);
    return true;
}

// Wave X93 Campaign 1: Standalone 4-Batch MoE 272 -> 256 || 16 overlap dispatcher (R == 2).
// Kept outside imma_launch_moe_dedup_rN so legacy launch-set audits stay 100% undisturbed.
//   Batch 1: router_128cta(128) || sh_gu_r2(16x128T) -> Fence #1 (fallback launches sh_gu_r2 here if !gu_already_done)
//   Batch 2: routed_gu<HAS_SHARED=false>(256) || sh_quant_h512(2x128T, slots 16..17) -> Fence #2
//   Batch 3: routed_quant_h512(16x128T, slots 0..15) || sh_down_r2(16x256T) -> Fence #3
//   Batch 4: routed_down<2, false, false, true, false, true>(256)
static inline bool imma_try_launch_moe_256_sh16_overlap_r2(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    cudaStream_t st) noexcept {
    const int ov_mode = imma_musa_moe_256_sh16_overlap_mode();
    if (ov_mode <= 0) return false;
    if (n != 2 || rr != 16 || !append_sh || !shared_append ||
        !shared_append->w_gate || !shared_append->w_up || !shared_append->w_down ||
        !shared_append->sh_h_buf || !shared_append->sh_out) return false;
    if (info.n_embd != 2048 || info.n_ff != 512 ||
        shared_append->w_gate->n_in != 2048 || shared_append->w_gate->n_out != 512 ||
        shared_append->w_down->n_in != 512 || shared_append->w_down->n_out != 2048) return false;
    if (!imma_musa_moe_down_prequant_r2_enabled() || !imma_musa_moe_down_batch_red_enabled()) return false;
    if (imma_musa_moe_per32_h_enabled() || imma_musa_moe_dedup_down_r64_enabled()) return false;
    const uint32_t r2_layout = imma_musa_moe_r2_layout();
    if ((r2_layout & 2u) != 0u) return false;

    int dev = 0;
    uint8_t* h_preq_sb = (cudaGetDevice(&dev) == cudaSuccess) ? imma_moe_h_preq_scratch(dev, st) : nullptr;
    if (!h_preq_sb) return false;

    const int tot_h = rr + n;
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    auto* h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);

    // Wave X98c Campaign 1 Steelman: strictly separate ov_mode==2 (Small-First) vs ov_mode==1 (X93)
    // disjoint-pair registrations so Fence #2 (routed_gu -> routed_quant) and Fence #3 (routed_quant -> sh_down)
    // are NEVER falsely skipped in Small-First mode!
    if (ov_mode == 2) {
        static std::once_flag s_reg_disjoint_m2_once;
        std::call_once(s_reg_disjoint_m2_once, []() {
            const void* fn_q = reinterpret_cast<const void*>(&imma_u4_quant_h512_range_kernel);
            const void* fn_shd = reinterpret_cast<const void*>(&imma_u4_shared_down_fw256_r2_kernel);
            const void* fn_rd = reinterpret_cast<const void*>(&imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false, false, true, false, true>);
            // Pair 2 (Small-First): sh_quant_h512(2) -> [ZF #2] -> routed_gu(256)
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, true>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true>));
            // Pair 3 (Small-First): sh_down_r2(16, 31V) -> [ZF #3] -> routed_down(256)
            musa_cdm_overlap_register_disjoint_pair(fn_shd, fn_rd);
        });
    } else if (ov_mode == 3) {
        static std::once_flag s_reg_disjoint_m3_once;
        std::call_once(s_reg_disjoint_m3_once, []() {
            const void* fn_q = reinterpret_cast<const void*>(&imma_u4_quant_h512_range_kernel);
            const void* fn_shd = reinterpret_cast<const void*>(&imma_u4_shared_down_fw256_r2_kernel);
            // Pair 2 (Small-First): sh_quant_h512(2) -> [ZF #2] -> routed_gu(256) -> [Fence #2]
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, true>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true>));
            // Pair 3 (Exact 32-CTA 1.0-wave): routed_quant_h512(16) -> [ZF #3] -> sh_down_r2(16) -> [Fence #3]
            // Strictly do NOT register (fn_shd -> fn_rd) so [Fence #3] protects routed_down reading h_preq[0..15]!
            musa_cdm_overlap_register_disjoint_pair(fn_q, fn_shd);
        });
    } else {
        static std::once_flag s_reg_disjoint_m1_once;
        std::call_once(s_reg_disjoint_m1_once, []() {
            const void* fn_q = reinterpret_cast<const void*>(&imma_u4_quant_h512_range_kernel);
            const void* fn_shd = reinterpret_cast<const void*>(&imma_u4_shared_down_fw256_r2_kernel);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, false>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, true>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(fn_q, fn_shd);
        });
    }

    // Batch 1 fallback: if seams.cpp did not overlap sh_gu_r2 with router_128cta, run it now before Fence #1.
    if (run_sh_gu) {
        const bool ok_sh = (ov_mode == 3)
            ? imma_launch_moe_shared_gu_only_r2(*shared_append, cx, n, st)
            : imma_launch_moe_shared_gu_r2(*shared_append, cx, n, st);
        if (!ok_sh) return false;
    }

    const bool split_proj = (r2_layout & 1u) != 0u;
    auto launch_routed_gu = [&]() {
        if (do_inline_route) {
            imma_launch_moe_dedup_gu_inline_r2(
                d_slots_layer, info, cx, inline_route, false, h_buf, n, rr, 16, clamp_limit,
                nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0.0f, 1.0f, 1.0f,
                st, split_proj, 512);
        } else if (split_proj) {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true><<<dim3(16, 16), 256, 0, st>>>(
                d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_use), nullptr,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, (&info)->gu_scales_off, (&info)->gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0.0f, 1.0f, 1.0f, 512, 16);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false><<<dim3(16, 16), 256, 0, st>>>(
                d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_use), nullptr,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, (&info)->gu_scales_off, (&info)->gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0.0f, 1.0f, 1.0f, 512, 16);
        }
    };

    const auto* sh_d = static_cast<const uint8_t*>(shared_append->w_down->base);
    if (ov_mode == 2 || ov_mode == 3) {
        // Wave X98c (ov_mode==2) / Wave X98d True Steelman (ov_mode==3):
        // Both share 4 fences total == baseline and Small-First Pair 2.
        // Pair 2: sh_quant_h512(2) -> [ZF #2] -> routed_gu(256) -> [Fence #2]
        imma_u4_quant_h512_range_kernel<<<2, 128, 0, st>>>(
            h_buf, shared_append->sh_h_buf, rr, rr, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        launch_routed_gu();
        // ov_mode==2: Batch 3 routed_quant(16) -> [Fence #3] -> Pair 3 sh_down(16) || routed_down(256) -> [Fence #4]
        // ov_mode==3: Pair 3 routed_quant(16) -> [ZF #3] -> sh_down(16) (32 CTA = 1.0 wave) -> [Fence #3]
        //             -> Batch 4 pure routed_down(256) (8.0 exact waves, zero 9th tail wave) -> [Fence #4]
        imma_u4_quant_h512_range_kernel<<<16, 128, 0, st>>>(
            h_buf, nullptr, rr, 0, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        imma_u4_shared_down_fw256_r2_kernel<<<16, 256, 0, st>>>(
            sh_d, shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            h_u32_preq, h_sc_preq, h_su_preq, shared_append->sh_out,
            rr, info.n_embd, 512, shared_append->down_scale);
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false, false, true, false, true><<<dim3(16, 16), 256, 0, st>>>(
            d_slots_layer, ids_use, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
            nullptr, 0u, 0u, nullptr, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 512, 0);
    } else {
        // X93 mode == 1: Batch 2 routed_gu || sh_quant -> Batch 3 routed_quant || sh_down -> Batch 4 routed_down.
        launch_routed_gu();
        musa_cdm_overlap_mark_disjoint_next(st);
        imma_u4_quant_h512_range_kernel<<<2, 128, 0, st>>>(
            h_buf, shared_append->sh_h_buf, rr, rr, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        imma_u4_quant_h512_range_kernel<<<16, 128, 0, st>>>(
            h_buf, nullptr, rr, 0, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        musa_cdm_overlap_mark_disjoint_next(st);
        imma_u4_shared_down_fw256_r2_kernel<<<16, 256, 0, st>>>(
            sh_d, shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            h_u32_preq, h_sc_preq, h_su_preq, shared_append->sh_out,
            rr, info.n_embd, 512, shared_append->down_scale);
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false, false, true, false, true><<<dim3(16, 16), 256, 0, st>>>(
            d_slots_layer, ids_use, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
            nullptr, 0u, 0u, nullptr, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 512, 0);
    }
    return true;
}

// Wave X12-B2: Standalone compact LPT dedup dispatcher (R in {4, 8}, 0 extra VRAM, subr2 backend).
// Kept outside imma_launch_moe_dedup_rN so legacy launch-set audits stay 100% undisturbed.
template <int R>
static inline bool imma_try_launch_moe_compact_dedup(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st,
    bool gu_only = false) {
    static_assert(R == 4 || R == 8);
    if (!imma_musa_moe_compact_dedup_enabled()) return false;
    if (imma_musa_moe_per32_h_enabled() || imma_musa_moe_dedup_down_r64_enabled() ||
        !imma_musa_moe_dedup_subr2_enabled()) return false;
    if (gu_only || !do_inline_route || !inline_route || !inline_route->rl ||
        !inline_route->d_ids || !inline_route->d_wts) return false;
    if (inline_route->n_expert <= 0 || inline_route->n_expert > 256) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 3 || n > R || rr != n * 8) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out || shared_append->w_down->n_in != 512)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* plan = reinterpret_cast<ImmaCompactDedupPlan*>(h_preq_sb + kImmaCompactDedupPlanOffset);
    imma_u4_route_top8_and_compact_dedup_kernel<<<1, 256, 0, st>>>(
        inline_route->rl, inline_route->n_expert, n,
        inline_route->d_ids, inline_route->d_wts, plan, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());

    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, true, split_proj>
                <<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                    d_slots_layer, plan,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, false, split_proj>
                <<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                    d_slots_layer, plan,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (imma_musa_moe_down_prequant_enabled()) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
        if (tot_h > 0 && (u32_b + sc_b + su_b) <= kImmaCompactDedupPlanOffset) {
            h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
            h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
            h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
            imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
                h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
                h_u32_preq, h_sc_preq, h_su_preq);
        }
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq);
            } else {
                imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr);
        } else {
            imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

// Wave X138 (O-24): Standalone pre-routed d_ids -> ImmaCompactDedupPlan builder for R=3
// (0-shfl, 0-atomic, descending LPT order so active slots [0..u-1] pack at the front).
__global__ void __launch_bounds__(256, 4)
imma_u4_build_compact_dedup_plan_from_ids_r3_kernel(const int32_t* __restrict__ d_ids,
                                                    int n,
                                                    ImmaCompactDedupPlan* __restrict__ plan) {
    const int tid = int(threadIdx.x);
    const int rr = n * 8;
    __shared__ int32_t s_ids[32];
    __shared__ int32_t s_u_eid[32];
    __shared__ int32_t s_u_cnt[32];
    __shared__ int32_t s_out_slot[64];
    __shared__ uint64_t s_dp[32];
    __shared__ uint64_t s_tp[32];

    if (tid < rr) s_ids[tid] = d_ids[tid];
    if (tid < 64) s_out_slot[tid] = -1;
    __syncthreads();

    if (tid < rr) {
        const int tok = tid >> 3;
        const int slot = tid & 7;
        const int eid = s_ids[tid];
        int c = 0;
        uint64_t dp = 0ULL;
        uint64_t tp = 0ULL;
        if (eid >= 0) {
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ids[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool seen_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ids[idx] == eid) {
                        seen_prev = true;
                        break;
                    }
                }
                if (!seen_prev) {
                    c = 1;
                    dp = uint64_t(tid);
                    tp = uint64_t(tok);
                    for (int tn = tok + 1; tn < n; ++tn) {
                        for (int s = 0; s < 8; ++s) {
                            if (s_ids[tn * 8 + s] == eid) {
                                const int da = tn * 8 + s;
                                dp |= uint64_t(da) << (c * 8);
                                tp |= uint64_t(tn) << (c * 8);
                                ++c;
                                break;
                            }
                        }
                    }
                }
            } else {
                c = 1;
                dp = uint64_t(tid);
                tp = uint64_t(tok);
            }
        }
        s_u_eid[tid] = (c > 0) ? eid : -1;
        s_u_cnt[tid] = c;
        s_dp[tid] = dp;
        s_tp[tid] = tp;
    }
    __syncthreads();

    if (tid < rr) {
        const int c = s_u_cnt[tid];
        if (c > 0) {
            int pos = 0;
#pragma unroll 1
            for (int b = 0; b < rr; ++b) {
                const int cb = s_u_cnt[b];
                if (cb > c || (cb == c && b < tid)) ++pos;
            }
            s_out_slot[pos] = tid;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int src = (tid < rr) ? s_out_slot[tid] : -1;
        if (src >= 0) {
            plan->eid[tid] = s_u_eid[src];
            plan->cnt[tid] = s_u_cnt[src];
            plan->dst_pack[tid] = s_dp[src];
            plan->tok_pack[tid] = s_tp[src];
        } else {
            plan->eid[tid] = -1;
            plan->cnt[tid] = 0;
            plan->dst_pack[tid] = 0ULL;
            plan->tok_pack[tid] = 0ULL;
        }
    }
}

// Wave X138 (O-24): Standalone 1-pass R=3 compact MoE GU kernel (V2_union_cnt_v4:
// 256-CTA full wave when u <= 15 / total_slots <= 16, union SMEM <= 2 KiB, on-demand cnt
// uint4 vectorized x load, #pragma unroll 1, zero outer tile loop, 0-shfl, 0-atomic, 0-ULP).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const ImmaCompactDedupPlan* __restrict__ plan,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base,
                                                   size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base,
                                                   size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf,
                                                   float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int slot_base) {
    const int by = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (by == 0);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint32_t dst_pack = 0u;
    uint32_t tok_pack = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = 3;
        dst_pack = 0u | (1u << 8) | (2u << 16);
        tok_pack = dst_pack;
    } else {
        const int a = slot_base + (HAS_SHARED ? (by - 1) : by);
        if (a >= rr) return;
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = uint32_t(plan->dst_pack[a] & 0xFFFFFFULL);
        tok_pack = uint32_t(plan->tok_pack[a] & 0xFFFFFFULL);
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    alignas(16) __shared__ union {
        uint32_t x_buf[3][128];
        uint32_t r_buf[256];
        uint32_t u_buf[3][32];
    } sm;
    alignas(8) __shared__ struct {
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float* out_base;
        const uint32_t* x_u32;
        const float* x_scales;
        const uint32_t* x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint32_t dst_pack;
        uint32_t tok_pack;
        float g_oscale;
        float u_oscale;
        float c_lim;
        int cnt;
    } sel_s;
    static_assert(sizeof(sm) + sizeof(sel_s) <= 2048u, "R3 compact GU SMEM must stay <= 2 KiB");

    if (tid == 0) {
        sel_s = {
            reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
            reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
            reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
            reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
            is_sh ? sh_h_buf : h_buf,
            x_u32,
            x_scales,
            x_sums,
            g_ptr0,
            u_ptr0,
            dst_pack,
            tok_pack,
            is_sh ? sh_g_scale : 1.0f,
            is_sh ? sh_u_scale : 1.0f,
            is_sh ? sh_clamp : clamp_limit,
            cnt,
        };
    }
    __syncthreads();

    auto* smp = &sm;
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* selp = &sel_s;
#else
    const volatile auto* selp = &sel_s;
#endif
    const int bx_it = int(blockIdx.x);
    const int lane_it = (bx_it & 1) * 128 + (tid & 127);
    const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
    HERD_GLOBAL_PTR(const uint4) wg_it =
        HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? selp->u_ptr0 : selp->g_ptr0) + wb_it;

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u;
#pragma unroll 1
    for (int chunk = 0; chunk < 4; ++chunk) {
        if (chunk > 0) __syncthreads();
        {
            const int c_cnt = selp->cnt;
            const uint32_t tp = selp->tok_pack;
            const uint32_t* x_cur = selp->x_u32;
            const int u4_off = chunk * 32;
            if (tid < 32) {
                reinterpret_cast<uint4*>(smp->x_buf[0])[tid] =
                    reinterpret_cast<const uint4*>(x_cur + size_t(tp & 0xFFu) * 512u)[u4_off + tid];
            } else if (tid < 64 && c_cnt > 1) {
                const int l = tid - 32;
                reinterpret_cast<uint4*>(smp->x_buf[1])[l] =
                    reinterpret_cast<const uint4*>(x_cur + size_t((tp >> 8) & 0xFFu) * 512u)[u4_off + l];
            } else if (tid >= 64 && tid < 96 && c_cnt > 2) {
                const int l = tid - 64;
                reinterpret_cast<uint4*>(smp->x_buf[2])[l] =
                    reinterpret_cast<const uint4*>(x_cur + size_t((tp >> 16) & 0xFFu) * 512u)[u4_off + l];
            }
        }
        __syncthreads();

        const int c_cnt = selp->cnt;
        const bool has1 = (c_cnt > 1);
        const bool has2 = (c_cnt > 2);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const uint4 g = wg_it[0];
            wg_it += 256u;
            const int ko = k * 32 + (tid & 3);
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                ag0 = __dp4a(lo, smp->x_buf[0][ko + off],     ag0);
                ag0 = __dp4a(hi, smp->x_buf[0][ko + off + 4], ag0);
                if (has1) {
                    ag1 = __dp4a(lo, smp->x_buf[1][ko + off],     ag1);
                    ag1 = __dp4a(hi, smp->x_buf[1][ko + off + 4], ag1);
                }
                if (has2) {
                    ag2 = __dp4a(lo, smp->x_buf[2][ko + off],     ag2);
                    ag2 = __dp4a(hi, smp->x_buf[2][ko + off + 4], ag2);
                }
            };
            step_w(g.x, 0);
            step_w(g.y, 8);
            step_w(g.z, 16);
            step_w(g.w, 24);
        }
    }

    const int c_end = selp->cnt;
    __syncthreads();
    smp->r_buf[tid] = ag0;
    __syncthreads();
    if ((tid & 3) == 0) ag0 = (smp->r_buf[tid] + smp->r_buf[tid + 1]) + (smp->r_buf[tid + 2] + smp->r_buf[tid + 3]);
    if (c_end > 1) {
        __syncthreads();
        smp->r_buf[tid] = ag1;
        __syncthreads();
        if ((tid & 3) == 0) ag1 = (smp->r_buf[tid] + smp->r_buf[tid + 1]) + (smp->r_buf[tid + 2] + smp->r_buf[tid + 3]);
    }
    if (c_end > 2) {
        __syncthreads();
        smp->r_buf[tid] = ag2;
        __syncthreads();
        if ((tid & 3) == 0) ag2 = (smp->r_buf[tid] + smp->r_buf[tid + 1]) + (smp->r_buf[tid + 2] + smp->r_buf[tid + 3]);
    }
    __syncthreads();

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int col = lt >> 2;
    if (half == 1 && k4 == 0) {
        smp->u_buf[0][col] = ag0;
        if (c_end > 1) smp->u_buf[1][col] = ag1;
        if (c_end > 2) smp->u_buf[2][col] = ag2;
    }
    __syncthreads();

    if (half == 0 && k4 == 0) {
        const int row = int(blockIdx.x) * 32 + col;
        const uint32_t wgs7 = selp->wg_sum[row] << 7;
        const float wgs_c = selp->wg_sc[row] * selp->g_oscale;
        const uint32_t wus7 = selp->wu_sum[row] << 7;
        const float wus_c = selp->wu_sc[row] * selp->u_oscale;
        const uint32_t ep_d = selp->dst_pack;
        const uint32_t ep_t = selp->tok_pack;
        const float cl = selp->c_lim;
        float* out_base = selp->out_base;
        const uint32_t* x_sums_ep = selp->x_sums;
        const float* x_scales_ep = selp->x_scales;
        auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = x_sums_ep[tk];
            const float xs = x_scales_ep[tk];
            const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wgs_c * xs);
            float uv = float(su_i) * (wus_c * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
        };
        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, smp->u_buf[0][col]);
        if (c_end > 1) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, smp->u_buf[1][col]);
        }
        if (c_end > 2) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu), ag2, smp->u_buf[2][col]);
        }
    }
}

// Wave X138 (O-24): Standalone 1-pass R=3 compact MoE DOWN kernel (prequantized h_u32,
// 256-CTA full wave when u <= 15 / total_slots <= 16, on-demand cnt uint4 load,
// #pragma unroll 1, zero outer tile loop, 0-shfl, 0-atomic, 0-ULP).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_r3_compact_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const ImmaCompactDedupPlan* __restrict__ plan,
                                                    float* __restrict__ d_buf,
                                                    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                    int n_embd, int rr,
                                                    const uint8_t* __restrict__ sh_down_base,
                                                    size_t sh_d_sc_off, size_t sh_d_su_off,
                                                    float* __restrict__ sh_out, float sh_d_scale,
                                                    const uint32_t* __restrict__ h_u32_preq,
                                                    const float* __restrict__ h_sc_preq,
                                                    const uint32_t* __restrict__ h_su_preq,
                                                    int slot_base) {
    const int by = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (by == 0);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint32_t dst_pack = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = 3;
        dst_pack = 0u | (1u << 8) | (2u << 16);
    } else {
        const int a = slot_base + (HAS_SHARED ? (by - 1) : by);
        if (a >= rr) return;
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = uint32_t(plan->dst_pack[a] & 0xFFFFFFULL);
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    alignas(16) __shared__ uint32_t sh[3][128];
    __shared__ uint32_t s_red[256];
    __shared__ float s_hsc[3];
    __shared__ uint32_t s_hsu[3];
    alignas(8) __shared__ struct {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        uint32_t dst_pack;
        float d_oscale;
        int cnt;
        int n_embd;
    } sel_s;
    static_assert(sizeof(sh) + sizeof(s_red) + sizeof(s_hsc) + sizeof(s_hsu) + sizeof(sel_s) <= 2800u,
                  "R3 compact DOWN SMEM must stay <= 2,800 B (<< 3,072 B cliff)");

    {
        const int base_off = is_sh ? rr : 0;
        const int idx0 = base_off + int(dst_pack & 0xFFu);
        const int idx1 = base_off + int((dst_pack >> 8) & 0xFFu);
        const int idx2 = base_off + int((dst_pack >> 16) & 0xFFu);
        if (tid < 32) {
            reinterpret_cast<uint4*>(sh[0])[tid] =
                reinterpret_cast<const uint4*>(h_u32_preq + size_t(idx0) * 128u)[tid];
        } else if (tid < 64 && cnt > 1) {
            const int l = tid - 32;
            reinterpret_cast<uint4*>(sh[1])[l] =
                reinterpret_cast<const uint4*>(h_u32_preq + size_t(idx1) * 128u)[l];
        } else if (tid >= 64 && tid < 96 && cnt > 2) {
            const int l = tid - 64;
            reinterpret_cast<uint4*>(sh[2])[l] =
                reinterpret_cast<const uint4*>(h_u32_preq + size_t(idx2) * 128u)[l];
        }
        if (tid == 0) {
            s_hsc[0] = h_sc_preq[idx0];
            s_hsu[0] = h_su_preq[idx0];
            if (cnt > 1) {
                s_hsc[1] = h_sc_preq[idx1];
                s_hsu[1] = h_su_preq[idx1];
            }
            if (cnt > 2) {
                s_hsc[2] = h_sc_preq[idx2];
                s_hsu[2] = h_su_preq[idx2];
            }
            sel_s = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
            };
        }
    }
    __syncthreads();

#if defined(__HIP_DEVICE_COMPILE__)
    const auto* selp = &sel_s;
#else
    const volatile auto* selp = &sel_s;
#endif
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
        HERD_KEEP_REG_1(tile);
#endif
        const int c_cnt = selp->cnt;
        const bool has1 = (c_cnt > 1);
        const bool has2 = (c_cnt > 2);
        HERD_GLOBAL_PTR(const uint4) wp =
            HERD_AS_GLOBAL(const uint4, selp->d_ptr0) +
            size_t(int(blockIdx.x) * 2 + tile) * 4u * 256u + size_t(tid);
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const uint4 w0 = wp[size_t(kt) * 256u];
            const int ko = kt * 32 + (tid & 3);
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, sh[0][ko + off],     a0);
                a0 = __dp4a(hi, sh[0][ko + off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, sh[1][ko + off],     a1);
                    a1 = __dp4a(hi, sh[1][ko + off + 4], a1);
                }
                if (has2) {
                    a2 = __dp4a(lo, sh[2][ko + off],     a2);
                    a2 = __dp4a(hi, sh[2][ko + off + 4], a2);
                }
            };
            step_w(w0.x, 0);
            step_w(w0.y, 8);
            asm volatile("" ::: "memory");
            step_w(w0.z, 16);
            step_w(w0.w, 24);
        }

        __syncthreads();
        s_red[tid] = a0;
        __syncthreads();
        if ((tid & 3) == 0) a0 = (s_red[tid] + s_red[tid + 1]) + (s_red[tid + 2] + s_red[tid + 3]);
        if (has1) {
            __syncthreads();
            s_red[tid] = a1;
            __syncthreads();
            if ((tid & 3) == 0) a1 = (s_red[tid] + s_red[tid + 1]) + (s_red[tid + 2] + s_red[tid + 3]);
        }
        if (has2) {
            __syncthreads();
            s_red[tid] = a2;
            __syncthreads();
            if ((tid & 3) == 0) a2 = (s_red[tid] + s_red[tid + 1]) + (s_red[tid + 2] + s_red[tid + 3]);
        }

        if ((tid & 3) == 0) {
            const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + (tid >> 2);
            const uint32_t wds7_0 = selp->wd_sum[r0] << 7;
            const float wds_c0 = selp->wd_sc[r0] * selp->d_oscale;
            const uint32_t ep_d = selp->dst_pack;
            float* out_base = selp->out_base;
            const int ep_n_embd = selp->n_embd;
            auto emit_one = [&](int dst_idx, int mi, unsigned int acc) {
                const int32_t sd = int32_t(acc - wds7_0 - (s_hsu[mi] << 3) + (512u << 10));
                out_base[size_t(dst_idx) * size_t(ep_n_embd) + size_t(r0)] = float(sd) * (wds_c0 * s_hsc[mi]);
            };
            emit_one(int(ep_d & 0xFFu), 0, a0);
            if (has1) emit_one(int((ep_d >> 8) & 0xFFu), 1, a1);
            if (has2) emit_one(int((ep_d >> 16) & 0xFFu), 2, a2);
        }
    }
}

static inline bool imma_try_launch_moe_r3_compact(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    if (!imma_musa_moe_r3_compact_enabled()) return false;
    const auto* inf = &info;
    const auto* cxp = &cx;
    if (n != 3 || rr != 24 || inf->n_embd != 2048 || inf->n_ff != 512 || inf->is_u3) return false;
    if (!imma_musa_moe_dedup_subr2_enabled() || !imma_musa_moe_down_prequant_enabled()) return false;
    if (imma_musa_moe_per32_h_enabled() || imma_musa_moe_dedup_down_r64_enabled()) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out ||
                      !shared_append->sh_h_buf || shared_append->w_down->n_in != 512)) return false;
    if (((reinterpret_cast<uintptr_t>(cxp->x_u32) | reinterpret_cast<uintptr_t>(h_buf) |
          reinterpret_cast<uintptr_t>(d_buf)) & 15u) != 0u) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    const int tot_h = rr + (append_sh ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
    if (tot_h <= 0 || (u32_b + sc_b + su_b) > kImmaCompactDedupPlanOffset) return false;

    auto* plan = reinterpret_cast<ImmaCompactDedupPlan*>(h_preq_sb + kImmaCompactDedupPlanOffset);
    if (do_inline_route) {
        if (!inline_route || !inline_route->rl || !inline_route->d_ids || !inline_route->d_wts ||
            inline_route->n_expert < 8 || inline_route->n_expert > 256) return false;
        imma_u4_route_top8_and_compact_dedup_kernel<<<1, 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, 3,
            inline_route->d_ids, inline_route->d_wts, plan,
            imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    } else {
        if (!ids_use) return false;
        imma_u4_build_compact_dedup_plan_from_ids_r3_kernel<<<1, 256, 0, st>>>(ids_use, 3, plan);
    }

    // Full 256-CTA wave (dim3(16, 16)) handles u <= 15 (with 1-slot Shared => total_slots <= 16)
    // or u <= 16 (no Shared); overflow tail launch guards rare u > 15/16 beats in static Graphs.
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<true><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, 0);
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<false><<<dim3(16u, 9u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 15);
    } else {
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<false><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 0);
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<false><<<dim3(16u, 8u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 16);
    }

    auto* h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
    imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
        h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
        h_u32_preq, h_sc_preq, h_su_preq, 512);

    if (append_sh) {
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<true><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            shared_append->sh_out, shared_append->down_scale,
            h_u32_preq, h_sc_preq, h_su_preq, 0);
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<false><<<dim3(16u, 9u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            nullptr, 0, 0, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 15);
    } else {
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<false><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            nullptr, 0, 0, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 0);
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<false><<<dim3(16u, 8u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            nullptr, 0, 0, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 16);
    }
    return true;
}

// Wave X10-B1: Standalone PerGroup32 MoE GU -> DOWN dispatcher (eliminates 40x/beat quant_h512_batch,
// reuses 64 KiB imma_moe_h_preq_scratch with 0 extra VRAM, returns false for lossless fallback).
template <int R>
static inline bool imma_try_launch_moe_dedup_per32(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float sh_cl, float sh_gs, float sh_us,
    unsigned r2_layout,
    bool gu_only,
    cudaStream_t st) {
    if (!imma_musa_moe_per32_h_enabled()) return false;
    if (gu_only || info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (imma_musa_moe_dedup_down_r64_enabled()) return false;
    if (append_sh && !run_sh_gu) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out || shared_append->w_down->n_in != 512)) return false;
    if (n <= 0 || n > R || rr <= 0 || rr > R * 8) return false;

    const int tot_h = rr + ((run_sh_gu || append_sh) ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 128u * sizeof(uint32_t));
    const size_t sc_b = imma_align16(size_t(tot_h) * 16u * sizeof(float));
    const size_t bi_b = imma_align16(size_t(tot_h) * 16u * sizeof(int32_t));
    if (tot_h <= 0 || u32_b + sc_b + bi_b > (size_t(64) << 10)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* h_u32_p = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_p = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_bi_p = reinterpret_cast<int32_t*>(h_preq_sb + u32_b + sc_b);

    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = (R == 2) ? r2_layout : imma_musa_moe_subr2_layout();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, true, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums,
                h_u32_p, h_sc_p, h_bi_p,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit,
                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, false, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums,
                h_u32_p, h_sc_p, h_bi_p,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit,
                nullptr, 0, 0, nullptr, 0, 0,
                0.0f, 1.0f, 1.0f);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    if (imma_musa_moe_per32_down_r64_enabled()) {
        if (append_sh) {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, true>
                <<<dim3(info.n_embd / 64, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off,
                    shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, false>
                <<<dim3(info.n_embd / 64, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    nullptr, 0, nullptr, 1.0f);
        }
        return true;
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, true, serial_tile>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off,
                    shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, false, serial_tile>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    nullptr, 0, nullptr, 1.0f);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

// Wave X26-B: Fail-closed toggle enabling 2-deep weight prefetch in GU R16 subr2 kernel (0-ULP, default ON).
static inline bool imma_musa_moe_gu_r16_prefetch_enabled() noexcept { return true; }

// Wave X36-B: Fail-closed opt-in toggle enabling 128-slot Compact LPT Dedup Plan for R=16 U4 MoE (0-ULP).
// Default OFF after S80 b16_288/b16_16uniq A/B showed +2.8..+4.2 ms/beat regression from 1-CTA serial 16-token
// routing (~190 us/layer vs 16-CTA parallel route_top8_batch); retained opt-in.
static inline bool imma_musa_moe_r16_compact_plan_enabled() noexcept { return false; }

static inline bool imma_try_launch_moe_dedup_plan_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    if (!imma_musa_moe_r16_compact_plan_enabled()) return false;
    if (!do_inline_route || !inline_route || !inline_route->rl ||
        !inline_route->d_ids || !inline_route->d_wts) return false;
    if (inline_route->n_expert < 8 || inline_route->n_expert > 256) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 9 || n > 16 || rr != n * 8) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* plan = reinterpret_cast<ImmaCompactDedupPlan128*>(h_preq_sb + kImmaCompactDedupPlan128Offset);
    imma_u4_route_top8_and_compact_dedup_r16_kernel<<<1, 256, 0, st>>>(
        inline_route->rl, inline_route->n_expert, n,
        inline_route->d_ids, inline_route->d_wts, plan, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());

    const int sh_slots = (n + 1) >> 1;
    const int y_gu = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();
    const bool gu_prefetch_w = imma_musa_moe_gu_r16_prefetch_enabled();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (gu_prefetch_w) {
            if (run_sh_gu) {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<true, split_proj, true>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<false, split_proj, true>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        } else {
            if (run_sh_gu) {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<true, split_proj, false>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<false, split_proj, false>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (imma_musa_moe_down_prequant_enabled()) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
        if (tot_h > 0 && (u32_b + sc_b + su_b) <= kImmaCompactDedupPlan128Offset) {
            h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
            h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
            h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
            imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
                h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
                h_u32_preq, h_sc_preq, h_su_preq);
        }
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq);
            } else {
                imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr);
        } else {
            imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

// Wave X37-B: Fail-closed toggle enabling 4-Cluster kSubR=4 U4 MoE R=16 path (0-ULP, default ON).
static inline bool imma_musa_moe_r16_subr4_enabled() noexcept { return true; }

// Wave X41-C1: Fail-closed opt-in toggle for 1-pass SubR=4 U4 DOWN kernel (0 reloads, 2 barriers, default OFF).
static inline bool imma_musa_moe_r16_subr4_dn1p_enabled() noexcept { return false; }

// Wave X41-C1: Fail-closed opt-in toggle for 1x-weight-read native IMMA Shared Expert on R=16 (default OFF).
static inline bool imma_musa_moe_r16_sh_imma1x_enabled() noexcept { return false; }

#if defined(__MUSA_BUILD__)
static inline bool imma_try_launch_moe_dedup_subr4_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    if (!imma_musa_moe_r16_subr4_enabled()) return false;
    if (imma_musa_moe_subr2_layout() != 3u) return false;
    if (!imma_musa_moe_down_prequant_enabled()) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 9 || n > 16 || rr != n * 8) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    const int tot_h = rr + (append_sh ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
    if (tot_h <= 0 || (u32_b + sc_b + su_b) > (size_t(128) << 10)) return false;

    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }

    const bool use_sh_imma1x =
        imma_musa_moe_r16_sh_imma1x_enabled() &&
        run_sh_gu && append_sh &&
        (info.n_embd & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u;
    const bool use_dn1p = imma_musa_moe_r16_subr4_dn1p_enabled();

    const int sh_slots = (n + 3) >> 2;
    const bool fused_sh_gu = run_sh_gu && !use_sh_imma1x;
    const bool fused_sh_dn = append_sh && !use_sh_imma1x;
    const int y_gu = fused_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn = fused_sh_dn ? (rr + sh_slots) : rr;
    const bool gu_prefetch_w = imma_musa_moe_gu_r16_prefetch_enabled();

    if (use_sh_imma1x) {
        // Wave X41-C1: 1x-weight-read native IMMA Shared GU (32 CTAs x 128T) eliminates 4x Shared weight reread.
        imma_u4_shared_gate_up_swiglu_kernel<false, 2>
            <<<unsigned(info.n_ff >> 4), 128, 0, st>>>(
                reinterpret_cast<const uint4*>(sh_g),
                reinterpret_cast<const float*>(sh_g + sh_g_sc),
                reinterpret_cast<const uint32_t*>(sh_g + sh_g_su),
                reinterpret_cast<const uint4*>(sh_u),
                reinterpret_cast<const float*>(sh_u + sh_u_sc),
                reinterpret_cast<const uint32_t*>(sh_u + sh_u_su),
                cx.x_u32, cx.x_scales, cx.x_sums,
                sh_h, info.n_embd, info.n_ff, n,
                sh_cl, sh_gs, sh_us);
    }

    if (gu_prefetch_w) {
        if (fused_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<true, true>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<false, true>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    } else {
        if (fused_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<true, false>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<false, false>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    }

    auto* h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
    imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
        h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
        h_u32_preq, h_sc_preq, h_su_preq);

    if (use_sh_imma1x) {
        // Wave X41-C1: 1x-weight-read 4-Cluster native IMMA Shared DOWN (128 CTAs = 1.000 full wave!).
        const auto* sh_dn_base = static_cast<const uint8_t*>(shared_append->w_down->base);
        const auto* sh_dn_w = reinterpret_cast<const uint4*>(sh_dn_base);
        const auto* sh_dn_sc = reinterpret_cast<const float*>(sh_dn_base + shared_append->w_down->scales_off);
        const auto* sh_dn_su = reinterpret_cast<const uint32_t*>(sh_dn_base + shared_append->w_down->wsums_off);
        if (n == 16) {
            imma_u4_c64_souter_decode_n8_kernel<2, true>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    h_u32_preq + size_t(rr) * 128u, h_sc_preq + rr, h_su_preq + rr,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        } else {
            imma_u4_c64_souter_decode_n8_kernel<2, false>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    h_u32_preq + size_t(rr) * 128u, h_sc_preq + rr, h_su_preq + rr,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        }
    }

    if (use_dn1p) {
        if (fused_sh_dn) {
            imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel<true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_out, shared_append->down_scale,
                    h_u32_preq, h_sc_preq, h_su_preq);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel<false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, 1.0f,
                    h_u32_preq, h_sc_preq, h_su_preq);
        }
    } else if (fused_sh_dn) {
        imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel<true>
            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                d_slots_layer, ids_use, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_out, shared_append->down_scale,
                h_u32_preq, h_sc_preq, h_su_preq);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel<false>
            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                d_slots_layer, ids_use, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, 1.0f,
                h_u32_preq, h_sc_preq, h_su_preq);
    }
    return true;
}
#endif


// Wave R10-A2: Fail-closed SUB_R selector for HIP R16 MoE dedup (2 or 4; default 4 on HIP, 2 on non-HIP).
static inline int imma_rocm_moe_r16_subr() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    return 4;
#else
    return 2;
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R16-B: Fail-closed opt-in toggle for HIP R16 MoE PerGroup32 H fusion.
// Defaults to OFF on RX 6800 (128 MiB Infinity Cache absorbs h_buf; 512-dim pure dp4a wins by +1.7 ms/step);
// set [collapsed-switch]=1 to opt into higher-precision per-32 H quantization.

static inline bool imma_rocm_moe_r16_per32_h_enabled() noexcept { return false; }
#endif

// Wave X18-A + Wave R5-B + Wave R10-A: Dedicated R=16 U4 MoE dedup launcher (n in [9..16], rr = n*8 <= 128).
// Kept outside imma_launch_moe_dedup_rN so legacy launch-set audits stay 100% undisturbed.
static inline void imma_launch_moe_dedup_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
#if defined(__MUSA_BUILD__)
    if (imma_try_launch_moe_dedup_plan_r16(
            d_slots_layer, info, cx, inline_route, do_inline_route,
            shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
            clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, st)) {
        return;
    }
    if (imma_try_launch_moe_dedup_subr4_r16(
            d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
            shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
            clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, st)) {
        return;
    }
#endif
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int sub_r = imma_rocm_moe_r16_subr();
    const int sh_rows_gu = (sh_n_ff == 256) ? (2 * sub_r) : sub_r;
    const int sh_slots_gu = (n + sh_rows_gu - 1) / sh_rows_gu;
    const int sh_slots_dn = (n + sub_r - 1) / sub_r;
    const int y_gu = run_sh_gu ? (rr + sh_slots_gu) : rr;
    const int y_dn = append_sh ? (rr + sh_slots_dn) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R16-B: HIP R16 PerGroup32 H fast path (0 quant_h512 launches, 0 h_buf FP32 round-trip).
    if (imma_rocm_moe_r16_per32_h_enabled() &&
        n > 0 && n <= 16 && rr > 0 && rr <= 128 &&
        info.n_ff == 512 && (info.n_embd & 127) == 0 && info.n_embd > 0 &&
        (run_sh_gu == append_sh) &&
        (!append_sh || (shared_append && shared_append->w_down &&
                        shared_append->sh_out &&
                        (sh_n_ff == 512 || sh_n_ff == 256)))) {
        const int tot_h = rr + ((run_sh_gu || append_sh) ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 128u * sizeof(uint32_t));
        const size_t sc_b = imma_align16(size_t(tot_h) * 16u * sizeof(float));
        const size_t bi_b = imma_align16(size_t(tot_h) * 16u * sizeof(int32_t));
        int dev_p32 = 0;
        uint8_t* h_p32_sb = (tot_h > 0 && (u32_b + sc_b + bi_b <= (size_t(128) << 10)) &&
                             cudaGetDevice(&dev_p32) == cudaSuccess)
                                ? imma_moe_h_preq_scratch(dev_p32, st)
                                : nullptr;
        if (h_p32_sb) {
            auto* h_u32_p = reinterpret_cast<uint32_t*>(h_p32_sb);
            auto* h_sc_p = reinterpret_cast<float*>(h_p32_sb + u32_b);
            auto* h_bi_p = reinterpret_cast<int32_t*>(h_p32_sb + u32_b + sc_b);
            auto launch_gu_p32 = [&](auto tag_sp, auto tag_sr) {
                constexpr bool split_proj = decltype(tag_sp)::value;
                constexpr int kSR = decltype(tag_sr)::value;
                if (run_sh_gu) {
                    imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel<true, split_proj, kSR>
                        <<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, ids_use,
                            cx.x_u32, cx.x_scales, cx.x_sums,
                            h_u32_p, h_sc_p, h_bi_p,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                            sh_cl, sh_gs, sh_us, sh_n_ff);
                } else {
                    imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel<false, split_proj, kSR>
                        <<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, ids_use,
                            cx.x_u32, cx.x_scales, cx.x_sums,
                            h_u32_p, h_sc_p, h_bi_p,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0,
                            0.0f, 1.0f, 1.0f, 512);
                }
            };
            auto dispatch_gu_p32 = [&](auto tag_sr) {
                if (layout & 1u) launch_gu_p32(std::true_type{}, tag_sr);
                else launch_gu_p32(std::false_type{}, tag_sr);
            };
            if (sub_r == 4) dispatch_gu_p32(std::integral_constant<int, 4>{});
            else dispatch_gu_p32(std::integral_constant<int, 2>{});

            auto launch_dn_p32 = [&](auto tag_st, auto tag_sr) {
                constexpr bool serial_tile = decltype(tag_st)::value;
                constexpr int kSR = decltype(tag_sr)::value;
                if (append_sh) {
                    imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel<true, serial_tile, kSR>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                            info.down_off, info.d_scales_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off,
                            shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                } else {
                    imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel<false, serial_tile, kSR>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                            info.down_off, info.d_scales_off, info.n_embd, n, rr,
                            nullptr, 0, nullptr, 1.0f, 512);
                }
            };
            auto dispatch_dn_p32 = [&](auto tag_sr) {
                if (layout & 2u) launch_dn_p32(std::true_type{}, tag_sr);
                else launch_dn_p32(std::false_type{}, tag_sr);
            };
            if (sub_r == 4) dispatch_dn_p32(std::integral_constant<int, 4>{});
            else dispatch_dn_p32(std::integral_constant<int, 2>{});
            return;
        }
    }
#endif
    bool gu_prefetch_w = true;
#if defined(__MUSA_BUILD__)
    gu_prefetch_w = imma_musa_moe_gu_r16_prefetch_enabled();
#endif
    auto launch_gu = [&](auto tag_sp, auto tag_sr, auto tag_pf) {
        constexpr bool split_proj = decltype(tag_sp)::value;
        constexpr int kSR = decltype(tag_sr)::value;
        constexpr bool kPrefetchW = decltype(tag_pf)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, split_proj, kSR, kPrefetchW>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<false, split_proj, kSR, kPrefetchW>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
        }
    };
    auto dispatch_gu = [&](auto tag_sr) {
        auto go = [&](auto tag_sp) {
            if (gu_prefetch_w) launch_gu(tag_sp, tag_sr, std::true_type{});
            else launch_gu(tag_sp, tag_sr, std::false_type{});
        };
        if (layout & 1u) go(std::true_type{});
        else go(std::false_type{});
    };
    if (sub_r == 4) dispatch_gu(std::integral_constant<int, 4>{});
    else dispatch_gu(std::integral_constant<int, 2>{});

    int dev_preq = 0;
    uint8_t* h_preq_sb = (imma_musa_moe_down_prequant_enabled() && cudaGetDevice(&dev_preq) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (h_preq_sb) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
        h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
        h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
        imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
            h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff, ids_use);
    }
    auto launch_down = [&](auto tag_st, auto tag_sr) {
        constexpr bool serial_tile = decltype(tag_st)::value;
        constexpr int kSR = decltype(tag_sr)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, serial_tile, true, kSR>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff);
            } else {
                imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<false, serial_tile, true, kSR>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq, 512);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, serial_tile, false, kSR>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr, sh_n_ff);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<false, serial_tile, false, kSR>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr, 512);
        }
    };
    auto dispatch_down = [&](auto tag_sr) {
        if (layout & 2u) launch_down(std::true_type{}, tag_sr);
        else launch_down(std::false_type{}, tag_sr);
    };
    if (sub_r == 4) dispatch_down(std::integral_constant<int, 4>{});
    else dispatch_down(std::integral_constant<int, 2>{});
}

inline void check_tp3_plan_launch(const char* operation) {
    if (const auto error = cudaGetLastError(); error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

template <int R>
static inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,
                                            const ImmaU4ExpertLayer& info,
                                            const ImmaCompactX& cx,
                                            const int32_t* ids_use,
                                            const ImmaU4InlineRoute* inline_route,
                                            bool do_inline_route,
                                            const ImmaU4SharedAppend* shared_append,
                                            bool append_sh,
                                            bool run_sh_gu,
                                            float* h_buf,
                                            float* d_buf,
                                            int n,
                                            int rr,
                                            float clamp_limit,
                                            const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
                                            const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
                                            float* sh_h, float sh_cl, float sh_gs, float sh_us,
                                            cudaStream_t st, bool gu_only = false,
                                            const RocmRouteSlot* plan = nullptr) {
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    // Wave L5: Pre-route Top-8 in lightweight n-CTA kernel, then run dedup_gu with INLINE_TOP8 = false
    // so duplicate CTAs early-exit immediately on 64B d_ids without 16x __syncthreads() or Top-8 VGPR bloat!
    // Wave M5-B2: Opt-in [collapsed-switch]=1 tests 0-extra-SMEM double-buffered inline Top-8 for R==2.
    const unsigned r2_layout = R == 2 && n == 2 && rr == 16 && info.n_embd == 2048 && info.n_ff == 512
        ? imma_musa_moe_r2_layout() : 0u;
    if (R == 2 && do_inline_route && imma_musa_moe_dedup_inline_route_enabled()) {
        if constexpr (R == 2) {
            imma_launch_moe_dedup_gu_inline_r2(
                d_slots_layer, info, cx, inline_route, run_sh_gu, h_buf,
                n, rr, y_gu, clamp_limit,
                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, st, (r2_layout & 1u) != 0u, sh_n_ff);
        }
    } else {
        if (do_inline_route) {
            imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
                inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
        }
        // R==3: per32 kernels support only R in {2,4,8}; skip via compile-time guard.
        if constexpr (R != 3) {
            if (imma_try_launch_moe_dedup_per32<R>(
                    d_slots_layer, info, cx, ids_use, shared_append, append_sh, run_sh_gu,
                    d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_cl, sh_gs, sh_us, r2_layout, gu_only, st)) {
                return;
            }
        }
        if constexpr (R >= 3) {
            if (imma_musa_moe_dedup_subr2_enabled()) {
                imma_launch_moe_dedup_subr2_compute<R>(
                    d_slots_layer, info, cx, ids_use, shared_append, append_sh, run_sh_gu,
                    h_buf, d_buf, n, rr, y_gu, y_dn, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
                return;
            }
        }
        const bool use_256cta_lpt = (R == 2) && imma_musa_moe_256cta_lpt_enabled();
        const int gy_gu = (use_256cta_lpt && run_sh_gu && y_gu == 17) ? 16 : y_gu;
        constexpr bool gu_r4_lowvgpr_on = false;
        auto launch_gu = [&](auto tag) {
            constexpr bool split_proj = decltype(tag)::value;
            if constexpr (R == 4 && !split_proj) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool gu_r4_fullsmem_on = true;
#else
                constexpr bool gu_r4_fullsmem_on = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool gu_r4_splitsp_on = true;
#else
                constexpr bool gu_r4_splitsp_on = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr int gu_r4_fs_lv64 = 2;
#else
                constexpr int gu_r4_fs_lv64 = 0;
#endif
                constexpr bool gu_r4_serial_on = false;
                constexpr bool gu_r4_epi2_on = false;
                constexpr bool gu_r4_mt2_on = false;
                if (gu_r4_fullsmem_on) {
                    if (gu_r4_splitsp_on) {
                        if (gu_r4_fs_lv64 == 1) {
                            if (run_sh_gu) {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); }
                            } else {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); }
                            }
                        } else if (gu_r4_fs_lv64 == 2) {
                            constexpr bool gu_r4_fs_pf_gu = false;
                            if (gu_r4_fs_pf_gu) {
                                if (run_sh_gu) {
                                    if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); }
                                } else {
                                    if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); }
                                }
                            } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                constexpr bool gu_r4_pf_meta = true;
#else
                                constexpr bool gu_r4_pf_meta = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                const bool gu_r4_mt2_ok = gu_r4_mt2_on && info.n_ff == 512 && (!run_sh_gu || sh_n_ff == 512);
#else
                                const bool gu_r4_mt2_ok = false;
#endif
                                if (gu_r4_pf_meta) {
                                    if (plan && !gu_r4_serial_on && !gu_r4_epi2_on && !gu_r4_mt2_ok) {
                                        auto launch_planned = [&](auto shared) {
                                            imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<decltype(shared)::value, false, false, true>
                                                <<<dim3(16, y_gu), 256, 0, st>>>(
                                                    d_slots_layer, plan, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                                        };
                                        if (run_sh_gu) launch_planned(std::true_type{});
                                        else launch_planned(std::false_type{});
                                        check_tp3_plan_launch("TP3 planned GU launch failed");
                                        return;
                                    }
                                    if (run_sh_gu) {
                                        if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { if (gu_r4_epi2_on && !gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_epi2_kernel<true, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { if (gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_mt2_kernel<true, false, false, true><<<dim3(8, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } } }
                                    } else {
                                        if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { if (gu_r4_epi2_on && !gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_epi2_kernel<false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { if (gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_mt2_kernel<false, false, false, true><<<dim3(8, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } } }
                                    }
                                } else if (run_sh_gu) {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); }
                            } else {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); }
                                }
                            }
                        } else if (run_sh_gu) {
                            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, false, false, false, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                d_slots_layer, nullptr, 0,
                                const_cast<int32_t*>(ids_use), nullptr,
                                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                        } else {
                            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, false, false, false, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                d_slots_layer, nullptr, 0,
                                const_cast<int32_t*>(ids_use), nullptr,
                                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
                        }
                    } else if (run_sh_gu) {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, false, false, false, true, false><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, false, false, false, true, false><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
                    }
                    return;
                }
                if (gu_r4_lowvgpr_on) {
                    if (run_sh_gu) {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
                    }
                    return;
                }
            }
            if (run_sh_gu) {
                if (gy_gu < y_gu) {
                    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, split_proj, true><<<dim3(16, gy_gu), 256, 0, st>>>(
                        d_slots_layer, nullptr, 0,
                        const_cast<int32_t*>(ids_use), nullptr,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, y_gu);
                } else {
                    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, split_proj, false><<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, nullptr, 0,
                        const_cast<int32_t*>(ids_use), nullptr,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, 0);
                }
            } else {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, split_proj><<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512, y_gu);
            }
        };
        if constexpr (R == 2) {
            if (r2_layout & 1u) launch_gu(std::true_type{});
            else launch_gu(std::false_type{});
        } else {
            launch_gu(std::false_type{});
        }
    }
    if constexpr (R == 2) {
        if (gu_only) return;
    }
    // R==3: down_r64 kernel supports only R in {2,4,8}; skip via compile-time guard.
    if constexpr (R != 3) {
        if (imma_musa_moe_dedup_down_r64_enabled() &&
            imma_launch_moe_dedup_down_r64<R>(
                d_slots_layer, info, ids_use, shared_append, append_sh,
                h_buf, d_buf, n, rr, st)) {
            return;
        }
    }
    if constexpr (R == 2) {
        if (imma_try_launch_moe_dedup_down_fast_inline_r2(
                d_slots_layer, info, ids_use, shared_append, append_sh,
                h_buf, d_buf, n, rr, y_dn, sh_n_ff, r2_layout, st)) {
            return;
        }
    }
    uint32_t* h_u32_preq_r2 = nullptr;
    float* h_sc_preq_r2 = nullptr;
    uint32_t* h_su_preq_r2 = nullptr;
    if constexpr (R == 2 || R == 4) {
        if (R == 2 || imma_rocm_moe_r4_prequant_enabled()) {
            (void)imma_maybe_prequant_h512_r2(
                h_buf, shared_append, append_sh, n, rr, st,
                &h_u32_preq_r2, &h_sc_preq_r2, &h_su_preq_r2);
        }
    }
    const bool use_256cta_lpt_dn = (R == 2) && imma_musa_moe_256cta_lpt_enabled();
    const int gy_dn = (use_256cta_lpt_dn && append_sh && y_dn == 17) ? 16 : y_dn;
    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if constexpr (R == 2 || R == 4) {
            if (h_u32_preq_r2) {
                if (append_sh) {
                    if (gy_dn < y_dn) {
                        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, true, true>
                            <<<dim3(info.n_embd / 128, gy_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, y_dn);
                    } else if (!serial_tile && y_dn == 17 && (info.n_embd == 2048) && (imma_musa_moe_2bx_136_mode() & 2)) {
                        imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_2bx136_kernel<<<dim3(8, 17), 256, 0, st>>>(
                            d_slots_layer, ids_use, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                            shared_append->sh_out, shared_append->down_scale,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff);
                    } else if (!serial_tile && y_dn == 17 && (info.n_embd == 2048) && imma_musa_moe_persist128_enabled()) {
                        imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_persist128_kernel<<<128u, 256, 0, st>>>(
                            d_slots_layer, ids_use, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                            shared_append->sh_out, shared_append->down_scale,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, y_dn);
                    } else {
                        if (!serial_tile && imma_musa_moe_down_batch_red_enabled()) {
                            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, false, true, false, true>
                                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    static_cast<const uint8_t*>(shared_append->w_down->base),
                                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                    h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, 0);
                        } else {
                            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, true, false, false>
                                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    static_cast<const uint8_t*>(shared_append->w_down->base),
                                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                    h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, 0);
                        }
                    }
                } else {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, serial_tile, true>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            nullptr, 0, 0, nullptr, nullptr, 1.0f,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, 512, y_dn);
                }
                return;
            }
        }
        if constexpr (R == 4 && !serial_tile) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr bool down_r4_parq_on = true;
#else
            constexpr bool down_r4_parq_on = false;
#endif
            constexpr bool down_r4_pf4_on = false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr int down_r4_lv64 = 1;
#else
            constexpr int down_r4_lv64 = 0;
#endif
            if (down_r4_parq_on) {
                if (down_r4_lv64 == 1) {
                    constexpr bool down_r4_pf_meta = false;
                    constexpr bool down_r4_sc_on = false;
                    // DOWN_R4_SC is intentionally limited to LV64==1 and 64-row-aligned shapes.
                    if (down_r4_sc_on && (info.n_embd % 64) == 0) {
                        if (down_r4_pf_meta) {
                            if (append_sh) {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<true, true, true><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    static_cast<const uint8_t*>(shared_append->w_down->base),
                                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                            } else {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<false, true, true><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                            }
                        } else if (append_sh) {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<true, true, false><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                        } else {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<false, true, false><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                        }
                        return;
                    }
                    if (down_r4_pf_meta) {
                        if (append_sh) {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<true, true, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                        } else {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<false, true, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                        }
                    } else {
                        auto launch_lv64 = [&](const auto* routes) {
                            if (append_sh) {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<true, true, false>
                                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                        d_slots_layer, routes, h_buf, d_buf,
                                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                        static_cast<const uint8_t*>(shared_append->w_down->base),
                                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                            } else {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<false, true>
                                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                        d_slots_layer, routes, h_buf, d_buf,
                                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                        nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                            }
                        };
                        if (plan) {
                            launch_lv64(plan);
                            check_tp3_plan_launch("TP3 planned DOWN launch failed");
                        } else launch_lv64(ids_use);
                    }
                    return;
                }
                if (down_r4_lv64 == 2) {
                    if (append_sh) {
                        imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<true, false>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<false, false>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                    }
                    return;
                }
                if (down_r4_pf4_on) {
                    if (append_sh) {
                        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, false, false, false, false, true, true>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                nullptr, nullptr, nullptr, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, false, false, false, false, true, true>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f,
                                nullptr, nullptr, nullptr, 512);
                    }
                    return;
                }
                if (append_sh) {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, false, false, false, false, true, false>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                            nullptr, nullptr, nullptr, sh_n_ff);
                } else {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, false, false, false, false, true, false>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            nullptr, 0, 0, nullptr, nullptr, 1.0f,
                            nullptr, nullptr, nullptr, 512);
                }
                return;
            }
        }
        if (append_sh) {
            if (gy_dn < y_dn) {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, false, true>
                    <<<dim3(info.n_embd / 128, gy_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        nullptr, nullptr, nullptr, sh_n_ff, y_dn);
            } else {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, false, false>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        nullptr, nullptr, nullptr, sh_n_ff, 0);
            }
        } else {
            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, serial_tile, false, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr, 512, y_dn);
        }
    };
    if constexpr (R == 2) {
        if (r2_layout & 2u) launch_down(std::true_type{});
        else launch_down(std::false_type{});
    } else {
        launch_down(std::false_type{});
    }
}

// ============================================================================
// Wave K (Roads 2B + 3 + 4B): 32-CTA x 512T Single-Launch Micro-Mega U4 MoE
//   - Strictly grid == 32 (16,384 threads -> saturates all 32 mp_21 MPs, deadlock-free!)
//   - slot = blockIdx.x >> 2 (8 routed experts), sub = blockIdx.x & 3 (4 CTAs/expert)
//   - Phase 0: Inline Top-8 softmax routing + load sx[512]
//   - Phase 1: 4 CTAs x 128 rows/CTA Gate + Up + SwiGLU (2x uint4 double-buffer) -> h_buf[slot]
//   - Barrier: 4-CTA cache-line-aligned slot_bar[slot * 16] atomicAdd (1.97 us on mp_21;
//              pre-cleared by 33-CTA Router CTA 0 for 100% MUSA Graph replay idempotency!)
//   - Phase 2A: 4 CTAs x 512 rows/CTA Routed Down (inline q512 + 2x uint4 double-buffer) -> d_buf[slot]
//   - Phase 2B: 32 CTAs x 64 rows/CTA Shared_DOWN (b64 = blockIdx.x, Split-K=2) -> sh_out
//   - Zero local arrays -> 0 B/thread LMEM!
// ============================================================================
__global__ void __launch_bounds__(512)
imma_u4_moe_micro_mega_32cta_512_kernel(const void* const* __restrict__ d_slots_layer,
                                        const float* __restrict__ rl, int n_expert,
                                        int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ x_scales,
                                        const uint32_t* __restrict__ x_sums,
                                        float* __restrict__ h_buf,
                                        float* __restrict__ d_buf,
                                        size_t gate_off, size_t up_off,
                                        size_t gu_scales_off, size_t gu_wsums_off,
                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                        float clamp_limit,
                                        const uint8_t* __restrict__ sh_down_base,
                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                        const float* __restrict__ sh_h_buf,
                                        float* __restrict__ sh_out, float sh_d_scale,
                                        uint32_t* __restrict__ slot_bar) {
    // Strictly requires gridDim.x == 32, blockDim.x == 512, n_embd == 2048, n_ff == 512, n_used == 8.
    const int blk = int(blockIdx.x);
    const int slot = blk >> 2;  // 0..7
    const int sub = blk & 3;    // 0..3
    const int tid = int(threadIdx.x);

    __shared__ uint32_t sx[512];
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    __shared__ int32_t s_ti[8];
    __shared__ int32_t s_eid;

    // Phase 0: 512T coalesced sx[512] load + exact inline Top-8 softmax routing
    sx[tid] = x_u32[tid];
    {
        float v0 = -3.4e38f, v1 = -3.4e38f;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (tid < 128) {
            if (tid < n_expert) {
                v0 = rl[tid];
                k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
            }
            if (tid + 128 < n_expert) {
                v1 = rl[tid + 128];
                k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
            }
        }
        auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
        for (int j = 0; j < 8; ++j) {
            if (tid < 128) sk[tid] = mx2(k0, k1);
            __syncthreads();
            if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
            __syncthreads();
            if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
            __syncthreads();
            if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
            __syncthreads();
            const uint64_t win = mx2(sk[0], sk[1]);
            const int win_id = 255 - int(win & 0xFFu);
            if (tid == 0) s_ti[j] = win_id;
            if (tid < 128) {
                if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
            }
            __syncthreads();
        }
        if (blk == 0) {
            if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
            __syncthreads();
            if (tid < 8) {
                const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                  ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                const float denom = fmaxf(sum, 6.103515625e-5f);
                d_ids[tid] = s_ti[tid];
                d_wts[tid] = s_e[tid] / denom;
            }
        }
        if (tid == 0) s_eid = s_ti[slot];
        __syncthreads();
    }

    const int eid = s_eid;
    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    float* h_row_ptr = h_buf + size_t(slot) * 512u;
    float* d_row_ptr = d_buf + size_t(slot) * 2048u;

    const int half = tid >> 8;     // 0..1
    const int l256 = tid & 255;    // 0..255
    const int k4 = l256 & 3;       // 0..3

    // Phase 1: Routed Gate + Up + SwiGLU (each CTA computes 2 b64 blocks = 128 rows of this expert)
    if (exp_base) {
        const uint8_t* g_ptr = exp_base + gate_off;
        const uint8_t* u_ptr = exp_base + up_off;
        const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
        const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);

        const int b64_gu = sub * 2 + half; // 0..7 -> 512 rows across 4 CTAs
        const size_t w_base = size_t(b64_gu) * 16u * 256u + size_t(l256);

        unsigned int ag = 0u, au = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const size_t o = w_base + size_t(kt) * 256u;
            const uint4 g_cur = wg_u4[o];
            const uint4 u_cur = wu_u4[o];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
            ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
            ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
            ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
            au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
            au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
            au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
            au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        }
        ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
        if (k4 == 0) {
            const int row = b64_gu * 64 + (l256 >> 2);
            const uint32_t xsu = x_sums[0];
            const float xs = x_scales[0];
            const int32_t sg_i = int32_t(ag - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(au - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wg_sc[row] * xs);
            float uv = float(su_i) * (wu_sc[row] * xs);
            if (clamp_limit > 0.0f) {
                gv = fminf(gv, clamp_limit);
                uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
            }
            h_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }

    // 4-CTA local slot micro-barrier (64B cache-line aligned slot_bar[slot * 16]).
    // Verified on mp_21: single-thread (tid == 0) enter+exit __musa_barrier_slc() + atomicAdd is 3.92 us
    // (putting __musa_barrier_slc() outside tid==0 issued 32,768 flushes/layer and cost +516 us!).
    // Adding 8-tick (~0.64 us) clock64() backoff inside the L2 spin prevents atomic storms stalling slow peers.
    __syncthreads();
    if (tid == 0) {
#if defined(__MUSA_BUILD__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
        atomicAdd(&slot_bar[slot * 16], 1u);
        while (atomicAdd(&slot_bar[slot * 16], 0u) < 4u) {
#if defined(__MUSA_BUILD__)
            const long long t0 = clock64();
            while (clock64() - t0 < 8LL) { asm volatile("" ::: "memory"); }
#endif
        }
#if defined(__MUSA_BUILD__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
    }
    __syncthreads();

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    // Phase 2A: Routed Down (each CTA quantizes h_buf[slot] once and computes 512 rows = 4 rounds x 128 rows)
    if (exp_base) {
        float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float am = 0.0f;
        if (tid < 128) {
            const volatile float* vh = h_row_ptr + tid * 4;
            v0.x = vh[0];
            v0.y = vh[1];
            v0.z = vh[2];
            v0.w = vh[3];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
        const float row_amax = u4_block_max_512_shfl(am, s_wmax);
        const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < 128) {
            if (row_amax > 0.0f) {
                sh[tid] = u4_pack4_u8(v0, hinv, lsum);
            } else {
                sh[tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
        const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);

        const uint8_t* d_ptr = exp_base + down_off;
        const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int b64_dn = sub * 8 + p * 2 + half; // 32 b64 blocks total across 4 CTAs = 2048 rows
            const uint4* wp = wd_u4 + size_t(b64_dn) * 4u * 256u + size_t(l256);
            unsigned int acc = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 w_nxt{};
                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
                const uint32_t* xp = sh + kt * 32 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
                acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
                acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
                acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
                w_cur = w_nxt;
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            if (k4 == 0) {
                const int row = b64_dn * 64 + (l256 >> 2);
                const int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
                d_row_ptr[row] = float(sd) * (wd_sc[row] * hsc);
            }
        }
    }

    // Phase 2B: Piggybacked Shared_DOWN (32 CTAs x 64 rows/CTA = 2048 rows, Split-K=2 -> 0 extra launch!)
    __syncthreads();
    {
        float4 sv0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float sam = 0.0f;
        if (tid < 128) {
            sv0 = reinterpret_cast<const float4*>(sh_h_buf)[tid];
            sam = fmaxf(fmaxf(fabsf(sv0.x), fabsf(sv0.y)), fmaxf(fabsf(sv0.z), fabsf(sv0.w)));
        }
        const float sh_amax = u4_block_max_512_shfl(sam, s_wmax);
        const float sh_sc = (sh_amax > 0.0f) ? (sh_amax * (1.0f / 127.0f)) : 0.0f;
        const float sh_inv = (sh_amax > 0.0f) ? (127.0f / sh_amax) : 0.0f;
        uint32_t slsum = 0u;
        if (tid < 128) {
            if (sh_amax > 0.0f) {
                sh[tid] = u4_pack4_u8(sv0, sh_inv, slsum);
            } else {
                sh[tid] = 0x80808080u;
                slsum = 4u * 128u;
            }
        }
        const uint32_t sh_su = u4_block_sum_512_shfl(slsum, s_wsum);

        const uint4* wsd = reinterpret_cast<const uint4*>(sh_down_base);
        const float* wsd_sc = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off);
        const uint32_t* wsd_sum = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off);
        const uint4* wp = wsd + size_t(blk) * 4u * 256u + size_t(l256);

        const int kt_beg = half * 2;
        const int kt_end = kt_beg + 2;
        unsigned int acc = 0u;
        uint4 w_cur = wp[size_t(kt_beg) * 256u];
#pragma unroll 1
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < kt_end) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sh + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
            w_cur = w_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        __shared__ unsigned int sp_sh[64];
        if (half == 1 && k4 == 0) sp_sh[l256 >> 2] = acc;
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int col = l256 >> 2;
            const int row = blk * 64 + col;
            const uint32_t tot = acc + sp_sh[col];
            const int32_t sd = int32_t(tot - (wsd_sum[row] << 7) - (sh_su << 3) + (512u << 10));
            sh_out[row] = float(sd) * (wsd_sc[row] * sh_d_scale * sh_sc);
        }
    }
}

// ============================================================================
// Wave K (Road 2B Full): Zero-Barrier 1-CTA-per-(tok,slot) Fused U4 MoE Kernel
//   for n in 2..4 (W2/W4 speculative verify & B=4/8 Tik-Tok beats, 18..36 CTAs):
//   - Each CTA owns 1 complete routed expert (or 1 shared expert when blk >= rr):
//     Gate + Up + SwiGLU (512 rows -> SMEM s_h[512]) -> inline q512 (SMEM sh[128])
//     -> complete Down (2048 rows -> d_buf[blk] or sh_out[tok]) in ONE launch!
//   - ZERO inter-CTA barriers, ZERO atomics, ZERO h_buf/sh_h_buf DRAM traffic, 0 B/thread LMEM!
// ============================================================================
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(512)
imma_u4_moe_zero_bar_fused_512_kernel(const void* const* __restrict__ d_slots_layer,
                                      const float* __restrict__ rl, int n_expert,
                                      int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ d_buf,
                                      size_t gate_off, size_t up_off,
                                      size_t gu_scales_off, size_t gu_wsums_off,
                                      size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                      int rr, float clamp_limit,
                                      const uint8_t* __restrict__ sh_g_base,
                                      size_t sh_g_sc_off, size_t sh_g_su_off,
                                      const uint8_t* __restrict__ sh_u_base,
                                      size_t sh_u_sc_off, size_t sh_u_su_off,
                                      const uint8_t* __restrict__ sh_d_base,
                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                      float* __restrict__ sh_out,
                                      float sh_cl, float sh_gs, float sh_us, float sh_ds) {
    // Strictly requires blockDim.x == 512, n_embd == 2048, n_ff == 512, n_used == 8.
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (blk >= rr);
    const int tok = is_sh ? (blk - rr) : (blk >> 3);
    const int slot = is_sh ? 0 : (blk & 7);

    __shared__ uint32_t sx[512];
    __shared__ float s_h[512];
    __shared__ uint32_t sh[128];
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    __shared__ int32_t s_ti[8];
    __shared__ int32_t s_eid;

    // Phase 0: Coalesced 512T load of tok's compact U8 input + optional exact inline Top-8 routing
    sx[tid] = x_u32[size_t(tok) * 512u + size_t(tid)];
    if constexpr (INLINE_TOP8) {
        if (!is_sh) {
            const float* rl_row = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = rl_row[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = rl_row[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t a, uint64_t b) { return (a > b) ? a : b; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sk[0], sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (slot == 0) {
                if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                      ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[tok * 8 + tid] = s_ti[tid];
                    d_wts[tok * 8 + tid] = s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = s_ti[slot];
        }
    } else {
        if (!is_sh && tid == 0) s_eid = d_ids[blk];
    }
    __syncthreads();

    const uint8_t *g_ptr = nullptr, *u_ptr = nullptr, *d_ptr = nullptr;
    size_t g_sc_off = 0u, g_su_off = 0u, u_sc_off = 0u, u_su_off = 0u, dn_sc_off = 0u, dn_su_off = 0u;
    float gs = 1.0f, us = 1.0f, ds = 1.0f, cl = clamp_limit;
    float* out_ptr = nullptr;
    if (is_sh) {
        g_ptr = sh_g_base; g_sc_off = sh_g_sc_off; g_su_off = sh_g_su_off;
        u_ptr = sh_u_base; u_sc_off = sh_u_sc_off; u_su_off = sh_u_su_off;
        d_ptr = sh_d_base; dn_sc_off = sh_d_sc_off; dn_su_off = sh_d_su_off;
        gs = sh_gs; us = sh_us; ds = sh_ds; cl = sh_cl;
        out_ptr = sh_out + size_t(tok) * 2048u;
    } else {
        if (s_eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        if (!exp_base) return;
        g_ptr = exp_base + gate_off; g_sc_off = gu_scales_off; g_su_off = gu_wsums_off;
        u_ptr = exp_base + up_off;   u_sc_off = gu_scales_off; u_su_off = gu_wsums_off;
        d_ptr = exp_base + down_off; dn_sc_off = d_scales_off; dn_su_off = d_wsums_off;
        out_ptr = d_buf + size_t(blk) * 2048u;
    }

    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    const float xs = x_scales[tok];
    const uint32_t xsu = x_sums[tok];

    // Phase 1: Complete Gate + Up + SwiGLU (512 rows = 4 rounds x 2 halves x 64 rows -> SMEM s_h[512])
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);

#pragma unroll 1
    for (int round = 0; round < 4; ++round) {
        const int b64_gu = round * 2 + half;
        const size_t w_base = size_t(b64_gu) * 16u * 256u + size_t(l256);
        unsigned int ag = 0u, au = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const size_t o = w_base + size_t(kt) * 256u;
            const uint4 g_cur = wg_u4[o];
            const uint4 u_cur = wu_u4[o];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
            ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
            ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
            ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
            au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
            au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
            au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
            au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        }
        ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
        if (k4 == 0) {
            const int row = b64_gu * 64 + (l256 >> 2);
            const int32_t sg_i = int32_t(ag - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(au - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wg_sc[row] * gs * xs);
            float uv = float(su_i) * (wu_sc[row] * us * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            s_h[row] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }
    __syncthreads();

    // Phase 2: In-SMEM quantization of s_h[512] -> sh[128] + Complete Down (2048 rows, 2x uint4 double-buffer)
    float4 hv0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float ham = 0.0f;
    if (tid < 128) {
        hv0 = reinterpret_cast<const float4*>(s_h)[tid];
        ham = fmaxf(fmaxf(fabsf(hv0.x), fabsf(hv0.y)), fmaxf(fabsf(hv0.z), fabsf(hv0.w)));
    }
    const float row_amax = u4_block_max_512_shfl(ham, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (tid < 128) {
        if (row_amax > 0.0f) {
            sh[tid] = u4_pack4_u8(hv0, hinv, lsum);
        } else {
            sh[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
    }
    const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + dn_sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + dn_su_off);

#pragma unroll 1
    for (int round = 0; round < 16; ++round) {
        const int b64_dn = round * 2 + half;
        const uint4* wp = wd_u4 + size_t(b64_dn) * 4u * 256u + size_t(l256);
        unsigned int acc = 0u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sh + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
            w_cur = w_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (k4 == 0) {
            const int row = b64_dn * 64 + (l256 >> 2);
            const int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
            out_ptr[row] = float(sd) * (wd_sc[row] * ds * hsc);
        }
    }
}

