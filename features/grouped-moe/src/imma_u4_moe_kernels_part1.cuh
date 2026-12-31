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


