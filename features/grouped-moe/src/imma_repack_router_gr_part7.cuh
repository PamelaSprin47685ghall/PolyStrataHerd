template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_qtr0(const float* __restrict__ x, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    static_assert(R == 3 || R == 4, "inline_quant_fp32_2048_rN_qtr0 supports R in {3, 4}");
    const int tid = int(threadIdx.x);
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;

#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, rbuf.wmax);
        // Convergent WAR barrier before reusing rbuf union for wsum!
        __syncthreads();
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
        uint32_t r_qa = 0x80808080u;
        uint32_t r_qb = 0x80808080u;
        if (tid < 128) {
            sx[ri * 128 + tid] = v_lo;
            r_qa = v_hi;
        } else {
            r_qa = v_lo;
            r_qb = v_hi;
        }
        const uint32_t r_su = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else if constexpr (R == 4) { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
        // Convergent WAR/RAW barrier between rows and before K-loop Pass 0!
        __syncthreads();
    }
}

// Wave M10-D: 192-CTA 4-Pass K-Quarter (<= 3 KiB SMEM, 0-LMEM, 0-atomic, 0-ULP)
// fused GDN U4 wqkv_gate + U8 beta_alpha + R-step causal conv4 + SiLU + past/snap_past + alpha/beta epilogue.
// Strictly for single-sequence causal windows (rows == R in {3, 4}).
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "imma_mixed2_gdn_conv_gates_rN_kernel supports R in {3, 4}");
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u;
    uint32_t q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(
        x, sx,
        xsc0, xsu0, q_a0, q_b0,
        xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2,
        xsc3, xsu3, q_a3, q_b3);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto dp_u4_rN_word = [&](uint32_t w, int ko, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sx[0 * 128 + ko + o0], acc0);
        acc0 = __dp4a(hi, sx[0 * 128 + ko + o1], acc0);
        acc1 = __dp4a(lo, sx[1 * 128 + ko + o0], acc1);
        acc1 = __dp4a(hi, sx[1 * 128 + ko + o1], acc1);
        acc2 = __dp4a(lo, sx[2 * 128 + ko + o0], acc2);
        acc2 = __dp4a(hi, sx[2 * 128 + ko + o1], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sx[3 * 128 + ko + o0], acc3);
            acc3 = __dp4a(hi, sx[3 * 128 + ko + o1], acc3);
        }
    };

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        // U4 wqkv_gate: 4 steps per K-quarter (kt_abs = p*4 + kt in [0..15]) with 2-deep prefetch
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int kt_abs = p * 4 + kt;
            uint4 w_nxt;
            if (kt_abs + 1 < k128) w_nxt = wp[size_t(kt_abs + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_u4_rN_word(w_cur.x, ko, 0,  4);
            dp_u4_rN_word(w_cur.y, ko, 8,  12);
            dp_u4_rN_word(w_cur.z, ko, 16, 20);
            dp_u4_rN_word(w_cur.w, ko, 24, 28);
            w_cur = w_nxt;
        }
        // Piggybacked U8 beta_alpha row `b64`: 8 steps per K-quarter (kt_abs = p*8 + kt in [0..31])
        if (b64 < ba_n_out && tid < 4) {
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[size_t(p * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < 8) bw_nxt = ba_wp[size_t(p * 8 + kt + 1) * 256u];
                const int ko = kt * 16 + k4;
                const uint32_t* xp0 = sx + 0 * 128 + ko;
                const uint32_t* xp1 = sx + 1 * 128 + ko;
                const uint32_t* xp2 = sx + 2 * 128 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                ba_acc2 = __dp4a(bw_cur.x, xp2[0],  ba_acc2); ba_acc2 = __dp4a(bw_cur.y, xp2[4],  ba_acc2);
                ba_acc2 = __dp4a(bw_cur.z, xp2[8],  ba_acc2); ba_acc2 = __dp4a(bw_cur.w, xp2[12], ba_acc2);
                if constexpr (R == 4) {
                    const uint32_t* xp3 = sx + 3 * 128 + ko;
                    ba_acc3 = __dp4a(bw_cur.x, xp3[0],  ba_acc3); ba_acc3 = __dp4a(bw_cur.y, xp3[4],  ba_acc3);
                    ba_acc3 = __dp4a(bw_cur.z, xp3[8],  ba_acc3); ba_acc3 = __dp4a(bw_cur.w, xp3[12], ba_acc3);
                }
                bw_cur = bw_nxt;
            }
        }
        // Convergent CTA-wide swap to next K-quarter
        if (p < 3) {
            __syncthreads();
            if (p == 0) {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_a0;
                    sx[1 * 128 + t] = q_a1;
                    sx[2 * 128 + t] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
                }
            } else if (p == 1) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_a0;
                    sx[1 * 128 + tid] = q_a1;
                    sx[2 * 128 + tid] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_a3;
                }
            } else {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_b0;
                    sx[1 * 128 + t] = q_b1;
                    sx[2 * 128 + t] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_b3;
                }
            }
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    if constexpr (R == 4) {
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            const float v2 = float(int32_t(acc2 - (wsu << 7) - (xsu2 << 3) + (2048u << 10))) * (ws * xsc2);
            float v3 = 0.0f;
            if constexpr (R == 4) {
                v3 = float(int32_t(acc3 - (wsu << 7) - (xsu3 << 3) + (2048u << 10))) * (ws * xsc3);
            }
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                    s0 = s1;
                    s1 = s2;
                    s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0;
                        dst[1] = s1;
                        dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };
                step_conv(0, v0);
                step_conv(1, v1);
                step_conv(2, v2);
                if constexpr (R == 4) step_conv(3, v3);
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            } else {
                qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
                qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
                qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
                if constexpr (R == 4) {
                    qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
                }
            }
        }
    }

    if (b64 < ba_n_out && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);
        if constexpr (R == 4) {
            ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 2);
        }
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            const float val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            float val3 = 0.0f;
            if constexpr (R == 4) {
                val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
            if (b64 < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val1));
                beta_out[size_t(2) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) {
                    beta_out[size_t(3) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val3));
                }
            } else {
                const int i = b64 - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    auto store_alpha = [&](int r, float val) {
                        const float g = val + dt_i;
                        alpha_out[size_t(r) * size_t(v_heads) + size_t(i)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_i);
                    };
                    store_alpha(0, val0);
                    store_alpha(1, val1);
                    store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

// Wave X96 (Campaign 3B, O-24 standalone sibling-tree kernel): strictly for single-sequence
// sibling-tree draft windows (R in {3, 4}, parent = {-1, 0, 0} or {-1, 0, 0, 0}).
// Row 0 advances from cur_past, saves post-row0 state in registers (r0_s0..r0_s2) and writes snap_slot[0];
// Row 1 advances from post-row0 and writes snap_slot[1];
// Row 2 restores post-row0 from registers (0 global reads), advances, and writes snap_slot[2] (R==4) or cur_past (R==3);
// Row 3 (R==4) restores post-row0 from registers, advances, and writes cur_past.
// Preserves priv=0, atom=0, .has_barrier=true.
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_sibling_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "imma_mixed2_gdn_conv_gates_sibling_rN_kernel supports R in {3, 4}");
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u;
    uint32_t q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(
        x, sx,
        xsc0, xsu0, q_a0, q_b0,
        xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2,
        xsc3, xsu3, q_a3, q_b3);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto dp_u4_rN_word = [&](uint32_t w, int ko, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sx[0 * 128 + ko + o0], acc0);
        acc0 = __dp4a(hi, sx[0 * 128 + ko + o1], acc0);
        acc1 = __dp4a(lo, sx[1 * 128 + ko + o0], acc1);
        acc1 = __dp4a(hi, sx[1 * 128 + ko + o1], acc1);
        acc2 = __dp4a(lo, sx[2 * 128 + ko + o0], acc2);
        acc2 = __dp4a(hi, sx[2 * 128 + ko + o1], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sx[3 * 128 + ko + o0], acc3);
            acc3 = __dp4a(hi, sx[3 * 128 + ko + o1], acc3);
        }
    };

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int kt_abs = p * 4 + kt;
            uint4 w_nxt;
            if (kt_abs + 1 < k128) w_nxt = wp[size_t(kt_abs + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_u4_rN_word(w_cur.x, ko, 0,  4);
            dp_u4_rN_word(w_cur.y, ko, 8,  12);
            dp_u4_rN_word(w_cur.z, ko, 16, 20);
            dp_u4_rN_word(w_cur.w, ko, 24, 28);
            w_cur = w_nxt;
        }
        if (b64 < ba_n_out && tid < 4) {
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[size_t(p * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < 8) bw_nxt = ba_wp[size_t(p * 8 + kt + 1) * 256u];
                const int ko = kt * 16 + k4;
                const uint32_t* xp0 = sx + 0 * 128 + ko;
                const uint32_t* xp1 = sx + 1 * 128 + ko;
                const uint32_t* xp2 = sx + 2 * 128 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                ba_acc2 = __dp4a(bw_cur.x, xp2[0],  ba_acc2); ba_acc2 = __dp4a(bw_cur.y, xp2[4],  ba_acc2);
                ba_acc2 = __dp4a(bw_cur.z, xp2[8],  ba_acc2); ba_acc2 = __dp4a(bw_cur.w, xp2[12], ba_acc2);
                if constexpr (R == 4) {
                    const uint32_t* xp3 = sx + 3 * 128 + ko;
                    ba_acc3 = __dp4a(bw_cur.x, xp3[0],  ba_acc3); ba_acc3 = __dp4a(bw_cur.y, xp3[4],  ba_acc3);
                    ba_acc3 = __dp4a(bw_cur.z, xp3[8],  ba_acc3); ba_acc3 = __dp4a(bw_cur.w, xp3[12], ba_acc3);
                }
                bw_cur = bw_nxt;
            }
        }
        if (p < 3) {
            __syncthreads();
            if (p == 0) {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_a0;
                    sx[1 * 128 + t] = q_a1;
                    sx[2 * 128 + t] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
                }
            } else if (p == 1) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_a0;
                    sx[1 * 128 + tid] = q_a1;
                    sx[2 * 128 + tid] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_a3;
                }
            } else {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_b0;
                    sx[1 * 128 + t] = q_b1;
                    sx[2 * 128 + t] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_b3;
                }
            }
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    if constexpr (R == 4) {
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            const float v2 = float(int32_t(acc2 - (wsu << 7) - (xsu2 << 3) + (2048u << 10))) * (ws * xsc2);
            float v3 = 0.0f;
            if constexpr (R == 4) {
                v3 = float(int32_t(acc3 - (wsu << 7) - (xsu3 << 3) + (2048u << 10))) * (ws * xsc3);
            }
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                    s0 = s1;
                    s1 = s2;
                    s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0;
                        dst[1] = s1;
                        dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };
                step_conv(0, v0);
                const float r0_s0 = s0, r0_s1 = s1, r0_s2 = s2;
                step_conv(1, v1);
                s0 = r0_s0;
                s1 = r0_s1;
                s2 = r0_s2;
                step_conv(2, v2);
                if constexpr (R == 4) {
                    s0 = r0_s0;
                    s1 = r0_s1;
                    s2 = r0_s2;
                    step_conv(3, v3);
                }
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            } else {
                qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
                qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
                qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
                if constexpr (R == 4) {
                    qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
                }
            }
        }
    }

    if (b64 < ba_n_out && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);
        if constexpr (R == 4) {
            ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 2);
        }
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            const float val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            float val3 = 0.0f;
            if constexpr (R == 4) {
                val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
            if (b64 < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val1));
                beta_out[size_t(2) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) {
                    beta_out[size_t(3) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val3));
                }
            } else {
                const int i = b64 - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    auto store_alpha = [&](int r, float val) {
                        const float g = val + dt_i;
                        alpha_out[size_t(r) * size_t(v_heads) + size_t(i)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_i);
                    };
                    store_alpha(0, val0);
                    store_alpha(1, val1);
                    store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

