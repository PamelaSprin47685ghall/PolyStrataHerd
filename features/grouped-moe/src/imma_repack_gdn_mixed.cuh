// =================================================================================================
// Wave M10-S4A & M10-S4B: Serpentine Multi-Block GDN O-07 Kernels (G in {1,2,3}: 192/96/64 CTAs)
// + Warp-0 32-Thread 8x-Parallel U8 beta_alpha + Multi-Seq seqs4 O-07 Fusion (R in {2,3,4})
// Constraints: <= 2,112 B static SMEM (<= 3,072 B S80 4-Cluster cliff), 0 B/thread LMEM,
// 0 global atomics, 100% convergent __syncthreads(), __shfl_xor_sync only, strict 0-ULP vs legacy!
// =================================================================================================

// Wave M10-S4A: 2-row FP32->U8 quantizer retaining BOTH K-halves (q0_lo, q0_hi, q1_lo, q1_hi)
// in 4 scalar registers for zero-reload serpentine alternation across G in {1,2,3} b64 blocks.
// Uses caller-owned separate s_wmax[8] / s_wsum[8] (zero union aliasing) -> 2,112 B total SMEM.
__device__ __forceinline__ void
inline_quant_fp32_2048_r2_both_halves(const float* __restrict__ x, uint32_t* sx,
                                      float* s_wmax, uint32_t* s_wsum,
                                      float& xsc0, uint32_t& xsu0, uint32_t& q0_lo, uint32_t& q0_hi,
                                      float& xsc1, uint32_t& xsu1, uint32_t& q1_lo, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    auto quant_row = [&](const float* rx, uint32_t* dst_lo,
                         float& out_sc, uint32_t& out_su, uint32_t& out_lo, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t lo = 0x80808080u;
        uint32_t hi = 0x80808080u;
        if (row_amax > 0.0f) {
            lo = pack4_u8_from_f4(v0, inv, lsum);
            hi = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        dst_lo[tid] = lo;
        out_lo = lo;
        out_hi = hi;
        out_su = imma_block_sum_u_256_shfl(lsum, s_wsum);
    };

    quant_row(x, sx, xsc0, xsu0, q0_lo, q0_hi);
    __syncthreads();
    quant_row(x + 2048u, sx + 256, xsc1, xsu1, q1_lo, q1_hi);
    __syncthreads();
}

// Wave M10-S4A/S4B: R in {3, 4} FP32->U8 quantizer retaining ALL 4 K-quarters in the existing
// (q_a*, q_b*) register pairs (0 extra VGPRs! On tid < 128, previously unused q_b* holds Q0 = v_lo).
// Mapping:
//   Q0 (kt_u4 0..3,  kt_ba 0..7):  tid < 128 -> q_b*  (already resident in sx on return!)
//   Q1 (kt_u4 4..7,  kt_ba 8..15): tid >= 128 -> q_a*
//   Q2 (kt_u4 8..11, kt_ba 16..23): tid < 128 -> q_a*
//   Q3 (kt_u4 12..15,kt_ba 24..31): tid >= 128 -> q_b*
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_qtr_all(const float* __restrict__ x, uint32_t* sx,
                                  float* s_wmax, uint32_t* s_wsum,
                                  float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                                  float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                                  float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                                  float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    static_assert(R == 3 || R == 4, "inline_quant_fp32_2048_rN_qtr_all supports R in {3, 4}");
    const int tid = int(threadIdx.x);
#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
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
        uint32_t r_qa = 0x80808080u;
        uint32_t r_qb = 0x80808080u;
        if (tid < 128) {
            sx[ri * 128 + tid] = v_lo;
            r_qb = v_lo; // Q0
            r_qa = v_hi; // Q2
        } else {
            r_qa = v_lo; // Q1
            r_qb = v_hi; // Q3
        }
        const uint32_t r_su = imma_block_sum_u_256_shfl(lsum, s_wsum);
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else if constexpr (R == 4) { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
        __syncthreads();
    }
}

// Wave M10-S4A (r1): Multi-block (G in {1,2,3} -> 192/96/64 CTAs) fused GDN O-07-r1 with
// Warp-0 32-thread 8x-parallel U8 beta_alpha (eliminates legacy 4-lane serial ba bottleneck).
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    (void)snap_stride;
    __shared__ uint32_t sx[512];
    float x_scale = 0.0f;
    uint32_t x_sum = 0u;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const auto* w_sc = reinterpret_cast<const float*>(wb + wqkv_sc_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off);

#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int b64 = b64_base + g;
        if (b64 < nb_wqkv) {
            const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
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
        }
    }

    // Warp-0 32-thread 8x-parallel U8 beta_alpha row `ba_row` (4 steps/thread covering kt=0..31)
    if (ba_row < ba_n_out && tid < 32) {
        const int kt_grp = tid >> 2;
        const int k4_w = tid & 3;
        const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
        const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(ba_row * 4 + k4_w);
        unsigned int ba_acc = 0u;
        uint4 bw_cur = ba_wp[size_t(kt_grp) * 256u];
#pragma unroll 1
        for (int t = 0; t < 4; ++t) {
            const int kt = t * 8 + kt_grp;
            uint4 bw_nxt;
            if (t + 1 < 4) bw_nxt = ba_wp[size_t((t + 1) * 8 + kt_grp) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4_w;
            ba_acc = __dp4a(bw_cur.x, xp[0],  ba_acc);
            ba_acc = __dp4a(bw_cur.y, xp[4],  ba_acc);
            ba_acc = __dp4a(bw_cur.z, xp[8],  ba_acc);
            ba_acc = __dp4a(bw_cur.w, xp[12], ba_acc);
            bw_cur = bw_nxt;
        }
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 4);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
        if (tid == 0) {
            const float w_sc_b = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row];
            const uint32_t w_su_b = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const int32_t sd = int32_t(ba_acc - ((w_su_b + x_sum) << 7) + 2048u * 16384u);
            const float val = float(sd) * (w_sc_b * ba_os * x_scale);
            if (ba_row < v_heads) {
                beta_out[ba_row] = 1.0f / (1.0f + expf(-val));
            } else {
                const int i = ba_row - v_heads;
                if (i < v_heads) {
                    const float g = val + dt[i];
                    alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
                }
            }
        }
    }
}

// Wave M10-S4A (r2): Zero-reload serpentine 2-Pass K-Half (G in {1,2,3} -> 192/96/64 CTAs)
// + Warp-0 32-thread 8x-parallel U8 beta_alpha (2 steps/pass/thread) for B=1/2 HIT beats.
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    __shared__ uint32_t sx[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_lo = 0u, q0_hi = 0u, q1_lo = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_both_halves(
        x, sx, s_wmax, s_wsum, xsc0, xsu0, q0_lo, q0_hi, xsc1, xsu1, q1_lo, q1_hi);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;
#if defined(__MUSA_BUILD__)
    uint32_t* s_red = sx;  // Reuse sx[0..63] to keep raw SMEM == 2,112 B (0 extra SMEM)
    auto reduce4_smem = [&](unsigned int& a, bool active) {
        unsigned int v1 = 0u, v2 = 0u, v3 = 0u;
        if (active && k4 == 1) s_red[r64] = a;
        __syncthreads();
        if (active && k4 == 0) v1 = s_red[r64];
        __syncthreads();
        if (active && k4 == 2) s_red[r64] = a;
        __syncthreads();
        if (active && k4 == 0) v2 = s_red[r64];
        __syncthreads();
        if (active && k4 == 3) s_red[r64] = a;
        __syncthreads();
        if (active && k4 == 0) {
            v3 = s_red[r64];
            a = (a + v1) + (v2 + v3);
        }
        __syncthreads();
    };
#endif

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;

    auto dp_u4_r2_word = [&](uint32_t w, const uint32_t* xp0, const uint32_t* xp1, int o0, int o1,
                             unsigned int& a0, unsigned int& a1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        a0 = __dp4a(lo, xp0[o0], a0);
        a0 = __dp4a(hi, xp0[o1], a0);
        a1 = __dp4a(lo, xp1[o0], a1);
        a1 = __dp4a(hi, xp1[o1], a1);
    };

#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int b64 = b64_base + g;
        const bool valid_b64 = (b64 < nb_wqkv);
        const bool rev = ((g & 1) != 0);
        const int h0 = rev ? 1 : 0;
        const int h1 = rev ? 0 : 1;
        const uint4* wp = valid_b64
            ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
            : nullptr;
        unsigned int acc0 = 0u, acc1 = 0u;

        // First half (already resident in sx via serpentine parity!)
        if (valid_b64) {
            uint4 w_cur = wp[size_t(h0 * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < 8) w_nxt = wp[size_t(h0 * 8 + kt + 1) * 256u];
                const int ko = kt * 32 + k4;
                const uint32_t* xp0 = sx + ko;
                const uint32_t* xp1 = sx + 256 + ko;
                dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                w_cur = w_nxt;
            }
        }
        if (g == 0 && ba_row < ba_n_out && tid < 32) {
            const int kt_grp = tid >> 2;
            const int k4_w = tid & 3;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
            const uint4 bw0 = ba_wp[size_t(kt_grp) * 256u];
            const uint4 bw1 = ba_wp[size_t(kt_grp + 8) * 256u];
            const int ko0 = kt_grp * 16 + k4_w;
            const int ko1 = (kt_grp + 8) * 16 + k4_w;
            const uint32_t* p00 = sx + ko0;       const uint32_t* p10 = sx + 256 + ko0;
            const uint32_t* p01 = sx + ko1;       const uint32_t* p11 = sx + 256 + ko1;
            ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
            ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
            ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
            ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
            ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
            ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
            ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
            ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
        }

        // Convergent CTA-wide swap to opposite K-half (0 global reloads!)
        __syncthreads();
        sx[tid] = rev ? q0_lo : q0_hi;
        sx[256 + tid] = rev ? q1_lo : q1_hi;
        __syncthreads();

        // Second half
        if (valid_b64) {
            uint4 w_cur = wp[size_t(h1 * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < 8) w_nxt = wp[size_t(h1 * 8 + kt + 1) * 256u];
                const int ko = kt * 32 + k4;
                const uint32_t* xp0 = sx + ko;
                const uint32_t* xp1 = sx + 256 + ko;
                dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                w_cur = w_nxt;
            }
        }
        if (g == 0 && ba_row < ba_n_out && tid < 32) {
            const int kt_grp = tid >> 2;
            const int k4_w = tid & 3;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
            const uint4 bw0 = ba_wp[size_t(16 + kt_grp) * 256u];
            const uint4 bw1 = ba_wp[size_t(16 + kt_grp + 8) * 256u];
            const int ko0 = kt_grp * 16 + k4_w;
            const int ko1 = (kt_grp + 8) * 16 + k4_w;
            const uint32_t* p00 = sx + ko0;       const uint32_t* p10 = sx + 256 + ko0;
            const uint32_t* p01 = sx + ko1;       const uint32_t* p11 = sx + 256 + ko1;
            ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
            ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
            ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
            ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
            ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
            ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
            ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
            ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
        }
#if defined(__MUSA_BUILD__)
        __syncthreads();
        reduce4_smem(acc0, valid_b64);
        reduce4_smem(acc1, valid_b64);
        if (g + 1 < G) {
            if (tid < 64) sx[tid] = rev ? q0_lo : q0_hi;
            __syncthreads();
        }
#endif
        if (valid_b64) {
#if !defined(__MUSA_BUILD__)
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
#endif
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
        }
    }

#if defined(__MUSA_BUILD__)
    if (ba_row < ba_n_out) {
        if (tid < 32) {
            s_red[tid] = ba_acc0;
            s_red[32 + tid] = ba_acc1;
        }
        __syncthreads();
#pragma unroll
        for (int stride = 16; stride >= 1; stride >>= 1) {
            if (tid < stride) {
                s_red[tid] += s_red[tid + stride];
                s_red[32 + tid] += s_red[32 + tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            ba_acc0 = s_red[0];
            ba_acc1 = s_red[32];
        }
    }
#else
    if (ba_row < ba_n_out && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 16);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 8);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 4);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 16);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 8);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 4);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1);
    }
#endif
    if (ba_row < ba_n_out) {
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            if (ba_row < v_heads) {
                beta_out[ba_row] = 1.0f / (1.0f + expf(-val0));
                beta_out[v_heads + ba_row] = 1.0f / (1.0f + expf(-val1));
            } else {
                const int i = ba_row - v_heads;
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

// Wave M10-S4A (r3/r4): Zero-reload serpentine 4-Pass K-Quarter (G in {1,2,3} -> 192/96/64 CTAs)
// + Warp-0 32-thread 8x-parallel U8 beta_alpha (1 step/quarter/thread) for single-seq R in {3, 4}.
template <int R, int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "serp_rN_kernel supports R in {3, 4}");
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    __shared__ uint32_t sx[R * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr_all<R>(
        x, sx, s_wmax, s_wsum,
        xsc0, xsu0, q_a0, q_b0,
        xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2,
        xsc3, xsu3, q_a3, q_b3);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto load_qtr = [&](int qtr) {
        if (qtr == 0) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_b0;
                sx[1 * 128 + tid] = q_b1;
                sx[2 * 128 + tid] = q_b2;
                if constexpr (R == 4) sx[3 * 128 + tid] = q_b3;
            }
        } else if (qtr == 1) {
            if (tid >= 128) {
                const int t = tid - 128;
                sx[0 * 128 + t] = q_a0;
                sx[1 * 128 + t] = q_a1;
                sx[2 * 128 + t] = q_a2;
                if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
            }
        } else if (qtr == 2) {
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
    };

#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int b64 = b64_base + g;
        const bool valid_b64 = (b64 < nb_wqkv);
        const bool rev = ((g & 1) != 0);
        const uint4* wp = valid_b64
            ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
            : nullptr;
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;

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

#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int qtr = rev ? (3 - step) : step;
            if (valid_b64) {
                uint4 w_cur = wp[size_t(qtr * 4) * 256u];
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    uint4 w_nxt;
                    if (kt + 1 < 4) w_nxt = wp[size_t(qtr * 4 + kt + 1) * 256u];
                    const int ko = kt * 32 + k4;
                    dp_u4_rN_word(w_cur.x, ko, 0,  4);
                    dp_u4_rN_word(w_cur.y, ko, 8,  12);
                    dp_u4_rN_word(w_cur.z, ko, 16, 20);
                    dp_u4_rN_word(w_cur.w, ko, 24, 28);
                    w_cur = w_nxt;
                }
            }
            if (g == 0 && ba_row < ba_n_out && tid < 32) {
                const int kt_grp = tid >> 2;
                const int k4_w = tid & 3;
                const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                const uint4 bw = ba_wp[size_t(qtr * 8 + kt_grp) * 256u];
                const int ko = kt_grp * 16 + k4_w;
                const uint32_t* xp0 = sx + 0 * 128 + ko;
                const uint32_t* xp1 = sx + 1 * 128 + ko;
                const uint32_t* xp2 = sx + 2 * 128 + ko;
                ba_acc0 = __dp4a(bw.x, xp0[0], ba_acc0); ba_acc0 = __dp4a(bw.y, xp0[4], ba_acc0);
                ba_acc0 = __dp4a(bw.z, xp0[8], ba_acc0); ba_acc0 = __dp4a(bw.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw.x, xp1[0], ba_acc1); ba_acc1 = __dp4a(bw.y, xp1[4], ba_acc1);
                ba_acc1 = __dp4a(bw.z, xp1[8], ba_acc1); ba_acc1 = __dp4a(bw.w, xp1[12], ba_acc1);
                ba_acc2 = __dp4a(bw.x, xp2[0], ba_acc2); ba_acc2 = __dp4a(bw.y, xp2[4], ba_acc2);
                ba_acc2 = __dp4a(bw.z, xp2[8], ba_acc2); ba_acc2 = __dp4a(bw.w, xp2[12], ba_acc2);
                if constexpr (R == 4) {
                    const uint32_t* xp3 = sx + 3 * 128 + ko;
                    ba_acc3 = __dp4a(bw.x, xp3[0], ba_acc3); ba_acc3 = __dp4a(bw.y, xp3[4], ba_acc3);
                    ba_acc3 = __dp4a(bw.z, xp3[8], ba_acc3); ba_acc3 = __dp4a(bw.w, xp3[12], ba_acc3);
                }
            }
            if (step < 3) {
                const int next_qtr = rev ? (2 - step) : (step + 1);
                __syncthreads();
                load_qtr(next_qtr);
                __syncthreads();
            }
        }

        if (valid_b64) {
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
        }
    }

    if (ba_row < ba_n_out && tid < 32) {
        auto reduce_ba = [](unsigned int v) -> unsigned int {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        ba_acc0 = reduce_ba(ba_acc0);
        ba_acc1 = reduce_ba(ba_acc1);
        ba_acc2 = reduce_ba(ba_acc2);
        if constexpr (R == 4) ba_acc3 = reduce_ba(ba_acc3);
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            const float val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            float val3 = 0.0f;
            if constexpr (R == 4) {
                val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
            if (ba_row < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val1));
                beta_out[size_t(2) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) {
                    beta_out[size_t(3) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val3));
                }
            } else {
                const int i = ba_row - v_heads;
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

// Wave M10-S4B: Multi-sequence O-07 fusion for B=4 HIT/MISS & B=8 No-Draft (R in {2,3,4}, n_seq in 1..4).
// Uses pure-scalar ImmaGdnSeqConv4 (0 array members -> 0 LMEM) + serpentine K-pass (2-Pass for R=2, 4-Pass
// for R=3/4) + Warp-0 32T 8x-parallel U8 beta_alpha + per-sequence causal conv4 + SiLU + past/snap epilogue.
template <int R, int G>
__global__ void __launch_bounds__(256, 2)
imma_mixed2_gdn_conv_gates_seqs4_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 2 || R == 3 || R == 4, "seqs4_rN_kernel supports R in {2, 3, 4}");
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    __shared__ uint32_t sx[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;

    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_both_halves(
            x, sx, s_wmax, s_wsum,
            xsc0, xsu0, q_a0, q_b0,
            xsc1, xsu1, q_a1, q_b1);
    } else {
        inline_quant_fp32_2048_rN_qtr_all<R>(
            x, sx, s_wmax, s_wsum,
            xsc0, xsu0, q_a0, q_b0,
            xsc1, xsu1, q_a1, q_b1,
            xsc2, xsu2, q_a2, q_b2,
            xsc3, xsu3, q_a3, q_b3);
    }

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;
#if defined(__MUSA_BUILD__)
    uint32_t* s_red = sx;  // Reuse sx[0..63] to keep raw SMEM == 2,112 B (0 extra SMEM)
    auto reduce4_smem = [&](unsigned int& a, bool active) {
        unsigned int v1 = 0u, v2 = 0u, v3 = 0u;
        if (active && k4 == 1) s_red[r64] = a;
        __syncthreads();
        if (active && k4 == 0) v1 = s_red[r64];
        __syncthreads();
        if (active && k4 == 2) s_red[r64] = a;
        __syncthreads();
        if (active && k4 == 0) v2 = s_red[r64];
        __syncthreads();
        if (active && k4 == 3) s_red[r64] = a;
        __syncthreads();
        if (active && k4 == 0) {
            v3 = s_red[r64];
            a = (a + v1) + (v2 + v3);
        }
        __syncthreads();
    };
#endif

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto emit_conv_seqs = [&](int mr, float v0, float v1, float v2, float v3) {
        if (mr < conv_dim) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            auto get_v = [&](int row) -> float {
                if (row == 0) return v0;
                if (row == 1) return v1;
                if constexpr (R >= 3) {
                    if (row == 2) return v2;
                }
                return v3;
            };
            auto run_seq = [&](int first, int cnt, float* past_s, float* snap_s) {
                float* p = past_s + size_t(mr) * 3u;
                float s0 = p[0], s1 = p[1], s2 = p[2];
                for (int r = 0; r < cnt; ++r) {
                    const int row = first + r;
                    const float vr = get_v(row);
                    const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                    s0 = s1;
                    s1 = s2;
                    s2 = vr;
                    if (r == 0 && snap_s) {
                        float* ps = snap_s + size_t(mr) * 3u;
                        ps[0] = s0;
                        ps[1] = s1;
                        ps[2] = s2;
                    }
                    qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                }
                p[0] = s0;
                p[1] = s1;
                p[2] = s2;
            };
#pragma unroll
            for (int s = 0; s < sc.n_seq; ++s) {
                const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
                const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
                float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
                float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
                run_seq(first, cnt, past_s, snap_s);
            }
        } else {
            qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
            qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
            if constexpr (R >= 3) qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
            if constexpr (R == 4) qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
        }
    };

    if constexpr (R == 2) {
        auto dp_u4_r2_word = [&](uint32_t w, const uint32_t* xp0, const uint32_t* xp1, int o0, int o1,
                                 unsigned int& a0, unsigned int& a1) {
            const uint32_t lo = w & 0x0F0F0F0Fu;
            const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[o0], a0); a0 = __dp4a(hi, xp0[o1], a0);
            a1 = __dp4a(lo, xp1[o0], a1); a1 = __dp4a(hi, xp1[o1], a1);
        };
#pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int b64 = b64_base + g;
            const bool valid_b64 = (b64 < nb_wqkv);
            const bool rev = ((g & 1) != 0);
            const int h0 = rev ? 1 : 0;
            const int h1 = rev ? 0 : 1;
            const uint4* wp = valid_b64
                ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
                : nullptr;
            unsigned int acc0 = 0u, acc1 = 0u;
            if (valid_b64) {
                uint4 w_cur = wp[size_t(h0 * 8) * 256u];
#pragma unroll 1
                for (int kt = 0; kt < 8; ++kt) {
                    uint4 w_nxt;
                    if (kt + 1 < 8) w_nxt = wp[size_t(h0 * 8 + kt + 1) * 256u];
                    const int ko = kt * 32 + k4;
                    const uint32_t* xp0 = sx + ko;
                    const uint32_t* xp1 = sx + 256 + ko;
                    dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                    dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                    dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                    dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                    w_cur = w_nxt;
                }
            }
            if (g == 0 && ba_row < ba_n_out && tid < 32) {
                const int kt_grp = tid >> 2;
                const int k4_w = tid & 3;
                const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                const uint4 bw0 = ba_wp[size_t(kt_grp) * 256u];
                const uint4 bw1 = ba_wp[size_t(kt_grp + 8) * 256u];
                const int ko0 = kt_grp * 16 + k4_w;
                const int ko1 = (kt_grp + 8) * 16 + k4_w;
                const uint32_t* p00 = sx + ko0; const uint32_t* p10 = sx + 256 + ko0;
                const uint32_t* p01 = sx + ko1; const uint32_t* p11 = sx + 256 + ko1;
                ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
                ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
                ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
                ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
                ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
                ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
                ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
                ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
            }
            __syncthreads();
            sx[tid] = rev ? q_a0 : q_b0;
            sx[256 + tid] = rev ? q_a1 : q_b1;
            __syncthreads();
            if (valid_b64) {
                uint4 w_cur = wp[size_t(h1 * 8) * 256u];
#pragma unroll 1
                for (int kt = 0; kt < 8; ++kt) {
                    uint4 w_nxt;
                    if (kt + 1 < 8) w_nxt = wp[size_t(h1 * 8 + kt + 1) * 256u];
                    const int ko = kt * 32 + k4;
                    const uint32_t* xp0 = sx + ko;
                    const uint32_t* xp1 = sx + 256 + ko;
                    dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                    dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                    dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                    dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                    w_cur = w_nxt;
                }
            }
            if (g == 0 && ba_row < ba_n_out && tid < 32) {
                const int kt_grp = tid >> 2;
                const int k4_w = tid & 3;
                const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                const uint4 bw0 = ba_wp[size_t(16 + kt_grp) * 256u];
                const uint4 bw1 = ba_wp[size_t(16 + kt_grp + 8) * 256u];
                const int ko0 = kt_grp * 16 + k4_w;
                const int ko1 = (kt_grp + 8) * 16 + k4_w;
                const uint32_t* p00 = sx + ko0; const uint32_t* p10 = sx + 256 + ko0;
                const uint32_t* p01 = sx + ko1; const uint32_t* p11 = sx + 256 + ko1;
                ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
                ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
                ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
                ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
                ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
                ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
                ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
                ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
            }
#if defined(__MUSA_BUILD__)
            __syncthreads();
            reduce4_smem(acc0, valid_b64);
            reduce4_smem(acc1, valid_b64);
            if (g + 1 < G) {
                if (tid < 64) sx[tid] = rev ? q_a0 : q_b0;
                __syncthreads();
            }
#endif
            if (valid_b64) {
#if !defined(__MUSA_BUILD__)
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
#endif
                if (k4 == 0) {
                    const int mr = b64 * 64 + r64;
                    if (mr < wqkv_n_out) {
                        const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                        const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                        const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                        const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
                        emit_conv_seqs(mr, v0, v1, 0.0f, 0.0f);
                    }
                }
            }
        }
    } else {
        auto load_qtr = [&](int qtr) {
            if (qtr == 0) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_b0;
                    sx[1 * 128 + tid] = q_b1;
                    sx[2 * 128 + tid] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_b3;
                }
            } else if (qtr == 1) {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_a0;
                    sx[1 * 128 + t] = q_a1;
                    sx[2 * 128 + t] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
                }
            } else if (qtr == 2) {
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
        };
#pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int b64 = b64_base + g;
            const bool valid_b64 = (b64 < nb_wqkv);
            const bool rev = ((g & 1) != 0);
            const uint4* wp = valid_b64
                ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
                : nullptr;
            unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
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
#pragma unroll 1
            for (int step = 0; step < 4; ++step) {
                const int qtr = rev ? (3 - step) : step;
                if (valid_b64) {
                    uint4 w_cur = wp[size_t(qtr * 4) * 256u];
#pragma unroll 1
                    for (int kt = 0; kt < 4; ++kt) {
                        uint4 w_nxt;
                        if (kt + 1 < 4) w_nxt = wp[size_t(qtr * 4 + kt + 1) * 256u];
                        const int ko = kt * 32 + k4;
                        dp_u4_rN_word(w_cur.x, ko, 0,  4);
                        dp_u4_rN_word(w_cur.y, ko, 8,  12);
                        dp_u4_rN_word(w_cur.z, ko, 16, 20);
                        dp_u4_rN_word(w_cur.w, ko, 24, 28);
                        w_cur = w_nxt;
                    }
                }
                if (g == 0 && ba_row < ba_n_out && tid < 32) {
                    const int kt_grp = tid >> 2;
                    const int k4_w = tid & 3;
                    const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                    const uint4 bw = ba_wp[size_t(qtr * 8 + kt_grp) * 256u];
                    const int ko = kt_grp * 16 + k4_w;
                    const uint32_t* xp0 = sx + 0 * 128 + ko;
                    const uint32_t* xp1 = sx + 1 * 128 + ko;
                    const uint32_t* xp2 = sx + 2 * 128 + ko;
                    ba_acc0 = __dp4a(bw.x, xp0[0], ba_acc0); ba_acc0 = __dp4a(bw.y, xp0[4], ba_acc0);
                    ba_acc0 = __dp4a(bw.z, xp0[8], ba_acc0); ba_acc0 = __dp4a(bw.w, xp0[12], ba_acc0);
                    ba_acc1 = __dp4a(bw.x, xp1[0], ba_acc1); ba_acc1 = __dp4a(bw.y, xp1[4], ba_acc1);
                    ba_acc1 = __dp4a(bw.z, xp1[8], ba_acc1); ba_acc1 = __dp4a(bw.w, xp1[12], ba_acc1);
                    ba_acc2 = __dp4a(bw.x, xp2[0], ba_acc2); ba_acc2 = __dp4a(bw.y, xp2[4], ba_acc2);
                    ba_acc2 = __dp4a(bw.z, xp2[8], ba_acc2); ba_acc2 = __dp4a(bw.w, xp2[12], ba_acc2);
                    if constexpr (R == 4) {
                        const uint32_t* xp3 = sx + 3 * 128 + ko;
                        ba_acc3 = __dp4a(bw.x, xp3[0], ba_acc3); ba_acc3 = __dp4a(bw.y, xp3[4], ba_acc3);
                        ba_acc3 = __dp4a(bw.z, xp3[8], ba_acc3); ba_acc3 = __dp4a(bw.w, xp3[12], ba_acc3);
                    }
                }
                if (step < 3) {
                    const int next_qtr = rev ? (2 - step) : (step + 1);
                    __syncthreads();
                    load_qtr(next_qtr);
                    __syncthreads();
                }
            }
#if defined(__MUSA_BUILD__)
            __syncthreads();
            reduce4_smem(acc0, valid_b64);
            reduce4_smem(acc1, valid_b64);
            reduce4_smem(acc2, valid_b64);
            if constexpr (R == 4) {
                reduce4_smem(acc3, valid_b64);
            }
            if (g + 1 < G) {
                load_qtr(rev ? 0 : 3);
                __syncthreads();
            }
#endif
            if (valid_b64) {
#if !defined(__MUSA_BUILD__)
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
                if constexpr (R == 4) {
                    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
                }
#endif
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
                        emit_conv_seqs(mr, v0, v1, v2, v3);
                    }
                }
            }
        }
    }

#if defined(__MUSA_BUILD__)
    {
        auto reduce_ba = [&](unsigned int v) -> unsigned int {
            if (tid < 32) s_red[tid] = v;
            __syncthreads();
#pragma unroll
            for (int stride = 16; stride >= 1; stride >>= 1) {
                if (tid < stride) s_red[tid] += s_red[tid + stride];
                __syncthreads();
            }
            return (tid == 0) ? s_red[0] : 0u;
        };
        const bool ba_active = (ba_row < ba_n_out && tid < 32);
        ba_acc0 = reduce_ba(ba_active ? ba_acc0 : 0u);
        ba_acc1 = reduce_ba(ba_active ? ba_acc1 : 0u);
        if constexpr (R >= 3) ba_acc2 = reduce_ba(ba_active ? ba_acc2 : 0u);
        if constexpr (R == 4) ba_acc3 = reduce_ba(ba_active ? ba_acc3 : 0u);
    }
#endif
    if (ba_row < ba_n_out && tid < 32) {
#if !defined(__MUSA_BUILD__)
        auto reduce_ba = [](unsigned int v) -> unsigned int {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        ba_acc0 = reduce_ba(ba_acc0);
        ba_acc1 = reduce_ba(ba_acc1);
        if constexpr (R >= 3) ba_acc2 = reduce_ba(ba_acc2);
        if constexpr (R == 4) ba_acc3 = reduce_ba(ba_acc3);
#endif
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            float val2 = 0.0f, val3 = 0.0f;
            if constexpr (R >= 3) val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            if constexpr (R == 4) val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            if (ba_row < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val1));
                if constexpr (R >= 3) beta_out[size_t(2) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) beta_out[size_t(3) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val3));
            } else {
                const int i = ba_row - v_heads;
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
                    if constexpr (R >= 3) store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

// Wave I: Zero-LUT 3-Bit U3_g256 + U8 mixed K=2048 inline-quant decode (wqkv_gate U3 + ssm_beta_alpha U8).
__device__ __forceinline__ uint32_t u3_dp12_repack(uint32_t w0, uint32_t w1, uint32_t w2,
                                                   const uint32_t* __restrict__ xp, uint32_t acc) {
    acc = __dp4a(w0 & 0x07070707u, xp[0], acc);
    acc = __dp4a((w0 >> 3) & 0x07070707u, xp[1], acc);
    acc = __dp4a(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), xp[2], acc);
    acc = __dp4a((w1 >> 1) & 0x07070707u, xp[3], acc);
    acc = __dp4a((w1 >> 4) & 0x07070707u, xp[4], acc);
    acc = __dp4a(((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), xp[5], acc);
    acc = __dp4a((w2 >> 2) & 0x07070707u, xp[6], acc);
    acc = __dp4a((w2 >> 5) & 0x07070707u, xp[7], acc);
    return acc;
}

__device__ __forceinline__ uint32_t u3_stream128_repack(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ xp, uint32_t acc) {
    const uint4 a = wp[0];
    acc = u3_dp12_repack(a.x, a.y, a.z, xp + 0, acc);
    const uint32_t c0 = a.w;
    const uint4 b = wp[stride];
    acc = u3_dp12_repack(c0, b.x, b.y, xp + 8, acc);
    const uint32_t c1 = b.z, c2 = b.w;
    const uint4 c = wp[stride * 2u];
    acc = u3_dp12_repack(c1, c2, c.x, xp + 16, acc);
    acc = u3_dp12_repack(c.y, c.z, c.w, xp + 24, acc);
    return acc;
}

__device__ __forceinline__ void inline_quant_fp32_2048_g256_to_sx(const float* __restrict__ x,
                                                                  uint32_t* sx, uint32_t* sxs,
                                                                  float& xsc, uint32_t& xsu_all) {
    const int tid = int(threadIdx.x);
    const float4 v0 = reinterpret_cast<const float4*>(x)[tid * 2 + 0];
    const float4 v1 = reinterpret_cast<const float4*>(x)[tid * 2 + 1];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    __shared__ float sw[8];
    const float gmax = imma_block_max_256_shfl(am, sw);
    const float inv = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
    xsc = (gmax > 1e-12f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    auto q4 = [&](float4 v) -> uint32_t {
        const uint32_t b0 = uint32_t(max(0, min(255, __float2int_rn(v.x * inv) + 128)));
        const uint32_t b1 = uint32_t(max(0, min(255, __float2int_rn(v.y * inv) + 128)));
        const uint32_t b2 = uint32_t(max(0, min(255, __float2int_rn(v.z * inv) + 128)));
        const uint32_t b3 = uint32_t(max(0, min(255, __float2int_rn(v.w * inv) + 128)));
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    const uint32_t p0 = (gmax > 1e-12f) ? q4(v0) : 0x80808080u;
    const uint32_t p1 = (gmax > 1e-12f) ? q4(v1) : 0x80808080u;
    sx[tid * 2 + 0] = p0;
    sx[tid * 2 + 1] = p1;
    uint32_t ls = __dp4a(p0, 0x01010101u, __dp4a(p1, 0x01010101u, 0u));
    ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    ls += __shfl_xor_sync(0xffffffffu, ls, 8);
    ls += __shfl_xor_sync(0xffffffffu, ls, 4);
    ls += __shfl_xor_sync(0xffffffffu, ls, 2);
    ls += __shfl_xor_sync(0xffffffffu, ls, 1);
    if ((tid & 31) == 0) sxs[tid >> 5] = ls;
    __syncthreads();
    xsu_all = ((sxs[0] + sxs[1]) + (sxs[2] + sxs[3])) + ((sxs[4] + sxs[5]) + (sxs[6] + sxs[7]));
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u3u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t meta0, float* y0, int no0, int nb0, float os0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1) {
    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs[8];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_g256_to_sx(x, sx, sxs, x_scale, x_sum);

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        const int tid = int(threadIdx.x);
        const int r = tid >> 2;
        const int k4 = tid & 3;
        const auto* wb = static_cast<const uint8_t*>(b0);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 12u * 256u + size_t(tid);
        const uint2 wm = reinterpret_cast<const uint2*>(wb + meta0)[size_t(blk) * 256u + size_t(tid)];
        float acc = 0.0f;
#pragma unroll 1
        for (int g = 0; g < 2; ++g) {
            const int gidx = g * 4 + k4;
            uint32_t a = 0u;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                a = u3_stream128_repack(wp + size_t((g * 2 + c) * 3) * 256u, 256u, sx + gidx * 64 + c * 32, a);
            }
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)),
                       __half2float(*reinterpret_cast<const __half*>(&hh)), acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (k4 == 0) {
            const int row = blk * 64 + r;
            if (row < no0) y0[row] = acc * (x_scale * os0);
        }
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, sx, x_scale, x_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048(u4_3, b3, sc3, ws3, y3, no3, os3, blk, sx, x_scale, x_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048(u4_3, b3, sc3, ws3, y3, no3, os3, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb3) < nb4) {
        exec_c64_fw256_tile_2048(u4_4, b4, sc4, ws4, y4, no4, os4, blk, sx, x_scale, x_sum);
    }
}

// Wave L1A: 32-CTA SK8 (n_b8 = (n_expert + 7) >> 3; 32 CTAs = 1.00 full wave for 256 experts!)
// 256T inline-quant Router + piggybacked sh_gate_inp on CTA 0 + 2-deep software prefetch for rows==1, n_in==2048.
// Eliminates the 17th-CTA tail wave and saturates all 32 MPs while writing CompactX(xn_) from blk==0!
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_r1_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    // Piggyback the 1-row sh_gate dot product onto CTA 0 so total grid is strictly n_b8 = (n_expert + 7) >> 3.
    if (blk == 0) {
        float sg_acc = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        if constexpr (SHGATE_BF16) {
            // 256 threads x 8 BF16 (1 uint4) = 2048 elements in 1 coalesced step!
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            sg_acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, sg_acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 w0 = w4[tid], w1 = w4[256 + tid];
            const float4 a0 = x4[tid], a1 = x4[256 + tid];
            sg_acc = fmaf(w0.x, a0.x, sg_acc); sg_acc = fmaf(w0.y, a0.y, sg_acc);
            sg_acc = fmaf(w0.z, a0.z, sg_acc); sg_acc = fmaf(w0.w, a0.w, sg_acc);
            sg_acc = fmaf(w1.x, a1.x, sg_acc); sg_acc = fmaf(w1.y, a1.y, sg_acc);
            sg_acc = fmaf(w1.z, a1.z, sg_acc); sg_acc = fmaf(w1.w, a1.w, sg_acc);
        }
        __shared__ float sf[8];
        const float tot = imma_block_sum_f_256_shfl(sg_acc, sf);
        if (tid == 0) sg_out[0] = tot;
        __syncthreads();
    }

    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sx, x_scale, x_sum);

    if (blk == 0 && xn_u32_out) {
        xn_u32_out[tid] = sx[tid];
        xn_u32_out[256 + tid] = sx[256 + tid];
        if (tid == 0) {
            xn_sc_out[0] = x_scale;
            xn_su_out[0] = x_sum;
        }
    }

    // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t* xp = sx + kt * 16 + k4;
        acc = __dp4a(wv.x, xp[0],  acc);
        acc = __dp4a(wv.y, xp[4],  acc);
        acc = __dp4a(wv.z, xp[8],  acc);
        acc = __dp4a(wv.w, xp[12], acc);
        wv = wv_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __shared__ unsigned int sr[64];
    if (k4 == 0) sr[k_sub * 8 + (lane32 >> 2)] = acc;
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const uint32_t dot_u = sr[tid] + sr[8 + tid] + sr[16 + tid] + sr[24 + tid]
                                 + sr[32 + tid] + sr[40 + tid] + sr[48 + tid] + sr[56 + tid];
            const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u);
            rl_out[mr] = float(d) * (w_scales[mr] * router_scale * x_scale);
        }
    }
}

// Wave K + Wave M2 (O-20a) + Wave M4-F2 (reg48 & SMEM union <= 2,112 B):
// 64-CTA BALANCED FULL-WAVE (32 SK8 2-deep Router [with sh_gate piggybacked on CTA 0]
// + 32 U4 SK4 2-deep Shared_Gate+Up+SwiGLU = 16 rows/CTA) 256T inline-quant fused kernel for rows == 1, n_in == 2048,
// sh_n_ff == 512. Strictly 64 CTAs = 2.00 full waves on 32-MP MTT S80, AND shrinks downstream MoE_GU from 144 CTAs
// to 128 CTAs (4.0 full waves). Single __shared__ union (2,048 B + 64 B helper = 2,112 B <= 3 KiB S80 cliff) +
// pre-offset wgp/wup/xp pointers + fixed 4-step loop + epilogue coord re-derivation -> <= 48 VGPR, 0 B LMEM, 0 atomic.
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_shgu_inline_r1_kernel(const uint4* __restrict__ w64,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const void* __restrict__ w_shgate,
                                            const uint8_t* __restrict__ sh_gate_base,
                                            size_t sh_g_sc_off, size_t sh_g_su_off,
                                            const uint8_t* __restrict__ sh_up_base,
                                            size_t sh_u_sc_off, size_t sh_u_su_off,
                                            const float* __restrict__ xn_f32,
                                            uint32_t* __restrict__ xn_u32_out,
                                            float* __restrict__ xn_sc_out,
                                            uint32_t* __restrict__ xn_su_out,
                                            float* __restrict__ rl_out,
                                            float* __restrict__ sg_out,
                                            float* __restrict__ sh_h_out,
                                            uint32_t* __restrict__ moe_slot_bar,
                                            float router_scale, float sh_g_scale, float sh_u_scale,
                                            float sh_clamp, int n_expert) {
    __shared__ union {
        uint32_t sx[512];
        float sf[8];
        unsigned int sr[64];
        struct {
            unsigned int sp_g[64];
            unsigned int sp_u[64];
        } sp;
    } sm;

    const int blk = int(blockIdx.x);
    const int n_b8 = (n_expert + 7) >> 3; // 32 CTAs for n_expert == 256
    const int tid = int(threadIdx.x);

    // Piggyback the 1-row sh_gate dot product onto CTA 0 (~0.3 us, 256 threads x 8 FMA) so total grid is
    // strictly 64 CTAs (32 SK8 Router + 32 SK4 Shared_GU = 2.00 full waves on 32-MP MTT S80!).
    if (blk == 0) {
        float acc = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            {
                const float4 w0 = w4[tid], a0 = x4[tid];
                acc = fmaf(w0.x, a0.x, acc); acc = fmaf(w0.y, a0.y, acc);
                acc = fmaf(w0.z, a0.z, acc); acc = fmaf(w0.w, a0.w, acc);
            }
            {
                const float4 w1 = w4[256 + tid], a1 = x4[256 + tid];
                acc = fmaf(w1.x, a1.x, acc); acc = fmaf(w1.y, a1.y, acc);
                acc = fmaf(w1.z, a1.z, acc); acc = fmaf(w1.w, a1.w, acc);
            }
        }
        const float tot = imma_block_sum_f_256_shfl(acc, sm.sf);
        if (tid == 0) sg_out[0] = tot;
        // Convergent WAR barrier: sf -> sx role transition in sm union!
        __syncthreads();
    }

    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sm.sx, x_scale, x_sum);

    if (blk < n_b8) {
        if (blk == 0 && xn_u32_out) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = sm.sx[256 + tid];
            if (tid == 0) {
                xn_sc_out[0] = x_scale;
                xn_su_out[0] = x_sum;
            }
        }
        if (blk == 0 && moe_slot_bar && tid < 16) {
            moe_slot_bar[tid * 16] = 0u;
        }
        // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
        const int b64 = blk >> 3;
        const int sub16 = (blk >> 1) & 3;
        const int sub8 = blk & 1;
        const int lane32 = tid & 31;
        const int k_sub = tid >> 5;
        const int k4 = tid & 3;
        const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
        unsigned int acc = 0u;
        uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
        for (int kt = k_sub; kt < 32; kt += 8) {
            const uint4 wv_nxt = (kt + 8 < 32)
                ? wp[size_t(kt + 8) * 256u]
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp = sm.sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
            wv = wv_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sr!
        __syncthreads();
        if (k4 == 0) sm.sr[k_sub * 8 + (lane32 >> 2)] = acc;
        __syncthreads();
        if (tid < 8) {
            const int mr = blk * 8 + tid;
            if (mr < n_expert) {
                const uint32_t dot_u = sm.sr[tid] + sm.sr[8 + tid] + sm.sr[16 + tid] + sm.sr[24 + tid]
                                     + sm.sr[32 + tid] + sm.sr[40 + tid] + sm.sr[48 + tid] + sm.sr[56 + tid];
                const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u);
                rl_out[mr] = float(d) * (w_scales[mr] * router_scale * x_scale);
            }
        }
        return;
    }

    // Shared Expert Gate + Up + SwiGLU (32 CTAs x 16 rows/CTA = 512 rows, Contig64 U4 SK4 + 0-VGPR ping-pong 2-deep!)
    // Pre-offset wgp/wup/xp pointers eliminate live w_base/o/kt_beg/kt_end across the 4-tile K-loop (<= 48 VGPR!).
    const uint4* wgp;
    const uint4* wup;
    const uint32_t* xp;
    {
        const int b16 = blk - n_b8; // 0..31
        if (b16 >= 32) return;
        const int k_sub = tid >> 6;         // 0..3 (Split-K=4: 4 tiles each out of 16)
        const int lane64 = tid & 63;        // 16 rows x 4 k4
        const size_t w_off = (size_t(b16 >> 2) * 16u + size_t(k_sub) * 4u) * 256u
                           + size_t(b16 & 3) * 64u + size_t(lane64);
        wgp = reinterpret_cast<const uint4*>(sh_gate_base) + w_off;
        wup = reinterpret_cast<const uint4*>(sh_up_base) + w_off;
        xp = sm.sx + k_sub * 128 + (lane64 & 3);
    }

    unsigned int ag = 0u, au = 0u;
    uint4 g = wgp[0];
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const uint4 u = wup[0];
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
        wup += 256u;
        xp += 32;
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sp!
    __syncthreads();
    {
        const int ep_k_sub = int(threadIdx.x >> 6);
        const int ep_lane64 = int(threadIdx.x & 63);
        if ((ep_lane64 & 3) == 0) {
            sm.sp.sp_g[ep_k_sub * 16 + (ep_lane64 >> 2)] = ag;
            sm.sp.sp_u[ep_k_sub * 16 + (ep_lane64 >> 2)] = au;
        }
    }
    __syncthreads();
    if (int(threadIdx.x) < 16) {
        const int ep_t = int(threadIdx.x);
        const int ep_b16 = static_cast<int>(blockIdx.x - ((n_expert + 7) >> 3));
        const int row = ep_b16 * 16 + ep_t;
        const uint32_t dg = sm.sp.sp_g[ep_t] + sm.sp.sp_g[16 + ep_t]
                          + sm.sp.sp_g[32 + ep_t] + sm.sp.sp_g[48 + ep_t];
        const uint32_t du = sm.sp.sp_u[ep_t] + sm.sp.sp_u[16 + ep_t]
                          + sm.sp.sp_u[32 + ep_t] + sm.sp.sp_u[48 + ep_t];
        const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        float gv = float(sg_i) * (wg_sc[row] * sh_g_scale * x_scale);
        float uv = float(su_i) * (wu_sc[row] * sh_u_scale * x_scale);
        if (sh_clamp > 0.0f) {
            gv = fminf(gv, sh_clamp);
            uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp);
        }
        sh_h_out[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// Wave F4: Single-matrix inline 8 KiB FP32 quant + Full-Width 256T U8 decode for rows==1, n_in==2048
// (eliminates remaining 10x idx_k_proj + 1x ple fast_quant_compact_u8 launches!).
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_r1_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int logical_n_out, float out_scale) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);
    exec_c64_fw256_tile_2048(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                             int(blockIdx.x), sx, x_scale, x_sum);
}

// ============================================================================
// 2i. Wave F5: Multi-Row (R in {2, 4}) Inline-Quant Mixed U4+U8, Router+sh_gate,
//     & Single-Matrix U8 K=2048 Kernels (B=4/B=8 Roofline: 0 LMEM, 357/356 nodes!)
// ============================================================================
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_to_sx(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0,
                                float& xsc1, uint32_t& xsu1,
                                float& xsc2, uint32_t& xsu2,
                                float& xsc3, uint32_t& xsu3) {
    static_assert(R == 2 || R == 4);
    inline_quant_fp32_2048_to_sx(x, sx, xsc0, xsu0);
    __syncthreads();
    const int r1 = (1 < rows) ? 1 : 0;
    inline_quant_fp32_2048_to_sx(x + size_t(r1) * 2048u, sx + 512, xsc1, xsu1);
    if constexpr (R == 4) {
        __syncthreads();
        const int r2 = (2 < rows) ? 2 : 0;
        inline_quant_fp32_2048_to_sx(x + size_t(r2) * 2048u, sx + 1024, xsc2, xsu2);
        __syncthreads();
        const int r3 = (3 < rows) ? 3 : 0;
        inline_quant_fp32_2048_to_sx(x + size_t(r3) * 2048u, sx + 1536, xsc3, xsu3);
    }
    __syncthreads();
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                            float* y, int logical_n_out, float out_scale, int b64, int rows,
                            uint32_t* sx,
                            float xsc0, uint32_t xsu0, float xsc1, uint32_t xsu1,
                            float xsc2, uint32_t xsu2, float xsc3, uint32_t xsu3) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);             acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[512 + ko_off], acc1);       acc1 = __dp4a(hi, sx[512 + ko_off + 4], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(lo, sx[1024 + ko_off], acc2);  acc2 = __dp4a(hi, sx[1024 + ko_off + 4], acc2);
                acc3 = __dp4a(lo, sx[1536 + ko_off], acc3);  acc3 = __dp4a(hi, sx[1536 + ko_off + 4], acc3);
            }
        };
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32; // 2048 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;

            const uint32_t* xp0 = sx + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);

            const uint32_t* xp1 = sx + 512 + ko;
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);

            if constexpr (R == 4) {
                const uint32_t* xp2 = sx + 1024 + ko;
                acc2 = __dp4a(w_cur.x, xp2[0],  acc2); acc2 = __dp4a(w_cur.y, xp2[4],  acc2);
                acc2 = __dp4a(w_cur.z, xp2[8],  acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);

                const uint32_t* xp3 = sx + 1536 + ko;
                acc3 = __dp4a(w_cur.x, xp3[0],  acc3); acc3 = __dp4a(w_cur.y, xp3[4],  acc3);
                acc3 = __dp4a(w_cur.z, xp3[8],  acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
            }
            w_cur = w_nxt;
        }
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred reuse, 0 end barriers!).
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            // Wave M7-A: Sink w_sc/w_su metadata pointers into epilogue (zero K-loop live-range!).
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                int32_t sd;
                if (is_u4) {
                    sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                }
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if constexpr (R == 4) {
                if (2 < rows) emit(acc2, xsu2, xsc2, 2);
                if (3 < rows) emit(acc3, xsu3, xsc3, 3);
            }
        }
    }
}

// Wave M4-B + Wave M7-A: Zero-reload 2-Pass K-Half tile executor for R==2 using ONLY sx[512]
// (2,112 B total SMEM <= 3 KiB cliff!) + #pragma unroll 1 + per-word unpack + sunk epilogue -> <= 48 VGPR!
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r2_2pass(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q0_hi,
                                  float xsc1, uint32_t xsu1, uint32_t q1_hi) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);       acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[256 + ko_off], acc1); acc1 = __dp4a(hi, sx[256 + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 8; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = (kt - 8) * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
            w_cur = w_nxt;
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 16; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = (kt - 16) * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
        }
    }
}

// Wave M9-A2: Zero-reload 4-Pass K-Quarter quantizer for up to 4 rows using ONLY sx[512] (2,048 B)
// + rbuf (32 B) = 2,080 B static SMEM (ELF <= 2,612 B <= 3,072 B S80 4-Cluster SMEM cliff)!
// Bijective K-Quarter register staging (0 local stack arrays, 0 LMEM, 0-ULP exact):
//   Pass 0 (K[0..511]):    tid < 128 writes v_lo directly into sx[ri*128 + tid]
//   Pass 1 (K[512..1023]): tid >= 128 parks v_lo in q_a{ri}, swaps into sx[ri*128 + (tid-128)]
//   Pass 2 (K[1024..1535]):tid < 128 parks v_hi in q_a{ri}, swaps into sx[ri*128 + tid]
//   Pass 3 (K[1536..2047]):tid >= 128 parks v_hi in q_b{ri}, swaps into sx[ri*128 + (tid-128)]
__device__ __forceinline__ void
inline_quant_fp32_2048_r4_qtr0(const float* __restrict__ x, int rows, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    // Wave X7-A (CF-06b): Sole audited hot caller is 32-CTA contention-free router_shgate_inline_rN.
    // Replacing 9-barrier/row half_smem (36 barriers + 8x 4T serial trees!) with shfl_xor + double-buffered
    // s_wsum[16] drops 36 -> <=8 barriers (96 B SMEM <= 128 B; total R==4 SMEM <= 2,400 B << 3,072 B).
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16];

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            const float row_amax = imma_block_max_256_shfl(am, s_wmax);
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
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
            if (tid < 128) {
                sx[ri * 128 + tid] = v_lo;
                r_qa = v_hi;
            } else {
                r_qa = v_lo;
                r_qb = v_hi;
            }
            r_su = imma_block_sum_u_256_shfl(lsum, s_wsum + ((ri & 1) << 3));
        } else if (tid < 128) {
            sx[ri * 128 + tid] = 0x80808080u;
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else              { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
    }
    if (rows < 4) __syncthreads(); // CTA-uniform RAW barrier for tail 0x80808080u fills when rows < 4.
}

// Wave M9-A2: Zero-reload 4-Pass K-Quarter tile executor for R==4 using ONLY sx[512]
// (2,080 B total SMEM <= 3 KiB S80 4-Cluster cliff!) + #pragma unroll 1 + per-word unpack
// + 2-deep prefetch + sunk epilogue -> 0 LMEM, 0-ULP exact!
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r4_4pass(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q_a0, uint32_t q_b0,
                                  float xsc1, uint32_t xsu1, uint32_t q_a1, uint32_t q_b1,
                                  float xsc2, uint32_t xsu2, uint32_t q_a2, uint32_t q_b2,
                                  float xsc3, uint32_t xsu3, uint32_t q_a3, uint32_t q_b3) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_a0;
                sx[1 * 128 + lt] = q_a1;
                sx[2 * 128 + lt] = q_a2;
                sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_a0;
                sx[1 * 128 + tid] = q_a1;
                sx[2 * 128 + tid] = q_a2;
                sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_b0;
                sx[1 * 128 + lt] = q_b1;
                sx[2 * 128 + lt] = q_b2;
                sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        constexpr int k_qtr = 4; // 512 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off],       acc0); acc0 = __dp4a(hi, sx[ko_off + 4],       acc0);
            acc1 = __dp4a(lo, sx[128 + ko_off], acc1); acc1 = __dp4a(hi, sx[128 + ko_off + 4], acc1);
            acc2 = __dp4a(lo, sx[256 + ko_off], acc2); acc2 = __dp4a(hi, sx[256 + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sx[384 + ko_off], acc3); acc3 = __dp4a(hi, sx[384 + ko_off + 4], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const int kt_nxt = p * k_qtr + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128)
                    ? wp[size_t(kt_nxt) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        constexpr int k64 = 32;  // 2048 / 64
        constexpr int k_qtr = 8; // 512 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[ko_off],       acc0);
            acc1 = __dp4a(ww, sx[128 + ko_off], acc1);
            acc2 = __dp4a(ww, sx[256 + ko_off], acc2);
            acc3 = __dp4a(ww, sx[384 + ko_off], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const int kt_nxt = p * k_qtr + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64)
                    ? wp[size_t(kt_nxt) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            // Sink w_sc/w_su metadata pointers into epilogue (zero K-loop live-range!).
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if (2 < rows) emit(acc2, xsu2, xsc2, 2);
            if (3 < rows) emit(acc3, xsu3, xsc3, 3);
        }
    }
}

// Wave X10-B2: 0-shuffle inline FP32(2048)->Compact-U8 quantizers & 2-Pass/4-Pass tile executors
// for 86-92 CTA mixed4/mixed5 kernels (eliminates CF-06 cluster mutex without touching legacy
// r2_half0/r4_qtr0 used by 32-CTA contention-free router_shgate_inline_rN; SMEM 2,080 B << 3 KiB).
__device__ __forceinline__ void
inline_quant_fp32_2048_0shfl_r2(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    uint32_t q0_lo = 0x80808080u, q1_lo = 0x80808080u;
    q0_hi = 0x80808080u; q1_hi = 0x80808080u;
    xsc0 = 0.0f; xsc1 = 0.0f;
    xsu0 = 2048u * 128u; xsu1 = 2048u * 128u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            sx[tid] = __float_as_uint(am);
            __syncthreads();
            if (tid < 8) {
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) m = fmaxf(m, __uint_as_float(sx[tid * 32 + j]));
                sx[256 + tid] = __float_as_uint(m);
            }
            __syncthreads();
            const float row_amax = fmaxf(
                fmaxf(fmaxf(__uint_as_float(sx[256]), __uint_as_float(sx[257])),
                      fmaxf(__uint_as_float(sx[258]), __uint_as_float(sx[259]))),
                fmaxf(fmaxf(__uint_as_float(sx[260]), __uint_as_float(sx[261])),
                      fmaxf(__uint_as_float(sx[262]), __uint_as_float(sx[263]))));
            const float r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                const float inv = 127.0f / row_amax;
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            sx[tid] = lsum;
            __syncthreads();
            if (tid < 8) {
                uint32_t su = 0u;
#pragma unroll
                for (int j = 0; j < 32; ++j) su += sx[tid * 32 + j];
                sx[256 + tid] = su;
            }
            __syncthreads();
            const uint32_t r_su = ((sx[256] + sx[257]) + (sx[258] + sx[259]))
                                + ((sx[260] + sx[261]) + (sx[262] + sx[263]));
            if (ri == 0) { xsc0 = r_sc; xsu0 = r_su; q0_lo = v_lo; q0_hi = v_hi; }
            else         { xsc1 = r_sc; xsu1 = r_su; q1_lo = v_lo; q1_hi = v_hi; }
            __syncthreads();
        }
    }
    sx[tid] = q0_lo;
    sx[256 + tid] = q1_lo;
    __syncthreads();
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_0shfl_r2(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q0_hi,
                                  float xsc1, uint32_t xsu1, uint32_t q1_hi) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);       acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[256 + ko_off], acc1); acc1 = __dp4a(hi, sx[256 + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 8; kt < k128; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = (kt - 8) * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(wv.x, xp0[0],  acc0); acc1 = __dp4a(wv.x, xp1[0],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.y, xp0[4],  acc0); acc1 = __dp4a(wv.y, xp1[4],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.z, xp0[8],  acc0); acc1 = __dp4a(wv.z, xp1[8],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.w, xp0[12], acc0); acc1 = __dp4a(wv.w, xp1[12], acc1);
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 16; kt < k64; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = (kt - 16) * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(wv.x, xp0[0],  acc0); acc1 = __dp4a(wv.x, xp1[0],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.y, xp0[4],  acc0); acc1 = __dp4a(wv.y, xp1[4],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.z, xp0[8],  acc0); acc1 = __dp4a(wv.z, xp1[8],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.w, xp0[12], acc0); acc1 = __dp4a(wv.w, xp1[12], acc1);
        }
    }

    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reduction.
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
        }
    }
}

__device__ __forceinline__ void
inline_quant_fp32_2048_0shfl_r4(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                                float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                                float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                                float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    uint32_t q0_0 = 0x80808080u, q1_0 = 0x80808080u, q2_0 = 0x80808080u, q3_0 = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 2048u * 128u, r_q0 = 0x80808080u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            sx[tid] = __float_as_uint(am);
            __syncthreads();
            if (tid < 8) {
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) m = fmaxf(m, __uint_as_float(sx[tid * 32 + j]));
                sx[256 + tid] = __float_as_uint(m);
            }
            __syncthreads();
            const float row_amax = fmaxf(
                fmaxf(fmaxf(__uint_as_float(sx[256]), __uint_as_float(sx[257])),
                      fmaxf(__uint_as_float(sx[258]), __uint_as_float(sx[259]))),
                fmaxf(fmaxf(__uint_as_float(sx[260]), __uint_as_float(sx[261])),
                      fmaxf(__uint_as_float(sx[262]), __uint_as_float(sx[263]))));
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                const float inv = 127.0f / row_amax;
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                r_q0 = v_lo;
                r_qa = v_hi;
            } else {
                r_qa = v_lo;
                r_qb = v_hi;
            }
            sx[tid] = lsum;
            __syncthreads();
            if (tid < 8) {
                uint32_t su = 0u;
#pragma unroll
                for (int j = 0; j < 32; ++j) su += sx[tid * 32 + j];
                sx[256 + tid] = su;
            }
            __syncthreads();
            r_su = ((sx[256] + sx[257]) + (sx[258] + sx[259]))
                 + ((sx[260] + sx[261]) + (sx[262] + sx[263]));
            __syncthreads();
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q0_0 = r_q0; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q1_0 = r_q0; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q2_0 = r_q0; q_a2 = r_qa; q_b2 = r_qb; }
        else              { xsc3 = r_sc; xsu3 = r_su; q3_0 = r_q0; q_a3 = r_qa; q_b3 = r_qb; }
    }
    if (tid < 128) {
        sx[0 * 128 + tid] = q0_0;
        sx[1 * 128 + tid] = q1_0;
        sx[2 * 128 + tid] = q2_0;
        sx[3 * 128 + tid] = q3_0;
    }
    __syncthreads();
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_0shfl_r4(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q_a0, uint32_t q_b0,
                                  float xsc1, uint32_t xsu1, uint32_t q_a1, uint32_t q_b1,
                                  float xsc2, uint32_t xsu2, uint32_t q_a2, uint32_t q_b2,
                                  float xsc3, uint32_t xsu3, uint32_t q_a3, uint32_t q_b3) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    auto swap_quarter = [&](int p) {
        __syncthreads();
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_a0; sx[1 * 128 + lt] = q_a1;
                sx[2 * 128 + lt] = q_a2; sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_a0; sx[1 * 128 + tid] = q_a1;
                sx[2 * 128 + tid] = q_a2; sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_b0; sx[1 * 128 + lt] = q_b1;
                sx[2 * 128 + lt] = q_b2; sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads();
    };

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_qtr = 4;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off],       acc0); acc0 = __dp4a(hi, sx[ko_off + 4],       acc0);
            acc1 = __dp4a(lo, sx[128 + ko_off], acc1); acc1 = __dp4a(hi, sx[128 + ko_off + 4], acc1);
            acc2 = __dp4a(lo, sx[256 + ko_off], acc2); acc2 = __dp4a(hi, sx[256 + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sx[384 + ko_off], acc3); acc3 = __dp4a(hi, sx[384 + ko_off + 4], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const uint4 wv = wp[size_t(p * k_qtr + kt) * 256u];
                const int ko = kt * 32 + k4;
                dp_word(wv.x, ko + 0);
                asm volatile("" ::: "memory");
                dp_word(wv.y, ko + 8);
                asm volatile("" ::: "memory");
                dp_word(wv.z, ko + 16);
                asm volatile("" ::: "memory");
                dp_word(wv.w, ko + 24);
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_qtr = 8;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[ko_off],       acc0);
            acc1 = __dp4a(ww, sx[128 + ko_off], acc1);
            acc2 = __dp4a(ww, sx[256 + ko_off], acc2);
            acc3 = __dp4a(ww, sx[384 + ko_off], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const uint4 wv = wp[size_t(p * k_qtr + kt) * 256u];
                const int ko = kt * 16 + k4;
                dp_u8_word(wv.x, ko + 0);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.y, ko + 4);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.z, ko + 8);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.w, ko + 12);
            }
            if (p < 3) swap_quarter(p);
        }
    }

    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sx);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if (2 < rows) emit(acc2, xsu2, xsc2, 2);
            if (3 < rows) emit(acc3, xsu3, xsc3, 3);
        }
    }
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                     float* y, int logical_n_out, float out_scale, int b64, int rows,
                                     uint32_t* sx,
                                     const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
#else
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
#endif
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    const int rem = min(R, rows - row_base);
    x_u32    += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums   += row_base;
    y        += size_t(row_base) * size_t(logical_n_out);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R17-C + R19-B2a2 + R20-2B (HIP-only): 1-pass LDS across R in {2, 4, 8, 16} (4/8/16/32 KiB, 0 swap barriers).
    constexpr int kStride = 512;
    constexpr int kPasses = 1;
#else
    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);
#endif

    auto load_chunk = [&](int p) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        (void)p;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const bool inb = (ri < rem);
            const uint32_t* src = inb ? (x_u32 + size_t(ri) * 512u) : nullptr;
            sx[ri * 512 + tid]       = inb ? src[tid]       : 0x80808080u;
            sx[ri * 512 + 256 + tid] = inb ? src[256 + tid] : 0x80808080u;
        }
#else
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sx[tid]       = (0 < rem) ? x_u32[size_t(off)]        : 0x80808080u;
            sx[256 + tid] = (1 < rem) ? x_u32[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 3 || R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * 128 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sx[(ri + 2) * 128 + wi] = (ri + 2 < rem) ? x_u32[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sx[ri * 64 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sx[(ri + 4) * 64 + wi] = (ri + 4 < rem) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
#endif
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses; // 4 for R=4, 2 for R=8 (MUSA); 16 for HIP 1-pass
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u4_1 = [&](int r, uint32_t lo, uint32_t hi, int ko_off) {
            acc[r] = __dp4a(lo, sx[r * kStride + ko_off],     acc[r]);
            acc[r] = __dp4a(hi, sx[r * kStride + ko_off + 4], acc[r]);
        };
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            if constexpr (R == 16) {
                // Wave R20-2B: 4-row scheduling slices keep R=16 <= 64 VGPR (0 spill) on gfx1030.
                auto dp_u4_4 = [&](int r0) {
                    dp_u4_1(r0 + 0, lo, hi, ko_off);
                    dp_u4_1(r0 + 1, lo, hi, ko_off);
                    dp_u4_1(r0 + 2, lo, hi, ko_off);
                    dp_u4_1(r0 + 3, lo, hi, ko_off);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                };
                dp_u4_4(0);
                dp_u4_4(4);
                dp_u4_4(8);
                dp_u4_4(12);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_u4_1(r, lo, hi, ko_off);
            }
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
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses; // 8 for R=4, 4 for R=8 (MUSA); 32 for HIP 1-pass
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_1 = [&](int r, uint32_t ww, int ko_off) {
            acc[r] = __dp4a(ww, sx[r * kStride + ko_off], acc[r]);
        };
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            if constexpr (R == 16) {
                auto dp_u8_4 = [&](int r0) {
                    dp_u8_1(r0 + 0, ww, ko_off);
                    dp_u8_1(r0 + 1, ww, ko_off);
                    dp_u8_1(r0 + 2, ww, ko_off);
                    dp_u8_1(r0 + 3, ww, ko_off);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                };
                dp_u8_4(0);
                dp_u8_4(4);
                dp_u8_4(8);
                dp_u8_4(12);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_u8_1(r, ww, ko_off);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

#if !defined(__HIP_DEVICE_COMPILE__)
    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reductions.
#endif
#pragma unroll
    for (int r = 0; r + 1 < R; r += 2) {
        imma_reduce4_u32_pair_smem(acc[r], acc[r + 1], sx);
    }
    if constexpr (R % 2 == 1) {
        imma_reduce4_u32_smem(acc[R - 1], sx);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, int r) {
                if (r < rem) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = is_u4
                        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                    y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[r]);
                }
            };
#pragma unroll
            for (int r = 0; r < R; ++r) emit(acc[r], r);
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone R=2 device helper consuming 16-way x_part_sums[rows][16] in epilogue
// (0-ULP, 0 extra main-loop VGPR, keeps consumer <= 44V without touching default exec_c64_fw256_tile_2048_prequant_rN).
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_pxsum_r2(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                           float* y, int logical_n_out, float out_scale, int b64, int rows,
                                           uint32_t* sx,
                                           const uint32_t* x_u32, const float* x_scales,
                                           const uint32_t* x_part_sums) {
    const int row_base = int(blockIdx.y) * 2;
    if (row_base >= rows) return;
    const int rem = min(2, rows - row_base);
    x_u32       += size_t(row_base) * 512u;
    x_scales    += row_base;
    x_part_sums += size_t(row_base) * 16u;
    y           += size_t(row_base) * size_t(logical_n_out);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    constexpr int kStride = 256;
    constexpr int kPasses = 2;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sx[tid]       = (0 < rem) ? x_u32[size_t(off)]        : 0x80808080u;
        sx[256 + tid] = (1 < rem) ? x_u32[512u + size_t(off)] : 0x80808080u;
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[0 * kStride + ko_off],     acc0);
            acc0 = __dp4a(hi, sx[0 * kStride + ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[1 * kStride + ko_off],     acc1);
            acc1 = __dp4a(hi, sx[1 * kStride + ko_off + 4], acc1);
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
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sx[1 * kStride + ko_off], acc1);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

#if !defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);

    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, int r) {
                if (r < rem) {
                    uint32_t xsu = 0u;
                    const uint32_t* xp = x_part_sums + size_t(r) * 16u;
#pragma unroll
                    for (int i = 0; i < 16; ++i) xsu += xp[i];
                    const int32_t sd = is_u4
                        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                    y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[r]);
                }
            };
            emit(acc0, 0);
            emit(acc1, 1);
        }
    }
}

// Wave CDM-9C2: 193-CTA (nb_wqkv + 1) prequantized GDN wqkv_gate(U4) + beta_alpha(U8) + 0-ULP non-fmaf
// Wave CDM-9E (E1): Strict config switch for 193-CTA prequantized 2-row GDN O-07 fusion (<= 48 VGPR).
static inline bool imma_musa_gdn_prequant_r2_enabled() noexcept {
    return true;
}

// Wave CDM-10A-2: Strict config switch for 193-CTA inline 2-pass streaming 2048 FP32->U8 GDN conv_r2.
// Opt-in default-OFF ("0"): S80 A/B showed 193x redundant quant broadcast (-0.32% b2_288 / -0.18% b2_1280 vs 2-CTA prequant).
static inline bool imma_musa_gdn_inline_r2_enabled() noexcept {
    return false;
}

// Wave X10-B2: Fail-closed toggle for 192-CTA 0-shfl SFU inline-quant GDN conv kernels.
// 0 = off (prequant), 1 = R==2 only, 2 = R==2 and seqs4 R<=4 (seqs4 R>4 stays prequant); invalid aborts.
static inline int imma_musa_gdn_inline_0shfl_mode() noexcept {
    return 0;
}

// Wave X99: Fail-closed opt-in toggle for the partial-amax consumer-self-quant GDN conv R2 path.
// Default OFF: unset/""/"0" -> false, "1" -> true, any other value aborts (refuse to guess).
inline bool imma_musa_gdn_inline_pmax_r2_enabled() noexcept {
    return false;
}

// Wave X99: Fail-closed opt-in toggle for SMEM pre-reduction of 16-way x_part_sums in GDN R2.
// Default OFF: unset/""/"0" -> false, "1" -> true, any other value aborts (refuse to guess).
inline bool imma_musa_gdn_pxsum_smem_reduce_r2_enabled() noexcept {
    return false;
}

// Wave X112: Fail-closed opt-in toggle for T94 B3 GDN prequant_conv 1-pass 4KB union SMEM R2 path (0-ULP).
inline bool imma_musa_gdn_prequant_1pass_4k_r2_enabled() noexcept {
    return false;
}

// Wave X112: T94 B3 ba0 1-pass 4KB union SMEM R2 kernel (4 barriers, 25V, 0-ULP).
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
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(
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
    static_assert(R == 3 || R == 4, "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel supports R in {3, 4}");
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[4][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_rN raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        const int t128 = tid & 127;
        const size_t off = size_t(p * 128 + t128);
        if (tid < 128) {
            sm.sx[0 * kStride + t128] = x_u32[0u * 512u + off];
            sm.sx[1 * kStride + t128] = x_u32[1u * 512u + off];
        } else {
            sm.sx[2 * kStride + t128] = x_u32[2u * 512u + off];
            if constexpr (R == 4) {
                sm.sx[3 * kStride + t128] = x_u32[3u * 512u + off];
            }
        }
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        }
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
            const int sub_k = tid >> 2; // 0..7 -> 8 k64 tiles per pass x 4 passes = 32 k64 tiles = 2048
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            const uint4 bw = bwp[size_t(p * 8 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            ba2 = __dp4a(bw.x, sm.sx[2 * kStride + ko0 + 0],  ba2);
            ba2 = __dp4a(bw.y, sm.sx[2 * kStride + ko0 + 4],  ba2);
            ba2 = __dp4a(bw.z, sm.sx[2 * kStride + ko0 + 8],  ba2);
            ba2 = __dp4a(bw.w, sm.sx[2 * kStride + ko0 + 12], ba2);
            if constexpr (R == 4) {
                ba3 = __dp4a(bw.x, sm.sx[3 * kStride + ko0 + 0],  ba3);
                ba3 = __dp4a(bw.y, sm.sx[3 * kStride + ko0 + 4],  ba3);
                ba3 = __dp4a(bw.z, sm.sx[3 * kStride + ko0 + 8],  ba3);
                ba3 = __dp4a(bw.w, sm.sx[3 * kStride + ko0 + 12], ba3);
            }
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle reductions.
    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
            sm.sx[64 + tid] = ba2;
            if constexpr (R == 4) sm.sx[96 + tid] = ba3;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            ba2 = imma_tree32_sum_u(sm.sx + 64);
            if constexpr (R == 4) ba3 = imma_tree32_sum_u(sm.sx + 96);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            auto emit_ba = [&](int r, unsigned int ba_dot) {
                const float vr = float(int32_t(ba_dot - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
                if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                    beta_out[size_t(r) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vr);
#else
                    beta_out[size_t(r) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vr));
#endif
                } else {
                    const int h = ba_row - v_heads;
                    const float g = vr + dt[h];
                    const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                    alpha_out[size_t(r) * size_t(v_heads) + size_t(h)] =
                        herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                    alpha_out[size_t(r) * size_t(v_heads) + size_t(h)] =
                        expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
                }
            };
            emit_ba(0, ba0);
            emit_ba(1, ba1);
            emit_ba(2, ba2);
            if constexpr (R == 4) emit_ba(3, ba3);
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R == 4) {
        imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    } else {
        imma_reduce4_u32_smem(acc2, sm.sx);
    }

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (x_sums[0] << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (x_sums[1] << 3) + (2048u << 10))) * (ws * x_scales[1]);
            sm.sv[2][r64] = float(int32_t(acc2 - (wsu << 7) - (x_sums[2] << 3) + (2048u << 10))) * (ws * x_scales[2]);
            if constexpr (R == 4) {
                sm.sv[3][r64] = float(int32_t(acc3 - (wsu << 7) - (x_sums[3] << 3) + (2048u << 10))) * (ws * x_scales[3]);
            }
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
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
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            };
            step_conv(0, sm.sv[0][col]);
            step_conv(1, sm.sv[1][col]);
            step_conv(2, sm.sv[2][col]);
            if constexpr (R == 4) step_conv(3, sm.sv[3][col]);
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        if (s < R) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave X96 (Campaign 3B, O-24 standalone sibling-tree kernel): prequantized GDN conv4 + gates
// for single-sequence sibling-tree draft windows (R in {3, 4}, parent = {-1, 0, 0} or {-1, 0, 0, 0}).
// Preserves exact 2,048 B raw SMEM, priv=0, atom=0, 0 __shfl_down_sync, .has_barrier=true.
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel(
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
    static_assert(R == 3 || R == 4, "imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel supports R in {3, 4}");
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[4][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_sibling_rN raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        const int t128 = tid & 127;
        const size_t off = size_t(p * 128 + t128);
        if (tid < 128) {
            sm.sx[0 * kStride + t128] = x_u32[0u * 512u + off];
            sm.sx[1 * kStride + t128] = x_u32[1u * 512u + off];
        } else {
            sm.sx[2 * kStride + t128] = x_u32[2u * 512u + off];
            if constexpr (R == 4) {
                sm.sx[3 * kStride + t128] = x_u32[3u * 512u + off];
            }
        }
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        }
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
            const uint4 bw = bwp[size_t(p * 8 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            ba2 = __dp4a(bw.x, sm.sx[2 * kStride + ko0 + 0],  ba2);
            ba2 = __dp4a(bw.y, sm.sx[2 * kStride + ko0 + 4],  ba2);
            ba2 = __dp4a(bw.z, sm.sx[2 * kStride + ko0 + 8],  ba2);
            ba2 = __dp4a(bw.w, sm.sx[2 * kStride + ko0 + 12], ba2);
            if constexpr (R == 4) {
                ba3 = __dp4a(bw.x, sm.sx[3 * kStride + ko0 + 0],  ba3);
                ba3 = __dp4a(bw.y, sm.sx[3 * kStride + ko0 + 4],  ba3);
                ba3 = __dp4a(bw.z, sm.sx[3 * kStride + ko0 + 8],  ba3);
                ba3 = __dp4a(bw.w, sm.sx[3 * kStride + ko0 + 12], ba3);
            }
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
            sm.sx[64 + tid] = ba2;
            if constexpr (R == 4) sm.sx[96 + tid] = ba3;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            ba2 = imma_tree32_sum_u(sm.sx + 64);
            if constexpr (R == 4) ba3 = imma_tree32_sum_u(sm.sx + 96);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            auto emit_ba = [&](int r, unsigned int ba_dot) {
                const float vr = float(int32_t(ba_dot - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
                if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                    beta_out[size_t(r) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vr);
#else
                    beta_out[size_t(r) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vr));
#endif
                } else {
                    const int h = ba_row - v_heads;
                    const float g = vr + dt[h];
                    const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                    alpha_out[size_t(r) * size_t(v_heads) + size_t(h)] =
                        herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                    alpha_out[size_t(r) * size_t(v_heads) + size_t(h)] =
                        expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
                }
            };
            emit_ba(0, ba0);
            emit_ba(1, ba1);
            emit_ba(2, ba2);
            if constexpr (R == 4) emit_ba(3, ba3);
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R == 4) {
        imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    } else {
        imma_reduce4_u32_smem(acc2, sm.sx);
    }

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (x_sums[0] << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (x_sums[1] << 3) + (2048u << 10))) * (ws * x_scales[1]);
            sm.sv[2][r64] = float(int32_t(acc2 - (wsu << 7) - (x_sums[2] << 3) + (2048u << 10))) * (ws * x_scales[2]);
            if constexpr (R == 4) {
                sm.sv[3][r64] = float(int32_t(acc3 - (wsu << 7) - (x_sums[3] << 3) + (2048u << 10))) * (ws * x_scales[3]);
            }
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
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
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            };
            step_conv(0, sm.sv[0][col]);
            const float r0_s0 = s0, r0_s1 = s1, r0_s2 = s2;
            step_conv(1, sm.sv[1][col]);
            s0 = r0_s0;
            s1 = r0_s1;
            s2 = r0_s2;
            step_conv(2, sm.sv[2][col]);
            if constexpr (R == 4) {
                s0 = r0_s0;
                s1 = r0_s1;
                s2 = r0_s2;
                step_conv(3, sm.sv[3][col]);
            }
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        if (s < R) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave CDM-10A-2: 2-pass streaming inline FP32(2048)->Compact-U8 + 193-CTA fused GDN U4 wqkv_gate + U8 beta_alpha
// + 0-ULP fmaf causal conv4 + SiLU + arbitrary snaps mask + alpha/beta epilogue.
// Eliminates 30x 2-CTA fast_quant_compact_u8_kernel(2048) drains while keeping 0 local arrays, <= 48 VGPR,
// and 2,112 B raw SMEM (<= 2,644 B ELF <= 3,072 B 4-Cluster cliff).
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_inline_gdn_conv_r2_kernel(
    const float* __restrict__ x,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int raw_blk = int(blockIdx.x);
    if (raw_blk > nb_wqkv) return;
    // U8-first block mapping: schedule 32-step U8 beta_alpha at hardware blockIdx.x==0 (wave 0).
    const int blk = (raw_blk == 0) ? nb_wqkv : (raw_blk - 1);
    const bool is_ba = (blk == nb_wqkv);

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;
    __shared__ union {
        float wmax[16];
        uint32_t wsum[16];
    } s_meta;
    static_assert(sizeof(sm) == 2048u, "inline_gdn_conv_r2 sm must stay == 2,048 B");
    static_assert(sizeof(s_meta) == 64u, "inline_gdn_conv_r2 s_meta must stay == 64 B");
    static_assert(sizeof(sm) + sizeof(s_meta) <= 2112u, "inline_gdn_conv_r2 raw SMEM must stay <= 2,112 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const float4* x4_0 = reinterpret_cast<const float4*>(x);
    const float4* x4_1 = x4_0 + 512u;

    // Pass A (streaming amax): 1 float4 live at a time -> 0 local arrays, matches imma_block_max_256_shfl 0-ULP.
    {
        float am0;
        {
            const float4 v = x4_0[tid];
            am0 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        }
        {
            const float4 v = x4_0[tid + 256];
            am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        float am1;
        {
            const float4 v = x4_1[tid];
            am1 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        }
        {
            const float4 v = x4_1[tid + 256];
            am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#if defined(__MUSA_BUILD__)
        float* sf0 = reinterpret_cast<float*>(sm.sx);
        float* sf1 = sf0 + 256;
        sf0[tid] = am0;
        sf1[tid] = am1;
        __syncthreads();
        const int lane = tid & 31;
#pragma unroll
        for (int stride = 16; stride >= 1; stride >>= 1) {
            if (lane < stride) {
                sf0[tid] = fmaxf(sf0[tid], sf0[tid + stride]);
                sf1[tid] = fmaxf(sf1[tid], sf1[tid + stride]);
            }
            __syncthreads();
        }
        if (lane == 0) {
            s_meta.wmax[tid >> 5] = sf0[tid];
            s_meta.wmax[8 + (tid >> 5)] = sf1[tid];
        }
#else
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 16));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 8));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 4));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        if ((tid & 31) == 0) s_meta.wmax[tid >> 5] = am0;
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 16));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 8));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 4));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        if ((tid & 31) == 0) s_meta.wmax[8 + (tid >> 5)] = am1;
#endif
    }
    __syncthreads();

    const float rmax0 = fmaxf(
        fmaxf(fmaxf(s_meta.wmax[0], s_meta.wmax[1]), fmaxf(s_meta.wmax[2], s_meta.wmax[3])),
        fmaxf(fmaxf(s_meta.wmax[4], s_meta.wmax[5]), fmaxf(s_meta.wmax[6], s_meta.wmax[7])));
    const float rmax1 = fmaxf(
        fmaxf(fmaxf(s_meta.wmax[8], s_meta.wmax[9]), fmaxf(s_meta.wmax[10], s_meta.wmax[11])),
        fmaxf(fmaxf(s_meta.wmax[12], s_meta.wmax[13]), fmaxf(s_meta.wmax[14], s_meta.wmax[15])));

    const float xsc0 = (rmax0 > 0.0f) ? (rmax0 * (1.0f / 127.0f)) : 0.0f;
    const float inv0 = (rmax0 > 0.0f) ? (127.0f / rmax0) : 0.0f;
    const float xsc1 = (rmax1 > 0.0f) ? (rmax1 * (1.0f / 127.0f)) : 0.0f;
    const float inv1 = (rmax1 > 0.0f) ? (127.0f / rmax1) : 0.0f;

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    uint32_t lsum0 = 0u, lsum1 = 0u;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        if (inv0 > 0.0f || xsc0 > 0.0f) {
            sm.sx[tid] = pack4_u8_from_f4(x4_0[off], inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        if (inv1 > 0.0f || xsc1 > 0.0f) {
            sm.sx[256 + tid] = pack4_u8_from_f4(x4_1[off], inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u;

    if (!is_ba) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const auto* wb = static_cast<const uint8_t*>(wqkv_base);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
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
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses;
        const auto* wb = static_cast<const uint8_t*>(ba_base);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], acc1);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

#if defined(__MUSA_BUILD__)
    // 0-shfl SMEM tree reductions reusing sm.sx (zero extra SMEM bytes).
    __syncthreads();
    sm.sx[tid] = lsum0;
    sm.sx[256 + tid] = lsum1;
    __syncthreads();
    {
        const int lane = tid & 31;
#pragma unroll
        for (int stride = 16; stride >= 1; stride >>= 1) {
            if (lane < stride) {
                sm.sx[tid] += sm.sx[tid + stride];
                sm.sx[256 + tid] += sm.sx[256 + tid + stride];
            }
            __syncthreads();
        }
        if (lane == 0) {
            s_meta.wsum[tid >> 5] = sm.sx[tid];
            s_meta.wsum[8 + (tid >> 5)] = sm.sx[256 + tid];
        }
    }
    __syncthreads();
    sm.sx[tid] = acc0;
    sm.sx[256 + tid] = acc1;
    __syncthreads();
    if (k4 == 0) {
        acc0 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        acc1 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
    }
#else
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Publish warp-reduced x_sums into s_meta.wsum (s_meta.wmax reads retired before K-loop).
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 16);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 4);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 16);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 4);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
    if ((tid & 31) == 0) {
        s_meta.wsum[tid >> 5] = lsum0;
        s_meta.wsum[8 + (tid >> 5)] = lsum1;
    }
#endif

    // Shared WAR barrier: retires sm.sx reads before sm.sv writes AND publishes s_meta.wsum[0..15].
    __syncthreads();

    if (k4 == 0) {
        const uint32_t xsu0 =
            ((s_meta.wsum[0] + s_meta.wsum[1]) + (s_meta.wsum[2] + s_meta.wsum[3])) +
            ((s_meta.wsum[4] + s_meta.wsum[5]) + (s_meta.wsum[6] + s_meta.wsum[7]));
        const uint32_t xsu1 =
            ((s_meta.wsum[8] + s_meta.wsum[9]) + (s_meta.wsum[10] + s_meta.wsum[11])) +
            ((s_meta.wsum[12] + s_meta.wsum[13]) + (s_meta.wsum[14] + s_meta.wsum[15]));
        if (!is_ba) {
            const int mr = blk * 64 + r64;
            if (mr < wqkv_n_out) {
                const auto* wb = static_cast<const uint8_t*>(wqkv_base);
                const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            }
        } else if (r64 < ba_n_out) {
            const auto* wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(wb + ba_sc_off)[r64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + ba_ws_off)[r64];
            sm.sv[0][r64] = float(int32_t(acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            sm.sv[1][r64] = float(int32_t(acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
        }
    }
    __syncthreads();

    // Parallel epilogue (s = tid >> 6 in 0..3, col = tid & 63): exact 0-ULP parity with prequant_gdn_conv_r2_kernel.
    const int s = tid >> 6;
    const int col = tid & 63;
    if (!is_ba) {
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
                qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
                qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
            }
        } else if (mr < wqkv_n_out) {
            if (s < 2) {
                qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
            }
        }
    } else if (s < 2 && col < ba_n_out && col < 2 * v_heads) {
        if (col < v_heads) {
            const float vb = sm.sv[s][col];
            beta_out[size_t(s) * size_t(v_heads) + size_t(col)] = 1.0f / (1.0f + expf(-vb));
        } else {
            const int h = col - v_heads;
            const float g = sm.sv[s][col] + dt[h];
            alpha_out[size_t(s) * size_t(v_heads) + size_t(h)] =
                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
        }
    }
}

// Wave M10-S4B + Wave X8-C: 192-CTA zero-tail-wave LPT piggyback (eliminates 193rd orphan tail CTA!)
// per-sequence causal conv4 + SiLU + past/snap + alpha/beta epilogue for b4 (R=4) & b8 (R=8).
// Uses union-aliased SMEM (sx[512] <-> sv[R][64] == 2,048 B raw) to sever K-loop vs epilogue live-ranges
// so VGPR stays <= 64 (4-CTA/MP), 0 B LMEM, 0 global atomics, 0 inline FP32 quantization.
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    int rows,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 2 || R == 4 || R == 8, "prequant_gdn_conv_seqs4_rN_kernel supports R in {2, 4, 8}");
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[R][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_seqs4 raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    // Wave X8-C LPT piggyback: place ba rows onto lightest z-only CTAs (blk >= conv_dim>>6) when they fit.
    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    // Wave X20-C: Hoist piggybacked U8 beta_alpha dot product BEFORE load_chunk(0) using the
    // 32-lane direct SLC-hot x_u32 path (mirrors slc_rN_kernel, 0 extra SMEM, strictly 0-ULP:
    // 32 tiles x 4 k4, uint32 __dp4a sum associative/commutative). Removes cross-K-loop ba0..ba7
    // (4/8 VGPR) & kBaP/kBaLanes from the hot wqkv K-loop to fit <=48 VGPR (4-Cluster).
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? x_u32[size_t(off)]        : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? x_u32[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    // Wave X20-C: Complete piggybacked U8 beta_alpha row BEFORE load_chunk(0) (sm.sx is free here).
    // Row-serialized (#pragma unroll 1) single-accumulator 1-warp (tid < 32) loop:
    // avoids both unrolled VGPR explosion (V=92/124 -> V=36/40 4-Cluster, 0 spill) and multi-warp
    // strided L1/L2 thrash (8-warp tid<R*32 regressed B=8 by -14 tok/s on S80).
    if (do_ba) {
        if (tid < 32) {
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4);
            const size_t tile_base = size_t(tid) * 256u;
#pragma unroll 1
            for (int r = 0; r < R; ++r) {
                unsigned int ba = 0u;
                const bool r_ok = (r < rows);
                const size_t r_off = size_t(r) * 512u;
#pragma unroll 1
                for (int k4i = 0; k4i < 4; ++k4i) {
                    const uint4 bw = bwp[tile_base + size_t(k4i)];
                    const int ko = tid * 16 + k4i;
                    const uint32_t x0 = r_ok ? x_u32[r_off + size_t(ko + 0)]  : 0x80808080u;
                    const uint32_t x1 = r_ok ? x_u32[r_off + size_t(ko + 4)]  : 0x80808080u;
                    const uint32_t x2 = r_ok ? x_u32[r_off + size_t(ko + 8)]  : 0x80808080u;
                    const uint32_t x3 = r_ok ? x_u32[r_off + size_t(ko + 12)] : 0x80808080u;
                    ba = __dp4a(bw.x, x0, ba);
                    ba = __dp4a(bw.y, x1, ba);
                    ba = __dp4a(bw.z, x2, ba);
                    ba = __dp4a(bw.w, x3, ba);
                }
                sm.sx[r * 32 + tid] = ba;
            }
        }
        __syncthreads();
        if (tid < R && tid < rows && ba_row < 2 * v_heads) {
            const uint32_t ba_sum = imma_tree32_sum_u(sm.sx + tid * 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float vb = float(int32_t(ba_sum - ((wsu + x_sums[tid]) << 7) + 2048u * 16384u)) * (ws * x_scales[tid]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vb);
#else
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
            }
        }
        // WAR barrier: retire sm.sx reads before load_chunk(0) overwrites sm.sx.
        __syncthreads();
    }

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        if constexpr (R >= 4) {
            acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        }
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, sm.sx[4 * kStride + ko_off], acc4); acc4 = __dp4a(hi, sm.sx[4 * kStride + ko_off + 4], acc4);
            acc5 = __dp4a(lo, sm.sx[5 * kStride + ko_off], acc5); acc5 = __dp4a(hi, sm.sx[5 * kStride + ko_off + 4], acc5);
            acc6 = __dp4a(lo, sm.sx[6 * kStride + ko_off], acc6); acc6 = __dp4a(hi, sm.sx[6 * kStride + ko_off + 4], acc6);
            acc7 = __dp4a(lo, sm.sx[7 * kStride + ko_off], acc7); acc7 = __dp4a(hi, sm.sx[7 * kStride + ko_off + 4], acc7);
        }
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
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // WAR barrier: every thread finished reading sm.sx before reusing sm.sx for 0-shuffle reductions.
    __syncthreads();

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < rows) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * x_scales[r]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1);
            if constexpr (R >= 4) { store_u4(acc2, 2); store_u4(acc3, 3); }
            if constexpr (R == 8) {
                store_u4(acc4, 4); store_u4(acc5, 5); store_u4(acc6, 6); store_u4(acc7, 7);
            }
        }
    }
    __syncthreads();

    // 256-thread 4-sequence parallel epilogue (s = tid >> 6 in 0..3, col = tid & 63):
    // 100% CTA utilization on b8 (4 seqs in parallel) and 4x parallel stores for z.
    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < sc.n_seq && s < R) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
            const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
            float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
            float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
            const bool flip = (sc.d_parity != nullptr) && (sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int row = first + r;
                const float vr = sm.sv[row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1;
                s1 = s2;
                s2 = vr;
                if (r == 0 && alt_past && (sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0;
                    ps[1] = s1;
                    ps[2] = s2;
                }
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            }
            p[0] = s0;
            p[1] = s1;
            p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < rows; r += 4) {
            qkv_gate_out[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}

#if defined(__MUSA_BUILD__)
// Wave X17-B: 0-barrier SLC-direct GDN seqs4 proj kernel (R in {4, 8}).
// Eliminates all pass boundaries/load_chunk __syncthreads() by reading SLC-hot x_u32 directly;
// uint32 __dp4a accumulation is associative/commutative -> strictly 0-ULP identical to prequant kernel.
// Raw SMEM = 2,048 B (<= 2,500 B), 0-shfl, 0-atomic, 0-LMEM.
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    int rows,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 4 || R == 8, "prequant_gdn_conv_seqs4_slc_rN_kernel supports R in {4, 8}");
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[R][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_seqs4_slc_rN raw SMEM must stay <= 2,048 B");

    int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    auto load_x_bounded = [&](int r, int wo) -> uint32_t {
        return (r < rows) ? x_u32[uint32_t(r) * 512u + uint32_t(wo)] : 0x80808080u;
    };

    // Wave X41-B (port of X20-C): Row-serialized single-accumulator 1-warp (tid < 32) beta_alpha loop
    // eliminates unrolled 8-acc VGPR explosion (V=124, PRIV=136 B -> V<=48 4-Cluster, 0 spill, 0-ULP).
    if (do_ba) {
        if (tid < 32) {
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4);
            const size_t tile_base = size_t(tid) * 256u;
#pragma unroll 1
            for (int r = 0; r < R; ++r) {
                unsigned int ba = 0u;
#pragma unroll 1
                for (int k4i = 0; k4i < 4; ++k4i) {
                    const uint4 bw = bwp[tile_base + size_t(k4i)];
                    const int ko = tid * 16 + k4i;
                    ba = __dp4a(bw.x, load_x_bounded(r, ko + 0),  ba);
                    ba = __dp4a(bw.y, load_x_bounded(r, ko + 4),  ba);
                    ba = __dp4a(bw.z, load_x_bounded(r, ko + 8),  ba);
                    ba = __dp4a(bw.w, load_x_bounded(r, ko + 12), ba);
                }
                sm.sx[r * 32 + tid] = ba;
            }
        }
        __syncthreads();
        if (tid < R && tid < rows && ba_row < 2 * v_heads) {
            const uint32_t ba_sum = imma_tree32_sum_u(sm.sx + tid * 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float vb = float(int32_t(ba_sum - ((wsu + x_sums[tid]) << 7) + 2048u * 16384u)) * (ws * x_scales[tid]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vb);
#else
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 16u * 256u + size_t(tid);
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, load_x_bounded(0, ko_off), acc0); acc0 = __dp4a(hi, load_x_bounded(0, ko_off + 4), acc0);
        acc1 = __dp4a(lo, load_x_bounded(1, ko_off), acc1); acc1 = __dp4a(hi, load_x_bounded(1, ko_off + 4), acc1);
        acc2 = __dp4a(lo, load_x_bounded(2, ko_off), acc2); acc2 = __dp4a(hi, load_x_bounded(2, ko_off + 4), acc2);
        acc3 = __dp4a(lo, load_x_bounded(3, ko_off), acc3); acc3 = __dp4a(hi, load_x_bounded(3, ko_off + 4), acc3);
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, load_x_bounded(4, ko_off), acc4); acc4 = __dp4a(hi, load_x_bounded(4, ko_off + 4), acc4);
            acc5 = __dp4a(lo, load_x_bounded(5, ko_off), acc5); acc5 = __dp4a(hi, load_x_bounded(5, ko_off + 4), acc5);
            acc6 = __dp4a(lo, load_x_bounded(6, ko_off), acc6); acc6 = __dp4a(hi, load_x_bounded(6, ko_off + 4), acc6);
            acc7 = __dp4a(lo, load_x_bounded(7, ko_off), acc7); acc7 = __dp4a(hi, load_x_bounded(7, ko_off + 4), acc7);
        }
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(kt) :: "memory");
        asm volatile("" : "+R"(tid));
#endif
        const uint4 w_nxt = (kt + 1 < 16) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const int ko = kt * 32 + k4;
        dp_word(w_cur.x, ko + 0);
        dp_word(w_cur.y, ko + 8);
#if defined(__MUSA_ARCH__)
        asm volatile("" ::: "memory");
#endif
        dp_word(w_cur.z, ko + 16);
        dp_word(w_cur.w, ko + 24);
        w_cur = w_nxt;
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < rows) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * x_scales[r]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
            if constexpr (R == 8) {
                store_u4(acc4, 4); store_u4(acc5, 5); store_u4(acc6, 6); store_u4(acc7, 7);
            }
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < sc.n_seq) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
            const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
            float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
            float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
            const bool flip = (sc.d_parity != nullptr) && (sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int row = first + r;
                const float vr = sm.sv[row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1;
                s1 = s2;
                s2 = vr;
                if (r == 0 && alt_past && (sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0;
                    ps[1] = s1;
                    ps[2] = s2;
                }
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            }
            p[0] = s0;
            p[1] = s1;
            p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < rows; r += 4) {
            qkv_gate_out[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}

// Wave X40-2a: 192-CTA SLC-Direct 0-shfl fused GDN U4 wqkv_gate + U8 beta_alpha + single-seq causal conv4
// + SiLU + arbitrary snaps bitmask for rows in [5..8].
// Raw SMEM = 2,048 B (union sx[512] / sv[8][64]), 0-shfl, 0-atomic, 0-LMEM, strict 0-ULP fmaf+__fmul_rn.
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    int rows,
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
        float sv[8][64];
    } sm;
    static_assert(sizeof(sm) <= 2048u, "prequant_gdn_conv_r8 raw SMEM must stay <= 2,048 B");

    int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    auto load_x_bounded = [&](int r, int wo) -> uint32_t {
        return (r < rows) ? x_u32[uint32_t(r) * 512u + uint32_t(wo)] : 0x80808080u;
    };

    // Wave X41-B (port of X20-C): Row-serialized single-accumulator 1-warp (tid < 32) beta_alpha loop
    // eliminates unrolled 8-acc VGPR explosion (V=124, PRIV=136 B -> V<=48 4-Cluster, 0 spill, 0-ULP).
    if (do_ba) {
        if (tid < 32) {
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4);
            const size_t tile_base = size_t(tid) * 256u;
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                unsigned int ba = 0u;
#pragma unroll 1
                for (int k4i = 0; k4i < 4; ++k4i) {
                    const uint4 bw = bwp[tile_base + size_t(k4i)];
                    const int ko = tid * 16 + k4i;
                    ba = __dp4a(bw.x, load_x_bounded(r, ko + 0),  ba);
                    ba = __dp4a(bw.y, load_x_bounded(r, ko + 4),  ba);
                    ba = __dp4a(bw.z, load_x_bounded(r, ko + 8),  ba);
                    ba = __dp4a(bw.w, load_x_bounded(r, ko + 12), ba);
                }
                sm.sx[r * 32 + tid] = ba;
            }
        }
        __syncthreads();
        if (tid < 8 && tid < rows && ba_row < 2 * v_heads) {
            const uint32_t ba_sum = imma_tree32_sum_u(sm.sx + tid * 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float vb = float(int32_t(ba_sum - ((wsu + x_sums[tid]) << 7) + 2048u * 16384u)) * (ws * x_scales[tid]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vb);
#else
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 16u * 256u + size_t(tid);
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, load_x_bounded(0, ko_off), acc0); acc0 = __dp4a(hi, load_x_bounded(0, ko_off + 4), acc0);
        acc1 = __dp4a(lo, load_x_bounded(1, ko_off), acc1); acc1 = __dp4a(hi, load_x_bounded(1, ko_off + 4), acc1);
        acc2 = __dp4a(lo, load_x_bounded(2, ko_off), acc2); acc2 = __dp4a(hi, load_x_bounded(2, ko_off + 4), acc2);
        acc3 = __dp4a(lo, load_x_bounded(3, ko_off), acc3); acc3 = __dp4a(hi, load_x_bounded(3, ko_off + 4), acc3);
        acc4 = __dp4a(lo, load_x_bounded(4, ko_off), acc4); acc4 = __dp4a(hi, load_x_bounded(4, ko_off + 4), acc4);
        acc5 = __dp4a(lo, load_x_bounded(5, ko_off), acc5); acc5 = __dp4a(hi, load_x_bounded(5, ko_off + 4), acc5);
        acc6 = __dp4a(lo, load_x_bounded(6, ko_off), acc6); acc6 = __dp4a(hi, load_x_bounded(6, ko_off + 4), acc6);
        acc7 = __dp4a(lo, load_x_bounded(7, ko_off), acc7); acc7 = __dp4a(hi, load_x_bounded(7, ko_off + 4), acc7);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(kt) :: "memory");
        asm volatile("" : "+R"(tid));
#endif
        const uint4 w_nxt = (kt + 1 < 16) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const int ko = kt * 32 + k4;
        dp_word(w_cur.x, ko + 0);
        dp_word(w_cur.y, ko + 8);
#if defined(__MUSA_ARCH__)
        asm volatile("" ::: "memory");
#endif
        dp_word(w_cur.z, ko + 16);
        dp_word(w_cur.w, ko + 24);
        w_cur = w_nxt;
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < rows) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * x_scales[r]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
            store_u4(acc4, 4); store_u4(acc5, 5); store_u4(acc6, 6); store_u4(acc7, 7);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            float* st = past + size_t(mr) * 3u;
            float s0 = st[0], s1 = st[1], s2 = st[2];
#pragma unroll 1
            for (int r = 0; r < rows; ++r) {
                const float vr = sm.sv[r][col];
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
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            }
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < rows; r += 4) {
            qkv_gate_out[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}
#endif // defined(__MUSA_BUILD__)

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R12-C: Pure-scalar 2-group carrier (0 array fields -> 0 LMEM) for seqs8 HIP O-07 fusion.
// Each group holds <= 4 complete sequences and <= 8 contiguous rows with local 0-based first offsets.
struct ImmaGdnSeqConv8Groups {
    int n_groups = 0;
    int row_base0 = 0, grp_rows0 = 0;
    int row_base1 = 0, grp_rows1 = 0;
    ImmaGdnSeqConv4 grp0{};
    ImmaGdnSeqConv4 grp1{};
};

// Wave R12-C: HIP-only 64-VGPR isolated-tail-CTA prequantized GDN O-07 fusion for rows in [2..16], n_seq in [1..8].
// Grid = (nb_wqkv + 1, n_groups), block = 256:
//   - blk == nb_wqkv: isolated tail CTA computes all ba_n_out <= 64 U8 beta_alpha rows + alpha/beta gates and returns.
//   - blk <  nb_wqkv: zero ba0..ba7 registers, zero do_ba branches -> keeps VGPR <= 64 (0 spill), 128-bit float4 conv_w.
// Strict accuracy contract: exact 1.0f / (1.0f + expf(-x)) sigmoid (NEVER __builtin_amdgcn_rcpf!).
template <int R>
__global__ void __launch_bounds__(256, 16)
imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv8Groups groups,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 4 || R == 8, "prequant_gdn_conv_seqs8_hip_kernel supports R in {4, 8}");
    const int blk = int(blockIdx.x);
    const int gy = int(blockIdx.y);
    if (blk > nb_wqkv || gy >= groups.n_groups) return;

    const ImmaGdnSeqConv4 g_sc = (gy == 0) ? groups.grp0 : groups.grp1;
    const int row_base = (gy == 0) ? groups.row_base0 : groups.row_base1;
    const int grp_rows = (gy == 0) ? groups.grp_rows0 : groups.grp_rows1;

    // Wave R17-C + R19-B2a2 (HIP-only): 1-pass LDS for both R==4 (8 KiB) and R==8 (16 KiB) (4 CTA/CU, 0 swap barriers).
    constexpr int kStride = 512;
    constexpr int kPasses = 1;
    constexpr int kSmWords = R * 512;

    __shared__ union {
        uint32_t sx[kSmWords];
        float sv[R][64];
    } sm;
    static_assert(sizeof(sm) <= 16384u, "prequant_gdn_conv_seqs8_hip raw SMEM must stay <= 16,384 B (4 CTA/CU)");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    auto load_chunk = [&](int p) {
        (void)p;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const bool inb = (ri < grp_rows);
            const uint32_t* src = inb ? (x_u32 + size_t(row_base + ri) * 512u) : nullptr;
            sm.sx[ri * 512 + tid]       = inb ? src[tid]       : 0x80808080u;
            sm.sx[ri * 512 + 256 + tid] = inb ? src[256 + tid] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    if (blk == nb_wqkv) {
        // Isolated tail CTA: full 256T U8 beta_alpha matmul (64 rows x 4 lanes) + alpha/beta epilogue.
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        constexpr int k64 = 32;
        constexpr int k_p_ba = k64 / kPasses;
        const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
        const uint4* bwp = reinterpret_cast<const uint4*>(ba_wb) + size_t(tid);
        uint4 bw_cur = bwp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], acc1);
            acc2 = __dp4a(ww, sm.sx[2 * kStride + ko_off], acc2);
            acc3 = __dp4a(ww, sm.sx[3 * kStride + ko_off], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, sm.sx[4 * kStride + ko_off], acc4);
                acc5 = __dp4a(ww, sm.sx[5 * kStride + ko_off], acc5);
                acc6 = __dp4a(ww, sm.sx[6 * kStride + ko_off], acc6);
                acc7 = __dp4a(ww, sm.sx[7 * kStride + ko_off], acc7);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p_ba; ++kt) {
                const int kt_nxt = p * k_p_ba + kt + 1;
                const uint4 bw_nxt = (kt_nxt < k64) ? bwp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(bw_cur.x, ko + 0);
                dp_u8_word(bw_cur.y, ko + 4);
                dp_u8_word(bw_cur.z, ko + 8);
                dp_u8_word(bw_cur.w, ko + 12);
                bw_cur = bw_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
        auto red4 = [](unsigned int& v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
        };
        red4(acc0); red4(acc1); red4(acc2); red4(acc3);
        if constexpr (R == 8) {
            red4(acc4); red4(acc5); red4(acc6); red4(acc7);
        }
        if (k4 == 0 && r64 < ba_n_out) {
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[r64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[r64];
            auto emit_ba = [&](unsigned int dot_u, int r) {
                if (r < grp_rows) {
                    const int gr = row_base + r;
                    const float vb = float(int32_t(dot_u - ((wsu + x_sums[gr]) << 7) + 2048u * 16384u)) *
                                     (ws * x_scales[gr]);
                    if (r64 < v_heads) {
                        beta_out[size_t(gr) * size_t(v_heads) + size_t(r64)] = 1.0f / (1.0f + expf(-vb));
                    } else {
                        const int h = r64 - v_heads;
                        const float g = vb + dt[h];
                        alpha_out[size_t(gr) * size_t(v_heads) + size_t(h)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
                    }
                }
            };
            emit_ba(acc0, 0); emit_ba(acc1, 1); emit_ba(acc2, 2); emit_ba(acc3, 3);
            if constexpr (R == 8) {
                emit_ba(acc4, 4); emit_ba(acc5, 5); emit_ba(acc6, 6); emit_ba(acc7, 7);
            }
        }
        return;
    }

    // Main U4 wqkv_gate CTA (blk < nb_wqkv): zero ba accumulators, zero do_ba branches.
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, sm.sx[4 * kStride + ko_off], acc4); acc4 = __dp4a(hi, sm.sx[4 * kStride + ko_off + 4], acc4);
            acc5 = __dp4a(lo, sm.sx[5 * kStride + ko_off], acc5); acc5 = __dp4a(hi, sm.sx[5 * kStride + ko_off + 4], acc5);
            acc6 = __dp4a(lo, sm.sx[6 * kStride + ko_off], acc6); acc6 = __dp4a(hi, sm.sx[6 * kStride + ko_off + 4], acc6);
            acc7 = __dp4a(lo, sm.sx[7 * kStride + ko_off], acc7); acc7 = __dp4a(hi, sm.sx[7 * kStride + ko_off + 4], acc7);
        }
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
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    auto red4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    red4(acc0); red4(acc1); red4(acc2); red4(acc3);
    if constexpr (R == 8) {
        red4(acc4); red4(acc5); red4(acc6); red4(acc7);
    }

    // WAR barrier: retire all sm.sx reads before overwriting union-aliased sm.sv.
    __syncthreads();

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < grp_rows) {
                    const int gr = row_base + r;
                    const uint32_t xsu = x_sums[gr];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * x_scales[gr]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
            if constexpr (R == 8) {
                store_u4(acc4, 4); store_u4(acc5, 5); store_u4(acc6, 6); store_u4(acc7, 7);
            }
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < g_sc.n_seq) {
            const float4 w4 = reinterpret_cast<const float4*>(conv_w)[mr];
            const float wc0 = w4.x, wc1 = w4.y, wc2 = w4.z, wc3 = w4.w;
            const int loc_first = (s == 0) ? g_sc.first0 : (s == 1) ? g_sc.first1 : (s == 2) ? g_sc.first2 : g_sc.first3;
            const int cnt       = (s == 0) ? g_sc.rows0  : (s == 1) ? g_sc.rows1  : (s == 2) ? g_sc.rows2  : g_sc.rows3;
            float* past_s       = (s == 0) ? g_sc.past0  : (s == 1) ? g_sc.past1  : (s == 2) ? g_sc.past2  : g_sc.past3;
            float* snap_s       = (s == 0) ? g_sc.snap0  : (s == 1) ? g_sc.snap1  : (s == 2) ? g_sc.snap2  : g_sc.snap3;
            const bool flip = (g_sc.d_parity != nullptr) && (g_sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int loc_row = loc_first + r;
                const int glob_row = row_base + loc_row;
                const float vr = sm.sv[loc_row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1;
                s1 = s2;
                s2 = vr;
                if (r == 0 && alt_past && (g_sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0;
                    ps[1] = s1;
                    ps[2] = s2;
                }
                qkv_out[size_t(glob_row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
            }
            p[0] = s0;
            p[1] = s1;
            p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < grp_rows; r += 4) {
            qkv_gate_out[size_t(row_base + r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}
#endif // STRATA_USE_HIP || __HIP_PLATFORM_AMD__
// Wave X10-B2: 192-CTA zero-tail 0-shfl SFU streaming inline-quant GDN seqs4 kernel for rows in 1..4.
// Eliminates 30x/beat fast_quant_compact_u8(2048) drains on b4 while keeping <= 2,128 B SMEM (<< 3 KiB),
// <= 2 lsum registers/thread (guarding 64V 2-Wave cliff), 0-shfl, 0-atomic, 0-LMEM, 100% 0-ULP!
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel(
    const float* __restrict__ x,
    int rows,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float red_f[256];
        uint32_t red_u[256];
        float sv[4][64];
    } sm;
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } s_red;
    __shared__ float s_xsc[4];
    __shared__ uint32_t s_xsu[4];
    __shared__ float s_inv[4];
    static_assert(sizeof(sm) + sizeof(s_red) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(s_inv) <= 2400u,
                  "inline_gdn_conv_seqs4_192_0shfl_r4 raw SMEM must stay <= 2,400 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    // Pass A: 0-shfl row-wise amax over SLC-hot <= 32 KiB FP32 input.
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        if (r < rows) {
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
        } else if (tid == 0) {
            s_xsc[r] = 0.0f;
            s_inv[r] = 0.0f;
            s_xsu[r] = 2048u * 128u;
        }
    }
    __syncthreads();

    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    constexpr int kBaP = 32 / kPasses; // 8
    constexpr int kBaLanes = kBaP * 4; // 32

    // Each thread permanently owns (ri = tid>>7) and (ri+2) across all 4 passes -> only 2 lsum registers!
    // Recompute x4/s_inv inside load_chunk(p) so pointers & scales never stay live across the K-loop!
    uint32_t lsum_a = 0u, lsum_b = 0u;

    auto load_chunk = [&](int p) {
        const int q_ri = tid >> 7;
        const int q_wi = tid & 127;
        const int off = p * 128 + q_wi;
        const float q_inv_a = s_inv[q_ri];
        if (q_ri < rows && q_inv_a > 0.0f) {
            sm.sx[q_ri * 128 + q_wi] = pack4_u8_from_f4(
                reinterpret_cast<const float4*>(x + size_t(q_ri) * 2048u)[off], q_inv_a, lsum_a);
        } else {
            sm.sx[q_ri * 128 + q_wi] = 0x80808080u;
            lsum_a += 4u * 128u;
        }
        const float q_inv_b = s_inv[q_ri + 2];
        if (q_ri + 2 < rows && q_inv_b > 0.0f) {
            sm.sx[(q_ri + 2) * 128 + q_wi] = pack4_u8_from_f4(
                reinterpret_cast<const float4*>(x + size_t(q_ri + 2) * 2048u)[off], q_inv_b, lsum_b);
        } else {
            sm.sx[(q_ri + 2) * 128 + q_wi] = 0x80808080u;
            lsum_b += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
    };
    auto dp_ba_word = [&](uint32_t ww, int ko_off) {
        ba0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], ba0);
        ba1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], ba1);
        ba2 = __dp4a(ww, sm.sx[2 * kStride + ko_off], ba2);
        ba3 = __dp4a(ww, sm.sx[3 * kStride + ko_off], ba3);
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
        if (do_ba && tid < kBaLanes) {
            const int sub_k = tid >> 2;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            const uint4 bw = bwp[size_t(p * kBaP + sub_k) * 256u];
            const int ko_ba = sub_k * 16 + k4;
            dp_ba_word(bw.x, ko_ba + 0);
            dp_ba_word(bw.y, ko_ba + 4);
            dp_ba_word(bw.z, ko_ba + 8);
            dp_ba_word(bw.w, ko_ba + 12);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reducing lsum_a (rows 0,1) and lsum_b (rows 2,3).
    auto reduce_pair_lsum = [&](uint32_t lv, int r_lo, int r_hi) {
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
            s_xsu[r_lo] = (s_red.wsum[0] + s_red.wsum[1]) + (s_red.wsum[2] + s_red.wsum[3]);
        } else if (tid == 1) {
            s_xsu[r_hi] = (s_red.wsum[4] + s_red.wsum[5]) + (s_red.wsum[6] + s_red.wsum[7]);
        }
        __syncthreads();
    };
    reduce_pair_lsum(lsum_a, 0, 1);
    reduce_pair_lsum(lsum_b, 2, 3);

    if (do_ba) {
        if (tid < kBaLanes) {
            sm.sx[0 * kBaLanes + tid] = ba0;
            sm.sx[1 * kBaLanes + tid] = ba1;
            sm.sx[2 * kBaLanes + tid] = ba2;
            sm.sx[3 * kBaLanes + tid] = ba3;
        }
        __syncthreads();
        if (tid < 4 && tid < rows && ba_row < 2 * v_heads) {
            const uint32_t ba_sum = imma_tree32_sum_u(sm.sx + tid * 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float vb = float(int32_t(ba_sum - ((wsu + s_xsu[tid]) << 7) + 2048u * 16384u)) * (ws * s_xsc[tid]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vb);
#else
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < rows) {
                    const uint32_t xsu = s_xsu[r];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * s_xsc[r]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < sc.n_seq) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
            const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
            float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
            float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
            const bool flip = (sc.d_parity != nullptr) && (sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int row = first + r;
                const float vr = sm.sv[row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1; s1 = s2; s2 = vr;
                if (r == 0 && alt_past && (sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0; ps[1] = s1; ps[2] = s2;
                }
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            }
            p[0] = s0; p[1] = s1; p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < rows; r += 4) {
            qkv_gate_out[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed2_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed3_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed4_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

#if defined(__MUSA_BUILD__)
// Wave X148 (O-24): Single-pass 4-Cluster (128T, V<=47, 0-shfl, 0-atomic, .has_barrier=true, 0-ULP)
// native IMMA m16n8k16 s-outer mixed U4+U8 decode for rows in [9..16] (N8=2).
// Eliminates 2x full weight re-reads (grid.y=2 -> 1) across 30x GDN (13.34 MB/L = 400 MB/beat)
// and 10x QSA (10.69 MB/L = 107 MB/beat) -> saves 507 MB/beat of DRAM reads without touching rows<=8!
static inline bool imma_musa_mixed_r16_souter_enabled() noexcept {
    return false;
}

template <bool FIXED_FULL>
__device__ __forceinline__ void exec_c64_souter_n8_2_tile_2048(
    bool is_u4, const void* bm, size_t scm, size_t wsm, float* ym, int nom, float osm,
    int sub_base, int rows,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums) {
    const int lane = int(threadIdx.x);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const auto* wb = static_cast<const uint8_t*>(bm);
    const float* w_scales = reinterpret_cast<const float*>(wb + scm);
    const uint32_t* w_sums = reinterpret_cast<const uint32_t*>(wb + wsm);
    const uint4* w64 = reinterpret_cast<const uint4*>(wb);

    int32_t acc0 = 0, acc1 = 0;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w64 + (size_t(b64) * size_t(k128) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);
        uint4 wc = act_a ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            uint4 wn = (kt + 1 < k128 && act_a) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0e = wc.x & 0x0F0F0F0Fu, w0o = (wc.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t w1e = wc.y & 0x0F0F0F0Fu, w1o = (wc.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t w2e = wc.z & 0x0F0F0F0Fu, w2o = (wc.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t w3e = wc.w & 0x0F0F0F0Fu, w3o = (wc.w >> 4) & 0x0F0F0F0Fu;
#if defined(__MUSA_ARCH__)
            {
                uint4 b0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                uint4 b1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                if (act_b && (FIXED_FULL || b_c8 < rows)) {
                    const uint32_t* xp = x_u32 + size_t(b_c8) * 512u + size_t(kt) * 32u + size_t(b_k4);
                    b0 = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    b1 = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
                int a0e = int(w0e), a0o = int(w0o), a1e = int(w1e), a1o = int(w1o);
                int a2e = int(w2e), a2o = int(w2o), a3e = int(w3e), a3o = int(w3o);
                int bx0 = int(b0.x), by0 = int(b0.y), bz0 = int(b0.z), bw0 = int(b0.w);
                int bx1 = int(b1.x), by1 = int(b1.y), bz1 = int(b1.z), bw1 = int(b1.w);
                __musa_imma_m16n8k16_mma(&acc0, &a0e, &bx0, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &a0o, &by0, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &a1e, &bz0, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &a1o, &bw0, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &a2e, &bx1, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &a2o, &by1, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &a3e, &bz1, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &a3o, &bw1, &acc0, 0, 0, 0, false, 0, 1);
            }
            {
                uint4 b0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                uint4 b1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                const int xr = 8 + b_c8;
                if (act_b && (FIXED_FULL || xr < rows)) {
                    const uint32_t* xp = x_u32 + size_t(xr) * 512u + size_t(kt) * 32u + size_t(b_k4);
                    b0 = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    b1 = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
                int a0e = int(w0e), a0o = int(w0o), a1e = int(w1e), a1o = int(w1o);
                int a2e = int(w2e), a2o = int(w2o), a3e = int(w3e), a3o = int(w3o);
                int bx0 = int(b0.x), by0 = int(b0.y), bz0 = int(b0.z), bw0 = int(b0.w);
                int bx1 = int(b1.x), by1 = int(b1.y), bz1 = int(b1.z), bw1 = int(b1.w);
                __musa_imma_m16n8k16_mma(&acc1, &a0e, &bx0, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &a0o, &by0, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &a1e, &bz0, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &a1o, &bw0, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &a2e, &bx1, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &a2o, &by1, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &a3e, &bz1, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &a3o, &bw1, &acc1, 0, 0, 0, false, 0, 1);
            }
#else
            (void)w0e; (void)w0o; (void)w1e; (void)w1o; (void)w2e; (void)w2o; (void)w3e; (void)w3o;
            (void)act_b; (void)b_c8; (void)b_k4;
#endif
            wc = wn;
        }
        const int r16 = lane >> 3;
        const int col8 = lane & 7;
        const int row = sub_base * 16 + r16;
        const float ws = w_scales[row] * osm;
        const uint32_t wsu = w_sums[row];
        constexpr uint32_t bias_k = 2048u << 10;
        {
            const int col = col8;
            const int col_s = FIXED_FULL ? col : ((col < rows) ? col : 0);
            const int32_t sdot = int32_t(uint32_t(acc0) - (wsu << 7) - (x_sums[col_s] << 3) + bias_k);
            if (row < nom && (FIXED_FULL || col < rows)) ym[size_t(col) * size_t(nom) + size_t(row)] = float(sdot) * (ws * x_scales[col_s]);
        }
        {
            const int col = 8 + col8;
            const int col_s = FIXED_FULL ? col : ((col < rows) ? col : 0);
            const int32_t sdot = int32_t(uint32_t(acc1) - (wsu << 7) - (x_sums[col_s] << 3) + bias_k);
            if (row < nom && (FIXED_FULL || col < rows)) ym[size_t(col) * size_t(nom) + size_t(row)] = float(sdot) * (ws * x_scales[col_s]);
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);
        uint4 wc = act_a ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            uint4 wn = (kt + 1 < k64 && act_a) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
#if defined(__MUSA_ARCH__)
            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            {
                uint4 bc = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                if (act_b && (FIXED_FULL || b_c8 < rows)) {
                    const uint32_t* xp = x_u32 + size_t(b_c8) * 512u + size_t(kt) * 16u + size_t(b_k4);
                    bc = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                }
                int bx = int(bc.x), by = int(bc.y), bz = int(bc.z), bw = int(bc.w);
                __musa_imma_m16n8k16_mma(&acc0, &ax, &bx, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &ay, &by, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &az, &bz, &acc0, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc0, &aw, &bw, &acc0, 0, 0, 0, false, 0, 1);
            }
            {
                uint4 bc = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                const int xr = 8 + b_c8;
                if (act_b && (FIXED_FULL || xr < rows)) {
                    const uint32_t* xp = x_u32 + size_t(xr) * 512u + size_t(kt) * 16u + size_t(b_k4);
                    bc = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                }
                int bx = int(bc.x), by = int(bc.y), bz = int(bc.z), bw = int(bc.w);
                __musa_imma_m16n8k16_mma(&acc1, &ax, &bx, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &ay, &by, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &az, &bz, &acc1, 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc1, &aw, &bw, &acc1, 0, 0, 0, false, 0, 1);
            }
#endif
            wc = wn;
        }
        const int r16 = lane >> 3;
        const int c8 = lane & 7;
        const int mr = sub_base * 16 + r16;
        const float ws = w_scales[mr] * osm;
        const uint32_t wsu = w_sums[mr];
        constexpr uint32_t bias_c = 2048u * 16384u;
        {
            const int nr = c8;
            const int nr_s = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
            const int32_t d = static_cast<int32_t>(uint32_t(acc0) - ((wsu + x_sums[nr_s]) << 7) + bias_c);
            if (mr < nom && (FIXED_FULL || nr < rows)) ym[size_t(nr) * size_t(nom) + size_t(mr)] = float(d) * (ws * x_scales[nr_s]);
        }
        {
            const int nr = 8 + c8;
            const int nr_s = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
            const int32_t d = static_cast<int32_t>(uint32_t(acc1) - ((wsu + x_sums[nr_s]) << 7) + bias_c);
            if (mr < nom && (FIXED_FULL || nr < rows)) ym[size_t(nr) * size_t(nom) + size_t(mr)] = float(d) * (ws * x_scales[nr_s]);
        }
    }
#if defined(__MUSA_ARCH__)
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

template <bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_mixed2_u4u8_souter_n8_2_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int ns0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int ns1, float os1, bool u4_1) {
    int sb = int(blockIdx.x);
    if (sb < ns0) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_0, b0, sc0, ws0, y0, no0, os0, sb, rows, x_u32, x_scales, x_sums);
    } else if ((sb -= ns0) < ns1) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_1, b1, sc1, ws1, y1, no1, os1, sb, rows, x_u32, x_scales, x_sums);
    }
}

template <bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_mixed3_u4u8_souter_n8_2_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int ns0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int ns1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int ns2, float os2, bool u4_2) {
    int sb = int(blockIdx.x);
    if (sb < ns0) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_0, b0, sc0, ws0, y0, no0, os0, sb, rows, x_u32, x_scales, x_sums);
    } else if ((sb -= ns0) < ns1) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_1, b1, sc1, ws1, y1, no1, os1, sb, rows, x_u32, x_scales, x_sums);
    } else if ((sb -= ns1) < ns2) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_2, b2, sc2, ws2, y2, no2, os2, sb, rows, x_u32, x_scales, x_sums);
    }
}

template <bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_mixed4_u4u8_souter_n8_2_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int ns0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int ns1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int ns2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int ns3, float os3, bool u4_3) {
    int sb = int(blockIdx.x);
    if (sb < ns0) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_0, b0, sc0, ws0, y0, no0, os0, sb, rows, x_u32, x_scales, x_sums);
    } else if ((sb -= ns0) < ns1) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_1, b1, sc1, ws1, y1, no1, os1, sb, rows, x_u32, x_scales, x_sums);
    } else if ((sb -= ns1) < ns2) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_2, b2, sc2, ws2, y2, no2, os2, sb, rows, x_u32, x_scales, x_sums);
    } else if ((sb -= ns2) < ns3) {
        exec_c64_souter_n8_2_tile_2048<FIXED_FULL>(u4_3, b3, sc3, ws3, y3, no3, os3, sb, rows, x_u32, x_scales, x_sums);
    }
}
#endif

// Wave X88: Separate PERSIST128 kernel (keeps default mixed4_rN<2> loop-free!).
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_prequant_r2_persist128_kernel(const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               const uint32_t* __restrict__ x_sums, int rows,
                                               const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                               const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                               const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                               const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[512];
    const int total_nb = nb0 + nb1 + nb2 + nb3;
    const int blk_step = int(gridDim.x);
#pragma unroll 1
    for (int blk0 = int(blockIdx.x); blk0 < total_nb; blk0 += blk_step) {
        int blk = blk0;
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else if ((blk -= nb2) < nb3) {
            bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_prequant_rN<2>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
        if (blk0 + blk_step < total_nb) __syncthreads();
    }
}

// Wave X113 (T104 / T99 M1): Standalone R=2 1-pass 4KB SMEM kernel (70V / 4116B, 0-ULP).
// Leaves imma_mixed4_u4u8_prequant_rN_kernel<R> and exec_c64_fw256_tile_2048_prequant_rN<R> untouched.
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_1pass4k_r2(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                             float* y, int logical_n_out, float out_scale, int b64, int rows,
                                             uint32_t* s_x,
                                             const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums) {
    const int row_base = int(blockIdx.y) * 2;
    if (row_base >= rows) return;
    const int rem = min(2, rows - row_base);
    x_u32    += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums   += row_base;
    y        += size_t(row_base) * size_t(logical_n_out);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    s_x[tid]       = (0 < rem) ? x_u32[size_t(tid)]        : 0x80808080u;
    s_x[256 + tid] = (0 < rem) ? x_u32[size_t(256 + tid)]  : 0x80808080u;
    s_x[512 + tid] = (1 < rem) ? x_u32[512u + size_t(tid)] : 0x80808080u;
    s_x[768 + tid] = (1 < rem) ? x_u32[768u + size_t(tid)] : 0x80808080u;
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, s_x[ko_off], acc0);
            acc0 = __dp4a(hi, s_x[ko_off + 4], acc0);
            acc1 = __dp4a(lo, s_x[512 + ko_off], acc1);
            acc1 = __dp4a(hi, s_x[512 + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int kt_nxt = kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, s_x[ko_off], acc0);
            acc1 = __dp4a(ww, s_x[512 + ko_off], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            const int kt_nxt = kt + 1;
            const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 16 + k4;
            dp_u8_word(w_cur.x, ko + 0);
            dp_u8_word(w_cur.y, ko + 4);
            dp_u8_word(w_cur.z, ko + 8);
            dp_u8_word(w_cur.w, ko + 12);
            w_cur = w_nxt;
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, s_x);

    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, int r) {
                if (r < rem) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = is_u4
                        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                    y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[r]);
                }
            };
            emit(acc0, 0);
            emit(acc1, 1);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_prequant_r2_1pass4k_kernel(const uint32_t* __restrict__ x_u32,
                                             const float* __restrict__ x_scales,
                                             const uint32_t* __restrict__ x_sums, int rows,
                                             const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                             const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                             const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                             const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t s_x[1024];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_1pass4k_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, s_x, x_u32, x_scales, x_sums);
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 QSA mixed4 prequant kernel consuming 16-way x_part_sums[rows][16].
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_prequant_pxsum_r2_kernel(const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_part_sums, int rows,
                                          const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                          const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                          const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                          const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_pxsum_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_part_sums);
}

__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_prequant_pxsum_r2_persist128_kernel(const uint32_t* __restrict__ x_u32,
                                                     const float* __restrict__ x_scales,
                                                     const uint32_t* __restrict__ x_part_sums, int rows,
                                                     const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                                     const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                                     const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                                     const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[512];
    const int total_nb = nb0 + nb1 + nb2 + nb3;
    const int blk_step = int(gridDim.x);
#pragma unroll 1
    for (int blk0 = int(blockIdx.x); blk0 < total_nb; blk0 += blk_step) {
        int blk = blk0;
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else if ((blk -= nb2) < nb3) {
            bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_prequant_pxsum_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_part_sums);
        if (blk0 + blk_step < total_nb) __syncthreads();
    }
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed5_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                                    const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else if ((blk -= nb3) < nb4) {
        bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_r4_qtr0(x + size_t(row_base) * 2048u, rem_rows, sx,
                                       xsc0, xsu0, q_a0, q_b0,
                                       xsc1, xsu1, q_a1, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

// Wave M5-A2: Zero-reload 2-Pass (g=0/g=1) + O-10b 4-step 2-deep prefetch cuts static SMEM from 4,192 B -> 2,144 B <= 3 KiB!
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u3u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t meta0, float* y0, int no0, int nb0, float os0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1) {
    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs[16];
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
    } rw;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

    auto quant_row_g256 = [&](const float* rx, int ri, float& out_sc, uint32_t& out_su, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, rw.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t p0 = 0x80808080u, p1 = 0x80808080u;
        uint32_t ls0 = 4u * 128u, ls1 = 4u * 128u;
        if (row_amax > 0.0f) {
            auto pack4 = [&](const float4& v, uint32_t& s_acc) -> uint32_t {
                const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
                const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
                const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
                const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
                s_acc = a + b + c + d;
                return a | (b << 8) | (c << 16) | (d << 24);
            };
            p0 = pack4(v0, ls0);
            p1 = pack4(v1, ls1);
        }
        sx[ri * 256 + tid] = p0;
        out_hi = p1;
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 16);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 8);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 4);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
        if ((tid & 31) == 0) rw.s_wsum[warp] = ls0;
        __syncthreads();
        if (tid < 4) sxs[ri * 8 + tid] = rw.s_wsum[tid * 2] + rw.s_wsum[tid * 2 + 1];
        __syncthreads();
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 16);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 8);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 4);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
        if ((tid & 31) == 0) rw.s_wsum[warp] = ls1;
        __syncthreads();
        if (tid < 4) sxs[ri * 8 + 4 + tid] = rw.s_wsum[tid * 2] + rw.s_wsum[tid * 2 + 1];
        __syncthreads();
        out_su = (sxs[ri * 8 + 0] + sxs[ri * 8 + 1] + sxs[ri * 8 + 2] + sxs[ri * 8 + 3])
               + (sxs[ri * 8 + 4] + sxs[ri * 8 + 5] + sxs[ri * 8 + 6] + sxs[ri * 8 + 7]);
    };

    quant_row_g256(x, 0, xsc0, xsu0, q0_hi);
    if (rows > 1) {
        quant_row_g256(x + 2048, 1, xsc1, xsu1, q1_hi);
    }

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        const int r = tid >> 2;
        const int k4 = tid & 3;
        const auto* wb = static_cast<const uint8_t*>(b0);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 12u * 256u + size_t(tid);
        const uint2 wm = reinterpret_cast<const uint2*>(wb + meta0)[size_t(blk) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u;
        uint4 wa = wp[0];
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1;
            const int c = step & 1;
            const int gidx = g * 4 + k4;
            const uint32_t* xp0 = sx + k4 * 64 + c * 32;
            const uint32_t* xp1 = sx + 256 + k4 * 64 + c * 32;
            const uint4* wc = wp + size_t(step * 3) * 256u;
            const uint4 wbv = wc[256u];
            a0 = u3_dp12_repack(wa.x, wa.y, wa.z, xp0 + 0, a0);
            if (rows > 1) a1 = u3_dp12_repack(wa.x, wa.y, wa.z, xp1 + 0, a1);
            const uint32_t c0 = wa.w;
            const uint4 wcv = wc[512u];
            a0 = u3_dp12_repack(c0, wbv.x, wbv.y, xp0 + 8, a0);
            if (rows > 1) a1 = u3_dp12_repack(c0, wbv.x, wbv.y, xp1 + 8, a1);
            a0 = u3_dp12_repack(wbv.z, wbv.w, wcv.x, xp0 + 16, a0);
            if (rows > 1) a1 = u3_dp12_repack(wbv.z, wbv.w, wcv.x, xp1 + 16, a1);
            if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];
            a0 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp0 + 24, a0);
            if (rows > 1) a1 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp1 + 24, a1);
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
                if (rows > 1) {
                    acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                }
                a0 = 0u; a1 = 0u;
                if (g == 0) {
                    __syncthreads();
                    sx[tid] = q0_hi;
                    if (rows > 1) sx[256 + tid] = q1_hi;
                    __syncthreads();
                }
            }
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        if (k4 == 0) {
            const int row = blk * 64 + r;
            if (row < no0) {
                y0[row] = acc0 * (xsc0 * os0);
                if (rows > 1) y0[size_t(no0) + size_t(row)] = acc1 * (xsc1 * os0);
            }
        }
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048_r2_2pass(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_r4_qtr0(x + size_t(row_base) * 2048u, rem_rows, sx,
                                       xsc0, xsu0, q_a0, q_b0,
                                       xsc1, xsu1, q_a1, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_0shfl_r2(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_0shfl_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_0shfl_r4(x + size_t(row_base) * 2048u, rem_rows, sx,
                                        xsc0, xsu0, q_a0, q_b0,
                                        xsc1, xsu1, q_a1, q_b1,
                                        xsc2, xsu2, q_a2, q_b2,
                                        xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_0shfl_r4(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else if ((blk -= nb3) < nb4) {
        bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_0shfl_r2(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_0shfl_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_0shfl_r4(x + size_t(row_base) * 2048u, rem_rows, sx,
                                        xsc0, xsu0, q_a0, q_b0,
                                        xsc1, xsu1, q_a1, q_b1,
                                        xsc2, xsu2, q_a2, q_b2,
                                        xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_0shfl_r4(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    // Wave M5-A3a + M10-ROUTER-R4 + Wave X7-A: Unified sx[512] across both R==2 and R==4
    // (sf[R*8] <= 128 B fits inside sx[512] = 2,048 B -> 0 B SMEM growth, <= 2,676 B ELF << 3 KiB cliff!).
    __shared__ union {
        float sf[R * 8];
        uint32_t sx[512];
        unsigned int sr[R * 64];
    } sm;

    // Wave M2 (O-20b): Piggyback sh_gate onto CTA 0 so total grid is strictly 32 CTAs (1.00 full wave on 32-MP S80!).
    if (blk == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        const int r1 = (1 < rows) ? 1 : 0;
        const int r2 = (2 < rows) ? 2 : 0;
        const int r3 = (3 < rows) ? 3 : 0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(p.x & 0xffff0000u);
            const float w2 = __uint_as_float((p.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(p.y & 0xffff0000u);
            const float w4 = __uint_as_float((p.z & 0xffffu) << 16);
            const float w5 = __uint_as_float(p.z & 0xffff0000u);
            const float w6 = __uint_as_float((p.w & 0xffffu) << 16);
            const float w7 = __uint_as_float(p.w & 0xffff0000u);
            auto dot8 = [&](int r_idx) -> float {
                const float4 xa = x4[size_t(r_idx) * 512u + size_t(tid * 2)];
                const float4 xb = x4[size_t(r_idx) * 512u + size_t(tid * 2 + 1)];
                float acc = fmaf(w0, xa.x, 0.0f);
                acc = fmaf(w1, xa.y, acc); acc = fmaf(w2, xa.z, acc); acc = fmaf(w3, xa.w, acc);
                acc = fmaf(w4, xb.x, acc); acc = fmaf(w5, xb.y, acc); acc = fmaf(w6, xb.z, acc);
                return fmaf(w7, xb.w, acc);
            };
            a0 = dot8(0);
            a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            auto dot8 = [&](int r_idx) -> float {
                const float4 xa = x4[size_t(r_idx) * 512u + size_t(tid)];
                const float4 xb = x4[size_t(r_idx) * 512u + 256u + size_t(tid)];
                float acc = fmaf(wa.x, xa.x, 0.0f);
                acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
                acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
                return fmaf(wb.w, xb.w, acc);
            };
            a0 = dot8(0);
            a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        }
        // Wave X7-A: 1-barrier combined sh_gate warp-reduction across all R rows (8/4 -> 2 barriers, 0-ULP bit-identical!).
        auto warp_sum_f = [](float v) -> float {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        const int lane = tid & 31;
        const int warp = tid >> 5;
        a0 = warp_sum_f(a0);
        a1 = warp_sum_f(a1);
        if constexpr (R == 4) {
            a2 = warp_sum_f(a2);
            a3 = warp_sum_f(a3);
        }
        if (lane == 0) {
            sm.sf[warp] = a0;
            sm.sf[8 + warp] = a1;
            if constexpr (R == 4) {
                sm.sf[16 + warp] = a2;
                sm.sf[24 + warp] = a3;
            }
        }
        __syncthreads();
        if (tid == 0) {
            auto tree8 = [&](int off) -> float {
                return ((sm.sf[off + 0] + sm.sf[off + 1]) + (sm.sf[off + 2] + sm.sf[off + 3]))
                     + ((sm.sf[off + 4] + sm.sf[off + 5]) + (sm.sf[off + 6] + sm.sf[off + 7]));
            };
            if (0 < rows) sg_out[0] = tree8(0);
            if (1 < rows) sg_out[1] = tree8(8);
            if constexpr (R == 4) {
                if (2 < rows) sg_out[2] = tree8(16);
                if (3 < rows) sg_out[3] = tree8(24);
            }
        }
        __syncthreads();
    }

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0x80808080u, q_b0 = 0x80808080u;
    uint32_t q1_hi = 0x80808080u, q_b1 = 0x80808080u;
    uint32_t q_a2 = 0x80808080u, q_b2 = 0x80808080u;
    uint32_t q_a3 = 0x80808080u, q_b3 = 0x80808080u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,
                                       xsc0, xsu0, q0_hi, q_b0,
                                       xsc1, xsu1, q1_hi, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
    }

    if (blk == 0 && xn_u32_out) {
        if constexpr (R == 2) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) {
                xn_u32_out[512 + tid] = sm.sx[256 + tid];
                xn_u32_out[768 + tid] = q1_hi;
            }
        } else {
            auto store_row_qtr = [&](int ri, uint32_t qa, uint32_t qb) {
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                if (tid < 128) {
                    dst[tid] = sm.sx[ri * 128 + tid];
                    dst[256 + tid] = qa;
                } else {
                    dst[tid] = qa;
                    dst[256 + tid] = qb;
                }
            };
            store_row_qtr(0, q0_hi, q_b0);
            if (1 < rows) store_row_qtr(1, q1_hi, q_b1);
            if (2 < rows) store_row_qtr(2, q_a2, q_b2);
            if (3 < rows) store_row_qtr(3, q_a3, q_b3);
        }
        if (tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
            if constexpr (R == 4) {
                if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
                if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
            }
        }
    }

    // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const int ko = ((R == 2) ? (kt & 15) : (kt & 7)) * 16 + k4;
        const uint32_t* xp0 = sm.sx + ko;
        acc0 = __dp4a(wv.x, xp0[0],  acc0); acc0 = __dp4a(wv.y, xp0[4],  acc0);
        acc0 = __dp4a(wv.z, xp0[8],  acc0); acc0 = __dp4a(wv.w, xp0[12], acc0);

        const uint32_t* xp1 = sm.sx + ((R == 2) ? 256 : 128) + ko;
        acc1 = __dp4a(wv.x, xp1[0],  acc1); acc1 = __dp4a(wv.y, xp1[4],  acc1);
        acc1 = __dp4a(wv.z, xp1[8],  acc1); acc1 = __dp4a(wv.w, xp1[12], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = sm.sx + 256 + ko;
            acc2 = __dp4a(wv.x, xp2[0],  acc2); acc2 = __dp4a(wv.y, xp2[4],  acc2);
            acc2 = __dp4a(wv.z, xp2[8],  acc2); acc2 = __dp4a(wv.w, xp2[12], acc2);

            const uint32_t* xp3 = sm.sx + 384 + ko;
            acc3 = __dp4a(wv.x, xp3[0],  acc3); acc3 = __dp4a(wv.y, xp3[4],  acc3);
            acc3 = __dp4a(wv.z, xp3[8],  acc3); acc3 = __dp4a(wv.w, xp3[12], acc3);
        }
        if constexpr (R == 2) {
            if (kt == k_sub + 8) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (1 < rows) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        } else {
            const int p = kt >> 3;
            if (p < 3) {
                __syncthreads();
                if (p == 0) {
                    if (tid >= 128) {
                        const int lt = tid - 128;
                        sm.sx[0 * 128 + lt] = q0_hi;
                        sm.sx[1 * 128 + lt] = q1_hi;
                        sm.sx[2 * 128 + lt] = q_a2;
                        sm.sx[3 * 128 + lt] = q_a3;
                    }
                } else if (p == 1) {
                    if (tid < 128) {
                        sm.sx[0 * 128 + tid] = q0_hi;
                        sm.sx[1 * 128 + tid] = q1_hi;
                        sm.sx[2 * 128 + tid] = q_a2;
                        sm.sx[3 * 128 + tid] = q_a3;
                    }
                } else {
                    if (tid >= 128) {
                        const int lt = tid - 128;
                        sm.sx[0 * 128 + lt] = q_b0;
                        sm.sx[1 * 128 + lt] = q_b1;
                        sm.sx[2 * 128 + lt] = q_b2;
                        sm.sx[3 * 128 + lt] = q_b3;
                    }
                }
                __syncthreads();
            }
        }
        wv = wv_nxt;
    }

    // Wave X3.5 (CF-06b): 32-CTA router_shgate_inline_rN is contention-free; 4-lane warp-shuffle saves 3 barriers.
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sr!
    __syncthreads();
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sm.sr[idx] = acc0;
        sm.sr[64 + idx] = acc1;
        if constexpr (R == 4) {
            sm.sr[128 + idx] = acc2;
            sm.sr[192 + idx] = acc3;
        }
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sm.sr[tid] + sm.sr[8 + tid] + sm.sr[16 + tid] + sm.sr[24 + tid]
                              + sm.sr[32 + tid] + sm.sr[40 + tid] + sm.sr[48 + tid] + sm.sr[56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sm.sr[64 + tid] + sm.sr[72 + tid] + sm.sr[80 + tid] + sm.sr[88 + tid]
                                  + sm.sr[96 + tid] + sm.sr[104 + tid] + sm.sr[112 + tid] + sm.sr[120 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sm.sr[128 + tid] + sm.sr[136 + tid] + sm.sr[144 + tid] + sm.sr[152 + tid]
                                      + sm.sr[160 + tid] + sm.sr[168 + tid] + sm.sr[176 + tid] + sm.sr[184 + tid];
                    rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sm.sr[192 + tid] + sm.sr[200 + tid] + sm.sr[208 + tid] + sm.sr[216 + tid]
                                      + sm.sr[224 + tid] + sm.sr[232 + tid] + sm.sr[240 + tid] + sm.sr[248 + tid];
                    rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                }
            }
        }
    }
}

// Wave X7-A (Layer 2): 4..5-barrier 1-Pass zero-swap 32-CTA Router + Distributed sh_gate & xn_u32_out!
//   - At 32 CTAs (1 CTA/MP on MTT S80), there is NO 3 KiB 4-Cluster cliff: 1-Pass full sx[R*512]
//     (4,192 B for R==2, 8,288 B for R==4) eliminates ALL 2-Pass/4-Pass K-loop swap barriers (0 in K-loop!).
//   - Sub-CTA parallel quantization (R==2: 2x128T register-resident; R==4: 4x64T 2-pass L1) quantizes all R rows
//     in strictly 2 __syncthreads() (vs 36 in legacy r4_qtr0!) with 0-ULP bit-identical scale/sum/codes.
//   - Distributed 0-ULP sh_gate: CTAs blk in [0..rows-1] each compute 1 row in parallel (1 barrier, bit-identical
//     to 256T imma_block_sum_f_256_shfl) while CTAs [rows..2*rows-1] each write 1 row of xn_u32_out -> 0 CTA0 straggler!
// Wave X31-C: 4-Cluster (raw SMEM 2048 B, 0-shfl/0-ballot/0-atomic) Pre-Quantized R<=4 Router + sh_gate.
// Consumes ImmaCompactX (x_u32/x_scales/x_sums) written by imma_quant_compact_u8; 4-pass streaming K-loop
// preserves the exact __dp4a accumulation order and epilogue dequantization of fast_rN (0-ULP bit-identical).
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_preq_r4_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const void* __restrict__ w_shgate,
                                     const float* __restrict__ xn_f32,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ rl_out,
                                     float* __restrict__ sg_out,
                                     float router_scale, int n_expert, int rows) {
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    x_u32 += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t sx[512];
        unsigned int sr[4][64];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_preq_r4 SMEM must stay within 2048 B");

    // Phase 0: Distributed 1-row 256T sh_gate on CTAs [0..rows-1] (0-shfl, exact fast_rN tree).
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
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    // Phase 1: 4-pass streaming U8 dot product (4x128 u32 per pass into union sm.sx[512]).
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                           + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    const int q_row = tid >> 6;
    const int q_lt = tid & 63;
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        if (q_row < rows) {
            const uint32_t* src = x_u32 + size_t(q_row) * 512u + size_t(p) * 128u;
            sm.sx[q_row * 128 + q_lt] = src[q_lt];
            sm.sx[q_row * 128 + 64 + q_lt] = src[64 + q_lt];
        } else {
            sm.sx[q_row * 128 + q_lt] = 0x80808080u;
            sm.sx[q_row * 128 + 64 + q_lt] = 0x80808080u;
        }
        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];
        __syncthreads();
        const uint32_t* xp0 = sm.sx + k_sub * 16 + k4;
        acc0 = __dp4a(wv_pref.x, xp0[0],   acc0); acc0 = __dp4a(wv_pref.y, xp0[4],   acc0);
        acc0 = __dp4a(wv_pref.z, xp0[8],   acc0); acc0 = __dp4a(wv_pref.w, xp0[12],  acc0);
        acc1 = __dp4a(wv_pref.x, xp0[128], acc1); acc1 = __dp4a(wv_pref.y, xp0[132], acc1);
        acc1 = __dp4a(wv_pref.z, xp0[136], acc1); acc1 = __dp4a(wv_pref.w, xp0[140], acc1);
        acc2 = __dp4a(wv_pref.x, xp0[256], acc2); acc2 = __dp4a(wv_pref.y, xp0[260], acc2);
        acc2 = __dp4a(wv_pref.z, xp0[264], acc2); acc2 = __dp4a(wv_pref.w, xp0[268], acc2);
        acc3 = __dp4a(wv_pref.x, xp0[384], acc3); acc3 = __dp4a(wv_pref.y, xp0[388], acc3);
        acc3 = __dp4a(wv_pref.z, xp0[392], acc3); acc3 = __dp4a(wv_pref.w, xp0[396], acc3);
        if (p + 1 < 4) {
            __syncthreads();
        }
    }
    __syncthreads(); // WAR: all K-loop reads of sm.sx complete before union reuse.

    // Phase 2: 0-shfl SMEM 4-lane reduction reusing union sm.sx[512] (2 rows per round).
    sm.sx[tid] = acc0;
    sm.sx[256 + tid] = acc1;
    __syncthreads();
    unsigned int r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    if (k4 == 0) {
        r0 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        r1 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
    }
    __syncthreads();
    sm.sx[tid] = acc2;
    sm.sx[256 + tid] = acc3;
    __syncthreads();
    if (k4 == 0) {
        r2 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        r3 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
    }
    __syncthreads(); // WAR before writing union-aliased sm.sr.
    if (k4 == 0) {
        const int rslot = k_sub * 8 + (lane32 >> 2);
        sm.sr[0][rslot] = r0;
        sm.sr[1][rslot] = r1;
        sm.sr[2][rslot] = r2;
        sm.sr[3][rslot] = r3;
    }
    __syncthreads();

    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sm.sr[0][tid] + sm.sr[0][8 + tid] + sm.sr[0][16 + tid] + sm.sr[0][24 + tid]
                              + sm.sr[0][32 + tid] + sm.sr[0][40 + tid] + sm.sr[0][48 + tid] + sm.sr[0][56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + x_sums[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            if (1 < rows) {
                const uint32_t d1 = sm.sr[1][tid] + sm.sr[1][8 + tid] + sm.sr[1][16 + tid] + sm.sr[1][24 + tid]
                                  + sm.sr[1][32 + tid] + sm.sr[1][40 + tid] + sm.sr[1][48 + tid] + sm.sr[1][56 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + x_sums[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            }
            if (2 < rows) {
                const uint32_t d2 = sm.sr[2][tid] + sm.sr[2][8 + tid] + sm.sr[2][16 + tid] + sm.sr[2][24 + tid]
                                  + sm.sr[2][32 + tid] + sm.sr[2][40 + tid] + sm.sr[2][48 + tid] + sm.sr[2][56 + tid];
                rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + x_sums[2]) << 7) + 2048u * 16384u)) * (ws * x_scales[2]);
            }
            if (3 < rows) {
                const uint32_t d3 = sm.sr[3][tid] + sm.sr[3][8 + tid] + sm.sr[3][16 + tid] + sm.sr[3][24 + tid]
                                  + sm.sr[3][32 + tid] + sm.sr[3][40 + tid] + sm.sr[3][48 + tid] + sm.sr[3][56 + tid];
                rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + x_sums[3]) << 7) + 2048u * 16384u)) * (ws * x_scales[3]);
            }
        }
    }
}

#if defined(__MUSA_BUILD__)
// Wave X148 (O-24): Single-pass 4-Cluster (16 CTAs x 128T, V<=38, <=1056 B SMEM, 0-shfl, .has_barrier=true, 0-ULP)
// native IMMA m16n8k16 Router + sh_gate for rows in [9..16] (eliminates 4x router weight re-reads!).
static inline bool imma_musa_router_r16_imma_enabled() noexcept {
    return false;
}

template <bool SHGATE_BF16, bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_u8_router_shgate_imma_r16_kernel(const uint4* __restrict__ w64,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const void* __restrict__ w_shgate,
                                      const float* __restrict__ xn_f32,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ rl_out,
                                      float* __restrict__ sg_out,
                                      float router_scale, int n_expert, int rows) {
    const int sub_base = int(blockIdx.x); // 0..15 -> 16 experts/CTA = 256 experts!
    const int lane = int(threadIdx.x);
    __shared__ float s_sg[128];
    __shared__ float s_sg8[8];

    if (sub_base < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(sub_base) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4* p4 = reinterpret_cast<const uint4*>(w_shgate);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = lane * 2 + j;
                const uint4 p = p4[idx];
                const float4 xa = x4[idx * 2];
                const float4 xb = x4[idx * 2 + 1];
                acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, acc);
                acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
                acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
                acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
                acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
                acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
                acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
                acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
            }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 wv = w4[j * 128 + lane];
                const float4 xv = x4[j * 128 + lane];
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        }
        s_sg[lane] = acc;
        __syncthreads();
        if (lane < 8) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) s += s_sg[lane * 16 + j];
            s_sg8[lane] = s;
        }
        __syncthreads();
        if (lane == 0) {
            sg_out[sub_base] = ((s_sg8[0] + s_sg8[1]) + (s_sg8[2] + s_sg8[3])) +
                               ((s_sg8[4] + s_sg8[5]) + (s_sg8[6] + s_sg8[7]));
        }
    } else {
        __syncthreads();
        __syncthreads();
    }

    constexpr int k64 = 32;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc0 = 0, acc1 = 0;
    uint4 wc = act_a ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn = (kt + 1 < k64 && act_a) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
#if defined(__MUSA_ARCH__)
        int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
        {
            uint4 bc = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (act_b && (FIXED_FULL || b_c8 < rows)) {
                const uint32_t* xp = x_u32 + size_t(b_c8) * 512u + size_t(kt) * 16u + size_t(b_k4);
                bc = make_uint4(xp[0], xp[4], xp[8], xp[12]);
            }
            int bx = int(bc.x), by = int(bc.y), bz = int(bc.z), bw = int(bc.w);
            __musa_imma_m16n8k16_mma(&acc0, &ax, &bx, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc0, &ay, &by, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc0, &az, &bz, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc0, &aw, &bw, &acc0, 0, 0, 0, false, 0, 1);
        }
        {
            uint4 bc = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const int xr = 8 + b_c8;
            if (act_b && (FIXED_FULL || xr < rows)) {
                const uint32_t* xp = x_u32 + size_t(xr) * 512u + size_t(kt) * 16u + size_t(b_k4);
                bc = make_uint4(xp[0], xp[4], xp[8], xp[12]);
            }
            int bx = int(bc.x), by = int(bc.y), bz = int(bc.z), bw = int(bc.w);
            __musa_imma_m16n8k16_mma(&acc1, &ax, &bx, &acc1, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &ay, &by, &acc1, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &az, &bz, &acc1, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &aw, &bw, &acc1, 0, 0, 0, false, 0, 1);
        }
#else
        (void)act_b; (void)b_c8; (void)b_k4;
#endif
        wc = wn;
    }
    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_base * 16 + r16;
    if (mr < n_expert) {
        const float ws = w_scales[mr] * router_scale;
        const uint32_t wsu = w_sums[mr];
        constexpr uint32_t bias_c = 2048u * 16384u;
        const size_t ldo = size_t(n_expert);
        {
            const int nr = c8;
            const int nr_s = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
            const int32_t d = static_cast<int32_t>(uint32_t(acc0) - ((wsu + x_sums[nr_s]) << 7) + bias_c);
            if (FIXED_FULL || nr < rows) rl_out[size_t(nr) * ldo + size_t(mr)] = float(d) * (ws * x_scales[nr_s]);
        }
        {
            const int nr = 8 + c8;
            const int nr_s = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
            const int32_t d = static_cast<int32_t>(uint32_t(acc1) - ((wsu + x_sums[nr_s]) << 7) + bias_c);
            if (FIXED_FULL || nr < rows) rl_out[size_t(nr) * ldo + size_t(mr)] = float(d) * (ws * x_scales[nr_s]);
        }
    }
}
#endif

// Wave X69-B: 128-CTA Router+ShGate for rows==2 (2 experts/CTA, 100% of 128 MPs, <=2048 B SMEM, 0-shfl, 0-ULP).
// INLINE_QUANT=true: 1-launch inline quant (eliminates 2-CTA quant_compact_u8 micro-launch).
// INLINE_QUANT=false: 2-launch prequant (4x less SLC broadcast traffic, tests Anti-Broadcast Law).
template <bool SHGATE_BF16, bool INLINE_QUANT>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_r2_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ x_u32,
                                       float* __restrict__ x_scales,
                                       uint32_t* __restrict__ x_sums,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x); // 0..127 (2 experts per CTA)
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;       // 2 experts x 4 k4
    const int k32 = tid >> 3;        // 0..31 (32 x 64B = 2048B)
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        struct { uint32_t s256[256]; uint32_t sw8[8]; } su;
        uint32_t sx[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_r2 SMEM must stay <= 2048 B");

    // Phase 0: Prefetch single uint4 router weight tile per thread (100% of 2048 K covered in 1 load!).
    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    // Distributed sh_gate on blk < rows (0-shfl, exact fast_rN tree).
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
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    uint32_t u0_lo = 0x80808080u, u0_hi = 0x80808080u;
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;

    if constexpr (INLINE_QUANT) {
        auto quant_row = [&](int r, uint32_t& u_lo, uint32_t& u_hi, float& xsc_o, uint32_t& xsu_o) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(r) * 2048u);
            const float4 f0 = x4[tid];
            const float4 f1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            const float amax = imma_block_max_256_smem(am, sm.sg.s256, sm.sg.sw8);
            __syncthreads();
            xsc_o = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint32_t lsum = 0u;
            if (amax > 0.0f) {
                u_lo = pack4_u8_from_f4(f0, qinv, lsum);
                u_hi = pack4_u8_from_f4(f1, qinv, lsum);
            } else {
                u_lo = 0x80808080u;
                u_hi = 0x80808080u;
                lsum = 8u * 128u;
            }
            xsu_o = imma_block_sum_u_256_smem(lsum, sm.su.s256, sm.su.sw8);
            __syncthreads();
            if (blk == 0 && x_u32) {
                x_u32[size_t(r) * 512u + size_t(tid)] = u_lo;
                x_u32[size_t(r) * 512u + 256u + size_t(tid)] = u_hi;
                if (tid == 0) {
                    x_scales[r] = xsc_o;
                    x_sums[r] = xsu_o;
                }
            }
        };
        quant_row(0, u0_lo, u0_hi, xsc0, xsu0);
        if (1 < rows) quant_row(1, u1_lo, u1_hi, xsc1, xsu1);
    } else {
        u0_lo = x_u32[tid];
        u0_hi = x_u32[256 + tid];
        xsc0 = x_scales[0];
        xsu0 = x_sums[0];
        if (1 < rows) {
            u1_lo = x_u32[512 + tid];
            u1_hi = x_u32[768 + tid];
            xsc1 = x_scales[1];
            xsu1 = x_sums[1];
        }
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    // Pass 0: K-bytes [0..1023] (k32 < 16)
    sm.sx[tid] = u0_lo;
    sm.sx[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.sx + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    // Pass 1: K-bytes [1024..2047] (k32 >= 16)
    sm.sx[tid] = u0_hi;
    sm.sx[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.sx + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    // Phase 3: 0-shfl SMEM reduction (128 threads/expert x 2 experts x 2 rows).
    const int e_local = lane8 >> 2;     // 0 or 1
    const int e_slot = k32 * 4 + k4;    // 0..127
    sm.sx[e_local * 128 + e_slot] = acc0;
    sm.sx[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.sx[base] = (sm.sx[base] + sm.sx[base + 1]) + (sm.sx[base + 2] + sm.sx[base + 3]);
        sm.sx[256 + base] = (sm.sx[256 + base] + sm.sx[256 + base + 1]) + (sm.sx[256 + base + 2] + sm.sx[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.sx[tid * 128 + i * 4];
                d1 += sm.sx[256 + tid * 128 + i * 4];
            }
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                rl_out[size_t(n_expert) + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 clone of imma_u8_router_shgate_128cta_r2_kernel
// consuming 16-way x_part_sums[rows][16] in epilogue (0-ULP, 0 extra main-loop VGPR). Also backfills
// x_sums[0..rows-1] on blk==0 && tid==0 so downstream MoE routed_gu reusing qcx.x_sums stays 0-ULP.
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_pxsum_r2_kernel(const uint4* __restrict__ w64,
                                             const float* __restrict__ w_scales,
                                             const uint32_t* __restrict__ w_sums,
                                             const void* __restrict__ w_shgate,
                                             const float* __restrict__ xn_f32,
                                             const uint32_t* __restrict__ x_u32,
                                             const float* __restrict__ x_scales,
                                             uint32_t* __restrict__ x_sums,
                                             const uint32_t* __restrict__ x_part_sums,
                                             float* __restrict__ rl_out,
                                             float* __restrict__ sg_out,
                                             float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;
    const int k32 = tid >> 3;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t xbuf[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_pxsum_r2 SMEM must stay <= 2048 B");

    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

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
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    const uint32_t u0_lo = x_u32[tid];
    const uint32_t u0_hi = x_u32[256 + tid];
    const float xsc0 = x_scales[0];
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc1 = 0.0f;
    if (1 < rows) {
        u1_lo = x_u32[512 + tid];
        u1_hi = x_u32[768 + tid];
        xsc1 = x_scales[1];
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    sm.xbuf[tid] = u0_lo;
    sm.xbuf[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.xbuf + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    sm.xbuf[tid] = u0_hi;
    sm.xbuf[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.xbuf + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    const int e_local = lane8 >> 2;
    const int e_slot = k32 * 4 + k4;
    sm.xbuf[e_local * 128 + e_slot] = acc0;
    sm.xbuf[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.xbuf[base] = (sm.xbuf[base] + sm.xbuf[base + 1]) + (sm.xbuf[base + 2] + sm.xbuf[base + 3]);
        sm.xbuf[256 + base] = (sm.xbuf[256 + base] + sm.xbuf[256 + base + 1]) + (sm.xbuf[256 + base + 2] + sm.xbuf[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        uint32_t xsu0 = 0u, xsu1 = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) xsu0 += x_part_sums[i];
        if (1 < rows) {
#pragma unroll
            for (int i = 0; i < 16; ++i) xsu1 += x_part_sums[16 + i];
        }
        if (blk == 0 && tid == 0 && x_sums) {
            x_sums[0] = xsu0;
            if (1 < rows) x_sums[1] = xsu1;
        }
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.xbuf[tid * 128 + i * 4];
                d1 += sm.xbuf[256 + tid * 128 + i * 4];
            }
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                rl_out[size_t(n_expert) + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 128-CTA Router+ShGate (prequant, grid=(128, 2) x 256T).
// blockIdx.y selects row-pair [2*y, 2*y+1] -> preserves <=2,048 B SMEM and ~36V, 0-atomic, priv=0, 0-ULP.
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_r34_kernel(const uint4* __restrict__ w64,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const void* __restrict__ w_shgate,
                                        const float* __restrict__ xn_f32,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ x_scales,
                                        const uint32_t* __restrict__ x_sums,
                                        float* __restrict__ rl_out,
                                        float* __restrict__ sg_out,
                                        float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x); // 0..127 (2 experts per CTA)
    const int r_base = int(blockIdx.y) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;
    const int k32 = tid >> 3;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t xbuf[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_r34 SMEM must stay <= 2048 B");

    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    // Distributed sh_gate: each (blockIdx.y, blk<2) owns row r_base + blk (zero contention).
    if (blk < 2 && (r_base + blk) < rows) {
        const int r_sg = r_base + blk;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(r_sg) * 2048u);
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
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[r_sg] = tot;
    }
    __syncthreads();

    const uint32_t u0_lo = x_u32[size_t(r_base) * 512u + size_t(tid)];
    const uint32_t u0_hi = x_u32[size_t(r_base) * 512u + 256u + size_t(tid)];
    const float xsc0 = x_scales[r_base];
    const uint32_t xsu0 = x_sums[r_base];
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc1 = 0.0f;
    uint32_t xsu1 = 0u;
    if (has_r1) {
        u1_lo = x_u32[size_t(r_base + 1) * 512u + size_t(tid)];
        u1_hi = x_u32[size_t(r_base + 1) * 512u + 256u + size_t(tid)];
        xsc1 = x_scales[r_base + 1];
        xsu1 = x_sums[r_base + 1];
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    sm.xbuf[tid] = u0_lo;
    sm.xbuf[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.xbuf + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    sm.xbuf[tid] = u0_hi;
    sm.xbuf[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.xbuf + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    const int e_local = lane8 >> 2;
    const int e_slot = k32 * 4 + k4;
    sm.xbuf[e_local * 128 + e_slot] = acc0;
    sm.xbuf[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.xbuf[base] = (sm.xbuf[base] + sm.xbuf[base + 1]) + (sm.xbuf[base + 2] + sm.xbuf[base + 3]);
        sm.xbuf[256 + base] = (sm.xbuf[256 + base] + sm.xbuf[256 + base + 1]) + (sm.xbuf[256 + base + 2] + sm.xbuf[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.xbuf[tid * 128 + i * 4];
                d1 += sm.xbuf[256 + tid * 128 + i * 4];
            }
            rl_out[size_t(r_base) * size_t(n_expert) + size_t(mr)] =
                float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (has_r1) {
                rl_out[size_t(r_base + 1) * size_t(n_expert) + size_t(mr)] =
                    float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 clone of imma_u8_router_shgate_128cta_r2_kernel
// Removes the leading `__syncthreads()` where 126/128 CTAs stalled waiting for blk<rows sh_gate reduction!
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_r2_v2_kernel(const uint4* __restrict__ w64,
                                          const float* __restrict__ w_scales,
                                          const uint32_t* __restrict__ w_sums,
                                          const void* __restrict__ w_shgate,
                                          const float* __restrict__ xn_f32,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_sums,
                                          float* __restrict__ rl_out,
                                          float* __restrict__ sg_out,
                                          float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;
    const int k32 = tid >> 3;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t sx[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_r2_v2 SMEM must stay <= 2048 B");

    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    const uint32_t u0_lo = x_u32[tid];
    const uint32_t u0_hi = x_u32[256 + tid];
    const float xsc0 = x_scales[0];
    const uint32_t xsu0 = x_sums[0];
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc1 = 0.0f;
    uint32_t xsu1 = 0u;
    if (1 < rows) {
        u1_lo = x_u32[512 + tid];
        u1_hi = x_u32[768 + tid];
        xsc1 = x_scales[1];
        xsu1 = x_sums[1];
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    sm.sx[tid] = u0_lo;
    sm.sx[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.sx + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    sm.sx[tid] = u0_hi;
    sm.sx[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.sx + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    const int e_local = lane8 >> 2;
    const int e_slot = k32 * 4 + k4;
    sm.sx[e_local * 128 + e_slot] = acc0;
    sm.sx[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.sx[base] = (sm.sx[base] + sm.sx[base + 1]) + (sm.sx[base + 2] + sm.sx[base + 3]);
        sm.sx[256 + base] = (sm.sx[256 + base] + sm.sx[256 + base + 1]) + (sm.sx[256 + base + 2] + sm.sx[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.sx[tid * 128 + i * 4];
                d1 += sm.sx[256 + tid * 128 + i * 4];
            }
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                rl_out[size_t(n_expert) + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }

    // Deferred sh_gate: 126/128 CTAs return immediately with ZERO barrier stall!
    if (blk >= rows) return;
    __syncthreads();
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
    const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
    if (tid == 0) sg_out[blk] = tot;
}

#if defined(__HIP_DEVICE_COMPILE__)
// Bit-exact IEEE-754 sortable u32 helpers matching grouped.hip::musa_route_top8_kernel (canonicalizes -0.0f -> +0.0f).
__device__ __forceinline__ uint32_t imma_route_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float imma_route_sortable_u32_to_float(uint32_t s) {
    const uint32_t u = (s & 0x80000000u) ? (s & 0x7fffffffu) : ~s;
    return __uint_as_float(u);
}
#endif

// Parity / TP-world expert ownership filter: parity_rank < 0 -> all experts;
// 0..15 -> 2-way (eid & 1) == parity_rank; >= 16 -> world = (parity_rank >> 4),
// rem = (parity_rank & 15), (eid % world) == rem (e.g. TP3 uses 48, 49, 50).
__device__ __host__ __forceinline__ bool imma_expert_owned_by_rank(int eid, int parity_rank) {
    if (parity_rank < 0) return true;
    if (parity_rank >= 16) return (eid % (parity_rank >> 4)) == (parity_rank & 15);
    return (eid & 1) == parity_rank;
}

// Wave X7-A + Wave R11-B: 1-Pass zero-swap 32-CTA Router (R in {2, 4, 8}) + Distributed sh_gate & xn_u32_out +
// optional HIP Last-CTA 8-Wave32 Top-8 Softmax & Post-Softmax Parity Filter!
//   - R==2 (4.2 KiB LDS): 2x128T register-resident quant (2 barriers).
//   - R==4 (8.3 KiB LDS): 4x64T L1 quant (2 barriers).
//   - R==8 (16.5 KiB LDS): 8x32T per-Wave32 1-barrier quant (0 cross-warp max/sum barriers!), halves router weight reads.
//   - Optional Phase 4 (HIP): __syncthreads() + __threadfence() + atomicAdd(&d_done_cnt[blockIdx.y], 1u);
//     Last-CTA resets d_done_cnt[blockIdx.y] = 0u (100% HIP Graph Replayable!) and runs 8 parallel Wave32 Top-8
//     via volatile L2 reads of rl_out + exact smaller-id tie-break + global Top-8 softmax + post-softmax parity filter.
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

