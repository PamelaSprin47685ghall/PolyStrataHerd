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

