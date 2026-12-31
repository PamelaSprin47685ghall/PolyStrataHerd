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

