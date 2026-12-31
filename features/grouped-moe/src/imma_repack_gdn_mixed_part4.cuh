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

