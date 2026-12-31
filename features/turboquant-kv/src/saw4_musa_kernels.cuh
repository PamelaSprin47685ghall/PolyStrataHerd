#if defined(__MUSA_BUILD__)
namespace {

// Wave K (Black Magic 2): Shared zero-LMEM 256-thread (2x128 half-head) SAW4 MSE encoder.
// Encodes an already H128-rotated float y (per thread tid = sub*128 + lane) into
// codes_base / scales_base at (target_pos, kvh, sub).
// All callers supply __shared__ buffers so this helper allocates 0 bytes of local memory.
__device__ __forceinline__ void saw4_encode_y_256(
    float y,
    int bad_flag,
    uint8_t* __restrict__ codes_base,
    uint16_t* __restrict__ scales_base,
    int kv_heads,
    int kvh,
    long long target_pos,
    int sub,
    int lane,
    float s_wpk[2][4],
    float s_wss[2][4],
    float s_werr[2][kNumCandidates][4],
    uint16_t cand_bits[2][kNumCandidates],
    uint16_t s_scale_bits[2],
    uint8_t s_q[2][kSawGroupDim],
    float s_sv[2][kSawGroupDim]) {
    if (bad_flag != 0) y = 0.0f;

    const float pk = fabsf(y);
    const float sq = y * y;
    s_sv[sub][lane] = pk;
    __syncthreads();
    if ((lane & 31) == 0) {
        s_wpk[sub][lane >> 5] = herd::musa_reduce::reduce32_max_tree(&s_sv[sub][lane]);
    }
    __syncthreads();
    s_sv[sub][lane] = sq;
    __syncthreads();
    if ((lane & 31) == 0) {
        s_wss[sub][lane >> 5] = herd::musa_reduce::reduce32_sum_tree(&s_sv[sub][lane]);
    }
    __syncthreads();
    const float peak = fmaxf(fmaxf(s_wpk[sub][0], s_wpk[sub][1]), fmaxf(s_wpk[sub][2], s_wpk[sub][3]));
    const float rms = sqrtf(((s_wss[sub][0] + s_wss[sub][1]) + (s_wss[sub][2] + s_wss[sub][3])) * (1.0f / float(kSawGroupDim)));
    if (lane < kNumCandidates) {
        if (peak != 0.0f) {
            const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                             : (lane == 1) ? (peak * (0.85f / 7.0f))
                             : (lane == 2) ? (peak * (0.72f / 7.0f))
                                           : (static_cast<float>(kRmsStepMult) * rms);
            uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
            if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
            else if (bits == 0u) bits = 0x0001u;
            cand_bits[sub][lane] = bits;
        } else {
            cand_bits[sub][lane] = 0x3c00u;
        }
    }
    __syncthreads();

    const int warp = lane >> 5;
#pragma unroll 1
    for (int c = 0; c < kNumCandidates; ++c) {
        const float stored = __half2float(__ushort_as_half(cand_bits[sub][c]));
        const int qi = quantize_s4(y, stored);
        const float diff = y - static_cast<float>(qi) * stored;
        s_sv[sub][lane] = diff * diff;
        __syncthreads();
        if ((lane & 31) == 0) {
            s_werr[sub][c][warp] = herd::musa_reduce::reduce32_sum_tree(&s_sv[sub][lane]);
        }
        __syncthreads();
    }

    if (lane == 0) {
        uint16_t best_bits = 0x3c00u;
        if (peak != 0.0f) {
            best_bits = cand_bits[sub][0];
            float best_err = (s_werr[sub][0][0] + s_werr[sub][0][1]) +
                             (s_werr[sub][0][2] + s_werr[sub][0][3]);
            for (int c = 1; c < kNumCandidates; ++c) {
                const float tot = (s_werr[sub][c][0] + s_werr[sub][c][1]) +
                                  (s_werr[sub][c][2] + s_werr[sub][c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = cand_bits[sub][c];
                }
            }
        }
        s_scale_bits[sub] = best_bits;
    }
    __syncthreads();

    const int group = kvh * 2 + sub;
    const int64_t group_slot = int64_t(target_pos) * int64_t(kv_heads * 2) + group;
    uint8_t* dst_codes = codes_base + group_slot * kCodesBytesPerGroup;
    uint16_t* dst_scale = scales_base + group_slot;

    const float stored = __half2float(__ushort_as_half(s_scale_bits[sub]));
    const int q = quantize_s4(y, stored);
    s_q[sub][lane] = static_cast<uint8_t>(static_cast<unsigned>(q) & 0xFu);
    __syncthreads();

    if (bad_flag != 0) {
        if (lane == 0) *dst_scale = 0x7c00u;
        if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
            if (lane < 16) reinterpret_cast<uint32_t*>(dst_codes)[lane] = 0u;
        } else if (lane < kCodesBytesPerGroup) {
            dst_codes[lane] = 0u;
        }
    } else {
        if (lane == 0) *dst_scale = s_scale_bits[sub];
        if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
            if (lane < 16) {
                const int base = lane * 8;
                const uint32_t b0 = static_cast<uint32_t>(s_q[sub][base + 0]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 1]) << 4);
                const uint32_t b1 = static_cast<uint32_t>(s_q[sub][base + 2]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 3]) << 4);
                const uint32_t b2 = static_cast<uint32_t>(s_q[sub][base + 4]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 5]) << 4);
                const uint32_t b3 = static_cast<uint32_t>(s_q[sub][base + 6]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 7]) << 4);
                reinterpret_cast<uint32_t*>(dst_codes)[lane] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        } else if (lane < kCodesBytesPerGroup) {
            const int base = lane * 2;
            dst_codes[lane] = static_cast<uint8_t>(s_q[sub][base] | (s_q[sub][base + 1] << 4));
        }
    }
}

__device__ __forceinline__ void saw4_encode_hot_row_256(
    const uint16_t* __restrict__ hot_plane,
    uint8_t* __restrict__ codes_base,
    uint16_t* __restrict__ scales_base,
    int kv_heads,
    int kvh,
    long long row_p,
    int tid,
    int sub,
    int lane,
    int s_bad[2],
    float s_wpk[2][4],
    float s_wss[2][4],
    float s_werr[2][kNumCandidates][4],
    uint16_t cand_bits[2][kNumCandidates],
    uint16_t s_scale_bits[2],
    uint8_t s_q[2][kSawGroupDim],
    float s_sv[2][kSawGroupDim]) {
    const size_t slot = size_t(row_p & 127);
    const uint16_t bits = hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)];
    if (tid < 2) s_bad[tid] = 0;
    __syncthreads();
    const float y = __half2float(__ushort_as_half(bits));
    if (!isfinite(y)) s_bad[sub] = 1;
    __syncthreads();
    saw4_encode_y_256(y, s_bad[sub], codes_base, scales_base, kv_heads, kvh, row_p, sub, lane,
                      s_wpk, s_wss, s_werr, cand_bits, s_scale_bits, s_q, s_sv);
}

// Wave M10-A1: Lift all 5-in-1 QSA prep shared scratch into ONE caller-owned struct so
// q4_prep_5in1_window_musa_kernel's 3 template instantiations (<false,1>, <USE_HOT,2>, <false,3>)
// share a single 1,532 B static allocation (~2,064 B ELF <= 3,072 B mp_21 4-Cluster cliff)
// instead of tripling sv+sw_r to 4,176 B!
struct Q4Prep5in1Smem {
    float sv[2][kSawGroupDim];                  // 1,024 B
    float sw_r[8];                              //    32 B
    int s_bad[2];                               //     8 B
    float s_wpk[2][4];                          //    32 B
    float s_wss[2][4];                          //    32 B
    float s_werr[2][kNumCandidates][4];         //   128 B
    uint16_t cand_bits[2][kNumCandidates];      //    16 B
    uint16_t s_scale_bits[2];                   //     4 B
    uint8_t s_q[2][kSawGroupDim];               //   256 B
};

template <bool USE_HOT = false, int MODE = 0, int N_HEAD = 16, int N_KV = 2>
__device__ __forceinline__ void q4_prep_5in1_body(
    Q4Prep5in1Smem& sm,
    const float* __restrict__ qg_row,
    const float* __restrict__ kraw_row,
    const float* __restrict__ vraw_row,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out_row,
    uint8_t* __restrict__ k_codes_base, uint16_t* __restrict__ k_scales_base,
    uint8_t* __restrict__ v_codes_base, uint16_t* __restrict__ v_scales_base,
    const float* __restrict__ idx_kraw_row,
    const float* __restrict__ idx_kraw_cur,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ idx_raw_ring,
    float* __restrict__ idx_pool,
    int idx_block,
    int n_rot,
    float theta_scale,
    long long target_pos,
    long long p0_idx,
    long long turn_pos,
    float eps,
    uint16_t* __restrict__ hot_k = nullptr,
    uint16_t* __restrict__ hot_v = nullptr,
    int idx_pool_fmt = 0,
    int64_t ring_mask = 0) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    if constexpr (MODE == 0 || MODE == 1) {
    if (blk < N_HEAD) {
        const float* xr = qg_row + size_t(blk) * 512u;
        const float xval = xr[tid];
        sm.sv[sub][lane] = xval * xval;
        __syncthreads();
        if ((tid & 31) == 0) {
            sm.sw_r[tid >> 5] = herd::musa_reduce::reduce32_sum_tree(&sm.sv[sub][lane]);
        }
        __syncthreads();
        const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                         ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
#if defined(__MUSA_BUILD__)
        const float scale = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + eps);
#else
        const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
#endif
        const int half = n_rot >> 1;
        float val;
        if (tid >= n_rot) {
            val = q_norm ? (xval * scale * q_norm[tid]) : (xval * scale);
        } else {
            const int j = (tid < half) ? tid : (tid - half);
#if defined(__MUSA_BUILD__)
            const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
            const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
            const float x0 = q_norm ? (xr[j] * scale * q_norm[j]) : (xr[j] * scale);
            const float x1 = q_norm ? (xr[j + half] * scale * q_norm[j + half]) : (xr[j + half] * scale);
            float s, c;
            sincosf(theta, &s, &c);
            val = (tid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }

        const float x = herd::musa_reduce::wht128_smem_inplace(
            sm.sv[sub], val * static_cast<float>(kSign1[lane]), lane);
        q_out_row[size_t(blk) * 256u + size_t(tid)] = x * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
        return;
    }
    }

    if constexpr (MODE == 0 || MODE == 2) {
    if (blk < kKvEnd) {
        if (target_pos < 0) HERD_GPU_TRAP();
        const bool is_v = (blk >= N_HEAD + N_KV);
        const int kvh = is_v ? (blk - N_HEAD - N_KV) : (blk - N_HEAD);
        float raw;
        if (!is_v) {
            const float* xr = kraw_row + size_t(kvh) * 256u;
            const float xval = xr[tid];
            sm.sv[sub][lane] = xval * xval;
            __syncthreads();
            if ((tid & 31) == 0) {
                sm.sw_r[tid >> 5] = herd::musa_reduce::reduce32_sum_tree(&sm.sv[sub][lane]);
            }
            __syncthreads();
            const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                             ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
#if defined(__MUSA_BUILD__)
            const float scale = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + eps);
#else
            const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
#endif
            const int half = n_rot >> 1;
            if (tid >= n_rot) {
                raw = k_norm ? (xval * scale * k_norm[tid]) : (xval * scale);
            } else {
                const int j = (tid < half) ? tid : (tid - half);
#if defined(__MUSA_BUILD__)
                const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
                const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
                const float x0 = k_norm ? (xr[j] * scale * k_norm[j]) : (xr[j] * scale);
                const float x1 = k_norm ? (xr[j + half] * scale * k_norm[j + half]) : (xr[j + half] * scale);
                float s, c;
                sincosf(theta, &s, &c);
                raw = (tid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        } else {
            raw = vraw_row[size_t(kvh) * 256u + size_t(tid)];
        }

        if (tid < 2) sm.s_bad[tid] = 0;
        __syncthreads();
        if (!isfinite(raw)) sm.s_bad[sub] = 1;
        const float x_in = isfinite(raw) ? (raw * static_cast<float>(kSign1[lane])) : 0.0f;
        const float x = herd::musa_reduce::wht128_smem_inplace(sm.sv[sub], x_in, lane);
        float y = x * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
        if (!isfinite(y)) sm.s_bad[sub] = 1;
        __syncthreads();

        uint8_t* dst_codes_base = is_v ? v_codes_base : k_codes_base;
        uint16_t* dst_scales_base = is_v ? v_scales_base : k_scales_base;

        // Wave K (Black Magic 2): Dual-speed hot-tail path!
        // Store H128-rotated FP16 into 128-slot ring on every step (skipping 4-candidate
        // FP32 MSE search on 63/64 steps); batch-archive the completed 64-row block to SAW4
        // in-kernel when (target_pos & 63) == 63 (0 extra Graph nodes, 0 cross-CTA races!).
        if constexpr (USE_HOT) {
        if (hot_k && hot_v) {
            uint16_t* hot_plane = is_v ? hot_v : hot_k;
            const size_t slot = size_t(target_pos & 127);
            const int cur_bad = sm.s_bad[sub];
            uint16_t hbits = (cur_bad != 0)
                ? uint16_t(0x7c00u)
                : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
            hot_plane[(slot * size_t(N_KV) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
            __syncthreads();
            if ((target_pos & 63) == 63) {
                static_assert(kHotTailBlock == 64 && kHotTailSlots == 128);
                const long long blk_start = target_pos - 63;
#pragma unroll 1
                for (int i = 0; i < 63; ++i) {
                    const long long arch_row = ring_mask ? ((blk_start + i) & ring_mask) : (blk_start + i);
                    saw4_encode_hot_row_256(hot_plane, dst_codes_base, dst_scales_base,
                                            /*kv_heads=*/N_KV, kvh, arch_row,
                                            tid, sub, lane,
                                            sm.s_bad, sm.s_wpk, sm.s_wss, sm.s_werr,
                                            sm.cand_bits, sm.s_scale_bits, sm.s_q, sm.sv);
                    __syncthreads();
                }
                // Wave M10-M2 + M10-N1: Archive the 64th (current) row directly from register hbits & cur_bad
                // (avoids const __restrict__ read-back aliasing on hot_plane[slot], avoids sm.s_bad
                // clobber from i=0..62, and folds FP16 overflow |y| > 65504.0f -> +-Inf into sm.s_bad[sub]
                // across lanes to stay 0-ULP identical to saw4_encode_hot_row_256).
                if (lane == 0) sm.s_bad[sub] = cur_bad;
                __syncthreads();
                const float y63 = (cur_bad != 0) ? 0.0f : __half2float(__ushort_as_half(hbits));
                if (!isfinite(y63)) sm.s_bad[sub] = 1;
                __syncthreads();
                const long long kv_row = ring_mask ? (target_pos & ring_mask) : target_pos;
                saw4_encode_y_256(y63, sm.s_bad[sub], dst_codes_base, dst_scales_base,
                                  /*kv_heads=*/N_KV, kvh, kv_row, sub, lane,
                                  sm.s_wpk, sm.s_wss, sm.s_werr,
                                  sm.cand_bits, sm.s_scale_bits, sm.s_q, sm.sv);
                __syncthreads();
            }
            return;
        }
        } else {
        const long long kv_row = ring_mask ? (target_pos & ring_mask) : target_pos;
        saw4_encode_y_256(y, sm.s_bad[sub], dst_codes_base, dst_scales_base,
                          /*kv_heads=*/N_KV, kvh, kv_row, sub, lane,
                          sm.s_wpk, sm.s_wss, sm.s_werr, sm.cand_bits, sm.s_scale_bits, sm.s_q, sm.sv);
        return;
        }
        return;
    }
    }

    // Block N_HEAD + 2 * N_KV: QSA idx_store_pool (idx_dim == 128, kIdxRawRing == 32).
    if constexpr (MODE == 0 || MODE == 3) {
    if (blk == kKvEnd && idx_kraw_row && idx_raw_ring && idx_pool && idx_block > 0) {
        constexpr int kIdxDim = 128;
        constexpr int kIdxRing = 32;
        if (target_pos % idx_block == idx_block - 1) {
            float m = 0.0f;
            if (tid < kIdxDim) {
                float sum = 0.0f;
                for (int k = 0; k < idx_block; ++k) {
                    const long long pk = target_pos - (idx_block - 1 - k);
                    const float* src = (pk >= p0_idx)
                        ? (idx_kraw_cur + size_t(pk - p0_idx) * kIdxDim)
                        : (idx_raw_ring + size_t(pk & (kIdxRing - 1)) * kIdxDim);
                    sum += src[tid];
                }
                m = sum * (1.0f / float(idx_block));
            }
            sm.sv[sub][lane] = m * m;
            __syncthreads();
            if ((tid & 31) == 0 && tid < kIdxDim) {
                sm.sw_r[tid >> 5] = herd::musa_reduce::reduce32_sum_tree(&sm.sv[sub][lane]);
            }
            __syncthreads();
            const float total_ss = (sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3]);
            if (tid < kIdxDim) {
#if defined(__MUSA_BUILD__)
                const float inv = herd::musa_math::rsqrtf_fast(total_ss * (1.0f / float(kIdxDim)) + eps);
#else
                const float inv = rsqrtf(total_ss * (1.0f / float(kIdxDim)) + eps);
#endif
                sm.sv[0][tid] = m * inv * idx_k_norm[tid];
            }
            __syncthreads();
            const long long b = target_pos / idx_block;
            const int half = n_rot >> 1;
            if (idx_pool_fmt == 0) {
                float* dst_pool = idx_pool + size_t(b) * kIdxDim;
                if (tid < half) {
                    const long long turn_first = turn_pos - (idx_block - 1);
#if defined(__MUSA_BUILD__)
                    const float theta = float(turn_first) * herd::musa_math::pow_pos_int_fast(theta_scale, tid);
#else
                    const float theta = float(turn_first) * powf(theta_scale, float(tid));
#endif
                    float s, c;
                    sincosf(theta, &s, &c);
                    const float x0 = sm.sv[0][tid], x1 = sm.sv[0][tid + half];
                    dst_pool[tid] = x0 * c - x1 * s;
                    dst_pool[tid + half] = x0 * s + x1 * c;
                } else if (tid >= n_rot && tid < kIdxDim) {
                    dst_pool[tid] = sm.sv[0][tid];
                }
            } else {
                if (tid < half) {
                    const long long turn_first = turn_pos - (idx_block - 1);
#if defined(__MUSA_BUILD__)
                    const float theta = float(turn_first) * herd::musa_math::pow_pos_int_fast(theta_scale, tid);
#else
                    const float theta = float(turn_first) * powf(theta_scale, float(tid));
#endif
                    float s, c;
                    sincosf(theta, &s, &c);
                    const float x0 = sm.sv[0][tid], x1 = sm.sv[0][tid + half];
                    sm.sv[1][tid] = x0 * c - x1 * s;
                    sm.sv[1][tid + half] = x0 * s + x1 * c;
                } else if (tid >= n_rot && tid < kIdxDim) {
                    sm.sv[1][tid] = sm.sv[0][tid];
                }
                __syncthreads();
                const auto fmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(idx_pool_fmt);
                uint8_t* dst_blk = reinterpret_cast<uint8_t*>(idx_pool) +
                                   size_t(b) * herd::idx_pool_quant::block_bytes(fmt);
                herd::idx_pool_quant::encode_block_128_smem(sm.sv[1], dst_blk, tid, fmt);
            }
        }
        if (tid < kIdxDim) {
            idx_raw_ring[size_t(target_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid)] = idx_kraw_row[tid];
        }
    }
    }
}

template <bool USE_HOT, int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_musa_kernel(const float* __restrict__ qg,
                         const float* __restrict__ kraw,
                         const float* __restrict__ vraw,
                         const float* __restrict__ q_norm,
                         const float* __restrict__ k_norm,
                         float* __restrict__ q_out,
                         uint8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
                         uint8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
                         const float* __restrict__ idx_kraw,
                         const float* __restrict__ idx_k_norm,
                         float* __restrict__ idx_raw_ring,
                         float* __restrict__ idx_pool,
                         int idx_block,
                         int n_rot,
                         float theta_scale,
                         long long pos,
                         long long turn0,
                         float eps,
                         const long long* __restrict__ at,
                         uint16_t* __restrict__ hot_k,
                         uint16_t* __restrict__ hot_v,
                         int idx_pool_fmt = 0,
                         int64_t ring_mask = 0) {
    __shared__ Q4Prep5in1Smem sm;
    const long long p = at ? at[0] : pos;
    const long long trn = at ? at[1] : turn0;
    q4_prep_5in1_body<USE_HOT, 0, N_HEAD, N_KV>(sm, qg, kraw, vraw, q_norm, k_norm, q_out,
                                                k_codes, k_scales, v_codes, v_scales,
                                                idx_kraw, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                                                n_rot, theta_scale, p, p, trn, eps, hot_k, hot_v,
                                                idx_pool_fmt, ring_mask);
}

// Wave J3 + Wave K + Wave M10-A1 + Wave CDM-10B: 1-launch multi-row contiguous window 5-in-1 QSA prep (rows in 2..8, 0 B LMEM!).
// Disjoint per-role compile-time specialization (MODE 1=Q, 2=KV, 3=IDX) sharing ONE outer Q4Prep5in1Smem
// cuts static SMEM from 4,176 B -> ~2,064 B (<= 3,072 B mp_21 4-Cluster cliff) with 0 B LMEM!
template <bool USE_HOT, int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 2)
q4_prep_5in1_window_musa_kernel(const float* __restrict__ qg,
                                const float* __restrict__ kraw,
                                const float* __restrict__ vraw,
                                const float* __restrict__ q_norm,
                                const float* __restrict__ k_norm,
                                float* __restrict__ q_out,
                                uint8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
                                uint8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
                                const float* __restrict__ idx_kraw,
                                const float* __restrict__ idx_k_norm,
                                float* __restrict__ idx_raw_ring,
                                float* __restrict__ idx_pool,
                                int idx_block,
                                int n_rot,
                                float theta_scale,
                                long long pos,
                                long long turn0,
                                int rows,
                                float eps,
                                const long long* __restrict__ at,
                                uint16_t* __restrict__ hot_k,
                                uint16_t* __restrict__ hot_v,
                                int idx_pool_fmt = 0,
                                int64_t ring_mask = 0) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4Prep5in1Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    if (blk < N_HEAD) {
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        q4_prep_5in1_body<false, 1, N_HEAD, N_KV>(
            sm,
            qg + size_t(r) * kQgStride, nullptr, nullptr,
            q_norm, nullptr, q_out + size_t(r) * kQOutStride,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps, nullptr, nullptr);
        return;
    }
    if (blk >= N_HEAD && blk < kKvEnd) {
        if constexpr (USE_HOT) {
            if (r != 0) return;
#pragma unroll 1
            for (int t = 0; t < rows; ++t) {
                const long long p = at ? at[2 * t] : (pos + t);
                const long long trn = at ? at[2 * t + 1] : (turn0 + t);
                q4_prep_5in1_body<true, 2, N_HEAD, N_KV>(
                    sm,
                    nullptr, kraw + size_t(t) * kKvStride, vraw + size_t(t) * kKvStride,
                    nullptr, k_norm, nullptr,
                    k_codes, k_scales, v_codes, v_scales,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                    n_rot, theta_scale, p, p, trn, eps, hot_k, hot_v, 0, ring_mask);
                if (t + 1 < rows) __syncthreads();
            }
        } else {
            const long long p = at ? at[2 * r] : (pos + r);
            const long long trn = at ? at[2 * r + 1] : (turn0 + r);
            q4_prep_5in1_body<false, 2, N_HEAD, N_KV>(
                sm,
                nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
                nullptr, k_norm, nullptr,
                k_codes, k_scales, v_codes, v_scales,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                n_rot, theta_scale, p, p, trn, eps, nullptr, nullptr, 0, ring_mask);
        }
        return;
    }
    if (blk == kKvEnd) {
        if (r != 0) return;
        const long long p0_idx = at ? at[0] : pos;
#pragma unroll 1
        for (int t = 0; t < rows; ++t) {
            const long long p = at ? at[2 * t] : (pos + t);
            const long long trn = at ? at[2 * t + 1] : (turn0 + t);
            q4_prep_5in1_body<false, 3, N_HEAD, N_KV>(
                sm,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                idx_kraw ? (idx_kraw + size_t(t) * 128u) : nullptr, idx_kraw,
                idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, p, p0_idx, trn, eps, nullptr, nullptr, idx_pool_fmt, 0);
            if (t + 1 < rows) __syncthreads();
        }
    }
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_device_musa_kernel(const float* __restrict__ qg,
                                     const float* __restrict__ kraw,
                                     const float* __restrict__ vraw,
                                     const float* __restrict__ q_norm,
                                     const float* __restrict__ k_norm,
                                     float* __restrict__ q_out,
                                     const RowCaches* __restrict__ kc,
                                     const RowCaches* __restrict__ vc,
                                     const float* __restrict__ idx_kraw,
                                     const float* __restrict__ idx_k_norm,
                                     float* rr0, float* pl0, float* rr1, float* pl1,
                                     float* rr2, float* pl2, float* rr3, float* pl3,
                                     float* rr4, float* pl4, float* rr5, float* pl5,
                                     float* rr6, float* pl6, float* rr7, float* pl7,
                                     int idx_block,
                                     int n_rot,
                                     float theta_scale,
                                     float eps,
                                     const long long* __restrict__ at,
                                     int idx_pool_fmt = 0,
                                     int64_t ring_mask = 0) {
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4Prep5in1Smem sm;
    const int r = int(blockIdx.y);
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    auto pick_rr = [&](int idx) -> float* {
        switch (idx) {
            case 0: return rr0; case 1: return rr1; case 2: return rr2; case 3: return rr3;
            case 4: return rr4; case 5: return rr5; case 6: return rr6; default: return rr7;
        }
    };
    auto pick_pl = [&](int idx) -> float* {
        switch (idx) {
            case 0: return pl0; case 1: return pl1; case 2: return pl2; case 3: return pl3;
            case 4: return pl4; case 5: return pl5; case 6: return pl6; default: return pl7;
        }
    };
    float* ring = pick_rr(r);
    float* pool = pick_pl(r);
    const bool prev_same = (idx_kraw && ring && r > 0 && pick_rr(r - 1) == ring);
    const long long p0_idx = prev_same ? at[2 * (r - 1)] : p;
    const float* idx_cur = idx_kraw ? (idx_kraw + size_t(prev_same ? (r - 1) : r) * 128u) : nullptr;
    q4_prep_5in1_body<false, 0, N_HEAD, N_KV>(
        sm,
        qg + size_t(r) * kQgStride,
        kraw + size_t(r) * kKvStride,
        vraw + size_t(r) * kKvStride,
        q_norm, k_norm,
        q_out + size_t(r) * kQOutStride,
        static_cast<uint8_t*>(kc->codes[r]), kc->scales[r],
        static_cast<uint8_t*>(vc->codes[r]), vc->scales[r],
        idx_kraw ? (idx_kraw + size_t(r) * 128u) : nullptr,
        idx_cur,
        idx_k_norm, ring, pool, idx_block,
        n_rot, theta_scale, p, p0_idx, trn, eps, nullptr, nullptr, idx_pool_fmt, ring_mask);
}

// Wave M9-C2 + Wave CDM-10B: Zero-LMEM host-pointer 5-in-1 QSA prep for non-graph q4rows (B=2/4/8 packed MTP / BGEN).
// Takes <=4 scalar pointer tuples by value (never RowCaches[32] or Q4IdxRowPtrs[32]) so MTGPU
// allocates strictly 0 B/thread local memory while reusing q4_prep_5in1_body (<= 3 KiB SMEM).
template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_host4_musa_kernel(const float* __restrict__ qg,
                                    const float* __restrict__ kraw,
                                    const float* __restrict__ vraw,
                                    const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    float* __restrict__ q_out,
                                    uint8_t* kc0, uint16_t* ks0, uint8_t* vc0, uint16_t* vs0,
                                    uint8_t* kc1, uint16_t* ks1, uint8_t* vc1, uint16_t* vs1,
                                    uint8_t* kc2, uint16_t* ks2, uint8_t* vc2, uint16_t* vs2,
                                    uint8_t* kc3, uint16_t* ks3, uint8_t* vc3, uint16_t* vs3,
                                    const float* __restrict__ idx_kraw,
                                    const float* __restrict__ idx_k_norm,
                                    float* rr0, float* pl0, float* rr1, float* pl1,
                                    float* rr2, float* pl2, float* rr3, float* pl3,
                                    int idx_block,
                                    int n_rot,
                                    float theta_scale,
                                    float eps,
                                    const long long* __restrict__ at,
                                    int idx_pool_fmt = 0,
                                    int64_t ring_mask = 0) {
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4Prep5in1Smem sm;
    const int r = int(blockIdx.y);
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    uint8_t* kc_r = kc0;
    uint16_t* ks_r = ks0;
    uint8_t* vc_r = vc0;
    uint16_t* vs_r = vs0;
    switch (r) {
        case 0: kc_r = kc0; ks_r = ks0; vc_r = vc0; vs_r = vs0; break;
        case 1: kc_r = kc1; ks_r = ks1; vc_r = vc1; vs_r = vs1; break;
        case 2: kc_r = kc2; ks_r = ks2; vc_r = vc2; vs_r = vs2; break;
        default: kc_r = kc3; ks_r = ks3; vc_r = vc3; vs_r = vs3; break;
    }
    auto pick_rr = [&](int idx) -> float* {
        switch (idx) {
            case 0: return rr0; case 1: return rr1; case 2: return rr2; default: return rr3;
        }
    };
    auto pick_pl = [&](int idx) -> float* {
        switch (idx) {
            case 0: return pl0; case 1: return pl1; case 2: return pl2; default: return pl3;
        }
    };
    float* ring = pick_rr(r);
    float* pool = pick_pl(r);
    const bool prev_same = (idx_kraw && ring && r > 0 && pick_rr(r - 1) == ring);
    const long long p0_idx = prev_same ? at[2 * (r - 1)] : p;
    const float* idx_cur = idx_kraw ? (idx_kraw + size_t(prev_same ? (r - 1) : r) * 128u) : nullptr;
    q4_prep_5in1_body<false, 0, N_HEAD, N_KV>(
        sm,
        qg + size_t(r) * kQgStride,
        kraw + size_t(r) * kKvStride,
        vraw + size_t(r) * kKvStride,
        q_norm, k_norm,
        q_out + size_t(r) * kQOutStride,
        kc_r, ks_r, vc_r, vs_r,
        idx_kraw ? (idx_kraw + size_t(r) * 128u) : nullptr,
        idx_cur,
        idx_k_norm, ring, pool, idx_block,
        n_rot, theta_scale, p, p0_idx, trn, eps, nullptr, nullptr, idx_pool_fmt, ring_mask);
}

// Wave K (Black Magic 2) maintenance kernels (all strictly 0 B/thread LMEM).
__global__ void __launch_bounds__(256, 4)
saw4_flush_hot_range_musa_kernel(const uint16_t* __restrict__ hot_k,
                                 const uint16_t* __restrict__ hot_v,
                                 uint8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
                                 uint8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
                                 int kv_heads, long long first) {
    const int blk = int(blockIdx.x);
    const bool is_v = (blk >= kv_heads);
    const int kvh = is_v ? (blk - kv_heads) : blk;
    const long long target_pos = first + static_cast<long long>(blockIdx.y);
    if (target_pos < 0) HERD_GPU_TRAP();
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    __shared__ int s_bad[2];
    __shared__ float s_wpk[2][4];
    __shared__ float s_wss[2][4];
    __shared__ float s_werr[2][kNumCandidates][4];
    __shared__ uint16_t cand_bits[2][kNumCandidates];
    __shared__ uint16_t s_scale_bits[2];
    __shared__ uint8_t s_q[2][kSawGroupDim];
    __shared__ float s_sv[2][kSawGroupDim];

    saw4_encode_hot_row_256(is_v ? hot_v : hot_k,
                            is_v ? v_codes : k_codes,
                            is_v ? v_scales : k_scales,
                            kv_heads, kvh, target_pos, tid, sub, lane,
                            s_bad, s_wpk, s_wss, s_werr, cand_bits, s_scale_bits, s_q, s_sv);
}

__global__ void __launch_bounds__(256, 4)
saw4_fill_hot_from_kv_musa_kernel(const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  uint16_t* __restrict__ hot_k,
                                  uint16_t* __restrict__ hot_v,
                                  int kv_heads,
                                  long long pos,
                                  int skip,
                                  const long long* __restrict__ at) {
    const int blk = int(blockIdx.x);
    const bool is_v = (blk >= kv_heads);
    const int kvh = is_v ? (blk - kv_heads) : blk;
    const int row = skip + int(blockIdx.y);
    const long long target_pos = (at ? at[0] : pos) + static_cast<long long>(row);
    if (target_pos < 0) HERD_GPU_TRAP();
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    __shared__ float sv[2][kSawGroupDim];
    __shared__ int s_bad[2];

    if (tid < 2) s_bad[tid] = 0;
    __syncthreads();
    const float* src = is_v ? v : k;
    const float raw = src[(size_t(row) * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)];
    if (!isfinite(raw)) s_bad[sub] = 1;
    float x = isfinite(raw) ? (raw * static_cast<float>(kSign1[lane])) : 0.0f;
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, x, h);
        x = (lane & h) ? (peer - x) : (x + peer);
    }
    sv[sub][lane] = x;
    __syncthreads();
    {
        const float peer = sv[sub][lane ^ 32];
        x = (lane & 32) ? (peer - x) : (x + peer);
    }
    __syncthreads();
    sv[sub][lane] = x;
    __syncthreads();
    {
        const float peer = sv[sub][lane ^ 64];
        x = (lane & 64) ? (peer - x) : (x + peer);
    }
    const float y = x * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
    if (!isfinite(y)) s_bad[sub] = 1;
    __syncthreads();

    uint16_t* hot_plane = is_v ? hot_v : hot_k;
    const size_t slot = size_t(target_pos & (kHotTailSlots - 1));
    const uint16_t hbits = (s_bad[sub] != 0)
        ? uint16_t(0x7c00u)
        : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
    hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
}

__global__ void __launch_bounds__(256, 4)
saw4_restore_hot_from_saw_musa_kernel(const uint8_t* __restrict__ k_codes,
                                      const uint16_t* __restrict__ k_scales,
                                      const uint8_t* __restrict__ v_codes,
                                      const uint16_t* __restrict__ v_scales,
                                      uint16_t* __restrict__ hot_k,
                                      uint16_t* __restrict__ hot_v,
                                      int kv_heads,
                                      long long first) {
    const int blk = int(blockIdx.x);
    const bool is_v = (blk >= kv_heads);
    const int kvh = is_v ? (blk - kv_heads) : blk;
    const long long row_p = first + static_cast<long long>(blockIdx.y);
    if (row_p < 0) HERD_GPU_TRAP();
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    const int group = kvh * 2 + sub;
    const int64_t group_slot = int64_t(row_p) * int64_t(kv_heads * 2) + group;
    const uint16_t* scales = is_v ? v_scales : k_scales;
    const uint8_t* codes = is_v ? v_codes : k_codes;
    const uint16_t sbits = scales[group_slot];

    uint16_t hbits;
    if ((sbits & 0x7c00u) == 0x7c00u) {
        hbits = uint16_t(0x7c00u);
    } else {
        const float scale = __half2float(__ushort_as_half(sbits));
        const uint8_t byte = codes[group_slot * kCodesBytesPerGroup + (lane >> 1)];
        const uint32_t nib = (static_cast<uint32_t>(byte) >> (4 * (lane & 1))) & 0xFu;
        const int q = static_cast<int>(nib << 28) >> 28;
        const float val = static_cast<float>(q) * scale;
        hbits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(val)));
    }
    uint16_t* hot_plane = is_v ? hot_v : hot_k;
    const size_t slot = size_t(row_p & (kHotTailSlots - 1));
    hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
}

inline bool q4_prep5in1_is_half_heads(int n_head, int n_kv, const char* caller) noexcept {
    if (n_head == 16 && n_kv == 2) return false;
    if (n_head == 8 && n_kv == 1) return true;
    std::fprintf(stderr, "SAW4: unsupported (n_head=%d, n_kv=%d) in %s (only (16,2) and (8,1) supported)\n",
                 n_head, n_kv, caller);
    std::abort();
}

}  // namespace

#include "saw4_musa_kernels_part1.cuh"
#include "saw4_musa_kernels_part2.cuh"
void q4_qsa_topk_seqs_musa(const Q4QsaTopkSeqs& seqs,
                           int top_blocks, int idx_block, void* stream) {
    if (seqs.n <= 0) return;
    if (seqs.n > Q4QsaTopkSeqs::kMax || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_topk_seqs_musa arguments\n");
        std::abort();
    }
    const auto st = reinterpret_cast<hipStream_t>(stream);
    QsaTopkFlatBatch batch{};
    auto flush_batch = [&]() {
        if (batch.n_rows <= 0) return;
        if (!q4_qsa_topk_radix_launch_musa(batch, dim3(unsigned(kQsaTopkParts), unsigned(batch.n_rows)), top_blocks, idx_block, st)) {
            for (int i = 0; i < batch.n_rows; ++i) {
                const auto& fr = batch.row[i];
                q4_qsa_topk_musa(fr.score, fr.score_stride, fr.sel_ids, fr.sel_cap, fr.sel_count,
                                 top_blocks, idx_block, fr.pos + fr.row_in_seq, 1,
                                 fr.at ? (fr.at + 2 * fr.row_in_seq) : nullptr, stream);
            }
        }
        batch.n_rows = 0;
    };
    for (int s = 0; s < seqs.n; ++s) {
        const auto& sr = seqs.row[s];
        for (int r = 0; r < sr.rows; ++r) {
            if (batch.n_rows == kQsaTopkMaxRows) flush_batch();
            batch.row[batch.n_rows++] = QsaTopkFlatRow{
                sr.score + size_t(r) * size_t(sr.score_stride),
                sr.sel_ids + size_t(r) * size_t(sr.sel_cap),
                sr.sel_count + r,
                sr.at,
                sr.pos,
                r,
                sr.score_stride,
                sr.sel_cap,
            };
        }
    }
    flush_batch();
    check_launch();
}

// Wave X138 (Campaign 3): Standalone O-24 0-shfl/0-ballot/0-atomic sparse QSA sibling-tree scorer.
// Every row t in [0, rows) scores strictly against root pooled blocks [0, nv_root), where
// nv_root = (p_root + 1) / idx_block, never reading unpooled/stale idx_pool[nv_root].
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_sibling_tree_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                                      float* __restrict__ score, int score_stride, int max_blocks,
                                      int idx_heads, int idx_dim, int idx_block, long long base_pos,
                                      const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B (<= 3,072 B 4-Cluster cliff)
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p_root = at ? at[0] : base_pos;
    const long long nv = (p_root >= 0) ? ((p_root + 1) / idx_block) : 0;
    const bool valid = in_bounds && (b < nv);

    const float* kb = valid ? (idx_pool + size_t(b) * size_t(idx_dim)) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
#if defined(__MUSA_ARCH__)
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : __musa_rsqrt_rn_f(float(idx_dim));
#else
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : rsqrtf(float(idx_dim));
#endif

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = valid
            ? *reinterpret_cast<const float4*>(kb + size_t(lane) * 4u)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        for (int h = 0; h < idx_heads; ++h) {
            float d = 0.0f;
            if (valid) {
                const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
                d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            s_red[warp][lane] = d;
            __syncthreads();
            if (lane == 0 && valid) {
                const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
                total += (r > 0.0f ? r : 0.0f);
            }
            if (h + 1 < idx_heads) __syncthreads();
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            float d = 0.0f;
            if (valid) {
                const float* qh = qt + size_t(h) * size_t(idx_dim);
                for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qh[i], d);
            }
            s_red[warp][lane] = d;
            __syncthreads();
            if (lane == 0 && valid) {
                const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
                total += (r > 0.0f ? r : 0.0f);
            }
            if (h + 1 < idx_heads) __syncthreads();
        }
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}

// Wave X138 (Campaign 3): Standalone O-24 0-atomic/0-shfl/0-ballot SWAR radix top-k for sibling-tree.
// Row qi == 0 selects top_blocks from [0, nv_root) + root tail [nv_root * idx_block .. p_root].
// Row qi >= 1 selects top_blocks from [0, nv_root) + root tail + ONLY self_slot = p_root + qi
// (strictly excluding sibling physical slots p_root + 1 .. p_root + qi - 1 and > p_root + qi).
__global__ void __launch_bounds__(256, 4)
q4_qsa_topk_sibling_tree_musa_kernel(const float* __restrict__ score, int score_stride,
                                     int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                                     int top_blocks, int idx_block, long long base_pos,
                                     const long long* __restrict__ at) {
    __shared__ union {
        struct {
            alignas(16) uint32_t lo[256];
            alignas(16) uint32_t hi[256];
        } h;
        struct {
            alignas(16) int a[256];
            alignas(16) int b[256];
        } scan;
        int32_t sel_b[512];
    } sm;
    __shared__ union {
        alignas(16) uint32_t blk[32];
        struct {
            int wsum_a[8];
            int wsum_b[8];
        } ps;
    } aux;
    __shared__ int s_hist[16];
    __shared__ int s_digit;
    __shared__ int s_above;
    __shared__ int s_done;

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long p_root = at ? at[0] : base_pos;
    const int n_kv_root = (p_root >= 0) ? int(p_root + 1) : 0;
    const int nv = n_kv_root / idx_block;
    const int n_tail = n_kv_root - nv * idx_block;
    const bool has_self = (qi > 0);
    const int32_t self_slot = int32_t(p_root + static_cast<long long>(qi));
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        for (int idx = tid; idx < n_tail; idx += 256) {
            if (idx < sel_cap) out[idx] = nv * idx_block + idx;
        }
        if (has_self && tid == 0 && n_tail < sel_cap) {
            out[n_tail] = self_slot;
        }
        if (tid == 0) {
            const int cnt = n_tail + (has_self ? 1 : 0);
            sel_count[qi] = (cnt < sel_cap) ? cnt : sel_cap;
        }
        return;
    }
    if (nv <= top_blocks) {
        for (int j = tid; j < n_kv_root; j += 256) {
            if (j < sel_cap) out[j] = j;
        }
        if (has_self && tid == 0 && n_kv_root < sel_cap) {
            out[n_kv_root] = self_slot;
        }
        if (tid == 0) {
            const int cnt = n_kv_root + (has_self ? 1 : 0);
            sel_count[qi] = (cnt < sel_cap) ? cnt : sel_cap;
        }
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    const int cnt_local = (b1 > b0) ? (b1 - b0) : 0;

    const bool cached = (per <= 4);
    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
    if (cached) {
        if (cnt_local > 0) k0 = q4_qsa_order_key_musa(sc[b0 + 0]);
        if (cnt_local > 1) k1 = q4_qsa_order_key_musa(sc[b0 + 1]);
        if (cnt_local > 2) k2 = q4_qsa_order_key_musa(sc[b0 + 2]);
        if (cnt_local > 3) k3 = q4_qsa_order_key_musa(sc[b0 + 3]);
    }
    auto get_key = [&](int j) -> uint32_t {
        if (cached) {
            if (j == 0) return k0;
            if (j == 1) return k1;
            if (j == 2) return k2;
            return k3;
        }
        return q4_qsa_order_key_musa(sc[b0 + j]);
    };

    uint32_t prefix = 0u;
    int above = 0;
#pragma unroll 1
    for (int shift = 28; shift >= 0; shift -= 4) {
        const uint32_t hi_mask = (shift == 28) ? 0u : (0xffffffffu << (shift + 4));
        const uint32_t pref_hi = prefix & hi_mask;
#pragma unroll 1
        for (int j0 = 0; j0 < per; j0 += 7) {
            uint32_t h_lo = 0u;
            uint32_t h_hi = 0u;
            const int j_end = (j0 + 7 < per) ? (j0 + 7) : per;
#pragma unroll 1
            for (int j = j0; j < j_end; ++j) {
                if (j < cnt_local) {
                    const uint32_t k = get_key(j);
                    if ((k & hi_mask) == pref_hi) {
                        const uint32_t d = (k >> shift) & 15u;
                        if (d < 8u) h_lo += 1u << (d << 2);
                        else        h_hi += 1u << ((d - 8u) << 2);
                    }
                }
            }
            sm.h.lo[tid] = h_lo;
            sm.h.hi[tid] = h_hi;
            __syncthreads();

            if (tid < 32) {
                const int blk = tid >> 2;
                const int grp = tid & 3;
                const uint32_t* src = (grp < 2) ? (sm.h.lo + (blk << 5)) : (sm.h.hi + (blk << 5));
                uint32_t acc = 0u;
                if ((grp & 1) == 0) {
#pragma unroll
                    for (int u = 0; u < 32; u += 4) {
                        const uint32_t w0 = src[u + 0];
                        const uint32_t w1 = src[u + 1];
                        const uint32_t w2 = src[u + 2];
                        const uint32_t w3 = src[u + 3];
                        acc += (w0 & 0x0F0F0F0Fu) + (w1 & 0x0F0F0F0Fu)
                             + (w2 & 0x0F0F0F0Fu) + (w3 & 0x0F0F0F0Fu);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 32; u += 4) {
                        const uint32_t w0 = src[u + 0];
                        const uint32_t w1 = src[u + 1];
                        const uint32_t w2 = src[u + 2];
                        const uint32_t w3 = src[u + 3];
                        acc += ((w0 >> 4) & 0x0F0F0F0Fu) + ((w1 >> 4) & 0x0F0F0F0Fu)
                             + ((w2 >> 4) & 0x0F0F0F0Fu) + ((w3 >> 4) & 0x0F0F0F0Fu);
                    }
                }
                aux.blk[tid] = acc;
            }
            __syncthreads();

            if (tid == 0) {
                const bool first_chunk = (j0 == 0);
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t e16 = 0u;
                    uint32_t o16 = 0u;
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const uint32_t v = aux.blk[(b << 2) + grp];
                        e16 += v & 0x00FF00FFu;
                        o16 += (v >> 8) & 0x00FF00FFu;
                    }
                    const int base_bin = ((grp >> 1) << 3) | (grp & 1);
                    const int c0 = int(e16 & 0xFFFFu);
                    const int c2 = int(o16 & 0xFFFFu);
                    const int c4 = int(e16 >> 16);
                    const int c6 = int(o16 >> 16);
                    if (first_chunk) {
                        s_hist[base_bin + 0] = c0;
                        s_hist[base_bin + 2] = c2;
                        s_hist[base_bin + 4] = c4;
                        s_hist[base_bin + 6] = c6;
                    } else {
                        s_hist[base_bin + 0] += c0;
                        s_hist[base_bin + 2] += c2;
                        s_hist[base_bin + 4] += c4;
                        s_hist[base_bin + 6] += c6;
                    }
                }
                if (j_end >= per) {
                    int cum = above;
                    int d = 15;
                    for (; d > 0; --d) {
                        if (cum + s_hist[d] >= top_blocks) break;
                        cum += s_hist[d];
                    }
                    s_digit = d;
                    const uint32_t next_prefix = prefix | (uint32_t(d) << shift);
                    if (shift > 0 && (cum + s_hist[d] == top_blocks) && next_prefix > 0u) {
                        s_done = 1;
                        s_above = top_blocks;
                    } else {
                        s_done = 0;
                        s_above = cum;
                    }
                }
            }
            __syncthreads();
        }
        if (s_done != 0) {
            prefix = (prefix | (uint32_t(s_digit) << shift)) - 1u;
            above = top_blocks;
            break;
        }
        prefix |= uint32_t(s_digit) << shift;
        above = s_above;
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0;
    int eq = 0;
#pragma unroll 1
    for (int j = 0; j < cnt_local; ++j) {
        const uint32_t k = get_key(j);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }

    sm.scan.a[tid] = gt;
    sm.scan.b[tid] = eq;
    __syncthreads();
    if (lane == 0) {
        int ag = 0;
        int ae = 0;
        const int base_i = wave * 32;
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            const int g = sm.scan.a[base_i + i];
            const int e = sm.scan.b[base_i + i];
            sm.scan.a[base_i + i] = ag;
            sm.scan.b[base_i + i] = ae;
            ag += g;
            ae += e;
        }
        aux.ps.wsum_a[wave] = ag;
        aux.ps.wsum_b[wave] = ae;
    }
    __syncthreads();
    if (tid == 0) {
        int ag = 0;
        int ae = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int g = aux.ps.wsum_a[w];
            const int e = aux.ps.wsum_b[w];
            aux.ps.wsum_a[w] = ag;
            aux.ps.wsum_b[w] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();

    const int excl_gt = sm.scan.a[tid] + aux.ps.wsum_a[wave];
    const int excl_eq = sm.scan.b[tid] + aux.ps.wsum_b[wave];
    int eq_left = eq_budget - excl_eq;
    if (eq_left < 0) eq_left = 0;
    if (eq_left > eq) eq_left = eq;
    const int prev_eq_used = (excl_eq < eq_budget) ? excl_eq : eq_budget;
    int blk_pos = excl_gt + prev_eq_used;
    const int base_sel = top_blocks * idx_block;

    if (top_blocks <= 512) {
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < cnt_local; ++j) {
            const uint32_t k = get_key(j);
            const int b = b0 + j;
            if (k > thr) {
                sm.sel_b[blk_pos++] = b;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                sm.sel_b[blk_pos++] = b;
            }
        }
        __syncthreads();
        const int write_sel = (base_sel < sel_cap) ? base_sel : sel_cap;
        if (idx_block == 4) {
            for (int idx = tid; idx < write_sel; idx += 256) {
                out[idx] = (sm.sel_b[idx >> 2] << 2) + (idx & 3);
            }
        } else {
            for (int idx = tid; idx < write_sel; idx += 256) {
                const int sbi = idx / idx_block;
                out[idx] = sm.sel_b[sbi] * idx_block + (idx - sbi * idx_block);
            }
        }
    } else {
        int wpos = blk_pos * idx_block;
#pragma unroll 1
        for (int j = 0; j < cnt_local; ++j) {
            const uint32_t k = get_key(j);
            const int b = b0 + j;
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < sel_cap) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < sel_cap) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            }
        }
    }
    for (int idx = tid; idx < n_tail; idx += 256) {
        if (base_sel + idx < sel_cap) {
            out[base_sel + idx] = nv * idx_block + idx;
        }
    }
    if (has_self && tid == 0 && (base_sel + n_tail) < sel_cap) {
        out[base_sel + n_tail] = self_slot;
    }
    if (tid == 0) {
        const int cnt = base_sel + n_tail + (has_self ? 1 : 0);
        sel_count[qi] = (cnt < sel_cap) ? cnt : sel_cap;
    }
}

void q4_qsa_score_sibling_tree_musa(const float* idx_q, const float* idx_pool,
                                    float* score, int score_stride, int max_blocks,
                                    int idx_heads, int idx_dim, int idx_block,
                                    int64_t base_pos, int rows, const long long* at, void* stream,
                                    int idx_pool_fmt) {
    if ((rows != 3 && rows != 4) || max_blocks <= 0 || !idx_q || !idx_pool || !score ||
        score_stride < max_blocks || idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0 ||
        (!at && base_pos < 0)) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_score_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    const unsigned gx = unsigned((max_blocks + 7) / 8);
    if (idx_pool_fmt != 0 && idx_dim == 128) {
        const auto* pool_u8 = reinterpret_cast<const uint8_t*>(idx_pool);
        if (idx_pool_fmt == 1) {
            hipLaunchKernelGGL((q4_qsa_score_sibling_tree_quant_musa_kernel<1>),
                               dim3(gx, unsigned(rows)), dim3(256), 0,
                               reinterpret_cast<hipStream_t>(stream),
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_heads, idx_dim, idx_block, static_cast<long long>(base_pos), at);
        } else {
            hipLaunchKernelGGL((q4_qsa_score_sibling_tree_quant_musa_kernel<2>),
                               dim3(gx, unsigned(rows)), dim3(256), 0,
                               reinterpret_cast<hipStream_t>(stream),
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_heads, idx_dim, idx_block, static_cast<long long>(base_pos), at);
        }
        check_launch();
        return;
    }
    hipLaunchKernelGGL(q4_qsa_score_sibling_tree_musa_kernel,
                       dim3(gx, unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       idx_q, idx_pool, score, score_stride, max_blocks,
                       idx_heads, idx_dim, idx_block, static_cast<long long>(base_pos), at);
    check_launch();
}

void q4_qsa_topk_sibling_tree_musa(const float* score, int score_stride,
                                   int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                                   int top_blocks, int idx_block,
                                   int64_t base_pos, int rows, const long long* at, void* stream) {
    if ((rows != 3 && rows != 4) || !score || !sel_ids || !sel_count ||
        score_stride <= 0 || sel_cap <= 0 || idx_block <= 0 || (!at && base_pos < 0)) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_topk_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    hipLaunchKernelGGL(q4_qsa_topk_sibling_tree_musa_kernel,
                       dim3(unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       score, score_stride, sel_ids, sel_cap, sel_count,
                       top_blocks, idx_block, static_cast<long long>(base_pos), at);
    check_launch();
}
#endif
