// ============================================================================
// Unseal kernels (R5)
// ============================================================================

// Scatters retained EB rows back into the remapped original planes.
// Each block handles one retained row j: reads d_eb_* compact buffers and writes into
// kh = eb_head slot of physical row d_eb_rows[j].
__global__ void hachi_unseal_scatter_kernel(uint8_t* __restrict__ kc, uint16_t* __restrict__ ks,
                                            uint8_t* __restrict__ vb, uint16_t* __restrict__ vs,
                                            const int32_t* __restrict__ eb_rows,
                                            const uint8_t* __restrict__ eb_kc,
                                            const uint16_t* __restrict__ eb_ks,
                                            const uint8_t* __restrict__ eb_vb,
                                            const uint16_t* __restrict__ eb_vs,
                                            int eb_kept, int eb_head, int kv_heads,
                                            int k_stride, int k_scale_stride,
                                            int v_stride, int v_scale_stride, int64_t map_begin, int64_t map_end) {
    const int j = blockIdx.x;
    if (j >= eb_kept) return;
    const int tid = threadIdx.x;
    const int64_t phys = int64_t(eb_rows[j]);
    if (phys < map_begin || phys >= map_end) return;
    const int64_t slot = phys * int64_t(kv_heads) + int64_t(eb_head);
    if (tid < k_stride) {
        kc[slot * int64_t(k_stride) + tid] = eb_kc[int64_t(j) * int64_t(k_stride) + tid];
    }
    if (k_scale_stride > 0 && tid < k_scale_stride) {
        ks[slot * int64_t(k_scale_stride) + tid] =
            eb_ks[int64_t(j) * int64_t(k_scale_stride) + tid];
    }
    if (tid < v_stride) {
        vb[slot * int64_t(v_stride) + tid] = eb_vb[int64_t(j) * int64_t(v_stride) + tid];
    }
    if (v_scale_stride > 0 && tid < v_scale_stride) {
        vs[slot * int64_t(v_scale_stride) + tid] =
            eb_vs[int64_t(j) * int64_t(v_scale_stride) + tid];
    }
}

// Reconstructs ONE mid row's SCB K and V into the target codec's planes:
//   K: rec[d] = mu_k[d] + sum_c B_K[d][c] * A_K[row][c]; V: rec[d] = mu_v[d] + sum_c
//      B_V[d][c] * A_V[row][c]. A are the whitened INT8 factors (dequantized with FP16
//      row scales); B = V * col_scale already stored in d_vk / d_vv.
//   Rejoin the post-RoPE prefix and NoPE suffix in the target codec frame.
//   Encodes rec into (kc, ks) for K and (vb, vs) for V with exact per-codec handlers:
//     SAW4: per 128-dim half, 4-candidate MSE clip (3x peak + 1x rms), nibble 0 in
//           [0,7], never 0x8, FP16 scale; V in the same rotated frame.
//     Turbo4 K: per 128-dim block, unit-normalize, nearest-centroid packing
//           (LOW nibble first), FP16 norm = least-squares alpha (matches turbo4.hip).
//     Turbo3 V + Q8_0 K: Turbo3: per 128-dim block 3-bit packing (qs[32] + qh[16]);
//           Q8_0: per 32-dim group, scale = amax/127, int8 code = rint(val/scale) clamp
//           [-127,127] (matches turbo3.hip encode_key), FP16 scale.
// Positional ABI: one block (256 threads) per physical row; kh is the SCB head only.
__global__ void hachi_unseal_mid_kernel(
    uint8_t* __restrict__ kc, uint16_t* __restrict__ ks,
    uint8_t* __restrict__ vb, uint16_t* __restrict__ vs,
    const float* __restrict__ d_vk, const float* __restrict__ d_vv,
    const int8_t* __restrict__ d_ak_q, const uint16_t* __restrict__ d_ak_scale,
    const int8_t* __restrict__ d_av_q, const uint16_t* __restrict__ d_av_scale,
    const float* __restrict__ d_mu_k, const float* __restrict__ d_mu_v,
    int rank_k, int rank_v, int scb_head, int sink, int mid_offset,
    int kv_heads, int codec_id, int rope_n_rot,
    const uint8_t* rope_codes, const uint16_t* rope_scales) {
    const int m = mid_offset + int(blockIdx.x);
    const int tid = threadIdx.x;  // 0..255 over one K head OR one V head (both live)
    const int64_t phys = int64_t(sink) + m;
    const int64_t slot = phys * int64_t(kv_heads) + int64_t(scb_head);

    __shared__ float rec_k[kHeadDim];
    __shared__ float rec_v[kHeadDim];
    // Reconstruct K and V in parallel: thread tid computes rec_k[tid], rec_v[tid].
    float ak = 0.0f, av = 0.0f;
    if (rank_k > 0 && d_ak_q != nullptr && tid < rank_k) {
        ak = float(d_ak_q[factor_code_offset(m, rank_k, tid)]) *
             __half2float(__ushort_as_half(d_ak_scale[m]));
    }
    if (rank_v > 0 && d_av_q != nullptr && tid < rank_v) {
        av = float(d_av_q[factor_code_offset(m, rank_v, tid)]) *
             __half2float(__ushort_as_half(d_av_scale[m]));
    }
    __shared__ float arow_k[kMaxRank];
    __shared__ float arow_v[kMaxRank];
    if (tid < rank_k) arow_k[tid] = ak;
    if (tid < rank_v) arow_v[tid] = av;
    __syncthreads();
    {
        float sk = 0.0f;
        if (tid >= rope_n_rot) {
            const int d = tid - rope_n_rot;
            sk = d_mu_k[d];
            for (int c = 0; c < rank_k; ++c) sk += arow_k[c] * d_vk[d * rank_k + c];
        }
        rec_k[tid] = tid < rope_n_rot ? hc_unpack_rope(rope_codes, rope_scales, m, rope_n_rot, tid) : sk;
        float sv = (d_mu_v != nullptr) ? d_mu_v[tid] : 0.0f;
        if (d_vv != nullptr) {
            for (int c = 0; c < rank_v; ++c) sv += arow_v[c] * d_vv[tid * rank_v + c];
        }
        rec_v[tid] = sv;
    }
    __syncthreads();
    const bool saw = codec_id == int(herd::turbo3::KvCodec::kSaw4K4V);
    const int cache_dims = saw ? rope_n_rot & ~127 : 0;
    __shared__ float kwork[kHeadDim];
    const float k = rec_k[tid];
    kwork[tid] = k;
    __syncthreads();
    if (rope_n_rot && cache_dims != kHeadDim && hc_wht_k(codec_id)) {
        hc_wht_double128(kwork, tid, false);
        if (tid < cache_dims) kwork[tid] = k;
    }
    __syncthreads();
    if (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V)) {
        // Two 128-dim halves; each thread handles ONE half (threads 0..127 half 0,
        // threads 128..255 half 1) in the same way saw4.hip encode_half does,
        // replicated here with the 4-candidate MSE clip selection.
        // Block-wide zero-block path: all rec zero -> encode zeros uniformly.
        const int half = tid >> 7;
        const int lane = tid & 127;
        __shared__ float half_y[2][128];
        __shared__ float half_peak[2];
        __shared__ float half_rms[2];
        __shared__ uint16_t half_best_bits[2];
        // Block norm and rms are per-half here: recompute via shared storage.
        // We compute peak and rms via shared-memory tree over the half's 128 lanes.
        half_y[half][lane] = kwork[half * 128 + lane];
        __syncthreads();
        if (lane == 0) {
            float p = 0.0f;
            for (int i = 0; i < 128; ++i) p = fmaxf(p, fabsf(half_y[half][i]));
            half_peak[half] = p;
            double s = 0.0;
            for (int i = 0; i < 128; ++i) s += double(half_y[half][i]) * double(half_y[half][i]);
            half_rms[half] = sqrt(double(s) / 128.0);
            // Candidate MSE scan (serial over 4 candidates x 128 lanes is fine here,
            // this is a cold unseal path not the hot attention loop).
            const double cand_step[4] = { double(half_peak[half]) / 7.0,
                                         double(half_peak[half]) * 0.85 / 7.0,
                                         double(half_peak[half]) * 0.72 / 7.0,
                                         0.3356 * double(half_rms[half]) };
            double best_err = 1e300;
            uint16_t best_bits = 0x3c00u;
            for (int c = 0; c < 4; ++c) {
                // FP16 round-to-nearest via __float2half_rn for the candidate step.
                // quantize inline for MSE: mag = min(|y|/step, 7), round.
                double err = 0.0;
                for (int i = 0; i < 128; ++i) {
                    const float sc = __half2float(__float2half_rn(float(cand_step[c])));
                    const double y = double(half_y[half][i]);
                    if (!(sc > 0.0f) || !isfinite(sc)) continue;
                    float mag = fabsf(float(y)) / float(sc);
                    if (mag > 7.0f) mag = 7.0f;
                    int q = int(rintf(mag));
                    if (q > 7) q = 7;
                    if (float(y) < 0.0f) q = -q;
                    const double d = y - double(q) * double(sc);
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_bits = __half_as_ushort(__float2half_rn(float(cand_step[c])));
                    if (!(cand_step[c] > 0.0)) best_bits = 0x0001u;
                }
            }
            half_best_bits[half] = best_bits;
        }
        __syncthreads();
        const uint16_t scale_bits = (half_best_bits[half] == 0) ? 0x3c00u : half_best_bits[half];
        const float sc = __half2float(__ushort_as_half(scale_bits));
        int q = 0;
        if (sc > 0.0f) {
            float mag = fabsf(half_y[half][lane]) / sc;
            if (mag > 7.0f) mag = 7.0f;
            q = int(rintf(mag));
            if (q > 7) q = 7;
            if (half_y[half][lane] < 0.0f) q = -q;
        }
        const uint8_t nib = uint8_t(unsigned(q) & 0xFu);
        const int64_t code_slot = slot * 128 + half * 64;
        // Pack nibbles via shared storage (nibble 0 = value 0; never 0x8).
        __shared__ uint8_t s_q[2][128];
        s_q[half][lane] = nib;
        __syncthreads();
        if (lane < 64) {
            kc[code_slot + lane] = half * 128 < cache_dims
                ? rope_codes[size_t(m) * rope_code_bytes(rope_n_rot) + half * 64 + lane]
                : uint8_t(s_q[half][2 * lane] | (s_q[half][2 * lane + 1] << 4));
        }
        if (lane == 0) {
            ks[slot * 2 + half] = half * 128 < cache_dims
                ? rope_scales[size_t(m) * hc_rope_groups(rope_n_rot) + half] : scale_bits;
        }
    } else if (codec_id == int(herd::turbo3::KvCodec::kTurbo4K3V)) {
        // rec_k lives pre-WHT here was already WHT'd into kwork. Turbo4 stores the
        // WHT-rotated unit-normalized vector with Lloyd-Max codebook. Per 128-dim block:
        //   norm = ||kwork||_2 (lane 0 serial), inv = 1/norm, y = kwork * inv,
        //   idx = nearest centroid index, alpha = <y,c>/||c||^2 * norm stored as FP16.
        // Do this per half in shared memory (serial inside one thread is OK: unseal
        // cold path). Threads 0..127 handle half 0, threads 128..255 handle half 1.
        const int half = tid >> 7;
        __shared__ float blk[2][128];
        __shared__ float blk_norm[2];
        __shared__ uint8_t blk_idx[2][128];
        for (int i = 0; i < 1; ++i) {
            blk[half][tid & 127] = kwork[half * 128 + (tid & 127)];
            __syncthreads();
            if ((tid & 127) == 0) {
                float sum = 0.0f;
                for (int i = 0; i < 128; ++i) sum += blk[half][i] * blk[half][i];
                blk_norm[half] = sqrtf(sum);
            }
            __syncthreads();
        }
        __syncthreads();
        {
            const float norm = blk_norm[half];
            const float inv = (norm > 1e-10f) ? (1.0f / norm) : 0.0f;
            const float y = blk[half][tid & 127] * inv;
            int lo = 0, hi = 15;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                const float mp[15] = {-0.206362001f, -0.156599214f, -0.120696007f,
                                      -0.091359366f, -0.065776109f, -0.042454542f,
                                      -0.020702715f, 0.000153972f, 0.021010595f,
                                      0.042689485f, 0.065927390f, 0.091516341f,
                                      0.120782738f, 0.156599214f, 0.206362001f};
                if (y < mp[mid]) hi = mid; else lo = mid + 1;
            }
            blk_idx[half][tid & 127] = uint8_t(lo);
            __syncthreads();
            if ((tid & 127) == 0) {
                float sum = 0.0f, dot = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    // centroids mirror turbo4.hip.
                    const float centroids[16] = {
                        -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
                        -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
                         0.010470113f, 0.031551077f, 0.053827894f, 0.078026885f,
                         0.105005797f, 0.136559678f, 0.176638749f, 0.236085253f};
                    const float c = centroids[blk_idx[half][i]];
                    sum += c * c;
                    // y needs recompute: blk holds pre-normalized, blk_idx already set.
                    // Re-derive y from blk[half][i] * inv.
                    const float inv2 = (blk_norm[half] > 1e-10f) ? (1.0f / blk_norm[half]) : 0.0f;
                    const float yy = blk[half][i] * inv2;
                    dot += yy * c;
                }
                float alpha = norm;
                if (dot > 0.0f && sum > 1e-20f) alpha = norm * dot / sum;
                else if (sum > 1e-10f) alpha = norm / sqrtf(sum);
                // __float2half fallback handled by caller thread via union.
                uint8_t* b = kc + (slot * 2 + half) * 66;
                const uint16_t norm_bits = __half_as_ushort(__float2half_rn(alpha));
                b[0] = uint8_t(norm_bits & 0xffu);
                b[1] = uint8_t(norm_bits >> 8);
            }
        }
        __syncthreads();
        if ((tid & 127) < 64) {
            const int lane = tid & 127;
            const int i = 2 * lane;
            uint8_t* b = kc + (slot * 2 + half) * 66;
            b[2 + lane] = uint8_t(blk_idx[half][i] | (blk_idx[half][i + 1] << 4));
        }
    } else {
        // Q8_0 K (Turbo3V): per 32-dim group, FP16 amax/127 scale, int8 codes.
        // One thread per 32-dim group via tid/32; but we have 256 threads - 8 groups.
        const int grp = tid >> 5;               // 0..7
        const int i32 = tid & 31;               // 0..31
        __shared__ float grp_blk[256];
        // handled below using shared gather.
        grp_blk[tid] = kwork[tid];
        __syncthreads();
        __shared__ float grp_scale;
        constexpr int kGroups = 8;
        for (int g = 0; g < kGroups; ++g) {
            if (grp == g && i32 == 0) {
                float a = 0.0f;
                for (int i = 0; i < 32; ++i) a = fmaxf(a, fabsf(grp_blk[g * 32 + i]));
                const float sc = a / 127.0f;
                grp_scale = sc;
            }
            __syncthreads();
            if (grp == g) {
                const float sc = grp_scale;
                int8_t code = 0;
                if (sc > 0.0f) {
                    float v = rintf(grp_blk[g * 32 + i32] / sc);
                    if (v > 127.0f) v = 127.0f;
                    if (v < -127.0f) v = -127.0f;
                    code = int8_t(v);
                }
                kc[slot * 256 + g * 32 + i32] = uint8_t(code);
                if (i32 == 0 && ks) {
                    if (sc > 0.0f) ks[slot * 8 + g] = __half_as_ushort(__float2half_rn(sc));
                    else ks[slot * 8 + g] = 0x0001u;
                }
            }
            __syncthreads();
        }
    }

    // V factors already reconstruct the codec's storage domain.
    __shared__ float vwork[kHeadDim];
    vwork[tid] = rec_v[tid];
    __syncthreads();
    if (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V)) {
        const int half = tid >> 7;
        const int lane = tid & 127;
        __shared__ float half_y[2][128];
        __shared__ float half_peak[2];
        __shared__ float half_rms[2];
        __shared__ uint16_t half_best_bits[2];
        half_y[half][lane] = vwork[half * 128 + lane];
        __syncthreads();
        if (lane == 0) {
            float p = 0.0f;
            for (int i = 0; i < 128; ++i) p = fmaxf(p, fabsf(half_y[half][i]));
            half_peak[half] = p;
            double s = 0.0;
            for (int i = 0; i < 128; ++i) s += double(half_y[half][i]) * double(half_y[half][i]);
            half_rms[half] = sqrt(double(s) / 128.0);
            const double cand_step[4] = { double(half_peak[half]) / 7.0,
                                         double(half_peak[half]) * 0.85 / 7.0,
                                         double(half_peak[half]) * 0.72 / 7.0,
                                         0.3356 * double(half_rms[half]) };
            double best_err = 1e300;
            uint16_t best_bits = 0x3c00u;
            for (int c = 0; c < 4; ++c) {
                double err = 0.0;
                for (int i = 0; i < 128; ++i) {
                    const float sc = __half2float(__float2half_rn(float(cand_step[c])));
                    const double y = double(half_y[half][i]);
                    if (!(sc > 0.0f) || !isfinite(sc)) continue;
                    float mag = fabsf(float(y)) / float(sc);
                    if (mag > 7.0f) mag = 7.0f;
                    int q = int(rintf(mag));
                    if (q > 7) q = 7;
                    if (float(y) < 0.0f) q = -q;
                    const double d = y - double(q) * double(sc);
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_bits = __half_as_ushort(__float2half_rn(float(cand_step[c])));
                    if (!(cand_step[c] > 0.0)) best_bits = 0x0001u;
                }
            }
            half_best_bits[half] = best_bits;
        }
        __syncthreads();
        const uint16_t scale_bits = (half_best_bits[half] == 0) ? 0x3c00u : half_best_bits[half];
        const float sc = __half2float(__ushort_as_half(scale_bits));
        int q = 0;
        if (sc > 0.0f) {
            float mag = fabsf(half_y[half][lane]) / sc;
            if (mag > 7.0f) mag = 7.0f;
            q = int(rintf(mag));
            if (q > 7) q = 7;
            if (half_y[half][lane] < 0.0f) q = -q;
        }
        __shared__ uint8_t s_q[2][128];
        s_q[half][lane] = uint8_t(unsigned(q) & 0xFu);
        __syncthreads();
        if (lane < 64 && vb) {
            vb[slot * 128 + half * 64 + lane] =
                uint8_t(s_q[half][2 * lane] | (s_q[half][2 * lane + 1] << 4));
        }
        if (lane == 0 && vs) {
            vs[slot * 2 + half] = scale_bits;
        }
    } else {
        // Turbo3 V: 3-bit Lloyd-Max per 128-dim block. Same pack as turbo3.hip
        // encode_block: qs[32], qh[16]; norm from least-squares alpha.
        const int half = tid >> 7;
        __shared__ float blk[2][128];
        __shared__ float blk_norm[2];
        __shared__ uint8_t blk_idx[2][128];
        blk[half][tid & 127] = vwork[half * 128 + (tid & 127)];
        __syncthreads();
        if ((tid & 127) == 0) {
            float sum = 0.0f;
            for (int i = 0; i < 128; ++i) sum += blk[half][i] * blk[half][i];
            blk_norm[half] = sqrtf(sum);
        }
        __syncthreads();
        {
            const float c3[8] = {-0.190207f, -0.118786f, -0.066822f, -0.021663f,
                                 0.021663f, 0.066822f, 0.118786f, 0.190207f};
            const float mp3[7] = {-0.154496f, -0.092804f, -0.044243f, 0.0f,
                                  0.044243f, 0.092804f, 0.154496f};
            const float norm = blk_norm[half];
            const float inv = (norm > 1e-10f) ? (1.0f / norm) : 0.0f;
            const float y = blk[half][tid & 127] * inv;
            int lo = 0, hi = 7;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (y < mp3[mid]) hi = mid; else lo = mid + 1;
            }
            blk_idx[half][tid & 127] = uint8_t(lo);
            __syncthreads();
            if ((tid & 127) == 0) {
                float sum = 0.0f, dot = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    const float c = c3[blk_idx[half][i]];
                    sum += c * c;
                    const float inv2 = (blk_norm[half] > 1e-10f) ? (1.0f / blk_norm[half]) : 0.0f;
                    dot += blk[half][i] * inv2 * c;
                }
                float alpha = norm;
                if (dot > 0.0f && sum > 1e-20f) alpha = norm * dot / sum;
                else if (sum > 1e-10f) alpha = norm / sqrtf(sum);
                uint8_t* b = vb + (slot * 2 + half) * 50;
                const uint16_t nb = __half_as_ushort(__float2half_rn(alpha));
                b[0] = uint8_t(nb & 0xffu);
                b[1] = uint8_t(nb >> 8);
            }
        }
        __syncthreads();
        if ((tid & 127) < 32 && vb) {
            const int lane = tid & 127;
            const int i = 4 * lane;
            uint8_t* b = vb + (slot * 2 + half) * 50;
            b[2 + lane] = uint8_t((blk_idx[half][i] & 3) | ((blk_idx[half][i + 1] & 3) << 2) |
                                  ((blk_idx[half][i + 2] & 3) << 4) | ((blk_idx[half][i + 3] & 3) << 6));
        }
        if ((tid & 127) < 16 && vb) {
            const int lane = tid & 127;
            const int i = 8 * lane;
            uint8_t high = 0;
            for (int j = 0; j < 8; ++j) high |= uint8_t((blk_idx[half][i + j] >> 2) << j);
            uint8_t* b = vb + (slot * 2 + half) * 50;
            b[2 + 32 + lane] = high;
        }
    }
}

