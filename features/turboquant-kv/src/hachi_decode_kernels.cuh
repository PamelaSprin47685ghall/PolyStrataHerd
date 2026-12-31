// ============================================================================
// Decode kernel: SCB low-rank subspace + EB sparse retention + exact sink/tail
// ============================================================================


__device__ __forceinline__ void hc_finish_decode(float ud, float l, float* out, int d) {
    // The numerator stays in the codec's rotated V basis until all rows merge.
    __shared__ float sq[kHeadDim];
    const float x = hc_wht_butterflies(hc_signed(ud, hc_sign2, d & 127), sq, d);
    const float inv = !isfinite(l) ? NAN : (l > 1e-30f ? kTurboUnit / l : 0.0f);
    out[d] = hc_signed(x * inv, hc_sign1, d & 127);
}

// Half-open ranges tile each row source independently. In particular, sparse
// retained EB rows are split by index, not by their potentially clustered positions.
__device__ __forceinline__ int64_t hc_split_offset(int64_t rows, int part, int splits) {
    return rows * part / splits;
}

__device__ __forceinline__ int hc_eb_visible(const int32_t* rows, int kept, int64_t vis) {
    if (rows[kept - 1] < vis) return kept;
    int lo = 0, hi = kept;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (rows[mid] < vis) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <bool Split>
__global__ void hachi_decode_kernel(
    const float* __restrict__ query,
    const int8_t* __restrict__ k_codes,
    const uint16_t* __restrict__ k_scales,
    const unsigned char* __restrict__ v_blocks,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ output,
    int heads, int kv_heads, int64_t pos, int tokens, bool whole, float scale,
    const long long* __restrict__ at, int room, int codec_id,
    int sink, int mid_len, const int* seal_cutoff,
    int scb_rank_k, int scb_rank_v, int scb_head, int eb_head,
    int eb_kept,
    const float* __restrict__ d_vk, const float* __restrict__ d_vv,
    const int8_t* __restrict__ d_ak_q, const uint16_t* __restrict__ d_ak_scale,
    const int8_t* __restrict__ d_av_q, const uint16_t* __restrict__ d_av_scale,
    const float* __restrict__ d_mu_k, const float* __restrict__ d_mu_v,
    int n_rot, const uint8_t* rope_codes, const uint16_t* rope_scales,
    const int32_t* __restrict__ d_eb_rows,
    const uint8_t* __restrict__ d_eb_k_codes, const uint16_t* __restrict__ d_eb_k_scales,
    const uint8_t* __restrict__ d_eb_v_blocks, const uint16_t* __restrict__ d_eb_v_scales,
    const uint8_t* __restrict__ d_exact_k_codes, const uint16_t* __restrict__ d_exact_k_scales,
    const uint8_t* __restrict__ d_exact_v_blocks, const uint16_t* __restrict__ d_exact_v_scales,
    DecodePartial* __restrict__ partials) {
    const int head = blockIdx.x;
    const int tok = Split ? blockIdx.z : blockIdx.y;
    const int split = Split ? blockIdx.y : 0;
    const int splits = Split ? gridDim.y : 1;
    const int64_t query_row = int64_t(tok) * heads + head;
    const int d = threadIdx.x;  // 0..255
    const int hpb = heads / kv_heads;
    const int kh = head / hpb;

    const int64_t p = at ? int64_t(at[0]) : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(tok + 1);
    const int64_t vis = hc_visible(p, delta, room);

    float* out_row = output + query_row * kHeadDim;
    if (!Split && vis <= 0) {
        out_row[d] = 0.0f;
        return;
    }

    const float qd = query[query_row * kHeadDim + d];
    __shared__ float warp_buf[9];
    auto begin = [&](int64_t rows) { return hc_split_offset(rows, split, splits); };
    auto end = [&](int64_t rows) { return hc_split_offset(rows, split + 1, splits); };

    float m = -INFINITY;
    float l = 0.0f;
    float ud = 0.0f;

    auto step_exact_buf = [&](const int8_t* kc, const uint16_t* ks,
                              const unsigned char* vb, const uint16_t* vs, int64_t row) {
        const float kd = hc_unpack_k(kc, ks, row, kv_heads, kh, d, codec_id);
        const float dot = hc_block_sum256(qd * kd, d, warp_buf);
        const float s = dot * scale;
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float w = expf(s - m_new);
        const float vd = hc_unpack_v(vb, vs, row, kv_heads, kh, d, codec_id);
        l = isfinite(s) ? l * alpha + w : NAN;
        ud = ud * alpha + w * vd;
        m = m_new;
    };
    auto step_exact = [&](int64_t row) {
        step_exact_buf(k_codes, k_scales, v_blocks, v_scales, row);
    };

    const bool has_exact_buf = (d_exact_k_codes != nullptr && d_exact_v_blocks != nullptr);
    const int8_t* ex_kc = reinterpret_cast<const int8_t*>(d_exact_k_codes);

    const int64_t sink_end = vis < int64_t(sink) ? vis : int64_t(sink);
    const int64_t mid_beg = int64_t(sink);
    const int64_t mid_full_end = int64_t(sink) + int64_t(mid_len);
    const int64_t mid_end = vis < mid_full_end ? vis : mid_full_end;

    // 1. Exact sink [0, min(sink, vis)) — reads self-contained d_exact_* so chunk 0 can be VMM punched!
    for (int64_t row = begin(sink_end); row < end(sink_end); ++row) {
        if (has_exact_buf)
            step_exact_buf(ex_kc, d_exact_k_scales, d_exact_v_blocks, d_exact_v_scales, row);
        else
            step_exact(row);
    }

    // 2. Sealed middle history [sink, min(sink + mid_len, vis)).
    // Both SCB and EB read EXCLUSIVELY from LayerState's compact self-contained buffers,
    // NEVER touching the original KV planes in [sink, sink + mid_len).
    if (mid_end > mid_beg) {
        const int mid_vis = int(mid_end - mid_beg);
        const int first = begin(mid_vis), last = end(mid_vis);
        const bool scb = kh == scb_head && scb_rank_v > 0;
        if (scb && first < last) {
            __shared__ float q_pre[kHeadDim], u_low[kMaxRank];
            const bool saw = codec_id == int(herd::turbo3::KvCodec::kSaw4K4V);
            const int cache_dims = saw ? n_rot & ~127 : 0;
            q_pre[d] = qd;
            __syncthreads();
            if (n_rot && cache_dims != kHeadDim && hc_wht_k(codec_id))
                hc_wht_double128(q_pre, d, true);
            float proj = 0.0f;
            if (d < scb_rank_k) for (int k = n_rot; k < kHeadDim; ++k)
                proj = fmaf(q_pre[k], d_vk[(k - n_rot) * scb_rank_k + d], proj);
            const float qmu = hc_block_sum256(d >= n_rot ? q_pre[d] * d_mu_k[d - n_rot] : 0.0f,
                                              d, warp_buf);
            const float qr = d < cache_dims ? qd : q_pre[d];
            float u_low_d = 0.0f;
            bool bad_score = false;
            float m_scb = -INFINITY, l_scb = 0.0f;
            for (int i = first; i < last; ++i) {
                const float ak = d < scb_rank_k
                    ? float(d_ak_q[factor_code_offset(i, scb_rank_k, d)]) *
                          __half2float(__ushort_as_half(d_ak_scale[i])) : 0.0f;
                float prod = proj * ak;
                if (d < n_rot) prod = fmaf(qr, hc_unpack_rope(rope_codes, rope_scales, i, n_rot, d), prod);
                const float dot = hc_block_sum256(prod, d, warp_buf);
                const float s = (dot + qmu) * scale;
                bad_score |= !isfinite(s);
                const float m_new = fmaxf(m_scb, s);
                const float alpha = (m_scb == -INFINITY) ? 0.0f : expf(m_scb - m_new);
                const float w = expf(s - m_new);
                l_scb = l_scb * alpha + w;
                if (d < scb_rank_v) {
                    const float av = float(d_av_q[factor_code_offset(i, scb_rank_v, d)]) *
                                     __half2float(__ushort_as_half(d_av_scale[i]));
                    u_low_d = u_low_d * alpha + w * av;
                }
                m_scb = m_new;
            }
            if (d < scb_rank_v) u_low[d] = u_low_d;
            __syncthreads();
            if (bad_score) l = NAN;

            if (l_scb > 0.0f) {
                float u_scb_d = 0.0f;
                const float* vv_row = d_vv + size_t(d) * size_t(scb_rank_v);
                for (int c = 0; c < scb_rank_v; ++c) {
                    u_scb_d += u_low[c] * vv_row[c];
                }
                // `ud` is the global unnormalized softmax numerator. `u_low` is
                // already the SCB-local unnormalized numerator, so do NOT divide
                // it by l_scb here. The centering term contributes once per SCB
                // token and therefore carries the SCB denominator l_scb.
                if (d_mu_v) u_scb_d += l_scb * d_mu_v[d];
                const float m_new = fmaxf(m, m_scb);
                const float a_exact = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float a_scb = expf(m_scb - m_new);
                ud = ud * a_exact + u_scb_d * a_scb;
                l = l * a_exact + l_scb * a_scb;
                m = m_new;
            }
        } else if (!scb && kh == eb_head && eb_kept > 0 && d_eb_rows && d_eb_k_codes && d_eb_v_blocks) {
            const int8_t* eb_kc = reinterpret_cast<const int8_t*>(d_eb_k_codes);
            const int kept = hc_eb_visible(d_eb_rows, eb_kept, vis);
            for (int j = begin(kept), last = end(kept); j < last; ++j) {
                const float kd = hc_unpack_k(eb_kc, d_eb_k_scales, int64_t(j), 1, 0, d, codec_id);
                const float dot = hc_block_sum256(qd * kd, d, warp_buf);
                const float s = dot * scale;
                const float m_new = fmaxf(m, s);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float w = expf(s - m_new);
                const float vd = hc_unpack_v(d_eb_v_blocks, d_eb_v_scales, int64_t(j), 1, 0, d, codec_id);
                l = isfinite(s) ? l * alpha + w : NAN;
                ud = ud * alpha + w * vd;
                m = m_new;
            }
        } else if (!scb) {
            for (int64_t row = mid_beg + first; row < mid_beg + last; ++row) {
                step_exact(row);
            }
        }
    }

    // 3a. Exact sealed recent [sink + mid_len, min(seal_end, vis)) from self-contained d_exact_*.
    const int64_t sealed_end = *seal_cutoff;
    const int64_t recent_rows = vis <= mid_full_end ? 0 :
        (vis < sealed_end ? vis : sealed_end) - mid_full_end;
    for (int64_t row = mid_full_end + begin(recent_rows);
         row < mid_full_end + end(recent_rows); ++row) {
        if (has_exact_buf)
            step_exact_buf(ex_kc, d_exact_k_scales, d_exact_v_blocks, d_exact_v_scales,
                           int64_t(sink) + (row - mid_full_end));
        else
            step_exact(row);
    }
    // 3b. Newly decoded post-seal tail [seal_end, vis) from live KV planes.
    const int64_t tail_rows = vis <= sealed_end ? 0 : vis - sealed_end;
    for (int64_t row = sealed_end + begin(tail_rows); row < sealed_end + end(tail_rows); ++row) {
        step_exact(row);
    }

    if constexpr (Split) {
        auto& partial = partials[query_row * splits + split];
        partial.weighted_v[d] = ud;
        if (d == 0) {
            partial.max_score = m;
            partial.sum = l;
        }
    } else {
        hc_finish_decode(ud, l, out_row, d);
    }
}

__global__ void hachi_decode_merge_kernel(const DecodePartial* __restrict__ partials,
                                          float* __restrict__ output, int splits) {
    const int64_t row = int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const int d = threadIdx.x;
    const auto* part = partials + row * splits;
    float m = -INFINITY, l = 0.0f, ud = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float sum = part[s].sum;
        if (sum == 0.0f) continue;  // Empty: do not evaluate exp(-inf - -inf).
        if (!isfinite(sum)) {
            l = NAN;
            break;
        }
        const float m_new = fmaxf(m, part[s].max_score);
        const float a = m == -INFINITY ? 0.0f : expf(m - m_new);
        const float b = expf(part[s].max_score - m_new);
        ud = ud * a + part[s].weighted_v[d] * b;
        l = l * a + sum * b;
        m = m_new;
    }
    hc_finish_decode(ud, l, output + row * kHeadDim, d);
}

// Packed dot4 uses two signed-byte limbs for skinny queries and three
// base-128 limbs for batched projections. The batched prefix remains FP32.
constexpr int kFastVRank = 96, kFastRoPE = 64;
template<int RankK> constexpr int kPackedQueryCells = kFastRoPE + 3 * RankK / 4;

__device__ __forceinline__ int hc_dot4(int32_t a, int32_t b, int acc) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    for (int i = 0; i < 4; ++i) acc += int8_t(uint32_t(a) >> (8*i)) * int8_t(uint32_t(b) >> (8*i));
    return acc;
#endif
}

template <bool Skinny>
__device__ __forceinline__ void hc_pack_query_limbs(float x, float unit, bool valid, int d,
                                                     int stride, float* packed) {
    int a = valid ? int(rintf(x / unit)) : 0;
    const int lane = (d / stride) & 3;
    #pragma unroll
    for (int b = 0; b < (Skinny ? 2 : 3); ++b) {
        constexpr int base = Skinny ? 256 : 128;
        const int digit = ((a + base / 2) & (base - 1)) - base / 2;
        uint32_t word = uint32_t(uint8_t(digit)) << (lane * 8);
        word |= __shfl_xor(word, stride, 4 * stride);
        word |= __shfl_xor(word, 2 * stride, 4 * stride);
        if (lane == 0) packed[b] = __uint_as_float(word);
        a = (a - digit) / base;
    }
}

// One logical wave packs a complete exact SAW query, in the same lane
// order used by the eight-lane score teams.
__device__ __forceinline__ void hc_prepare_exact_query(const float* query, int2* q, float* unit, float scale) {
    const int lane = threadIdx.x & 31;
    const auto* src = reinterpret_cast<const float4*>(query) + lane;
    const float4 v[2]{src[0], src[32]};
    float peak = 0.f;
    int bad = 0;
    #pragma unroll
    for (const float4 x : v) {
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        bad |= !(isfinite(x.x) && isfinite(x.y) && isfinite(x.z) && isfinite(x.w));
    }
    for (int x = 16; x; x >>= 1) {
        peak = fmaxf(peak, __shfl_xor(peak, x, 32));
        bad |= __shfl_xor(bad, x, 32);
    }
    const float step = peak > 0.f ? fmaxf(peak * (1.f / 32512.f), 0x1p-126f) : 1.f;
    const float inv = 1.f / step;
    if (!lane) *unit = bad ? NAN : step * scale;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float x[4]{v[j].x, v[j].y, v[j].z, v[j].w};
        uint32_t lo = 0, hi = 0;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int z = bad ? 0 : int(rintf(x[d] * inv));
            lo |= uint32_t(uint8_t(z)) << (8 * d);
            hi |= uint32_t(uint8_t((z + 128) >> 8)) << (8 * d);
        }
        q[(lane % 8) * 8 + lane / 8 + j * 4] = make_int2(int(lo), int(hi));
    }
}

constexpr int kExactQueryCells = 2 * 8 * (128 + 1);

template <int RankK, bool Skinny>
__device__ __forceinline__ void hc_prepare_queries(const float* query, float* prepared, const float* vk,
                                      const float* mu, int heads, int scb_head,
                                      int rk, int n_rot, int codec, float* exact_query, float scale, int j,
                                      int kv_heads = 2) {
    const int d = threadIdx.x, hpb = heads / kv_heads;
    if constexpr (Skinny) {
        if (d < 64) {
            const int h = d / 32 * hpb + j;
            hc_prepare_exact_query(query + h * kHeadDim,
                reinterpret_cast<int2*>(exact_query) + h * 64, exact_query + 2 * hpb * 128 + h, scale);
        }
    }
    const int src = (j / hpb) * heads + scb_head * hpb + j % hpb;
    constexpr int limbs = Skinny ? 2 : 3;
    constexpr int packed_rope = Skinny ? limbs * kFastRoPE / 4 : kFastRoPE;
    const int cells = RankK ? packed_rope + limbs * RankK / 4 : n_rot + rk;
    float* out = prepared + size_t(j) * (cells + (RankK ? (Skinny ? 3 : 2) : 1));
    __shared__ float q[kHeadDim], warp_buf[9];
    const float qd = query[size_t(src) * kHeadDim + d];
    q[d] = qd;
    __syncthreads();
    const int cache_dims = codec == int(herd::turbo3::KvCodec::kSaw4K4V) ? n_rot & ~127 : 0;
    if (n_rot && cache_dims != kHeadDim && hc_wht_k(codec)) hc_wht_double128(q, d, true);
    if (!Skinny && d < n_rot) out[d] = d < cache_dims ? qd : q[d];
    float a = 0.0f;
    if constexpr (Skinny) {
        constexpr int cols = 128;
        __shared__ float upper[RankK];
        const int col = d % cols, half = d / cols;
        if (col < RankK) {
            float dot[4]{};
            const int begin = half * (kHeadDim - kFastRoPE) / 2;
            const int end = begin + (kHeadDim - kFastRoPE) / 2;
            #pragma unroll 1
            for (int c = begin; c < end; c += 4) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot[j] = fmaf(q[kFastRoPE + c + j], vk[(c + j) * RankK + col], dot[j]);
            }
            a = (dot[0] + dot[1]) + (dot[2] + dot[3]);
            if (half) upper[col] = a;
        }
        __syncthreads();
        a = d < RankK ? a + upper[d] : 0.0f;
    } else if (d < rk) for (int c = n_rot; c < kHeadDim; ++c)
        a = fmaf(q[c], vk[(c - n_rot) * rk + d], a);
    if constexpr (Skinny) {
        struct QueryStats { float bias, peak, rope_peak; };
        __shared__ QueryStats stats[8];
        const float qr = d < kFastRoPE ? q[d] : 0.f;
        QueryStats v{d >= n_rot ? q[d] * mu[d - n_rot] : 0.f,
                     isfinite(a) ? fabsf(a) : INFINITY,
                     isfinite(qr) ? fabsf(qr) : INFINITY};
        #pragma unroll
        for (int x = 16; x; x >>= 1) {
            v.bias += __shfl_xor(v.bias, x, 32);
            v.peak = fmaxf(v.peak, __shfl_xor(v.peak, x, 32));
            v.rope_peak = fmaxf(v.rope_peak, __shfl_xor(v.rope_peak, x, 32));
        }
        if ((d & 31) == 0) stats[d / 32] = v;
        __syncthreads();
        float bias = 0.f, peak = 0.f, rope_peak = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bias += stats[w].bias;
            peak = fmaxf(peak, stats[w].peak);
        }
        rope_peak = fmaxf(stats[0].rope_peak, stats[1].rope_peak);
        const bool good = isfinite(peak), rope_good = isfinite(rope_peak);
        const float unit = good && peak > 0.f ? fmaxf(peak * (1.f / 32512.f), 0x1p-126f) : 1.f;
        const float rope_unit = rope_good && rope_peak > 0.f ? fmaxf(rope_peak * (1.f / 32512.f), 0x1p-126f) : 1.f;
        if (d < RankK)
            hc_pack_query_limbs<true>(a, unit, good, d, 1, out + packed_rope + 2 * (d / 4));
        if (d < kFastRoPE)
            hc_pack_query_limbs<true>(qr, rope_unit, rope_good, d, 1, out + 2 * (d / 4));
        if (d == 0) {
            out[cells] = good ? bias : NAN;
            out[cells + 1] = unit;
            out[cells + 2] = rope_good ? rope_unit : NAN;
        }
        return;
    }
    float bias = hc_block_sum256(d >= n_rot ? q[d] * mu[d - n_rot] : 0.0f, d, warp_buf);
    if constexpr (RankK != 0 && !Skinny) {
        const bool invalid = hc_block_sum256(isfinite(a) ? 0.0f : 1.0f, d, warp_buf) != 0.0f;
        const float peak = hc_block_max256(fabsf(a), d, warp_buf);
        const float unit = peak > 0.0f ? fmaxf(peak * 0x1p-19f, 0x1p-126f) : 1.0f;
        if (d < RankK)
            hc_pack_query_limbs<false>(a, unit, !invalid, d, 1, out + packed_rope + limbs * (d / 4));
        if (d == 0) out[cells + 1] = unit;
        if (invalid) bias = NAN;
    } else if (d < rk) out[n_rot + d] = a;
    if (d == 0) out[cells] = bias;
}

template <int RankK, bool Skinny = false>
__global__ void hachi_prepare_queries(const float* query, float* prepared, const float* vk,
                                      const float* mu, int heads, int scb_head,
                                      int rk, int n_rot, int codec, float* exact_query, float scale,
                                      int kv_heads = 2) {
    hc_prepare_queries<RankK, Skinny>(query, prepared, vk, mu, heads, scb_head, rk, n_rot,
                                     codec, exact_query, scale, blockIdx.x, kv_heads);
}

// Separate exact and SCB numerators: the latter is rank-sized until the final
// merge. Each CTA sweeps one physical head for all its batched query rows.
constexpr int kDecodeTile = 8;
constexpr int kBatchTokens = 8;
constexpr int kGqaHeads = 8;

using DecodeSources = SkinnySources;

__device__ void hc_load_decode_row(DecodeSources src, int64_t slot, int codec,
                                    float* k, float* v, int lane, int lanes) {
    if (codec == int(herd::turbo3::KvCodec::kSaw4K4V) &&
        ((reinterpret_cast<uintptr_t>(src.k) | reinterpret_cast<uintptr_t>(src.v)) & 15u) == 0) {
        if (lane < 8) {
            const uint4 kw = reinterpret_cast<const uint4*>(src.k)[slot * 8 + lane];
            const uint4 vw = reinterpret_cast<const uint4*>(src.v)[slot * 8 + lane];
            const uint32_t kw32[] = {kw.x, kw.y, kw.z, kw.w};
            const uint32_t vw32[] = {vw.x, vw.y, vw.z, vw.w};
            const float ks = __half2float(__ushort_as_half(src.ks[slot * 2 + lane / 4]));
            const float vs = __half2float(__ushort_as_half(src.vs[slot * 2 + lane / 4]));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    k[lane * 32 + i * 8 + j] = ks * hc_s4_unpack_nib((kw32[i] >> (4 * j)) & 15u);
                    v[lane * 32 + i * 8 + j] = vs * hc_s4_unpack_nib((vw32[i] >> (4 * j)) & 15u);
                }
        }
    } else {
        for (int d = lane; d < kHeadDim; d += lanes) {
            k[d] = hc_unpack_k(src.k, src.ks, slot, 1, 0, d, codec);
            v[d] = hc_unpack_v(src.v, src.vs, slot, 1, 0, d, codec);
        }
    }
}

__device__ void hc_load_factors(const int8_t* codes, const uint16_t* scales,
                                 int row, int rank, float* dst, int lane) {
    const float scale = __half2float(__ushort_as_half(scales[row]));
    for (int i = lane; i < rank; i += 32)
        dst[i] = float(codes[factor_code_offset(row, rank, i)]) * scale;
}

// Exact records [KV head][token][GQA head][split], then SCB records
// [token][GQA head][split], then prepared queries.
// Records are assigned by the launch shape, not the mutable graph frontier.
template <int MaxTokens, bool Factor>
__device__ __forceinline__ void hachi_decode_group_body(
    const float* query, const float* prepared, float* partials, DecodeSources live, DecodeSources exact,
    DecodeSources eb, int heads, int kv_heads, int tokens, int64_t pos, const long long* at,
    int offset, int whole_rows, int room, float scale, int codec, int sink, int mid_len, const int* seal_cutoff,
    int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int rank_k, int rank_v, int rope_dims,
    int exact_splits, int compact_splits) {
    constexpr int tile = kDecodeTile;
    constexpr int key_stride = kHeadDim + 1, value_stride = kHeadDim + 1;
    const int rk = rank_k, rv = rank_v, n_rot = rope_dims;
    constexpr int max_q = MaxTokens * kGqaHeads;
    const int hpb = heads / kv_heads;
    const int kh = Factor ? scb_head : int(blockIdx.x);
    const int d = threadIdx.x;
    const int split = blockIdx.y;
    const int splits = Factor ? int(gridDim.y) : (kh == scb_head ? compact_splits : exact_splits);
    if (split >= splits) return;
    const int nq = tokens * hpb;
    const int64_t p = (at ? at[0] : pos) + offset;
    const int max_vis = int(hc_visible(p, whole_rows ? whole_rows : tokens, room));
    const int mid_end = sink + mid_len;
    const int score_dim = Factor ? n_rot + rk : kHeadDim;
    const int value_dim = Factor ? rv : kHeadDim;

    __shared__ float key[tile][key_stride], value[tile][value_stride];
    __shared__ float kfactor[Factor ? tile : 1][Factor ? kMaxRank + 1 : 1];
    __shared__ float weights[max_q][tile + 1];
    __shared__ float rescales[max_q], sums[max_q], maxima[max_q], bias[max_q];
    alignas(16) extern __shared__ float queries[];
    constexpr int query_tile = 4;
    const int query_cells = ((nq + query_tile - 1) & -query_tile) * score_dim;
    const bool cache_query = query_cells <= kSharedQueryCells;
    const auto query_row = [&](int j) {
        return Factor ? prepared + size_t(j) * (score_dim + 1) :
            query + (size_t(j / hpb) * heads + kh * hpb + j % hpb) * kHeadDim;
    };
    __shared__ int visibility[max_q];
    __shared__ int logical[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif

    if (d < nq) {
        sums[d] = 0.0f;
        maxima[d] = -INFINITY;
        bias[d] = Factor ? query_row(d)[score_dim] : 0.0f;
        visibility[d] = whole_rows ? max_vis : int(hc_visible(p, d / hpb + 1, room));
    }
    if (cache_query) for (int j = 0; j < query_cells / score_dim; ++j) {
        const float* q = query_row(min(j, nq - 1));
        for (int c = d; c < score_dim; c += blockDim.x)
            queries[((j / query_tile) * score_dim + c) * query_tile + j % query_tile] = q[c];
    }
    __syncthreads();

    // Split query and output dimensions on the value side so the rank-96
    // path keeps all waves busy, and each weight feeds multiple FMAs.
    constexpr int value_lanes = Factor ? 32 : 64;
    constexpr int value_groups = 256 / value_lanes;
    constexpr int values_per_lane = (value_stride - 1) / value_lanes;
    constexpr int queries_per_lane = max_q / value_groups;
    const int vd = d % value_lanes, qg = d / value_lanes;
    float acc[queries_per_lane][values_per_lane]{};
    constexpr int lanes = 256 / tile;
    const int lane = d % lanes, row = d / lanes;
    const int sub = d & 7;
    auto scan = [&](int count, int logical_start, DecodeSources src, int src_start,
                    bool compact, int row_stride) {
        const int first = int(hc_split_offset(count, split, splits));
        const int end = int(hc_split_offset(count, split + 1, splits));
        for (int base = first; base < end; base += tile) {
            const int nr = min(tile, end - base);
            if (row < nr) {
                const int i = base + row;
                if (lane == 0) logical[row] = compact ? eb_rows[i] : logical_start + i;
                if constexpr (Factor) {
                    if (rk) hc_load_factors(ak, ks, i, rk, kfactor[row], lane);
                    for (int c = lane; c < n_rot; c += lanes)
                        key[row][c] = hc_unpack_rope(rope, rs, i, n_rot, c);
                    hc_load_factors(av, vs, i, rv, value[row], lane);
                } else {
                    hc_load_decode_row(src, int64_t(src_start + i) * row_stride +
                                       (compact ? 0 : kh), codec, key[row], value[row], lane, lanes);
                }
            }
            __syncthreads();

            // A subgroup handles one key and four queries. Load each key
            // fragment once into registers and reuse it across four dot chains.
            for (int pair = d / 8; pair < ((nq + query_tile - 1) / query_tile) * tile;
                 pair += blockDim.x / 8) {
                const int j = (pair / tile) * query_tile, r = pair % tile;
                if (r >= nr) continue;
                float a[query_tile]{}, b[query_tile]{};
                const auto load = [&](int c) {
                    if (cache_query)
                        return reinterpret_cast<const float4*>(queries)[j / query_tile * score_dim + c];
                    return float4{query_row(j)[c], query_row(min(j+1, nq-1))[c],
                                  query_row(min(j+2, nq-1))[c], query_row(min(j+3, nq-1))[c]};
                };
                const auto dot4 = [](float k, float4 x, float* sum) {
                    sum[0] = fmaf(k, x.x, sum[0]);
                    sum[1] = fmaf(k, x.y, sum[1]);
                    sum[2] = fmaf(k, x.z, sum[2]);
                    sum[3] = fmaf(k, x.w, sum[3]);
                };
                if constexpr (Factor) {
                    for (int c = sub; c < n_rot; c += 8) {
                        const float k = key[r][c];
                        dot4(k, load(c), a);
                    }
                    for (int c = sub; c < rk; c += 8) {
                        const float k = kfactor[r][c];
                        dot4(k, load(n_rot + c), a);
                    }
                } else {
                    #pragma unroll 4
                    for (int c = sub; c < kHeadDim; c += 16) {
                        const float k0 = key[r][c], k1 = key[r][c + 8];
                        dot4(k0, load(c), a);
                        dot4(k1, load(c + 8), b);
                    }
                }
                #pragma unroll
                for (int t = 0; t < query_tile; ++t) {
                    float s = a[t] + b[t];
#if defined(__MUSA_BUILD__)
                    const int _mb = d & ~7;
                    musa_red[d] = s;
                    __syncwarp();
                    s = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 8; ++_mi) s += musa_red[_mb + _mi];
                    __syncwarp();
#else
                    for (int x = 4; x; x >>= 1) s += __shfl_xor(s, x, 8);
#endif
                    if (sub == 0 && j + t < nq) weights[j + t][r] = (s + bias[j + t]) * scale;
                }
            }
            __syncthreads();
            for (int j = d / 8; j < nq; j += blockDim.x / 8) {
                const int visible = visibility[j];
                const float old_max = maxima[j], old_sum = sums[j];
                float m = old_max;
                float scores[tile / 8];
                bool valid = true;
                #pragma unroll
                for (int i = 0; i < tile / 8; ++i) {
                    const int r = sub + i * 8;
                    const bool attend = r < nr && logical[r] < visible;
                    const float s = attend ? weights[j][r] : -INFINITY;
                    valid &= !attend || isfinite(s);
                    m = fmaxf(m, s);
                    scores[i] = s;
                }
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~7;
                    musa_red[d] = m;
                    __syncwarp();
                    m = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 8; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                    __syncwarp();
                }
#else
                for (int x = 4; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 8));
#endif
                const float a = old_sum == 0.0f ? 0.0f : __expf(old_max - m);
                float l = valid ? 0.0f : NAN;
                #pragma unroll
                for (int i = 0; i < tile / 8; ++i) {
                    const float w = scores[i] == -INFINITY ? 0.0f : __expf(scores[i] - m);
                    weights[j][sub + i * 8] = w;
                    l += w;
                }
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~7;
                    musa_red[d] = l;
                    __syncwarp();
                    l = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 8; ++_mi) l += musa_red[_mb + _mi];
                    __syncwarp();
                }
#else
                for (int x = 4; x; x >>= 1) l += __shfl_xor(l, x, 8);
#endif
                if (sub == 0) {
                    rescales[j] = a;
                    sums[j] = fmaf(old_sum, a, l);
                    maxima[j] = m;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < queries_per_lane; ++q) {
                const int j = q * value_groups + qg;
                if (j < nq) {
                    const float alpha = rescales[j];
                    #pragma unroll
                    for (int c = 0; c < values_per_lane; ++c) acc[q][c] *= alpha;
                }
            }
            for (int r = 0; r < nr; ++r) {
                float vals[values_per_lane];
                #pragma unroll
                for (int c = 0; c < values_per_lane; ++c) {
                    const int col = c * value_lanes + vd;
                    vals[c] = col < value_dim ? value[r][col] : 0.0f;
                }
                #pragma unroll
                for (int q = 0; q < queries_per_lane; ++q) {
                    const int j = q * value_groups + qg;
                    if (j >= nq) continue;
                    const float w = weights[j][r];
                    #pragma unroll
                    for (int c = 0; c < values_per_lane; ++c)
                        acc[q][c] = fmaf(w, w != 0.0f ? vals[c] : 0.0f, acc[q][c]);
                }
            }
            __syncthreads();
        }
    };
    const int middle = max(0, min(mid_end, max_vis) - sink);
    if constexpr (Factor) {
        scan(middle, sink, {}, 0, false, 0);
    } else {
        const bool packed = exact.k && exact.v;
        scan(min(sink, max_vis), 0, packed ? exact : live, 0, false, kv_heads);
        if (middle > 0) {
            if (kh == eb_head && eb_kept > 0)
                scan(hc_eb_visible(eb_rows, eb_kept, max_vis), 0, eb, 0, true, 1);
            else if (kh != scb_head)
                scan(middle, sink, live, sink, false, kv_heads);
        }
        const int seal_end = *seal_cutoff;
        scan(max(0, min(seal_end, max_vis) - mid_end), mid_end, packed ? exact : live,
             packed ? sink : mid_end, false, kv_heads);
        scan(max(0, max_vis - seal_end), seal_end, live, seal_end, false, kv_heads);
    }
    #pragma unroll
    for (int q = 0; q < queries_per_lane; ++q) {
        const int j = q * value_groups + qg;
        if (j >= nq) continue;
        const size_t record = Factor ? size_t(j) * splits + split :
            size_t(kh == 1 ? (scb_head == 0 ? compact_splits : exact_splits) : 0) * tokens * hpb +
            size_t(j) * splits + split;
        float* rec = partials + record * decode_record_cells(value_dim);
        #pragma unroll
        for (int c = 0; c < values_per_lane; ++c) {
            const int col = c * value_lanes + vd;
            if (col < value_dim) rec[col] = acc[q][c];
        }
        if (vd == 0) {
            rec[value_dim] = maxima[j];
            rec[value_dim + 1] = sums[j];
        }
    }
}

// Sage factor scan: lanes within a wave own adjacent keys and reuse each
// packed K word across four queries. Value waves share the keys and each
// lane accumulates three rank-96 channels for all eight heads of its token.
template <int MaxTokens, int RankK>
struct SageFactorLds {
    static constexpr int Threads = MaxTokens == 1 ? 128 : 256, Waves = Threads / 32;
    static constexpr int Q = MaxTokens * 8, Groups = Q / 4, Tile = Threads / Groups;
    static constexpr int Shares = Waves / MaxTokens, SoftmaxHeads = Q / Waves;
    static constexpr int Cells = kPackedQueryCells<RankK>;
    static constexpr int KWords = RankK / 4, VWords = kFastVRank / 4, RWords = kFastRoPE / 4;
    alignas(16) float q[Cells][Q];
    uint32_t codes[Tile][(KWords + RWords > VWords ? KWords + RWords : VWords) + 1];
    float ks_lds[Tile], rs_lds[Tile], vs_lds[Tile], unit[Q], bias[Q];
    float scores[Q][Tile + 1], weights[Tile][Q], shrink[Q];
    float reduce[Shares > 1 ? (Shares - 1) * Q * kFastVRank : 1];
};

template <int MaxTokens, int RankK>
__device__ __forceinline__ void hachi_decode_sage_factor(
    const float* prepared, float* partials, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int tokens, int64_t p, int whole_rows, int room, float scale,
    int sink, int mid_len, int split, int splits, SageFactorLds<MaxTokens, RankK>& lds) {
    using Layout = SageFactorLds<MaxTokens, RankK>;
    constexpr int Threads = Layout::Threads, Waves = Threads / 32;
    constexpr int Q = Layout::Q, Groups = Layout::Groups, Tile = Layout::Tile;
    constexpr int Shares = Layout::Shares, SoftmaxHeads = Layout::SoftmaxHeads;
    constexpr int Cells = Layout::Cells, KWords = Layout::KWords, VWords = Layout::VWords, RWords = Layout::RWords;
    auto& q = lds.q;
    auto& codes = lds.codes;
    auto& ks_lds = lds.ks_lds;
    auto& rs_lds = lds.rs_lds;
    auto& vs_lds = lds.vs_lds;
    auto& unit = lds.unit;
    auto& bias = lds.bias;
    auto& scores = lds.scores;
    auto& weights = lds.weights;
    auto& shrink = lds.shrink;
    auto& reduce = lds.reduce;
    const int d = threadIdx.x, w = d / 32, lane = d % 32;
    const int visible = int(hc_visible(p, whole_rows ? whole_rows : tokens, room));
    const int count = max(0, min(sink + mid_len, visible) - sink);
    const int first = int(hc_split_offset(count, split, splits));
    const int end = int(hc_split_offset(count, split + 1, splits));
    for (int i = d; i < Q * Cells; i += Threads) {
        const int j = i / Cells, c = i % Cells;
        q[c][j] = j < tokens * 8 ? prepared[size_t(j) * (Cells + 2) + c] : 0.f;
    }
    if (d < Q) {
        unit[d] = d < tokens * 8 ? prepared[size_t(d) * (Cells + 2) + Cells + 1] : 0.f;
        bias[d] = d < tokens * 8 ? prepared[size_t(d) * (Cells + 2) + Cells] : 0.f;
    }
    __syncthreads();
    const int group = w % Groups, r = (w / Groups) * 32 + lane;
    const int score_token = group / 2;
    const int frontier = whole_rows ? visible : int(hc_visible(p, score_token + 1, room));
    const int tg = w % MaxTokens, share = w / MaxTokens;
    float acc[8][3]{}, mx[SoftmaxHeads], sum[SoftmaxHeads]{};
    #pragma unroll
    for (int t = 0; t < SoftmaxHeads; ++t) mx[t] = -INFINITY;

    for (int base = first; base < end; base += Tile) {
        const int nr = min(Tile, end - base);
        const auto stage = [&](const void* packed, int words, int offset) {
            for (int i = d; i < Tile * words; i += Threads) {
                const int row = i % Tile, j = i / Tile;
                if (row < nr) codes[row][offset + j] = *reinterpret_cast<const uint32_t*>(
                    static_cast<const uint8_t*>(packed) + factor_code_offset(base + row, words * 4, j * 4));
            }
        };
        stage(rope, RWords, 0);
        stage(ak, KWords, RWords);
        if (d < nr) {
            ks_lds[d] = __half2float(__ushort_as_half(ks[base + d]));
            rs_lds[d] = __half2float(__ushort_as_half(rs[base + d]));
        }
        __syncthreads();
        const bool attend = score_token < tokens && r < nr && sink + base + r < frontier;
        float dot[4]{};
        if (attend) {
            for (int j = 0; j < RWords; ++j) {
                const uint32_t word = codes[r][j];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float k = float(int8_t(word >> (8 * c)));
                    const float4 x = *reinterpret_cast<const float4*>(&q[j * 4 + c][group * 4]);
                    dot[0] = fmaf(k, x.x, dot[0]); dot[1] = fmaf(k, x.y, dot[1]);
                    dot[2] = fmaf(k, x.z, dot[2]); dot[3] = fmaf(k, x.w, dot[3]);
                }
            }
            int a[3][4]{};
            for (int j = 0; j < KWords; ++j) {
                const int32_t k = int32_t(codes[r][RWords + j]);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float4 x = *reinterpret_cast<const float4*>(&q[kFastRoPE + 3*j + c][group * 4]);
                    a[c][0] = hc_dot4(k, __float_as_int(x.x), a[c][0]);
                    a[c][1] = hc_dot4(k, __float_as_int(x.y), a[c][1]);
                    a[c][2] = hc_dot4(k, __float_as_int(x.z), a[c][2]);
                    a[c][3] = hc_dot4(k, __float_as_int(x.w), a[c][3]);
                }
            }
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float x = float(a[0][h]) + 128.0f * a[1][h] + 16384.0f * a[2][h];
                const int j = group * 4 + h;
                dot[h] = (fmaf(x, unit[j] * ks_lds[r], fmaf(dot[h], rs_lds[r], bias[j]))) * scale;
            }
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            scores[group * 4 + h][r] = attend ? (isfinite(dot[h]) ? dot[h] : NAN) : -INFINITY;
        __syncthreads();
        stage(av, VWords, 0);
        if (d < nr) vs_lds[d] = __half2float(__ushort_as_half(vs[base + d]));
        #pragma unroll
        for (int t = 0; t < SoftmaxHeads; ++t) {
            const int h = t * Waves + w;
            float peak = mx[t];
            for (int j = lane; j < nr; j += 32) peak = fmaxf(peak, scores[h][j]);
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~31;
                volatile float* musa_red = reduce;
                musa_red[d] = peak;
                __syncwarp();
                peak = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 32; ++_mi) peak = fmaxf(peak, musa_red[_mb + _mi]);
                __syncwarp();
            }
#else
            for (int j = 16; j; j >>= 1) peak = fmaxf(peak, __shfl_xor(peak, j, 32));
#endif
            const float f = mx[t] == -INFINITY ? 0.0f : __expf(mx[t] - peak);
            float z = 0.f;
            for (int j = lane; j < nr; j += 32) {
                const float s = scores[h][j];
                const float v = s == -INFINITY ? 0.0f : __expf(s - peak);
                weights[j][h] = v;
                z += v;
            }
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~31;
                volatile float* musa_red = reduce;
                musa_red[d] = z;
                __syncwarp();
                float _ms = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 32; ++_mi) _ms += musa_red[_mb + _mi];
                __syncwarp();
                sum[t] = fmaf(sum[t], f, _ms);
            }
#else
            sum[t] = fmaf(sum[t], f, hc_sum32(z));
#endif
            mx[t] = peak;
            if (lane == 0) shrink[h] = f;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 8; ++h)
            #pragma unroll
            for (int c = 0; c < 3; ++c) acc[h][c] *= shrink[tg * 8 + h];
        for (int j = share; j < nr; j += Shares) {
            float v[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c)
                v[c] = float(int8_t(codes[j][lane / 4 + c * 8] >> ((lane & 3) * 8))) * vs_lds[j];
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float a = weights[j][tg * 8 + h];
                #pragma unroll
                for (int c = 0; c < 3; ++c) acc[h][c] = fmaf(a, a != 0.0f ? v[c] : 0.0f, acc[h][c]);
            }
        }
        __syncthreads();
    }
    if constexpr (Shares > 1) {
        if (share) for (int h = 0; h < 8; ++h)
            for (int c = 0; c < 3; ++c)
                reduce[((share - 1) * Q + tg * 8 + h) * kFastVRank + 32 * c + lane] = acc[h][c];
        __syncthreads();
    }
    auto record = [&](int t, int h) {
        return partials + (size_t(t * 8 + h) * splits + split) * decode_record_cells(kFastVRank);
    };
    if (share == 0 && tg < tokens) for (int h = 0; h < 8; ++h) {
        float* rec = record(tg, h);
        for (int c = 0; c < 3; ++c) {
            float x = acc[h][c];
            #pragma unroll
            for (int s = 1; s < Shares; ++s) x += reduce[((s - 1) * Q + tg * 8 + h) * kFastVRank + 32 * c + lane];
            rec[32 * c + lane] = x;
        }
    }
    if (lane == 0) for (int t = 0; t < tokens * 8 / Waves; ++t) {
        const int h = t * Waves + w;
        float* rec = record(h / 8, h % 8);
        rec[kFastVRank] = mx[t];
        rec[kFastVRank + 1] = sum[t];
    }
}

template <int MaxTokens>
struct SawExactLds {
    static constexpr int Threads = MaxTokens == 1 ? 128 : 256, Waves = Threads / 32;
    static constexpr int Q = MaxTokens * 8, Groups = Q / 4, Tile = Threads / Groups;
    static constexpr int Shares = Threads / 64 / MaxTokens, SoftmaxHeads = Q / Waves;
    union {
        alignas(16) float q[kHeadDim][Q];
        float reduce[(Shares - 1) * Q * kHeadDim + 1];
    };
    uint32_t codes[Tile][33];
    float scales[Tile][2], scores[Q][Tile + 1], weights[Tile][Q], shrink[Q];
#if defined(__MUSA_BUILD__)
    volatile float musa_red[Threads];
#endif
};

// SAW compact EB scans share the same packed tiles among all GQA heads.
// A wave scores four queries over 32 rows; V uses the same LDS after K's
// reads retire. For n=1/2, multiple shares split the value reduction.
template <int MaxTokens>
__device__ __forceinline__ void hachi_decode_saw_exact(
    const float* query, float* partials, DecodeSources live, DecodeSources exact, DecodeSources eb,
    int heads, int tokens, int64_t p, int whole_rows, int room, float scale,
    int sink, int mid_len, int seal_end, int scb_head, int eb_head, int eb_kept,
    const int32_t* eb_rows, int exact_splits, int compact_splits, int kh, int split, SawExactLds<MaxTokens>& lds) {
    constexpr int Threads = SawExactLds<MaxTokens>::Threads, Waves = Threads / 32;
    constexpr int Q = SawExactLds<MaxTokens>::Q, Groups = SawExactLds<MaxTokens>::Groups, Tile = SawExactLds<MaxTokens>::Tile;
    constexpr int Shares = SawExactLds<MaxTokens>::Shares, SoftmaxHeads = SawExactLds<MaxTokens>::SoftmaxHeads;
    auto& q = lds.q;
    auto& codes = lds.codes;
    auto& scales = lds.scales;
    auto& scores = lds.scores;
    auto& weights = lds.weights;
    auto& shrink = lds.shrink;
    auto& reduce = lds.reduce;
    const int d = threadIdx.x, w = d / 32, lane = d % 32;
    const int hpb = heads / 2;
    const int splits = kh == scb_head ? compact_splits : exact_splits;
    if (split >= splits) return;
    static_assert(MaxTokens <= 4);
    const int visible = int(hc_visible(p, whole_rows ? whole_rows : tokens, room));
    for (int i = d; i < Q * kHeadDim; i += Threads) {
        const int j = i / kHeadDim, c = i % kHeadDim;
        q[c][j] = j < tokens * 8 ? query[(size_t(j / 8) * heads + kh * hpb + j % 8) * kHeadDim + c] : 0.f;
    }
    __syncthreads();
    const int dg = d & 63, tg = (d / 64) % MaxTokens, share = (d / 64) / MaxTokens;
    const int group = w % Groups, r = (w / Groups) * 32 + lane;
    const int token = group / 2, frontier = whole_rows ? visible : int(hc_visible(p, token + 1, room));
    float acc[8][4]{}, mx[SoftmaxHeads], sum[SoftmaxHeads]{};
    #pragma unroll
    for (int t = 0; t < SoftmaxHeads; ++t) mx[t] = -INFINITY;

    auto scan = [&](int count, int logical_start, DecodeSources src, int src_start, bool compact, bool short_span) {
        // Do not pay a whole tile of setup for one exact row in every EB CTA.
        if (count == 0) return;
        const int span_splits = short_span ? min(splits, 1 + (count - 1) / Tile) : splits;
        if (split >= span_splits) return;
        const int first = int(hc_split_offset(count, split, span_splits));
        const int end = int(hc_split_offset(count, split + 1, span_splits));
        const int row_stride = compact ? 1 : 2, head_slot = compact ? 0 : kh;
        for (int base = first; base < end; base += Tile) {
            const int nr = min(Tile, end - base);
            auto stage = [&](const uint8_t* packed, const uint16_t* packed_scales) {
                for (int i = d; i < nr * 8; i += Threads) {
                    const size_t slot = size_t(src_start + base + i / 8) * row_stride + head_slot;
                    const uint4 x = reinterpret_cast<const uint4*>(packed)[slot * 8 + (i & 7)];
                    uint32_t* dst = codes[i / 8] + (i & 7) * 4;
                    dst[0] = x.x; dst[1] = x.y; dst[2] = x.z; dst[3] = x.w;
                }
                for (int i = d; i < nr * 2; i += Threads) {
                    const size_t slot = size_t(src_start + base + i / 2) * row_stride + head_slot;
                    scales[i / 2][i & 1] = __half2float(__ushort_as_half(packed_scales[slot * 2 + (i & 1)]));
                }
            };
            stage(reinterpret_cast<const uint8_t*>(src.k), src.ks);
            __syncthreads();
            float dot[4]{};
            const bool attend = token < tokens && r < nr &&
                (compact ? eb_rows[base + r] : logical_start + base + r) < frontier;
            if (attend) for (int half = 0; half < 2; ++half) {
                float part[4]{};
                for (int j = 0; j < 16; ++j) {
                    const uint32_t word = codes[r][half * 16 + j];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float k = hc_s4_unpack_nib((word >> (4 * c)) & 15u);
                        const float4 x = *reinterpret_cast<const float4*>(&q[half * 128 + j * 8 + c][group * 4]);
                        part[0] = fmaf(k, x.x, part[0]); part[1] = fmaf(k, x.y, part[1]);
                        part[2] = fmaf(k, x.z, part[2]); part[3] = fmaf(k, x.w, part[3]);
                    }
                }
                #pragma unroll
                for (int h = 0; h < 4; ++h) dot[h] = fmaf(part[h], scales[r][half], dot[h]);
            }
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float s = dot[h] * scale;
                scores[group * 4 + h][r] = attend ? (isfinite(s) ? s : NAN) : -INFINITY;
            }
            __syncthreads();
            stage(src.v, src.vs);
            #pragma unroll
            for (int t = 0; t < SoftmaxHeads; ++t) {
                const int h = t * Waves + w;
                float peak = mx[t];
                for (int j = lane; j < nr; j += 32) peak = fmaxf(peak, scores[h][j]);
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~31;
                    volatile float* musa_red = lds.musa_red;
                    musa_red[d] = peak;
                    __syncwarp();
                    peak = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 32; ++_mi) peak = fmaxf(peak, musa_red[_mb + _mi]);
                    __syncwarp();
                }
#else
                for (int j = 16; j; j >>= 1) peak = fmaxf(peak, __shfl_xor(peak, j, 32));
#endif
                const float f = mx[t] == -INFINITY ? 0.0f : __expf(mx[t] - peak);
                float z = 0.f;
                for (int j = lane; j < nr; j += 32) {
                    const float s = scores[h][j];
                    const float v = s == -INFINITY ? 0.0f : __expf(s - peak);
                    weights[j][h] = v;
                    z += v;
                }
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~31;
                    volatile float* musa_red = lds.musa_red;
                    musa_red[d] = z;
                    __syncwarp();
                    float _ms = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 32; ++_mi) _ms += musa_red[_mb + _mi];
                    __syncwarp();
                    sum[t] = fmaf(sum[t], f, _ms);
                }
#else
                sum[t] = fmaf(sum[t], f, hc_sum32(z));
#endif
                mx[t] = peak;
                if (lane == 0) shrink[h] = f;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 8; ++h)
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[h][c] *= shrink[tg * 8 + h];
            for (int j = share; j < nr; j += Shares) {
                const uint32_t word = codes[j][dg / 2] >> ((dg & 1) * 16);
                const float s = scales[j][dg / 32];
                float v[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) v[c] = float(hc_s4_unpack_nib((word >> (4 * c)) & 15u)) * s;
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float a = weights[j][tg * 8 + h];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[h][c] = fmaf(a, a != 0.0f ? v[c] : 0.0f, acc[h][c]);
                }
            }
            __syncthreads();
        }
    };
    const bool copied = exact.k && exact.v;
    const int mid_end = sink + mid_len;
    #pragma unroll 1
    for (int section = 0; section < 4; ++section) {
        int count = 0, logical_start = 0, src_start = 0;
        bool compact = false;
        DecodeSources src = live;
        if (section == 0) {
            count = min(sink, visible);
            if (copied) src = exact;
        } else if (section == 1) {
            const int middle = max(0, min(mid_end, visible) - sink);
            if (middle > 0) {
                if (kh == eb_head && eb_kept > 0) {
                    count = hc_eb_visible(eb_rows, eb_kept, visible);
                    src = eb;
                    compact = true;
                } else if (kh != scb_head) {
                    count = middle;
                    logical_start = sink;
                    src_start = sink;
                }
            }
        } else if (section == 2) {
            count = max(0, min(seal_end, visible) - mid_end);
            logical_start = mid_end;
            src_start = copied ? sink : mid_end;
            if (copied) src = exact;
        } else {
            count = max(0, visible - seal_end);
            logical_start = seal_end;
            src_start = seal_end;
        }
        scan(count, logical_start, src, src_start, compact, section != 1);
    }
    // Empty final spans do not execute the scan's closing barrier; all query
    // reads must retire before the overlapping reduction buffer is written.
    __syncthreads();
    if constexpr (Shares > 1) {
        if (share) for (int h = 0; h < 8; ++h)
            for (int c = 0; c < 4; ++c)
                reduce[((share - 1) * Q + tg * 8 + h) * kHeadDim + 4 * dg + c] = acc[h][c];
        __syncthreads();
    }
    const size_t base = kh == 1 ? size_t(scb_head == 0 ? compact_splits : exact_splits) * tokens * 8 : 0;
    auto record = [&](int t, int h) {
        return partials + (base + size_t(t * 8 + h) * splits + split) * decode_record_cells(kHeadDim);
    };
    if (share == 0 && tg < tokens) for (int h = 0; h < 8; ++h) {
        float* rec = record(tg, h) + 4 * dg;
        for (int c = 0; c < 4; ++c) {
            float x = acc[h][c];
            #pragma unroll
            for (int s = 1; s < Shares; ++s) x += reduce[((s - 1) * Q + tg * 8 + h) * kHeadDim + 4 * dg + c];
            rec[c] = x;
        }
    }
    if (lane == 0) for (int t = 0; t < tokens * 8 / Waves; ++t) {
        const int h = t * Waves + w;
        float* rec = record(h / 8, h % 8);
        rec[kHeadDim] = mx[t];
        rec[kHeadDim + 1] = sum[t];
    }
}

__device__ __forceinline__ uint32_t hc_extend_saw_nibbles(uint32_t x) {
    x &= 0x0f0f0f0fu;
    return x | ((x & 0x08080808u) * 30u);
}

// Sixteen lanes own one GQA head and two halves of a 32-row factor panel.
// This uses the same CTA width as the exact SAW scan, so their disjoint
// split ranges can share one grid and run concurrently.
template <int RankK, int Width = 1>
struct SkinnyFactorLds {
    uint32_t k[kFastRoPE / 4 + RankK / 4][32];
    uint32_t v[kFastVRank / 4][33];
    float weight[Width * 8][32], key_scale[32], rope_scale[32], value_scale[32];
};

template <int RankK, int Width = 1>
__device__ __forceinline__ void hachi_decode_skinny_factor(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int visible, float scale, int sink, int mid_len, int split, int splits,
    SkinnyFactorLds<RankK, Width>& lds, int max_visible, bool active = true) {
    constexpr int tile = 32, value_words = kFastVRank / 4;
    constexpr int key_words = RankK / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = 2 * (rope_words + key_words);
    const int d = threadIdx.x, h = (d & 127) / 16, lane = d % 16;
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[128 * Width];
#endif
    const auto middle = [&](int n) { return max(0, min(sink + mid_len, n) - sink); };
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int limit = int(hc_split_offset(panels, split + 1, splits)) * tile;
    const int end = min(limit, middle(visible));
    const int load_end = min(limit, middle(max_visible));
    const auto* q = prepared + h * (cells + 3);
    const float bias = q[cells], unit = q[cells + 1], rope_unit = q[cells + 2];
    const int weight_head = d / 16;
    float numerator[6]{}, peak = -INFINITY, mass = 0.0f;
    for (int base = first; base < load_end; base += tile) {
        const auto stage = [&](const int8_t* src, auto& dst, int offset, int words) {
            for (int i = d; i < words * tile / 4; i += 128 * Width) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = offset + i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), lds.k, 0, rope_words);
        stage(ak, lds.k, rope_words, key_words);
        stage(av, lds.v, 0, value_words);
        if (d < min(tile, load_end - base)) {
            lds.key_scale[d] = __half2float(__ushort_as_half(ks[base + d]));
            lds.rope_scale[d] = __half2float(__ushort_as_half(rs[base + d]));
            lds.value_scale[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        const int nr = min(tile, end - base);
        if (active && nr > 0) {
            float scores[2]{-INFINITY, -INFINITY};
            int a[2][2][2]{}, k[2][2][2]{};
            #pragma unroll 4
            for (int c = 0; c < rope_words; ++c) {
                const int lo = __float_as_int(q[2 * c]), hi = __float_as_int(q[2 * c + 1]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) if (lane + 16 * j < nr) {
                    const int32_t x = lds.k[c][lane + 16 * j];
                    a[j][c & 1][0] = hc_dot4(x, lo, a[j][c & 1][0]);
                    a[j][c & 1][1] = hc_dot4(x, hi, a[j][c & 1][1]);
                }
            }
            #pragma unroll 4
            for (int c = rope_words; c < rope_words + key_words; ++c) {
                const int lo = __float_as_int(q[2 * c]), hi = __float_as_int(q[2 * c + 1]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) if (lane + 16 * j < nr) {
                    const int32_t x = lds.k[c][lane + 16 * j];
                    k[j][c & 1][0] = hc_dot4(x, lo, k[j][c & 1][0]);
                    k[j][c & 1][1] = hc_dot4(x, hi, k[j][c & 1][1]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = lane + 16 * j;
                if (r < nr) {
                    const float dot = float(k[j][0][0] + k[j][1][0] + 256 * (k[j][0][1] + k[j][1][1]));
                    const float rope_dot = float(a[j][0][0] + a[j][1][0] + 256 * (a[j][0][1] + a[j][1][1]));
                    scores[j] = (fmaf(dot, unit * lds.key_scale[r], rope_dot * (rope_unit * lds.rope_scale[r])) + bias) * scale;
                }
            }
            float m = fmaxf(peak, fmaxf(scores[0], scores[1]));
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~15;
                musa_red[d] = m;
                __syncwarp();
                m = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 16; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                __syncwarp();
            }
#else
            for (int x = 8; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 16));
#endif
            const float f = mass == 0.0f ? 0.0f : __expf(peak - m);
            float total = 0.f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = lane + 16 * j;
                const float z = r < nr ? __expf(scores[j] - m) : 0.0f;
                lds.weight[weight_head][r] = z != 0.0f ? z * lds.value_scale[r] : 0.0f;
                total += z;
            }
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~15;
                musa_red[d] = total;
                __syncwarp();
                total = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 16; ++_mi) total += musa_red[_mb + _mi];
                __syncwarp();
            }
#else
            for (int x = 8; x; x >>= 1) total += __shfl_xor(total, x, 16);
#endif
            peak = m;
            mass = fmaf(mass, f, total);
            __syncwarp();
            for (float& x : numerator) x *= f;
            #pragma unroll 4
            for (int r = 0; r < nr; ++r) {
                const float w = lds.weight[weight_head][r];
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    const auto x = lds.v[4 * i + lane / 4][r];
                    numerator[i] = fmaf(w, float(int8_t(x >> (8 * (lane & 3)))), numerator[i]);
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    float* rec = out + (size_t(h) * splits + split) * decode_record_cells(kFastVRank);
    for (int i = 0; i < 6; ++i) rec[16 * i + lane] = numerator[i];
    if (!lane) { rec[kFastVRank] = peak; rec[kFastVRank + 1] = mass; }
}

template <int MaxTokens, bool Factor>
__global__ __launch_bounds__(256, 2) void hachi_decode_group_kernel(
    const float* query, const float* prepared, float* partials, DecodeSources live, DecodeSources exact,
    DecodeSources eb, int heads, int kv_heads, int tokens, int64_t pos, const long long* at,
    int offset, int whole_rows, int room, float scale, int codec, int sink, int mid_len, const int* seal_cutoff,
    int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int rank_k, int rank_v, int rope_dims,
    int exact_splits, int compact_splits) {
    hachi_decode_group_body<MaxTokens, Factor>(
        query, prepared, partials, live, exact, eb, heads, kv_heads, tokens, pos, at,
        offset, whole_rows, room, scale, codec, sink, mid_len, seal_cutoff,
        scb_head, eb_head, eb_kept, eb_rows, ak, ks, rope, rs, av, vs,
        rank_k, rank_v, rope_dims, exact_splits, compact_splits);
}

// Factor=true (<8, true>) fits in 128 VGPR with zero spill (139V -> 128V, priv=0) on gfx1030.
// Keep Factor=false untouched to avoid spills (<2/4/8, false> would spill 16/144/496 B).
template <int MaxTokens>
__global__ __launch_bounds__(256, 2)
#if defined(__HIP_PLATFORM_AMD__)
__attribute__((amdgpu_waves_per_eu(4)))
#endif
void hachi_decode_group_factor_kernel(
    const float* query, const float* prepared, float* partials, DecodeSources live, DecodeSources exact,
    DecodeSources eb, int heads, int kv_heads, int tokens, int64_t pos, const long long* at,
    int offset, int whole_rows, int room, float scale, int codec, int sink, int mid_len, const int* seal_cutoff,
    int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int rank_k, int rank_v, int rope_dims,
    int exact_splits, int compact_splits) {
    hachi_decode_group_body<MaxTokens, true>(
        query, prepared, partials, live, exact, eb, heads, kv_heads, tokens, pos, at,
        offset, whole_rows, room, scale, codec, sink, mid_len, seal_cutoff,
        scb_head, eb_head, eb_kept, eb_rows, ak, ks, rope, rs, av, vs,
        rank_k, rank_v, rope_dims, exact_splits, compact_splits);
}

// At long contexts, each factor CTA sweeps several panels. One full wave
// per head keeps each query operand uniform and scores one row per lane.
template <int RankK>
__global__ __launch_bounds__(256, 4) void hachi_decode_skinny_factor_wide(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len) {
    constexpr int tile = 32, value_words = kFastVRank / 4;
    constexpr int key_words = RankK / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = 2 * (rope_words + key_words);
    const int d = threadIdx.x, h = d / 32, lane = d % 32;
    const int split = blockIdx.x, splits = gridDim.x;
    const int count = max(0, min(sink + mid_len, int(hc_visible(at ? *at : pos, 1, room))) - sink);
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int end = min(count, int(hc_split_offset(panels, split + 1, splits)) * tile);
    // The projected query address is uniform across a logical wave. Promote
    // it explicitly so each dot operand is fetched once, not once per lane.
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_readfirstlane)
    const int query_head = warpSize == 32 ? __builtin_amdgcn_readfirstlane(h) : h;
#else
    const int query_head = h;
#endif
    const float* q = prepared + query_head * (cells + 3);
    const float bias = q[cells], unit = q[cells + 1], rope_unit = q[cells + 2];
    __shared__ uint32_t rk[rope_words][tile];
    __shared__ uint32_t kk[key_words][tile];
    __shared__ uint32_t vv[value_words][tile + 4];
    __shared__ float weight[8][tile], sk[tile], sr[tile], sv[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif
    float numerator[3]{}, peak = -INFINITY, mass = 0.0f;
    for (int base = first; base < end; base += tile) {
        const int nr = min(tile, end - base);
        // Panels are padded to 32 rows, including the final panel. Four
        // neighboring rows share one aligned load, even at a clipped frontier.
        const auto stage = [&](const int8_t* src, auto& dst, int words) {
            for (int i = d; i < words * tile / 4; i += 256) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), rk, rope_words);
        stage(ak, kk, key_words);
        stage(av, vv, value_words);
        if (d < nr) {
            sk[d] = __half2float(__ushort_as_half(ks[base + d]));
            sr[d] = __half2float(__ushort_as_half(rs[base + d]));
            sv[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        float score = -INFINITY;
        if (lane < nr) {
            int a[2]{}, k[2]{};
            #pragma unroll 4
            for (int i = 0; i < rope_words; ++i) {
                const int32_t x = rk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) a[b] = hc_dot4(x, __float_as_int(q[2 * i + b]), a[b]);
            }
            #pragma unroll 4
            for (int i = 0; i < key_words; ++i) {
                const int32_t x = kk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) k[b] = hc_dot4(x, __float_as_int(q[2 * (rope_words + i) + b]), k[b]);
            }
            const float dot = float(k[0] + 256 * k[1]);
            const float rope_dot = float(a[0] + 256 * a[1]);
            score = (fmaf(dot, unit * sk[lane], rope_dot * (rope_unit * sr[lane])) + bias) * scale;
        }
        float m = fmaxf(peak, score);
#if defined(__MUSA_BUILD__)
        {
            const int _mb = d & ~31;
            musa_red[d] = m;
            __syncwarp();
            m = musa_red[_mb];
            #pragma unroll
            for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
            __syncwarp();
        }
#else
        for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
        const float f = mass == 0.0f ? 0.0f : __expf(peak - m);
        const float z = lane < nr ? __expf(score - m) : 0.0f;
        peak = m;
        mass = fmaf(mass, f, hc_sum32(z));
        weight[h][lane] = z != 0.0f ? z * sv[lane] : 0.0f;
        __syncwarp();
        for (float& x : numerator) x *= f;
        #pragma unroll 4
        for (int r = 0; r < nr; ++r) {
            const float a = weight[h][r];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const auto x = vv[8 * i + lane / 4][r];
                numerator[i] = fmaf(a, float(int8_t(x >> (8 * (lane & 3)))), numerator[i]);
            }
        }
        __syncthreads();
    }
    float* rec = out + (size_t(h) * splits + split) * decode_record_cells(kFastVRank);
    for (int i = 0; i < 3; ++i) rec[32 * i + lane] = numerator[i];
    if (!lane) { rec[kFastVRank] = peak; rec[kFastVRank + 1] = mass; }
}

// Aggressive (RankK=32, RankV=32, RoPE=64) skinny factor scan: 1 register per V channel
// instead of 3, 6.7 KiB static SMEM (<< 28672 B mp_21 cap), 0 bare __shfl under __MUSA_BUILD__.
__global__ __launch_bounds__(256, 4) void hachi_decode_skinny_factor_r32(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len) {
    constexpr int kRank32 = 32;
    constexpr int tile = 32, value_words = kRank32 / 4;
    constexpr int key_words = kRank32 / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = 2 * (rope_words + key_words);
    const int d = threadIdx.x, h = d / 32, lane = d % 32;
    const int split = blockIdx.x, splits = gridDim.x;
    const int count = max(0, min(sink + mid_len, int(hc_visible(at ? *at : pos, 1, room))) - sink);
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int end = min(count, int(hc_split_offset(panels, split + 1, splits)) * tile);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_readfirstlane)
    const int query_head = warpSize == 32 ? __builtin_amdgcn_readfirstlane(h) : h;
#else
    const int query_head = h;
#endif
    const float* q = prepared + query_head * (cells + 3);
    const float bias = q[cells], unit = q[cells + 1], rope_unit = q[cells + 2];
    __shared__ uint32_t rk[rope_words][tile];
    __shared__ uint32_t kk[key_words][tile];
    __shared__ uint32_t vv[value_words][tile + 4];
    __shared__ float weight[8][tile], sk[tile], sr[tile], sv[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif
    float numerator = 0.0f, peak = -INFINITY, mass = 0.0f;
    for (int base = first; base < end; base += tile) {
        const int nr = min(tile, end - base);
        const auto stage = [&](const int8_t* src, auto& dst, int words) {
            for (int i = d; i < words * tile / 4; i += 256) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), rk, rope_words);
        stage(ak, kk, key_words);
        stage(av, vv, value_words);
        if (d < nr) {
            sk[d] = __half2float(__ushort_as_half(ks[base + d]));
            sr[d] = __half2float(__ushort_as_half(rs[base + d]));
            sv[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        float score = -INFINITY;
        if (lane < nr) {
            int a[2]{}, k[2]{};
            #pragma unroll 4
            for (int i = 0; i < rope_words; ++i) {
                const int32_t x = rk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) a[b] = hc_dot4(x, __float_as_int(q[2 * i + b]), a[b]);
            }
            #pragma unroll 4
            for (int i = 0; i < key_words; ++i) {
                const int32_t x = kk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) k[b] = hc_dot4(x, __float_as_int(q[2 * (rope_words + i) + b]), k[b]);
            }
            const float dot = float(k[0] + 256 * k[1]);
            const float rope_dot = float(a[0] + 256 * a[1]);
            score = (fmaf(dot, unit * sk[lane], rope_dot * (rope_unit * sr[lane])) + bias) * scale;
        }
        float m = fmaxf(peak, score);
#if defined(__MUSA_BUILD__)
        {
            const int _mb = d & ~31;
            musa_red[d] = m;
            __syncwarp();
            m = musa_red[_mb];
            #pragma unroll
            for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
            __syncwarp();
        }
#else
        for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
        const float f = mass == 0.0f ? 0.0f : __expf(peak - m);
        const float z = lane < nr ? __expf(score - m) : 0.0f;
        peak = m;
        mass = fmaf(mass, f, hc_sum32(z));
        weight[h][lane] = z != 0.0f ? z * sv[lane] : 0.0f;
        __syncwarp();
        numerator *= f;
        #pragma unroll 4
        for (int r = 0; r < nr; ++r) {
            const float a = weight[h][r];
            const auto x = vv[lane / 4][r];
            numerator = fmaf(a, float(int8_t(x >> (8 * (lane & 3)))), numerator);
        }
        __syncthreads();
    }
    float* rec = out + (size_t(h) * splits + split) * decode_record_cells(kRank32);
    rec[lane] = numerator;
    if (!lane) { rec[kRank32] = peak; rec[kRank32 + 1] = mass; }
}

// Batched (1..MaxTokens) aggressive (RankK=32, RankV=32, RoPE=64) factor scan.
template <int MaxTokens>
__global__ __launch_bounds__(256, 4) void hachi_decode_batched_factor_r32(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int tokens, int64_t pos, const long long* at, int offset, int whole_rows, int room,
    float scale, int sink, int mid_len) {
    constexpr int kRank32 = 32;
    constexpr int tile = 32, value_words = kRank32 / 4;
    constexpr int key_words = kRank32 / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = kFastRoPE + 3 * key_words;
    const int d = threadIdx.x, h = d / 32, lane = d % 32;
    const int split = blockIdx.x, splits = gridDim.x;
    const int64_t p0 = (at ? *at : pos) + offset;
    const int64_t max_vis = hc_visible(p0, whole_rows ? whole_rows : tokens, room);
    const int count = max(0, min(sink + mid_len, int(max_vis)) - sink);
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int end = min(count, int(hc_split_offset(panels, split + 1, splits)) * tile);
    __shared__ uint32_t rk[rope_words][tile];
    __shared__ uint32_t kk[key_words][tile];
    __shared__ uint32_t vv[value_words][tile + 4];
    __shared__ float weight[8][tile], sk[tile], sr[tile], sv[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif
    float numerator[MaxTokens];
    float peak[MaxTokens];
    float mass[MaxTokens];
    #pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        numerator[t] = 0.0f;
        peak[t] = -INFINITY;
        mass[t] = 0.0f;
    }
    for (int base = first; base < end; base += tile) {
        const int nr = min(tile, end - base);
        const auto stage = [&](const int8_t* src, auto& dst, int words) {
            for (int i = d; i < words * tile / 4; i += 256) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), rk, rope_words);
        stage(ak, kk, key_words);
        stage(av, vv, value_words);
        if (d < nr) {
            sk[d] = __half2float(__ushort_as_half(ks[base + d]));
            sr[d] = __half2float(__ushort_as_half(rs[base + d]));
            sv[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < tokens; ++t) {
            const int64_t vis_t = hc_visible(p0, whole_rows ? whole_rows : (t + 1), room);
            const int nr_t = max(0, min(nr, int(vis_t) - sink - base));
            const float* q = prepared + size_t(t * 8 + h) * (cells + 2);
            const float bias = q[cells], unit = q[cells + 1];
            float score = -INFINITY;
            if (lane < nr_t) {
                float rope_dot = 0.0f;
                #pragma unroll 4
                for (int i = 0; i < rope_words; ++i) {
                    const uint32_t x = rk[i][lane];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        rope_dot = fmaf(q[4 * i + j], float(int8_t(x >> (8 * j))), rope_dot);
                }
                int k[3]{};
                #pragma unroll 4
                for (int i = 0; i < key_words; ++i) {
                    const int32_t x = kk[i][lane];
                    #pragma unroll
                    for (int b = 0; b < 3; ++b)
                        k[b] = hc_dot4(x, __float_as_int(q[kFastRoPE + 3 * i + b]), k[b]);
                }
                const float dot = float(k[0] + 128 * k[1] + 16384 * k[2]);
                score = (fmaf(dot, unit * sk[lane], rope_dot * sr[lane]) + bias) * scale;
            }
            float m = fmaxf(peak[t], score);
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~31;
                musa_red[d] = m;
                __syncwarp();
                m = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                __syncwarp();
            }
#else
            for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
            const float f = mass[t] == 0.0f ? 0.0f : __expf(peak[t] - m);
            const float z = lane < nr_t ? __expf(score - m) : 0.0f;
            peak[t] = m;
            mass[t] = fmaf(mass[t], f, hc_sum32(z));
            weight[h][lane] = z != 0.0f ? z * sv[lane] : 0.0f;
            __syncwarp();
            numerator[t] *= f;
            #pragma unroll 4
            for (int r = 0; r < nr_t; ++r) {
                const float a = weight[h][r];
                const auto x = vv[lane / 4][r];
                numerator[t] = fmaf(a, float(int8_t(x >> (8 * (lane & 3)))), numerator[t]);
            }
            __syncwarp();
        }
        __syncthreads();
    }
    for (int t = 0; t < tokens; ++t) {
        float* rec = out + (size_t(t * 8 + h) * splits + split) * decode_record_cells(kRank32);
        rec[lane] = numerator[t];
        if (!lane) { rec[kRank32] = peak[t]; rec[kRank32 + 1] = mass[t]; }
    }
}

// Eight score lanes cooperate on each SAW row. A 128-thread CTA shares the
// packed value tile across the GQA group and owns two output channels per lane.
template <int RankK>
__device__ __forceinline__ void hc_decode_skinny(
    const float* query, float* out, DecodeSources live, DecodeSources exact, DecodeSources eb,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len,
    const int* seal_cutoff, int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    int exact_splits, int compact_splits, const float* prepared, float* factor_out,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int factor_splits, const float* exact_query, int delta = 1) {
    constexpr int tile = 32;
    struct ExactLds {
        int2 q[8][8][8];
        float unit[8], weights[2][tile][9], shrink[8], value_scale[tile][2];
        uint4 values[tile][8];
    };
    union Storage {
        ExactLds exact;
        SkinnyFactorLds<RankK> factor;
    };
    __shared__ Storage storage;
    const int visible = int(hc_visible(at ? *at : pos, delta, room));
    int block = blockIdx.x;
    if constexpr (RankK > 0) {
        // Interleave both limbs so an entire dispatch wave does not have to
        // finish the longer scan before it can start the shorter one.
        const int pairs = min(factor_splits, exact_splits + compact_splits);
        const bool paired = block < 2 * pairs;
        const int f = paired ? block / 2 : block - pairs;
        if (paired ? block % 2 : f < factor_splits) {
            if (!threadIdx.x) ::new (&storage.factor) SkinnyFactorLds<RankK>;
            __syncthreads();
            hachi_decode_skinny_factor<RankK>(prepared, factor_out, ak, ks, rope, rs, av, vs,
                visible, scale, sink, mid_len, f, factor_splits, storage.factor, visible);
            return;
        }
        block = paired ? f : block - factor_splits;
    }
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, sub = tid % 8;
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[128];
#endif
    const int n0 = scb_head == 0 ? compact_splits : exact_splits;
    const int kh = block >= n0, splits = kh == scb_head ? compact_splits : exact_splits;
    const int split = block - kh * n0;
    if (!tid) ::new (&storage.exact) ExactLds;
    __syncthreads();
    auto& q = storage.exact.q;
    auto& unit = storage.exact.unit;
    auto& weights = storage.exact.weights;
    auto& shrink = storage.exact.shrink;
    auto& value_scale = storage.exact.value_scale;
    auto& values = storage.exact.values;
    if (exact_query) {
        const auto* packed = reinterpret_cast<const int2*>(exact_query) + kh * 8 * 64;
        auto* dst = reinterpret_cast<int2*>(q);
        for (int i = tid; i < 8 * 64; i += 128) dst[i] = packed[i];
        if (tid < 8) unit[tid] = exact_query[16 * 128 + kh * 8 + tid];
    } else for (int h = wave; h < 8; h += 4) {
        hc_prepare_exact_query(query + (kh * 8 + h) * kHeadDim,
                               reinterpret_cast<int2*>(q[h]), unit + h, scale);
    }
    __syncthreads();
    float acc[8][2]{}, peak[2]{-INFINITY, -INFINITY}, mass[2]{};
    auto scan = [&](int count, DecodeSources src, int src_first, bool compact, bool short_span) {
        if (!count) return;
        const int span_splits = short_span ? min(splits, (count + tile - 1) / tile) : splits;
        if (split >= span_splits) return;
        const int first = int(hc_split_offset(count, split, span_splits));
        const int end = int(hc_split_offset(count, split + 1, span_splits));
        const int stride = compact ? 1 : 2, head = compact ? 0 : kh;
        for (int base = first; base < end; base += tile) {
            const int nr = min(tile, end - base);
            const size_t slot0 = size_t(src_first + base + tid / 8) * stride + head;
            const uint4* keys = reinterpret_cast<const uint4*>(src.k) + slot0 * 8 + sub;
            const uint4* vals = reinterpret_cast<const uint4*>(src.v) + slot0 * 8 + sub;
            // Start both row loads before the dot chains. Short or clipped
            // spans may touch unmapped live pages, so mask before fetching.
            const bool lo_row = tid / 8 < nr, hi_row = tid / 8 + 16 < nr;
#if !defined(__MUSA_BUILD__)
            const uint4 k0 = lo_row ? keys[0] : uint4{};
            const uint4 k1 = hi_row ? keys[16 * stride * 8] : uint4{};
#endif
            if (lo_row) values[tid / 8][sub] = vals[0];
            if (hi_row) values[tid / 8 + 16][sub] = vals[16 * stride * 8];
            #pragma unroll
            for (int jrow = 0; jrow < 2; ++jrow) {
                const int r = tid / 8 + jrow * 16;
                if (r >= nr) continue;
                const size_t slot = slot0 + jrow * 16 * stride;
#if defined(__MUSA_BUILD__)
                const uint4 x = jrow == 0 ? keys[0] : keys[16 * stride * 8];
#else
                const uint4 x = jrow == 0 ? k0 : k1;
#endif
                int k[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t w32 = (j < 2) ? x.x : (j < 4) ? x.y : (j < 6) ? x.z : x.w;
                    const uint32_t word = w32 >> ((j % 2) * 16);
                    k[j] = int(hc_extend_saw_nibbles((word & 15u) | ((word & 240u) << 4) |
                                                   ((word & 3840u) << 8) | ((word & 61440u) << 12)));
                }
                const float norm = __half2float(__ushort_as_half(src.ks[slot * 2 + sub / 4]));
                #pragma unroll 1
                for (int h = 0; h < 8; ++h) {
                    int lo[2]{}, hi[2]{};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int2 a = q[h][j][sub];
                        lo[j % 2] = hc_dot4(k[j], a.x, lo[j % 2]);
                        hi[j % 2] = hc_dot4(k[j], a.y, hi[j % 2]);
                    }
                    float z = float(lo[0] + lo[1] + 256 * (hi[0] + hi[1])) * norm;
#if defined(__MUSA_BUILD__)
                    {
                        const int _mb = tid & ~7;
                        musa_red[tid] = z;
                        __syncwarp();
                        z = musa_red[_mb];
                        #pragma unroll
                        for (int _mi = 1; _mi < 8; ++_mi) z += musa_red[_mb + _mi];
                        __syncwarp();
                    }
#else
                    for (int x = 4; x; x >>= 1) z += __shfl_xor(z, x, 8);
#endif
                    if (sub == h) weights[0][r][h] = z * unit[h];
                }
            }
            if (tid < nr) {
                const size_t slot = size_t(src_first + base + tid) * stride + head;
                const uint32_t v = reinterpret_cast<const uint32_t*>(src.vs)[slot];
                value_scale[tid][0] = __half2float(__ushort_as_half(uint16_t(v)));
                value_scale[tid][1] = __half2float(__ushort_as_half(uint16_t(v >> 16)));
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int h = 2 * wave + j;
                const float score = lane < nr ? weights[0][lane][h] : -INFINITY;
                float m = fmaxf(peak[j], score);
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = tid & ~31;
                    musa_red[tid] = m;
                    __syncwarp();
                    m = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                    __syncwarp();
                }
#else
                for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
                const float f = mass[j] == 0.f ? 0.f : __expf(peak[j] - m);
                const float z = lane < nr ? __expf(score - m) : 0.f;
                peak[j] = m;
                mass[j] = fmaf(mass[j], f, hc_sum32(z));
                weights[0][lane][h] = z != 0.f ? z * value_scale[lane][0] : 0.f;
                weights[1][lane][h] = z != 0.f ? z * value_scale[lane][1] : 0.f;
                if (!lane) shrink[h] = f;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 8; ++h) for (float& a : acc[h]) a *= shrink[h];
#if defined(__MUSA_BUILD__)
            #pragma unroll 1
#else
            #pragma unroll 2
#endif
            for (int r = 0; r < nr; ++r) {
                const unsigned word = reinterpret_cast<const uint32_t*>(values[r])[tid / 4];
                const unsigned byte = word >> (8 * (tid % 4));
                const float a = float(hc_s4_unpack_nib(byte));
                const float b = float(hc_s4_unpack_nib(byte >> 4));
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float w = weights[tid / 64][r][h];
                    acc[h][0] = fmaf(w, a, acc[h][0]);
                    acc[h][1] = fmaf(w, b, acc[h][1]);
                }
            }
            __syncthreads();
        }
    };
    const bool copied = exact.k && exact.v;
    const int seal_end = *seal_cutoff, mid_end = sink + mid_len;
    #pragma unroll 1
    for (int section = 0; section < 4; ++section) {
        int rows, first;
        const bool compact = section == 1 && kh == eb_head && eb_kept > 0;
        DecodeSources planes = live;
        if (section == 0) {
            rows = min(sink, visible);
            first = 0;
            if (copied) planes = exact;
        } else if (section == 1) {
            rows = compact ? hc_eb_visible(eb_rows, eb_kept, visible) :
                kh != scb_head ? max(0, min(mid_end, visible) - sink) : 0;
            first = compact ? 0 : sink;
            if (compact) planes = eb;
        } else if (section == 2) {
            rows = max(0, min(seal_end, visible) - mid_end);
            first = copied ? sink : mid_end;
            if (copied) planes = exact;
        } else {
            rows = max(0, visible - seal_end);
            first = seal_end;
        }
        scan(rows, planes, first, compact, section != 1);
    }
    constexpr int stride = decode_record_cells(kHeadDim);
    float* rec = out + size_t(kh * n0 * 8 + split) * stride;
    #pragma unroll
    for (int h = 0; h < 8; ++h)
        reinterpret_cast<float2*>(rec + h * splits * stride)[tid] = make_float2(acc[h][0], acc[h][1]);
    if (!lane) for (int j = 0; j < 2; ++j) {
        float* p = rec + (2 * wave + j) * splits * stride;
        p[kHeadDim] = peak[j];
        p[kHeadDim + 1] = mass[j];
    }
}

template <int RankK>
#if defined(__MUSA_BUILD__)
__global__ __launch_bounds__(128, 4)
#else
__global__ __launch_bounds__(128, 6)
#endif
void hachi_decode_skinny(
    const float* query, float* out, DecodeSources live, DecodeSources exact, DecodeSources eb,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len,
    const int* seal_cutoff, int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    int exact_splits, int compact_splits, const float* prepared, float* factor_out,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int factor_splits, const float* exact_query) {
    hc_decode_skinny<RankK>(query, out, live, exact, eb, pos, at, room, scale,
        sink, mid_len, seal_cutoff, scb_head, eb_head, eb_kept, eb_rows, exact_splits,
        compact_splits, prepared, factor_out, ak, ks, rope, rs, av, vs, factor_splits, exact_query);
}

template <int MaxTokens, int RankK>
__global__ __launch_bounds__(MaxTokens == 1 ? 128 : 256, 2) void hachi_decode_saw_tiles(
    const float* query, const float* prepared, float* exact_out, float* factor_out,
    DecodeSources live, DecodeSources exact, DecodeSources eb,
    int heads, int tokens, int64_t pos, const long long* at, int offset, int whole_rows, int room, float scale,
    int sink, int mid_len, const int* seal_cutoff, int scb_head, int eb_head, int eb_kept,
    const int32_t* eb_rows, int exact_splits, int compact_splits, int factor_splits,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs) {
    union alignas(16) Storage {
        SawExactLds<MaxTokens> exact;
        SageFactorLds<MaxTokens, RankK == 0 ? 48 : RankK> factors;
    };
    __shared__ Storage scratch;
    const int count0 = scb_head == 0 ? compact_splits : exact_splits;
    const int count1 = scb_head == 1 ? compact_splits : exact_splits;
    const int split = blockIdx.x;
    const int64_t p = (at ? *at : pos) + offset;
    if constexpr (RankK != 0) {
        if (split >= count0 + count1) {
            if (threadIdx.x == 0) ::new (&scratch.factors) SageFactorLds<MaxTokens, RankK>;
            __syncthreads();
            hachi_decode_sage_factor<MaxTokens, RankK>(prepared, factor_out, ak, ks, rope, rs, av, vs,
                tokens, p, whole_rows, room, scale, sink, mid_len, split - count0 - count1, factor_splits,
                scratch.factors);
            return;
        }
    }
    const int kh = split >= count0;
    if (threadIdx.x == 0) ::new (&scratch.exact) SawExactLds<MaxTokens>;
    __syncthreads();
    hachi_decode_saw_exact<MaxTokens>(query, exact_out, live, exact, eb, heads, tokens, p,
        whole_rows, room, scale, sink, mid_len, *seal_cutoff, scb_head, eb_head, eb_kept, eb_rows,
        exact_splits, compact_splits, kh, kh ? split - count0 : split, scratch.exact);
}

template <bool Skinny>
__device__ __forceinline__ void hc_decode_group_merge(const float* exact, const float* scb,
                                         float* output, const float* vv, const float* mu_v,
                                         int rank, int scb_head, int exact_splits, int compact_splits,
                                         int factor_splits, int token, int tokens, int heads,
                                         int kv_heads = 2) {
    const int head = blockIdx.x;
    const int rv = Skinny ? kFastVRank : rank;
    const int d = threadIdx.x, hpb = heads / kv_heads, qr = token * heads + head;
    const bool factor = scb_head == head / hpb;
    const int fq = token * hpb + head % hpb;
    const int es = factor ? compact_splits : exact_splits;
    const size_t base = size_t(head >= hpb ? (scb_head == 0 ? compact_splits : exact_splits) : 0) *
                        tokens * hpb + size_t(fq) * es;
    constexpr int estride = decode_record_cells(kHeadDim);
    const int fstride = decode_record_cells(rv);
    const float* e = exact + base * estride;
    const int fs = factor ? factor_splits : 0;
    const float* f = scb + size_t(fq) * fs * fstride;
    __shared__ float em[kMaxDecodeSplits], fm[kMaxDecodeSplits];
    const float* er = d < es ? e + d * estride : nullptr;
    const float* fr = d < fs ? f + d * fstride : nullptr;
    const float le = er ? er[kHeadDim + 1] : 0.0f, lf = fr ? fr[rv + 1] : 0.0f;
    const float me = le != 0.0f ? er[kHeadDim] : -INFINITY;
    const float mf = lf != 0.0f ? fr[rv] : -INFINITY;
    __shared__ float scratch[9];
    const float m = hc_block_max256(fmaxf(me, mf), d, scratch);
    const float ew = me == -INFINITY ? 0.0f : __expf(me - m);
    const float fw = mf == -INFINITY ? 0.0f : __expf(mf - m);
    if (d < es) em[d] = ew;
    if (d < fs) fm[d] = fw;
    float exact_norm = 0.0f, factor_norm = 0.0f;
    if constexpr (Skinny) {
        // Reduce both denominators together; the same block barrier also
        // publishes the split weights to the numerator readers.
        __shared__ float2 norms[8];
        const float en = hc_sum32(ew * le), fnorm = hc_sum32(fw * lf);
        if ((d & 31) == 0) norms[d >> 5] = make_float2(en, fnorm);
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            exact_norm += norms[w].x;
            factor_norm += norms[w].y;
        }
    } else {
        exact_norm = hc_block_sum256(ew * le, d, scratch);
        factor_norm = hc_block_sum256(fw * lf, d, scratch);
    }
    constexpr int merge_lanes = 32, merge_groups = kHeadDim / merge_lanes;
    const int lane = d % merge_lanes, wave = d / merge_lanes;
    __shared__ float un[merge_groups][kHeadDim], fn[merge_groups][Skinny ? kFastVRank : kMaxRank];
    float ud[merge_groups]{}, ad[merge_groups]{};
    for (int s = wave; s < es; s += merge_groups) if (em[s] != 0.0f) {
        #pragma unroll
        for (int c = 0; c < merge_groups; ++c)
            ud[c] = fmaf(em[s], e[s * estride + c * merge_lanes + lane], ud[c]);
    }
    for (int s = wave; s < fs; s += merge_groups) if (fm[s] != 0.0f) {
        #pragma unroll
        for (int c = 0; c < merge_groups; ++c) if (c * merge_lanes + lane < rv)
            ad[c] = fmaf(fm[s], f[s * fstride + c * merge_lanes + lane], ad[c]);
    }
    #pragma unroll
    for (int c = 0; c < merge_groups; ++c) {
        un[wave][c * merge_lanes + lane] = ud[c];
        if (factor && c * merge_lanes + lane < rv) fn[wave][c * merge_lanes + lane] = ad[c];
    }
    __syncthreads();
    float u = 0.0f, a = 0.0f;
    #pragma unroll
    for (int w = 0; w < merge_groups; ++w) {
        u += un[w][d];
        if (factor && d < rv) a += fn[w][d];
    }
    if (factor) {
        __shared__ float acc[Skinny ? kFastVRank : kMaxRank], projected[kHeadDim];
#if defined(__MUSA_BUILD__)
        __shared__ volatile float musa_red[256];
#endif
        if (d < rv) acc[d] = a;
        __syncthreads();
        // Four lanes per output across contiguous basis columns, keeping
        // four independent dot chains per lane rather than one long chain.
        const int c0 = d & 3, r0 = d / 4;
        float dot[4]{};
        for (int c = c0; c < rv; c += 4) {
            const float x = acc[c];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                dot[i] = fmaf(x, vv[(r0 + i * 64) * rv + c], dot[i]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__MUSA_BUILD__)
            const int _mb = d & ~3;
            musa_red[d] = dot[i];
            __syncwarp();
            float x = musa_red[_mb] + musa_red[_mb + 1] + musa_red[_mb + 2] + musa_red[_mb + 3];
            __syncwarp();
#else
            float x = dot[i] + __shfl_xor(dot[i], 2, 4);
            x += __shfl_xor(x, 1, 4);
#endif
            if (c0 == 0) projected[r0 + i * 64] = x;
        }
        __syncthreads();
        u += projected[d] + factor_norm * mu_v[d];
    }
    hc_finish_decode(u, exact_norm + factor_norm, output + size_t(qr) * kHeadDim, d);
}

template <bool Skinny>
__global__ void hachi_decode_group_merge(const float* exact, const float* scb,
                                         float* output, const float* vv, const float* mu_v,
                                         int rank, int scb_head, int exact_splits, int compact_splits,
                                         int factor_splits, int kv_heads = 2) {
    hc_decode_group_merge<Skinny>(exact, scb, output, vv, mu_v, rank, scb_head, exact_splits,
                                 compact_splits, factor_splits, blockIdx.y, gridDim.y, gridDim.x, kv_heads);
}

std::shared_ptr<DecodeWorkspace> acquire_decode_workspace(hipStream_t stream) {
    // The per-thread stream handle does not identify a unique stream.
    if (stream == hipStreamPerThread) return {};
    struct Entry {
        int device = -1;
        hipStream_t stream = nullptr;
        std::weak_ptr<DecodeWorkspace> workspace;
    };
    struct Pool {
        std::mutex mutex;
        std::array<Entry, kDecodeWorkspaceSlots> slots;
    };
    static const auto pool = std::make_shared<Pool>();
    int device;
    hip_require(hipGetDevice(&device), "get decode workspace device");
    const std::lock_guard lock(pool->mutex);
    Entry* free_slot = nullptr;
    for (auto& slot : pool->slots) {
        if (slot.device == device && slot.stream == stream) {
            if (auto ws = slot.workspace.lock()) return ws;
        } else if (slot.device < 0 && !free_slot) {
            free_slot = &slot;
        }
    }
    if (!free_slot) return {};

    // Keep the slot occupied through hipFree, even if a concurrent seal sees
    // the weak pointer expire. A leased pointer never moves across reseals.
    auto ws = std::shared_ptr<DecodeWorkspace>(new DecodeWorkspace{stream},
        [owner = pool, free_slot, device](DecodeWorkspace* ptr) {
            if (!ptr->data) { delete ptr; return; }
            int prev_dev = -1;
            if (hipGetDevice(&prev_dev) != hipSuccess) prev_dev = -1;
            if (prev_dev != device) (void)hipSetDevice(device);
            (void)hipFree(ptr->data);
            if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
            delete ptr;
            const std::lock_guard guard(owner->mutex);
            *free_slot = {};
        });
    hip_require(hipMalloc(&ws->data, kDecodeWorkspaceBytes), "malloc shared Hachi decode workspace");
    ws->capacity = kDecodePartialCapacity;
    *free_slot = {device, stream, ws};
    return ws;
}

int decode_split_count(int64_t visible, int heads, int tokens, size_t partial_capacity) {
    if (visible <= kDecodeRowsPerSplit) return 1;
    const size_t rows = size_t(heads) * tokens;
    const int capacity = int(partial_capacity / rows);
    return std::clamp(int(1 + (visible - 1) / kDecodeRowsPerSplit), 1,
                      std::max(1, std::min(capacity, kMaxDecodeSplits)));
}

// Strict integer/float env parsers for fail-closed preflight.
int parse_int_env(const char* name, int def_val, int min_val, int max_val) {
    return herd::parse_strict_int_getenv("HachiWare", name, def_val, min_val, max_val);
}

float parse_float_env(const char* name, float def_val, float min_exclusive, float max_inclusive) {
    return herd::parse_strict_float_exclusive_min_getenv("HachiWare", name, def_val, min_exclusive, max_inclusive);
}

int eb_retention_floor(int rows) { return std::max(16, int((3LL * rows + 9) / 10)); }

// Deterministic EB selection: descending pooled score, ascending row on ties.
// Raw scores sum the maximum normalized mass across GQA heads and then
// observations. Their omitted sum bounds the omitted probability for every
// observed query, not just for the average query. For conditioning on the
// retained support, reverse KL is -log1p(-omitted_probability).
void select_eb_rows(const float* scores, const float* raw, double total, int mid_len, int sink,
                    int keep, std::vector<int32_t>& rows_out) {
    rows_out.resize(size_t(mid_len));
    std::iota(rows_out.begin(), rows_out.end(), int32_t(sink));
    const auto cmp_score = [&](int32_t a, int32_t b) {
        const float sa = scores[size_t(a - sink)], sb = scores[size_t(b - sink)];
        return sa == sb ? a < b : sa > sb;
    };
    if (keep == mid_len) return;
    std::nth_element(rows_out.begin(), rows_out.begin() + keep - 1, rows_out.end(), cmp_score);
    int32_t cutoff = rows_out[keep - 1];
    const int min_keep = eb_retention_floor(mid_len);
    if (raw && min_keep < keep) {
        double omitted = 0.0;
        for (int i = keep; i < mid_len; ++i) omitted += raw[rows_out[i] - sink];
        // Sum-of-max bounds each query's omitted mass. The full prefix
        // includes exact sink/recent, so 1 - omitted bounds the fixed-half
        // denominator from below. Limit the *additional* reverse KL against
        // that baseline to 1e-4, leaving margin for FP32 softmax and sums.
        const double budget = std::min(total * 0.015, omitted + (1.0 - omitted) * 0.000099);
        if (total > 0.0 && omitted < budget) {
            // Try the floor with a linear-time partition first. The sort is
            // only needed when the mass threshold lies inside the interval.
            std::nth_element(rows_out.begin(), rows_out.begin() + min_keep - 1,
                             rows_out.begin() + keep, cmp_score);
            double floor_omitted = omitted;
            for (int i = min_keep; i < keep; ++i) floor_omitted += raw[rows_out[i] - sink];
            if (floor_omitted <= budget) {
                keep = min_keep;
            } else {
                std::sort(rows_out.begin() + min_keep, rows_out.begin() + keep, cmp_score);
                while (keep > min_keep) {
                    const double next = omitted + raw[rows_out[keep - 1] - sink];
                    if (next > budget) break;
                    omitted = next;
                    --keep;
                }
            }
            cutoff = rows_out[keep - 1];
        }
    }
    const float threshold = scores[cutoff - sink];
    rows_out.resize(size_t(keep));
    int count = 0;
    for (int i = 0; i < mid_len; ++i)
        if (scores[i] > threshold || (scores[i] == threshold && sink + i <= cutoff))
            rows_out[count++] = sink + i;
}

// 5-tap average pooling (SnapKV average pooling) along the middle rows (radius 2),
// so the local context window of a high-attention row survives alongside the row itself.
// Input scores are causal probabilities; output is the mean over [i-2, i+2] clipped.
void pool5_avg(float* scores, int mid_len) {
    // Keep the two overwritten original inputs in registers. Sum in the same
    // left-to-right order as out-of-place pooling (including clipped edges).
    float prev2 = 0.0f, prev = 0.0f;
    for (int i = 0; i < mid_len; ++i) {
        const int hi = std::min(mid_len - 1, i + 2);
        const float current = scores[size_t(i)];
        double sum = double(prev2) + prev;
        for (int k = i; k <= hi; ++k) sum += double(scores[size_t(k)]);
        scores[size_t(i)] = float(sum / (hi - std::max(0, i - 2) + 1));
        prev2 = prev;
        prev = current;
    }
}

