                     int window = 0, int ring = 0) {
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int cid = int(eff);
    const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
    const bool skip_wht = q8_values;
    if (is_saw4 && heads == kv_heads * 8 && (tokens <= 8 || window > 0 || ring > 0)) {
        const int eff_win = (window > 0 && ring > 0) ? std::min(window, ring) : (window > 0 ? window : ring);
        const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
        int bound = at ? room : int(pos + tokens);
        if (eff_win > 0 && bound > eff_win) bound = eff_win;
        if (bound < 1) bound = 1;
#if defined(__MUSA_BUILD__)
        // Wave J3 + Wave N2: Single batched launch pair for multi-row speculative windows (tokens in 2..8).
        const bool cold_dp4a = ov_musa_qsa_cold_dp4a_enabled();
        if (tokens >= 2 && tokens <= 8) {
            const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / 64 + 1,
                                                score_stride / (tokens * kRecord)});
            if (skinny_splits >= 1) {
                const int rec_stride = skinny_splits * kRecord;
                if (cold_dp4a)
                    ov_saw_skinny_window<true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                        v_blocks, v_scales, score, heads, kv_heads, pos, at, room,
                        first, tokens, whole, scale, skinny_splits, rec_stride, window, ring);
                else
                    ov_saw_skinny_window<false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                        v_blocks, v_scales, score, heads, kv_heads, pos, at, room,
                        first, tokens, whole, scale, skinny_splits, rec_stride, window, ring);
                if (skinny_splits >= 8)
                    ov_saw_skinny_merge_window<4, 2><<<dim3(heads, tokens), 128, 0, s>>>(
                        score, output, heads, first, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge_window<1><<<dim3(heads, tokens), 64, 0, s>>>(
                        score, output, heads, first, rec_stride, skinny_splits);
                return;
            }
        }
        // ov_saw_split<2/4> require 34-46 KiB SMEM (> 28672 B mp_21 cap); run skinny per token.
        const int max_batch = 1;
#else
        const int max_batch = (window > 0 || ring > 0) ? 1 : std::min({4, tokens, score_stride / kRecord});
#endif
        const int splits = std::min({kMaxSplits, (bound - 1) / 128 + 1,
                                     score_stride / (max_batch * kRecord)});
        const int stride = splits * kRecord;
        for (int t = 0; t < tokens; t += max_batch) {
            const int c = std::min(max_batch, tokens - t);
#if !defined(__MUSA_BUILD__)
            auto launch = [&](auto width) {
                ov_saw_split<decltype(width)::value><<<dim3(kv_heads, splits), 256, 0, s>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks,
                    v_scales, score, heads, kv_heads, pos, at, room, c, first + t, first + tokens,
                    whole, scale, splits, stride);
            };
#endif
            if (c == 1) {
                const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / 64 + 1, score_stride / kRecord});
                const int rec_stride = skinny_splits * kRecord;
                const size_t offset = size_t(first + t) * heads * 256;
                const auto skinny = [&](auto exact) {
#if defined(__MUSA_BUILD__)
                    if (cold_dp4a)
                        ov_saw_skinny<decltype(exact)::value, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                            query + offset, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                            v_blocks, v_scales, score, kv_heads, pos, at, room,
                            whole ? first + tokens : first + t + 1, scale, skinny_splits, rec_stride, window, ring);
                    else
#endif
                        ov_saw_skinny<decltype(exact)::value, false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                            query + offset, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                            v_blocks, v_scales, score, kv_heads, pos, at, room,
                            whole ? first + tokens : first + t + 1, scale, skinny_splits, rec_stride, window, ring);
                };
                // Restored sink-only caches run exact scores; the long-context
                // path amortizes the packed query transform across keys.
                if (exact_saw || bound <= 128) skinny(std::true_type{});
                else skinny(std::false_type{});
#if defined(__MUSA_BUILD__)
                if (skinny_splits >= 8)
                    ov_saw_skinny_merge<4, 2><<<heads, 128, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
#else
                if (skinny_splits >= 32)
                    ov_saw_skinny_merge<4><<<heads, 256, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
#endif
                continue;
            }
#if !defined(__MUSA_BUILD__)
            if (c == 2) launch(std::integral_constant<int, 2>{});
            else launch(std::integral_constant<int, 4>{});
            ov_merge<<<dim3(heads, c), 256, 0, s>>>(score, output, heads, stride, first + t, splits, false);
#endif
        }
        return;
    }
    // A short context takes the launches the fp16 path takes, plus one inverse
    // rotation per output row (Turbo3V, Turbo4K3V, and SAW4K4V v2 all keep V in
    // the 128-pt Rademacher WHT rotated domain).
    if (!q8_values && heads == kv_heads * 8) {
        // The gate keeps its 4096-key ceiling: lifting it measured worse than the split
        // kernel it replaces (D11), so the scratch test below is a second filter, not
        // the only one.
        const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
        const int bound = at ? room : std::min(room, int(pos) + tokens);
        const int ld = bound > 0 ? bound : 1;
        const int per_token = heads * ld;
        if (bound > 0 && ld <= 4096 &&
            2 * int64_t(tokens) * per_token <= int64_t(heads) * int64_t(score_stride)) {
            float* wt = score + int64_t(tokens) * per_token;
            const int gx = std::min((ld + 7) / 8, 128);
            ov_score_fast<<<dim3(gx, kv_heads, tokens), dim3(256), 0, s>>>(
                query, k_codes, k_scales, score, heads, kv_heads, pos, at, room, tokens,
                first, whole, scale, ld, cid);
            ov_softmax_fast<<<dim3(heads, tokens), dim3(256), 0, s>>>(
                score, wt, heads, kv_heads, pos, at, room, tokens, first, whole, ld);
            // Splits buy the value stage its blocks back (four a token otherwise) while
            // the records stay a plain sum: one 258-float record a split a head.
            const int splits = std::min(std::max((ld + 127) / 128, 1), 8);
            const int stride = splits * kRecord;
            float* rec = wt + int64_t(tokens) * per_token;
            if (int64_t(tokens) * per_token * 2 + int64_t(tokens) * heads * stride <=
                int64_t(heads) * int64_t(score_stride)) {
                ov_value_split<<<dim3(kv_heads * 2, tokens, splits), dim3(512), 0, s>>>(
                    wt, v_blocks, rec, heads, kv_heads, pos, at, room, tokens, first, whole, ld,
                    splits, stride, v_scales, is_saw4);
                ov_value_merge<<<dim3(heads, tokens), dim3(256), 0, s>>>(rec, output, heads, stride,
                                                                        first, splits);
                ov_check("attend_split_k_decode");
                return;
            }
        }
        // Long contexts take one fused launch pair for Turbo3V, Turbo4K3V, and SAW-K4V4.
        if ((eff == KvCodec::kTurbo3V || eff == KvCodec::kTurbo4K3V || is_saw4) && bound > 4096) {
#if !defined(__MUSA_BUILD__)
            if ((eff == KvCodec::kTurbo3V || eff == KvCodec::kTurbo4K3V) &&
                heads == kv_heads * 8 && tokens >= 1) {
                const int skinny_splits =
                    std::min({kSkinnySplits, (bound - 1) / 64 + 1, score_stride / kRecord});
                if (skinny_splits >= 1) {
                    const int rec_stride = skinny_splits * kRecord;
                    for (int t = 0; t < tokens; ++t) {
                        const int ti = first + t;
                        const size_t offset = size_t(ti) * heads * 256;
                        const int delta = whole ? tokens : (ti + 1);
                        if (eff == KvCodec::kTurbo4K3V)
                            ov_turbo_skinny<true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                                query + offset, k_codes, k_scales, v_blocks, score, kv_heads, pos,
                                at, room, delta, scale, skinny_splits, rec_stride);
                        else
                            ov_turbo_skinny<false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                                query + offset, k_codes, k_scales, v_blocks, score, kv_heads, pos,
                                at, room, delta, scale, skinny_splits, rec_stride);
                        if (skinny_splits >= 32)
                            ov_saw_skinny_merge<4><<<heads, 256, 0, s>>>(
                                score, output + offset, rec_stride, skinny_splits);
                        else
                            ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(
                                score, output + offset, rec_stride, skinny_splits);
                    }
                    ov_check("attend_split_k_decode");
                    return;
                }
            }
#endif
            const int splits =
                std::min(std::max((bound + kFuseKeys - 1) / kFuseKeys, 1), kMaxSplits);
            const int stride = splits * kRecord;
            if (int64_t(tokens) * heads * stride <= int64_t(heads) * int64_t(score_stride)) {
                if (eff == KvCodec::kTurbo4K3V)
                    ov_fused_turbo3<true><<<dim3(kv_heads, tokens, splits), dim3(256), 0, s>>>(
                        query, k_codes, k_scales, v_blocks, score, heads, kv_heads, pos, at, room,
                        tokens, first, whole, scale, splits, stride, v_scales, false);
                else
                    ov_fused_turbo3<false><<<dim3(kv_heads, tokens, splits), dim3(256), 0, s>>>(
                        query, k_codes, k_scales, v_blocks, score, heads, kv_heads, pos, at, room,
                        tokens, first, whole, scale, splits, stride, v_scales, is_saw4);
                ov_merge<<<dim3(heads, tokens), dim3(256), 0, s>>>(score, output, heads, stride,
                                                                  first, splits, /*skip_wht=*/false);
                ov_check("attend_split_k_decode");
                return;
            }
        }
    }
    const OvPlan plan = ov_plan(at, pos, tokens, max_keys, score_stride, chunk);
    const int rec_stride = plan.splits * kRecord;
    const int cap = std::max(1, score_stride / rec_stride);
    for (int t0 = 0; t0 < tokens; t0 += cap) {
        const int c = std::min(cap, tokens - t0);
        const int t_first = first + t0;
        ov_split<<<dim3(plan.splits, kv_heads, c), dim3(256), 0, s>>>(
            query, k_codes, k_scales, v_blocks, score, heads, kv_heads, pos, whole, at,
            plan.room, rec_stride, t_first, tokens, plan.split_width, scale, q8_values,
            v_scales, cid);
        ov_merge<<<dim3(heads, c), dim3(256), 0, s>>>(
            score, output, heads, rec_stride, t_first, plan.splits, skip_wht);
    }
}

}  // namespace

// Head-major FP16 gathers for grouped BFLA prefill of kTurbo3V and kTurbo4K3V.
// Keeping them here avoids perturbing gemm_saw4.cuh contract-test line offsets.
namespace {
__global__ void ov_gather_q8_k_half(const int8_t* codes, const uint16_t* scales,
                                    const int* __restrict__ blocks, __half* out,
                                    int kv_heads, int n, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i >> 5, lane = i & 31;
    const int row = head / kv_heads;
    if (row >= n) return;
    const int kh = head % kv_heads;
    const int irow = first + row;
    const int key = blocks ? blocks[irow / bfla::kBlockSize] * bfla::kBlockSize + irow % bfla::kBlockSize : irow;
    const size_t src = size_t(key) * kv_heads + kh;
    const float scale = __half2float(__ushort_as_half(scales[src * 8 + (lane >> 2)]));
    const int8_t* kp = codes + src * 256 + lane * 8;
    const int dst = (kh * n + row) * 32 + lane;
#if defined(__CUDACC__) && !defined(__HIPCC__)
#pragma unroll
    for (int j = 0; j < 8; ++j)
        out[dst * 8 + j] = __float2half(float(kp[j]) * scale);
#else
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        result[j] = (_Float16)(float(kp[j]) * scale);
    reinterpret_cast<Half8*>(out)[dst] = result;
#endif
}

__global__ void ov_gather_turbo4_k_half(const uint8_t* codes, const int* __restrict__ blocks,
                                        __half* out, int kv_heads, int n, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i >> 5, lane = i & 31;
    const int row = head / kv_heads;
    if (row >= n) return;
    const int kh = head % kv_heads;
    const int irow = first + row;
    const int key = blocks ? blocks[irow / bfla::kBlockSize] * bfla::kBlockSize + irow % bfla::kBlockSize : irow;
    const size_t src = size_t(key) * kv_heads + kh;
    const uint8_t* blk = codes + (src * 2 + (lane >> 4)) * 66;
    uint16_t raw_scale;
    std::memcpy(&raw_scale, blk, sizeof(raw_scale));
    const float scale = __half2float(__ushort_as_half(raw_scale));
    const int sub = lane & 15;
    const int dst = (kh * n + row) * 32 + lane;
#if defined(__CUDACC__) && !defined(__HIPCC__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t byte = blk[2 + sub * 4 + j];
        out[dst * 8 + 2 * j] = __float2half(ov_centroids4[byte & 15u] * scale);
        out[dst * 8 + 2 * j + 1] = __float2half(ov_centroids4[byte >> 4] * scale);
    }
#else
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t byte = blk[2 + sub * 4 + j];
        result[2 * j] = (_Float16)(ov_centroids4[byte & 15u] * scale);
        result[2 * j + 1] = (_Float16)(ov_centroids4[byte >> 4] * scale);
    }
    reinterpret_cast<Half8*>(out)[dst] = result;
#endif
}

__global__ void ov_gather_turbo3_v_half(const uint8_t* v_blocks, const int* __restrict__ blocks,
                                        __half* out, int kv_heads, int n, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i >> 5, lane = i & 31;
    const int row = head / kv_heads;
    if (row >= n) return;
    const int kh = head % kv_heads;
    const int irow = first + row;
    const int key = blocks ? blocks[irow / bfla::kBlockSize] * bfla::kBlockSize + irow % bfla::kBlockSize : irow;
    const size_t src = size_t(key) * kv_heads + kh;
    const uint8_t* blk = v_blocks + (src * 2 + (lane >> 4)) * 50;
    uint16_t raw_norm;
    std::memcpy(&raw_norm, blk, sizeof(raw_norm));
    const float norm = __half2float(__ushort_as_half(raw_norm));
    const int sub = lane & 15;
    const uint8_t q0 = blk[2 + sub * 2];
    const uint8_t q1 = blk[2 + sub * 2 + 1];
    const uint8_t qh = blk[34 + sub];
    const int dst = (kh * n + row) * 32 + lane;
#if defined(__CUDACC__) && !defined(__HIPCC__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned idx0 = ((q0 >> (2 * j)) & 3u) | (((qh >> j) & 1u) << 2);
        const unsigned idx1 = ((q1 >> (2 * j)) & 3u) | (((qh >> (j + 4)) & 1u) << 2);
        out[dst * 8 + j] = __float2half(norm * ov_c3_alu(idx0));
        out[dst * 8 + j + 4] = __float2half(norm * ov_c3_alu(idx1));
    }
#else
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned idx0 = ((q0 >> (2 * j)) & 3u) | (((qh >> j) & 1u) << 2);
        const unsigned idx1 = ((q1 >> (2 * j)) & 3u) | (((qh >> (j + 4)) & 1u) << 2);
        result[j] = (_Float16)(norm * ov_c3_alu(idx0));
        result[j + 4] = (_Float16)(norm * ov_c3_alu(idx1));
    }
    reinterpret_cast<Half8*>(out)[dst] = result;
#endif
}
}  // namespace

int split_record_floats(int keys) { return ov_row_stride(keys); }
int saw_record_floats(int room) { return saw_splits(room, kSkinnySplits) * kRecord; }

void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int rows, bool whole, float scale,
                           int window, int ring, bool use_blas, void* blas,
                           float* score, size_t score_floats, void* work,
                           size_t work_halves, void* stream, bool k_turbo4,
                           const uint16_t* v_scales, KvCodec codec,
                           const KeySpan* spans, int num_spans, const bfla::DevicePlan* device_plan,
                           PrefillHalfGemm half_gemm, const bfla::GroupPlan* group_plan) {
    (void) use_blas;
    const KvCodec eff = ov_effective_codec(codec, k_turbo4);
    const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
    const bool is_turbo4 = (eff == KvCodec::kTurbo4K3V);
    const bool need_k_scales = !is_turbo4;
    const bool need_v_scales = is_saw4;
    if (!query || !k_codes || (need_k_scales && !k_scales) || !v_blocks ||
        (need_v_scales && !v_scales) || !output || !score ||
        rows <= 0 || heads <= 0 || heads > 65535 || kv_heads <= 0 ||
        heads % kv_heads != 0 || dim != 256 ||
        window < 0 || ring < 0 || pos < 0 || pos > INT_MAX - rows ||
        num_spans < 0 || (num_spans > 0 && (!spans || ring > 0)) ||
        (device_plan && (ring || window || whole || num_spans || rows > bfla::kQueryAlign ||
                         !device_plan->count || !device_plan->rows || device_plan->row_capacity != pos + rows)) ||
        (group_plan && (!half_gemm || device_plan || ring || window || whole || num_spans ||
                        rows > bfla::kQueryGroup || !group_plan->blocks || group_plan->keys <= 0))) {
        std::fprintf(stderr, "herd::turbo3::attend_prefill_turbo3: unsupported shape or invalid arguments\n");
        std::abort();
    }
    for (int i = 0; i < num_spans; ++i) {
        if (spans[i].k0 < 0 || spans[i].m <= 0 ||
            (i && int64_t(spans[i - 1].k0) + spans[i - 1].m > spans[i].k0)) {
            std::fprintf(stderr, "herd::turbo3: sparse key spans must be sorted and disjoint\n");
            std::abort();
        }
    }
    const int per = heads / kv_heads, width = kv_heads * dim;
    const int groups_per_row = width / 128;
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if ((is_saw4 || group_plan) && half_gemm && !device_plan && !num_spans && (!ring || is_saw4)) {
        // Unlike the legacy qres alias, all three operands share the whole
        // arena. Only the query/output tiles are fixed cost; K, scores and
        // weights divide the remaining storage without unused partitions.
        const int row_limit = std::min({bfla::kQueryGroup, 65535 / heads,
            int(score_floats / (size_t(heads) * (3 * dim + 16) + width))});
        if (!row_limit || (group_plan && row_limit < rows))
            throw std::invalid_argument("SAW4 half prefill scratch too small");
        for (int first = 0; first < rows;) {
            const int c = std::min(row_limit, rows - first);
            const int cols_rows = c * heads, cols = c * per;
            const size_t query_elements = size_t(cols_rows) * dim;
            float* og = score;
            float* top = og + query_elements;
            float* sum = top + cols_rows;
            float* shrink = sum + cols_rows;
            const size_t fixed = (query_elements + 3 * cols_rows + 3) & ~size_t(3);
            auto* q16 = reinterpret_cast<__half*>(score + fixed);
            float* scores = score + fixed + query_elements / 2;
            // K is dead after QK. Reuse its arena for FP16 weights and the
            // FP32 score arena for V once softmax has read the logits.
            const bool reuse = width <= 2 * cols_rows;
            const size_t halves_per_key = 2 * size_t(cols_rows) +
                (reuse ? std::max(width, cols_rows) : width + cols_rows);
            const int block = int((2 * (score_floats - fixed - 3) - query_elements) / halves_per_key);
            const int aligned_block = block >= bfla::kBlockSize ? block & ~(bfla::kBlockSize - 1) :
                block >= 8 ? block & ~7 : block;
            const int64_t last = whole ? pos + rows - 1 : -1;
            const int64_t p0 = pos + first;
            int eff_win = window;
            if (ring > 0) {
                const int max_causal_win = (rows < ring) ? (ring - rows + 1) : 1;
                eff_win = (eff_win > 0) ? std::min(eff_win, max_causal_win) : max_causal_win;
            }
            const int64_t lo = (eff_win > 0 && p0 >= eff_win) ? (p0 - eff_win + 1) : 0;
            const int n = group_plan ? group_plan->keys : int((whole ? last + 1 : p0 + c) - lo);
            const int* blocks = group_plan ? group_plan->blocks : nullptr;
            const int wave_blocks = (cols_rows + 3) / 4;
            if (is_saw4 || is_turbo4)
                ov_saw_half_columns<false, true><<<wave_blocks, 256, 0, s>>>(
                    query, q16, nullptr, nullptr, heads, per, cols, first);
            else
                ov_saw_half_columns<false, false><<<wave_blocks, 256, 0, s>>>(
                    query, q16, nullptr, nullptr, heads, per, cols, first);
            for (int k0 = 0; k0 < n;) {
                // Align the leading dimension for FP16 weight and KV vectors.
                // When ring > 0, split chunks at physical wrap boundaries so each gather stays contiguous in [0, ring).
                const int64_t key0 = lo + k0;
                const int phys_key0 = ring > 0 ? int(key0 % ring) : int(key0);
                const int ring_contig = ring > 0 ? (ring - phys_key0) : (n - k0);
                const int m = std::min({aligned_block, n - k0, ring_contig});
                const size_t score_cells = (size_t(m) * cols_rows + 3) & ~size_t(3);
                auto* kv16 = reinterpret_cast<__half*>(scores + score_cells);
                auto* weights16 = reuse ? kv16 : kv16 + size_t(m) * width;
                auto* v16 = reuse ? reinterpret_cast<__half*>(scores) : kv16;
                // Fuse when V can survive both QK and the softmax writes
                // without splitting the otherwise identical BLAS tile.
                const auto v_offset = 2 * (fixed + score_cells) + query_elements +
                    size_t(m) * (reuse ? std::max(width, cols_rows) : width + cols_rows);
                const bool fused = v_offset + size_t(m) * width <= 2 * score_floats;
                const auto* kc = reinterpret_cast<const uint8_t*>(k_codes);
                const int gather_grid = (m * kv_heads + 7) / 8;
                if (fused) {
                    auto* staged_v = reinterpret_cast<__half*>(score) + v_offset;
                    if (is_saw4) {
                        saw4_prefill_detail::launch_half_gather_kv(kc, k_scales, v_blocks, v_scales,
                            blocks, kv16, staged_v, kv_heads, m, phys_key0, s);
                    } else {
                        if (is_turbo4)
                            ov_gather_turbo4_k_half<<<gather_grid, 256, 0, s>>>(kc, blocks, kv16, kv_heads, m, phys_key0);
                        else
                            ov_gather_q8_k_half<<<gather_grid, 256, 0, s>>>(k_codes, k_scales, blocks, kv16, kv_heads, m, phys_key0);
                        ov_gather_turbo3_v_half<<<gather_grid, 256, 0, s>>>(v_blocks, blocks, staged_v, kv_heads, m, phys_key0);
                    }
                    v16 = staged_v;
                } else {
                    if (is_saw4)
                        saw4_prefill_detail::launch_half_gather<true>(kc, k_scales, blocks, kv16,
                            kv_heads, m, s, phys_key0, blocks != nullptr);
                    else if (is_turbo4)
                        ov_gather_turbo4_k_half<<<gather_grid, 256, 0, s>>>(kc, blocks, kv16, kv_heads, m, phys_key0);
                    else
                        ov_gather_q8_k_half<<<gather_grid, 256, 0, s>>>(k_codes, k_scales, blocks, kv16, kv_heads, m, phys_key0);
                }
                bool tiled = false;
#if defined(STRATA_HIP_ARCHS) && HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR == 17
                if constexpr (std::string_view(STRATA_HIP_ARCHS) == "gfx1030") {
                    // Full SAGE query groups dominate the HSS dispatch time.
                    // Keep the stock path for narrow groups and unaligned K/V tails.
                    tiled = heads == 16 && kv_heads == 2 && c == bfla::kQueryGroup && m >= 1024 && m % 32 == 0;
                    if (tiled)
                        saw4_prefill_detail::saw_half_gemm<true, 64><<<dim3((m + 63) / 64, cols / 64, kv_heads), 128, 0, s>>>(
                            m, cols, scale, false, kv16, q16, scores);
                }
#endif
                if (!tiled) half_gemm(blas, true, m, cols, dim, scale, kv16, dim, int64_t(m) * dim,
                    q16, dim, int64_t(cols) * dim, 0.f, scores, m, int64_t(cols) * m, kv_heads);
                ov_softmax_block_f32<<<cols_rows, 128, 0, s>>>(scores, m, m, key0, pos,
                    first, eff_win, c, per, last, top, sum, shrink, k0 == 0, nullptr, nullptr,
                    k0, false, weights16, blocks);
                if (k0) ov_scale<<<dim3(1, cols_rows), 256, 0, s>>>(og, shrink, dim);
                if (!fused) {
                    if (is_saw4)
                        saw4_prefill_detail::launch_half_gather<true>(v_blocks, v_scales, blocks, v16,
                            kv_heads, m, s, phys_key0, blocks != nullptr);
                    else
                        ov_gather_turbo3_v_half<<<gather_grid, 256, 0, s>>>(v_blocks, blocks, v16, kv_heads, m, phys_key0);
                }
#if defined(STRATA_HIP_ARCHS) && HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR == 17
                if (tiled)
                    saw4_prefill_detail::saw_half_gemm<false, 32><<<dim3(dim / 64, cols / 32, kv_heads), 128, 0, s>>>(
                        m, cols, 1.f, k0 != 0, v16, weights16, og);
                else
#endif
                    half_gemm(blas, false, dim, cols, m, 1.f, v16, dim, int64_t(m) * dim,
                    weights16, m, int64_t(cols) * m, k0 ? 1.f : 0.f, og, dim, int64_t(cols) * dim, kv_heads);
                k0 += m;
            }
            ov_saw_half_columns<true><<<wave_blocks, 256, 0, s>>>(
                og, nullptr, output, sum, heads, per, cols, first);
            first += c;
        }
        ov_check("attend_prefill_turbo3");
        return;
    }
    const size_t qres = prefill_reserve_floats(heads, dim);
    const size_t cells = (score_floats > qres ? score_floats - qres : 0) & ~size_t(3);
    if (cells < size_t(heads) * 4) {
        std::fprintf(stderr, "herd::turbo3::attend_prefill_turbo3: score_floats %zu is too small\n", score_floats);
        std::abort();
    }
    float* qg32 = score + cells;
    const long long last = whole ? pos + rows - 1 : -1;
    (void) work;
    (void) work_halves;
    const bool map_spans = num_spans > 1 && (is_saw4 || is_turbo4);
    const size_t rows_cap =
        (qres - (map_spans ? kMapRows + 3 : 3)) / (size_t(2) * heads * dim + size_t(3) * heads);
    for (int first = 0, c = 0; first < rows; first += c) {
        c = int(std::min({size_t(rows - first), size_t(65535 / heads), cells / (size_t(heads) * 4),
                          std::max<size_t>(16, (size_t(8) << 20) / (size_t(heads) * dim * sizeof(float))),
                          rows_cap}));
        const long long p0 = pos + first;
        int eff_win_fb = window;
        if (ring > 0) {
            const int max_causal_win = (rows < ring) ? (ring - rows + 1) : 1;
            eff_win_fb = (eff_win_fb > 0) ? std::min(eff_win_fb, max_causal_win) : max_causal_win;
        }
        const long long lo0 = eff_win_fb > 0 && p0 >= eff_win_fb ? p0 - eff_win_fb + 1 : 0;
        const int n_keys = int((whole ? last : p0 + c - 1) - lo0) + 1;
        const size_t cols_rows = size_t(c) * heads;
        float* og = qg32 + cols_rows * dim;
        float* top = og + cols_rows * dim;
        float* sum = top + cols_rows;
        float* shrink = sum + cols_rows;
        auto* mapped_rows = reinterpret_cast<int*>(shrink + cols_rows);
        const long long cols = (long long) c * per;
        ov_group_f32<<<dim3((dim + 255) / 256, unsigned(cols_rows)), dim3(256), 0, s>>>(
            query + size_t(first) * heads * dim, qg32, dim, heads, kv_heads, c);
        // Each rotated codec applies its own exported analysis operator, so the frame
        // the query lands in is the same one its store wrote, by construction rather
        // than by assuming the two implementations stay bit-identical.
        if (is_saw4) {
            herd::saw4::rotate_query_h128(qg32, dim, int(cols_rows), stream);
        } else if (is_turbo4) {
            herd::turbo4::rotate_query(qg32, dim, int(cols_rows), stream);
        }
        const int fit = int(std::min(cells / cols_rows, size_t(INT_MAX)));
        const int block = fit >= 16 ? fit & ~15 : fit & ~3;
        // The planner knows the exact finite support size before launching. In
        // the non-finite case the same prefix of the identity map goes through
        // HSS, followed by the device-gated packed remainder. Neither route
        // requires a device count on the host or multiplies padded keys.
        const int half_rows = is_saw4 && device_plan && half_gemm ?
            std::min(n_keys, device_plan->sparse_rows) : 0;
        const size_t query_elements = cols_rows * dim;
        const size_t group_end = (cols_rows * (2 * dim + 3) + 3) & ~size_t(3);
        const size_t free_halves = 2 * (qres - group_end);
        const int half_block = half_rows > 0 && free_halves > query_elements ?
            int(std::min<size_t>(block, (free_halves - query_elements) / (width + cols_rows))) : 0;
        auto* q16 = reinterpret_cast<__half*>(qg32 + group_end);
        auto* kv16 = half_block ? q16 + query_elements : nullptr;
        if (half_block)
            ov_to_half<<<(query_elements + 255) / 256, 256, 0, s>>>(qg32, q16, int(query_elements));

        auto run_half_subblock = [&](int k0, int m) {
            auto* weights16 = kv16 + size_t(m) * width;
            const int* mapping = device_plan->rows + k0;
            const auto* kc = reinterpret_cast<const uint8_t*>(k_codes);
            saw4_prefill_detail::launch_half_gather(kc, k_scales, mapping, kv16, kv_heads, m, s);
            half_gemm(blas, true, m, int(cols), dim, scale, kv16, width, dim,
                q16, dim, cols * dim, 0.f, score, m, cols * m, kv_heads);
            ov_softmax_block_f32<<<unsigned(cols_rows), 128, 0, s>>>(score, m, m, 0, pos,
                first, window, c, per, last, top, sum, shrink, k0 == 0, mapping, nullptr, 0, false, weights16);
            if (k0)
                ov_scale<<<dim3((dim + 255) / 256, unsigned(cols_rows)), 256, 0, s>>>(og, shrink, dim);
            saw4_prefill_detail::launch_half_gather(v_blocks, v_scales, mapping, kv16, kv_heads, m, s);
            half_gemm(blas, false, dim, int(cols), m, 1.f, kv16, width, dim,
                weights16, m, cols * m, k0 == 0 ? 0.f : 1.f, og, dim, cols * dim, kv_heads);
        };

        auto run_key_subblock = [&](int k0, int m, bool first_iter, const int* mapping = nullptr) {
            const int* retained = device_plan ? device_plan->count : nullptr;
            const long long row = ring > 0 ? (lo0 + k0) % ring : lo0 + k0;
            const int mp = (m + 3) & ~3;
            if (is_saw4) {
                launch_gemm_saw4_keys(reinterpret_cast<const uint8_t*>(k_codes), k_scales, qg32,
                                      score, m, int(cols), dim, kv_heads, int(row), dim, mp,
                                      scale, s, mapping, retained, k0, half_block != 0);
            } else if (is_turbo4) {
                herd::turbo4::prefill_gemm::ArgsKeys4 ah{};
                ah.blocks = reinterpret_cast<const unsigned char*>(k_codes);
                ah.row0 = row;
                ah.width = width;
                ah.dim = dim;
                ah.rb = groups_per_row * 66;
                ah.B = qg32;
                ah.b_stride = cols * dim;
                ah.ldb = dim;
                ah.C = score;
                ah.c_stride = cols * mp;
                ah.ldc = mp;
                ah.M = m;
                ah.N = int(cols);
                ah.K = dim;
                ah.alpha = scale;
                ah.accumulate = 0;
                ah.rows = mapping;
                herd::turbo4::prefill_gemm::launch_gemm_turbo4_keys(ah, kv_heads, stream);
            } else if (retained) {
                ov_score_mapped_q8<<<dim3((m + 7) / 8, int(cols), kv_heads), 256, 0, s>>>(
                    k_codes, k_scales, qg32, score, mapping, retained, k0, m, mp, int(cols), kv_heads, scale);
            } else {
#if defined(__MUSA_BUILD__)
                // Upstream hip_prefill_gemm::gemm_q8 uses 33792 B static SMEM (> 28672 B mp_21 cap).
                ov_score_mapped_q8<<<dim3((m + 7) / 8, int(cols), kv_heads), 256, 0, s>>>(
                    k_codes, k_scales, qg32, score, nullptr, nullptr, 0, m, mp, int(cols), kv_heads, scale, row);
#else
                hip_prefill_gemm::Args as{};
                as.codes = k_codes;
                as.scales = k_scales;
                as.row0 = row;
                as.width = width;
                as.dim = dim;
                as.B = qg32;
                as.b_stride = cols * dim;
                as.ldb = dim;
                as.C = score;
                as.c_stride = cols * mp;
                as.ldc = mp;
                as.M = m;
                as.N = int(cols);
                as.K = dim;
                as.alpha = scale;
                as.accumulate = 0;
                hip_prefill_gemm::gemm_q8<true><<<dim3((int(cols) + 127) / 128, (m + 127) / 128, kv_heads),
                                                 dim3(256), 0, s>>>(as);
#endif
            }
            ov_softmax_block_f32<<<dim3(unsigned(c * heads)), dim3(128), 0, s>>>(
                score, m, mp, lo0 + k0, pos, first, eff_win_fb, c, per, last,
                top, sum, shrink, first_iter, mapping, retained, k0, !is_saw4);
            if (!first_iter)
                ov_scale<<<dim3((dim + 255) / 256, unsigned(c * heads)), dim3(256), 0, s>>>(og, shrink, dim);
            if (is_saw4) {
                launch_gemm_saw4_values(v_blocks, v_scales, score, og, dim, int(cols), m,
                                        kv_heads, int(row), mp, dim, first_iter ? 0 : 1, s, mapping, retained, k0);
            } else {
                prefill_gemm::ArgsValues av{};
                av.blocks = v_blocks;
                av.row0 = row;
                av.width = width;
                av.dim = dim;
                av.rb = groups_per_row * 50;
                av.B = score;
                av.b_stride = cols * mp;
                av.ldb = mp;
                av.C = og;
                av.c_stride = cols * dim;
                av.ldc = dim;
                av.M = dim;
                av.N = int(cols);
                av.K = m;
                av.alpha = 1.0f;
                av.accumulate = first_iter ? 0 : 1;
                av.rows = mapping;
                prefill_gemm::gemm_turbo3_values<<<dim3((int(cols) + 127) / 128, (dim + 127) / 128, kv_heads),
                                                        dim3(256), 0, s>>>(av);
            }
            ov_check("attend_prefill_turbo3");
        };

        bool ran_sparse = false;
        if (device_plan) {
            int k0 = 0;
            if (half_block) {
                for (; k0 < half_rows;) {
                    const int m = std::min(half_block, half_rows - k0);
                    run_half_subblock(k0, m);
                    k0 += m;
                }
            }
            for (; k0 < n_keys;) {
                const int m = std::min(block, n_keys - k0);
                run_key_subblock(k0, m, k0 == 0, device_plan->rows + k0);
                k0 += m;
            }
            ran_sparse = true;
        } else if (num_spans > 0) {
            bool first_iter = true;
            SparseRows map{};
            int mapped = 0;
            const int limit = std::min(block, kMapRows);
            auto flush_map = [&] {
                if (!mapped) return;
                if (map.count == 1) {
                    run_key_subblock(int(map.runs[0].k0 - lo0), mapped, first_iter);
                } else {
                    ov_map_rows<<<dim3((mapped + 255) / 256), dim3(256), 0, s>>>(mapped_rows, mapped, map);
                    run_key_subblock(0, mapped, first_iter, mapped_rows);
                }
                first_iter = false;
                map.count = 0;
                mapped = 0;
            };
            for (int si = 0; si < num_spans; ++si) {
                const int sk0 = spans[si].k0;
                if (sk0 >= n_keys) break;
                const int sm_total = std::min(spans[si].m, n_keys - sk0);
                if (map_spans) {
                    for (int off = 0; off < sm_total;) {
                        const int m = std::min(limit - mapped, sm_total - off);
                        mapped += m;
                        map.runs[map.count++] = {int(lo0 + sk0 + off), mapped};
                        off += m;
                        if (mapped == limit || map.count == int(std::size(map.runs))) flush_map();
                    }
                    continue;
                }
                for (int off = 0, m = 0; off < sm_total; off += m) {
                    const int k0 = sk0 + off;
                    const long long row = ring > 0 ? (lo0 + k0) % ring : lo0 + k0;
                    m = int(std::min<long long>(std::min<long long>(block, sm_total - off),
                                                ring > 0 ? ring - row : sm_total - off));
                    if (m < 1) m = 1;
                    run_key_subblock(k0, m, first_iter);
                    first_iter = false;
                }
            }
            flush_map();
            ran_sparse = !first_iter;
        }
        if (!ran_sparse) {
            for (int k0 = 0, m = 0; k0 < n_keys; k0 += m) {
                const long long row = ring > 0 ? (lo0 + k0) % ring : lo0 + k0;
                m = int(std::min<long long>(std::min<long long>(block, n_keys - k0),
                                            ring > 0 ? ring - row : n_keys));
                if (m < 1) m = 1;
                run_key_subblock(k0, m, k0 == 0);
            }
        }
        ov_finish<<<dim3(unsigned(cols) * unsigned(kv_heads)), dim3(256), 0, s>>>(
            og, sum, output, dim, heads, per, int(cols), first);
        ov_check("attend_prefill_turbo3");
    }
}

#if defined(__MUSA_BUILD__)
static void ov_launch_saw4_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* output, int heads, int kv_heads,
    int64_t pos, int tokens, bool whole, float scale, void* stream,
    float* score, int score_stride,
    const long long* at, int max_keys, bool exact_saw,
    const float* qg_gate = nullptr, void* ph128_out = nullptr,
    bool* out_ph128_done = nullptr);
#endif

void attend_split_k_decode(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int tokens, bool whole, float scale,
                           void* stream, bool q8_values, float* score,
                           int chunk, int score_stride,
                           const long long* at, int max_keys, bool k_turbo4,
                           const uint16_t* v_scales, KvCodec codec, bool exact_saw,
                           const uint16_t* hot_k, const uint16_t* hot_v,
                           int window, int ring) {
#if !defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
    if (q8_values) { std::fprintf(stderr, "Q8 values require a diagnostic build\n"); std::abort(); }
#endif
    const KvCodec eff = ov_effective_codec(codec, k_turbo4);
    const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
    const bool is_turbo4 = (eff == KvCodec::kTurbo4K3V);
    if (!query || !k_codes || (!is_turbo4 && !k_scales) || !v_blocks ||
        (is_saw4 && (!v_scales || q8_values)) || !output || !score || tokens <= 0 ||
        heads <= 0 || kv_heads <= 0 || dim != 256 || heads % kv_heads != 0 ||
        heads / kv_heads < 1 || heads / kv_heads > kHeadsPerKvMax || score_stride < kRecord ||
        (!at && pos < 0) || (at && max_keys <= 0) ||
        (!at && max_keys > 0 && ring <= 0 && int64_t(pos) + tokens > int64_t(max_keys))) {
        std::fprintf(stderr,
                     "herd::turbo3::attend_split_k_decode: unsupported shape or invalid arguments"
                     " (q=%d k=%d ks=%d v=%d vs=%d o=%d s=%d tok=%d heads=%d kv=%d dim=%d per=%d ss=%d"
                     " at=%d max_keys=%d codec=%d q8=%d)\n",
                     query != nullptr, k_codes != nullptr, k_scales != nullptr, v_blocks != nullptr,
                     v_scales != nullptr, output != nullptr, score != nullptr, tokens, heads, kv_heads, dim,
                     kv_heads > 0 ? heads / kv_heads : -1, score_stride, at != nullptr, max_keys,
                     int(eff), int(q8_values));
        std::abort();
    }
#if defined(__MUSA_BUILD__)
    if (hot_k && hot_v && is_saw4 && heads == kv_heads * 8 && !q8_values && window <= 0 && ring <= 0) {
        ov_launch_saw4_hot_tail_musa(query, k_codes, k_scales, v_blocks, v_scales,
                                     hot_k, hot_v, output, heads, kv_heads, pos, tokens,
                                     whole, scale, stream, score, score_stride, at, max_keys,
                                     exact_saw);
        return;
    }
#else
    (void) hot_k;
    (void) hot_v;
#endif
    ov_launch_split(query, k_codes, k_scales, v_blocks, output, heads, kv_heads, pos, tokens,
                    whole, scale, stream, q8_values, score, score_stride, at, max_keys, chunk, 0,
                    v_scales, eff, exact_saw, window, ring);
    ov_check("attend_split_k_decode");
}

void attend_selected_turbo3(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                            const uint8_t* v_blocks, const uint16_t* v_scales, KvCodec codec,
                            const int32_t* ids, const int32_t* counts, int capacity,
                            float* output, int heads, int kv_heads, int tokens, float scale,
                            float* score, size_t score_floats, void* stream,
                            int split_room_hint) {
    if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || heads / kv_heads > kHeadsPerKvMax ||
        capacity <= 0 || tokens <= 0 || score_floats < size_t(heads) * kRecord)
        throw std::invalid_argument("TurboQuant selected attention: invalid shape or insufficient scratch");
    const auto st = reinterpret_cast<hipStream_t>(stream);
#if defined(__MUSA_BUILD__)
    if (codec == KvCodec::kSaw4K4V && v_scales && heads == kv_heads * 8) {
#else
    if (codec == KvCodec::kSaw4K4V && v_scales && heads % kv_heads == 0 && heads / kv_heads <= 8) {
#endif
        (void)split_room_hint;
        const int eff_room = capacity;
        const int splits = int(std::min<size_t>(saw_splits(eff_room, kSkinnySplits), score_floats / heads / kRecord));
        const int stride = splits * kRecord;
        const int chunk = int(std::min<size_t>(tokens, score_floats / heads / stride));
        for (int first = 0; first < tokens; first += chunk) {
            const int n = std::min(chunk, tokens - first);
#if defined(__MUSA_BUILD__)
            if (ov_musa_qsa_cold_dp4a_enabled()) {
                ov_saw_selected<true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    ids, counts, capacity, score, heads, kv_heads, first, splits, stride, scale);
            } else
#endif
            {
                ov_saw_selected<false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    ids, counts, capacity, score, heads, kv_heads, first, splits, stride, scale);
            }
            if (splits >= 32)
#if defined(__MUSA_BUILD__)
                ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
#else
                ov_saw_selected_merge<4><<<dim3(heads, n), 256, 0, st>>>(score, output, heads, stride, first, splits);
#endif
            else
#if defined(__MUSA_BUILD__)
                ov_saw_selected_merge<1><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
#else
                ov_saw_selected_merge<1><<<dim3(heads, n), 64, 0, st>>>(score, output, heads, stride, first, splits);
#endif
        }
        ov_check("attend_selected_turbo3");
        return;
    }
    const int splits = int(std::min<size_t>(ov_splits_for(capacity), score_floats / heads / kRecord));
    const int stride = splits * kRecord;
    const int split_width = (capacity + splits - 1) / splits;
    const int chunk = int(std::min<size_t>(tokens, score_floats / heads / stride));
    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        ov_split_selected<<<dim3(splits, kv_heads, n), 256, 0, st>>>(query, k_codes, k_scales,
            v_blocks, v_scales, int(codec), ids, counts, capacity, score,
            heads, kv_heads, stride, first, split_width, scale);
        ov_merge<<<dim3(heads, n), 256, 0, st>>>(score, output, heads, stride, first, splits, false);
    }
    ov_check("attend_selected_turbo3");
}

int saw_split_count(int room) { return saw_splits(room, kSkinnySplits); }

void attend_saw4_device(const Turbo3SeqsRow* rows, int slots, int width, int splits,
                        int kv_heads, float scale, void* stream) {
    ov_launch_saw_seqs(rows, slots, width, splits, kv_heads, scale, reinterpret_cast<hipStream_t>(stream));
    ov_check("attend_saw4_device");
}

void attend_seqs_turbo3(const Turbo3Seqs& seqs, int dim, int heads,
