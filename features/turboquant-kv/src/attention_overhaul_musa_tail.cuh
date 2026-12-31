#if defined(__MUSA_BUILD__)
static inline constexpr bool ov_musa_qsa_fuse_merge_enabled() noexcept { return false; }
static inline constexpr bool ov_musa_qsa_split_coldhot_enabled() noexcept { return false; }

static uint32_t* ov_musa_qsa_done_cnt(int slots, void* stream, bool do_free = false, int free_dev = -1) {
    static std::atomic<uint32_t*> g_buf[8]{};
    static std::mutex g_mu;
    if (do_free) {
        if (free_dev < 0 || free_dev >= 8) return nullptr;
        std::lock_guard<std::mutex> lock(g_mu);
        uint32_t* p = g_buf[free_dev].exchange(nullptr, std::memory_order_acq_rel);
        if (!p) return nullptr;
        int prev_dev = 0;
        const bool got = (hipGetDevice(&prev_dev) == hipSuccess);
        if (got && prev_dev != free_dev) (void)hipSetDevice(free_dev);
        (void)hipFree(p);
        (void)hipGetLastError();
        if (got && prev_dev != free_dev) (void)hipSetDevice(prev_dev);
        return nullptr;
    }
    if (slots <= 0 || slots > kMusaQsaDoneMaxSlots) return nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return nullptr;
    uint32_t* p = g_buf[dev].load(std::memory_order_acquire);
    if (p) return p;

    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(st, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        return nullptr;  // Fail-closed: never allocate during MUSA Graph capture.
    }

    std::lock_guard<std::mutex> lock(g_mu);
    p = g_buf[dev].load(std::memory_order_acquire);
    if (p) return p;

    void* raw = nullptr;
    constexpr size_t kBytes =
        size_t(kMusaQsaDoneMaxSlots) * size_t(kMusaQsaDoneStride) * sizeof(uint32_t);  // 4096 B
    if (hipMalloc(&raw, kBytes) != hipSuccess || !raw) return nullptr;
    if (hipMemsetAsync(raw, 0, kBytes, st) != hipSuccess || hipStreamSynchronize(st) != hipSuccess) {
        (void)hipFree(raw);
        return nullptr;
    }
    p = static_cast<uint32_t*>(raw);
    g_buf[dev].store(p, std::memory_order_release);
    return p;
}

extern "C" __attribute__((visibility("default"))) void herd_musa_prewarm_qsa_done_cnt(void* stream) noexcept {
    (void)stream;  // No-op now: two-stage merge allocates no arrival pool; symbol kept for callers.
}

extern "C" __attribute__((visibility("default"))) void herd_musa_free_qsa_done_cnt(int dev) noexcept {
    (void)ov_musa_qsa_done_cnt(0, nullptr, /*do_free=*/true, dev);
}

static inline constexpr bool ov_musa_qsa_qr_smem_enabled() noexcept { return false; }

// Wave M5-A3b + Wave M10-M1 + Wave X3 (B1): Configurable split step for QSA skinny window/single-token attention.
// When HERD_MUSA_QSA_SPLIT_STEP is explicitly set, returns clamped value in [16, 4096] (strict fixed step,
// unlocking 16/24/32 fine-grained splits on short contexts without KV amplification);
// when unset/invalid/non-positive, returns 0 sentinel to engage CF-04 32-MP adaptive splitting below.
static inline int ov_musa_qsa_split_step() {
    static const int step = herd::env_positive_int_clamped("HERD_MUSA_QSA_SPLIT_STEP", 0, 16, 4096);
    return step;
}

static inline int ov_musa_qsa_calc_splits(int bound, int tokens, int kv_heads,
                                          int env_step, int max_splits) {
    (void)tokens;
    (void)kv_heads;
    if (max_splits <= 1) return 1;
    if (env_step > 0) {
        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
}

static inline constexpr int ov_musa_qsa_direct_qgroups() noexcept { return 1; }

static inline int ov_musa_qsa_direct_max_keys() {
    static const int max_k = herd::env_positive_int_clamped("HERD_MUSA_QSA_DIRECT_MAX_KEYS", 2048, 64, 4096);
    return max_k;
}

static inline constexpr int ov_musa_qsa_shared_kv2_mode() noexcept { return 0; }

static inline bool ov_try_launch_saw4_window2_hot(
    const float* query, const uint8_t* kc_u8, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v, float* score,
    int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int tokens, bool whole, float scale,
    int skinny_splits, int rec_stride, bool qr_smem, hipStream_t s) {
    const int mode = ov_musa_qsa_shared_kv2_mode();
    if (mode <= 0 || qr_smem || tokens < 2 || (tokens & 1) != 0 || skinny_splits < 2) {
        return false;
    }
    const int pairs = tokens >> 1;
    if (mode != 2 && (kv_heads * skinny_splits * pairs) < 32) {
        return false;
    }
    if (ov_musa_qsa_cold_dp4a_enabled()) {
        ov_saw_skinny_window2_hot<true><<<dim3(kv_heads, skinny_splits, pairs), 256, 0, s>>>(
            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
    } else {
        ov_saw_skinny_window2_hot<<<dim3(kv_heads, skinny_splits, pairs), 256, 0, s>>>(
            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
    }
    return true;
}

static void ov_launch_saw4_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* output, int heads, int kv_heads,
    int64_t pos, int tokens, bool whole, float scale, void* stream,
    float* score, int score_stride,
    const long long* at, int max_keys, bool exact_saw,
    const float* qg_gate, void* ph128_out,
    bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    if (!hot_k || !hot_v) {
        attend_split_k_decode(query, k_codes, k_scales, v_blocks, output, 256, heads, kv_heads,
                              pos, tokens, whole, scale, stream, false, score, 0, score_stride,
                              at, max_keys, false, v_scales, KvCodec::kSaw4K4V, exact_saw);
        return;
    }
    if (!query || !k_codes || !k_scales || !v_blocks || !v_scales || !output || !score ||
        tokens <= 0 || heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8 ||
        score_stride < kRecord || (!at && pos < 0) || (at && max_keys <= 0)) {
        std::fprintf(stderr, "herd::saw4::attend_saw4_hot_tail_musa: invalid arguments\n");
        std::abort();
    }
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const auto* kc_u8 = reinterpret_cast<const uint8_t*>(k_codes);
    const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
    const int bound = std::max(1, at ? room : int(pos + tokens));
    const int split_step = ov_musa_qsa_split_step();
    const bool fuse_on = ov_musa_qsa_fuse_merge_enabled();
    const bool split_ch = ov_musa_qsa_split_coldhot_enabled();
    const bool qr_smem = ov_musa_qsa_qr_smem_enabled();
    const bool cold_dp4a = ov_musa_qsa_cold_dp4a_enabled() && !qr_smem;
    const bool dual_256t = ov_musa_qsa_256t_dual_enabled();
    const bool direct_qg4 = (ov_musa_qsa_direct_qgroups() == 4) && (bound <= ov_musa_qsa_direct_max_keys());
    if (tokens >= 2 && tokens <= 8) {
        if (direct_qg4) {
            ov_saw_skinny_window_hot_qg4<<<dim3(kv_heads * 4, 1, tokens), 128, 0, s>>>(
                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v,
                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, output);
            ov_check("attend_saw4_hot_tail_musa");
            return;
        }
        const int max_win_splits = std::min(kSkinnySplits, score_stride / (tokens * kRecord));
        const int skinny_splits = (max_win_splits >= 1)
            ? ov_musa_qsa_calc_splits(bound, tokens, kv_heads, split_step, max_win_splits)
            : 0;
        if (skinny_splits >= 1) {
            const int rec_stride = skinny_splits * kRecord;
            if (skinny_splits == 1) {
                if (qr_smem)
                    ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, true><<<dim3(kv_heads, 1, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, 1, rec_stride,
                        output, nullptr);
                else if (cold_dp4a)
                    ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false, true><<<dim3(kv_heads, 1, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, 1, rec_stride,
                        output, nullptr);
                else if (dual_256t)
                    ov_saw_skinny_window_hot_256t_dual<QsaFuseMode::kDirectSplit1><<<dim3(kv_heads, 1, tokens), 256, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, 1, rec_stride,
                        output);
                else
                    ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<dim3(kv_heads, 1, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, 1, rec_stride,
                        output, nullptr);
            } else {
                if (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits) {
                    if (qr_smem)
                        if (split_ch) {
                        ov_saw_skinny_window_hot_cold<QsaFuseMode::kFusedMulti, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        ov_saw_skinny_window_hot_hot<QsaFuseMode::kFusedMulti, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                            output, nullptr);
                        } else
                        ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                            output, nullptr);
                    else if (cold_dp4a)
                        if (split_ch) {
                        ov_saw_skinny_window_hot_cold<QsaFuseMode::kFusedMulti, false, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        ov_saw_skinny_window_hot_hot<QsaFuseMode::kFusedMulti, false, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                            output, nullptr);
                        } else
                        ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                            output, nullptr);
                    else
                        if (split_ch) {
                        ov_saw_skinny_window_hot_cold<QsaFuseMode::kFusedMulti, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        ov_saw_skinny_window_hot_hot<QsaFuseMode::kFusedMulti, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                            output, nullptr);
                        } else
                        ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                            output, nullptr);
                    ov_saw_skinny_fuse_merge_window<<<dim3(kv_heads, tokens), 128, 0, s>>>(
                        score, output, heads, 0, rec_stride, skinny_splits, tokens);
                } else {
                    if (!ov_try_launch_saw4_window2_hot(
                            query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                            heads, kv_heads, pos, at, room, tokens, whole, scale,
                            skinny_splits, rec_stride, qr_smem, s)) {
                        if (qr_smem)
                        if (split_ch) {
                            ov_saw_skinny_window_hot_cold<QsaFuseMode::kSplit, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                            ov_saw_skinny_window_hot_hot<QsaFuseMode::kSplit, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        } else
                            ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        else if (cold_dp4a)
                        if (split_ch) {
                            ov_saw_skinny_window_hot_cold<QsaFuseMode::kSplit, false, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                            ov_saw_skinny_window_hot_hot<QsaFuseMode::kSplit, false, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        } else
                            ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        else
                        if (split_ch) {
                            ov_saw_skinny_window_hot_cold<QsaFuseMode::kSplit, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                            ov_saw_skinny_window_hot_hot<QsaFuseMode::kSplit, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        } else if (dual_256t)
                            ov_saw_skinny_window_hot_256t_dual<QsaFuseMode::kSplit><<<dim3(kv_heads, skinny_splits, tokens), 256, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                        else
                            ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                                query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                                heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                    }
                    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);
                    if (skinny_splits >= 8)
                        ov_saw_skinny_merge_window<4, 2><<<dim3(heads, tokens), 128, 0, s>>>(
                            score, output, heads, 0, rec_stride, skinny_splits,
                            do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
                    else
                        ov_saw_skinny_merge_window<1><<<dim3(heads, tokens), 64, 0, s>>>(
                            score, output, heads, 0, rec_stride, skinny_splits,
                            do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
                    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
                }
            }
            ov_check("attend_saw4_hot_tail_musa");
            return;
        }
    }
    for (int t = 0; t < tokens; ++t) {
        const size_t offset = size_t(t) * size_t(heads) * 256u;
        const int delta = whole ? tokens : (t + 1);
        if (direct_qg4) {
            ov_saw_skinny_hot_qg4<<<dim3(kv_heads * 4, 1), 128, 0, s>>>(
                query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v,
                kv_heads, pos, at, room, delta, scale, output + offset);
            continue;
        }
        const int max_s_splits = std::max(1, std::min(kSkinnySplits, score_stride / kRecord));
        const int skinny_splits = ov_musa_qsa_calc_splits(bound, 1, kv_heads, split_step, max_s_splits);
        const int rec_stride = skinny_splits * kRecord;
        if (skinny_splits == 1) {
            if (qr_smem)
                ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, true><<<dim3(kv_heads, 1), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, 1, rec_stride,
                    output + offset, nullptr);
            else if (cold_dp4a)
                ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, false, true><<<dim3(kv_heads, 1), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, 1, rec_stride,
                    output + offset, nullptr);
            else if (dual_256t)
                ov_saw_skinny_hot_256t_dual<QsaFuseMode::kDirectSplit1><<<dim3(kv_heads, 1), 256, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, 1, rec_stride,
                    output + offset);
            else
                ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, false><<<dim3(kv_heads, 1), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, 1, rec_stride,
                    output + offset, nullptr);
        } else {
            if (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits &&
                !(tokens == 1 && qg_gate != nullptr && ph128_out != nullptr)) {
                if (qr_smem)
                    ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                        query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride,
                        output + offset, nullptr);
                else if (cold_dp4a)
                    ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, false, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                        query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride,
                        output + offset, nullptr);
                else
                    ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                        query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride,
                        output + offset, nullptr);
                ov_saw_skinny_fuse_merge_window<<<dim3(kv_heads, 1), 128, 0, s>>>(
                    score, output + offset, heads, 0, rec_stride, skinny_splits, 1);
            } else {
                if (qr_smem)
                    ov_saw_skinny_hot<QsaFuseMode::kSplit, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                        query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride);
                else if (cold_dp4a)
                    ov_saw_skinny_hot<QsaFuseMode::kSplit, false, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                        query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride);
                else if (dual_256t)
                    ov_saw_skinny_hot_256t_dual<QsaFuseMode::kSplit><<<dim3(kv_heads, skinny_splits), 256, 0, s>>>(
                        query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride);
                else
                    ov_saw_skinny_hot<QsaFuseMode::kSplit, false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                        query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride);
                const bool do_ph128_1 = (tokens == 1 && qg_gate != nullptr && ph128_out != nullptr);
                if (skinny_splits >= 8)
                    ov_saw_skinny_merge<4, 2><<<heads, 128, 0, s>>>(
                        score, output + offset, rec_stride, skinny_splits,
                        do_ph128_1 ? qg_gate : nullptr, do_ph128_1 ? ph128_out : nullptr,
                        heads, 1, 0);
                else
                    ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(
                        score, output + offset, rec_stride, skinny_splits,
                        do_ph128_1 ? qg_gate : nullptr, do_ph128_1 ? ph128_out : nullptr,
                        heads, 1, 0);
                if (do_ph128_1 && out_ph128_done) *out_ph128_done = true;
            }
        }
    }
    ov_check("attend_saw4_hot_tail_musa");
}

static void ov_launch_saw4_selected_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    const int32_t* ids, const int32_t* counts, int capacity,
    int64_t total_pos, int total_rows, const long long* at,
    float* output, int heads, int kv_heads, int tokens, float scale,
    float* score, size_t score_floats, void* stream,
    const float* qg_gate = nullptr, void* ph128_out = nullptr,
    bool* out_ph128_done = nullptr, int split_room_hint = -1) {
    if (out_ph128_done) *out_ph128_done = false;
    if (!hot_k || !hot_v) {
        attend_selected_turbo3(query, k_codes, k_scales, v_blocks, v_scales, KvCodec::kSaw4K4V,
                               ids, counts, capacity, output, heads, kv_heads, tokens, scale,
                               score, score_floats, stream, split_room_hint);
        return;
    }
    if (heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8 ||
        capacity <= 0 || tokens <= 0 || score_floats < size_t(heads) * kRecord)
        throw std::invalid_argument("SAW4 hot-tail selected attention: invalid shape or insufficient scratch");
    const auto st = reinterpret_cast<hipStream_t>(stream);
    (void)split_room_hint;
    const int eff_room = capacity;
    const int splits = std::max(1, int(std::min<size_t>(saw_splits(eff_room, kSkinnySplits),
                                                        score_floats / heads / kRecord)));
    const int stride = splits * kRecord;
    const int chunk = std::max(1, int(std::min<size_t>(tokens, score_floats / heads / stride)));
    const bool use_cold16 = ov_musa_qsa_selected_cold16_enabled();
    const bool use_dp4a = ov_musa_qsa_cold_dp4a_enabled();
    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (use_cold16) {
            if (use_dp4a) {
                ov_saw_selected_hot<true, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                    score, heads, kv_heads, first, splits, stride, scale);
            } else {
                ov_saw_selected_hot<false, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                    score, heads, kv_heads, first, splits, stride, scale);
            }
        } else {
            ov_saw_selected_hot<false, false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                score, heads, kv_heads, first, splits, stride, scale);
        }
        const bool do_ph128_sel = (qg_gate != nullptr && ph128_out != nullptr);
        if (splits >= 32)
            ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>(
                score, output, heads, stride, first, splits,
                do_ph128_sel ? qg_gate : nullptr, do_ph128_sel ? ph128_out : nullptr, tokens);
        else
            ov_saw_selected_merge<1><<<dim3(heads, n), 128, 0, st>>>(
                score, output, heads, stride, first, splits,
                do_ph128_sel ? qg_gate : nullptr, do_ph128_sel ? ph128_out : nullptr, tokens);
    }
    if (qg_gate != nullptr && ph128_out != nullptr && out_ph128_done) *out_ph128_done = true;
    ov_check("attend_saw4_selected_hot_tail_musa");
}

void attend_saw4_selected_seqs_musa(const Saw4SelectedSeqs& seqs, int heads, int kv_heads,
                                    float scale, void* stream,
                                    void* ph128_out, int ph128_total_rows,
                                    bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    if (seqs.n <= 0) return;
    if (seqs.n > Saw4SelectedSeqs::kMax || heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8)
        throw std::invalid_argument("SAW4 batched selected attention: invalid shape");
    int max_cap = 0;
    int max_width = 0;
    int max_splits_cap = kSkinnySplits;
    bool all_qg = (ph128_out != nullptr && ph128_total_rows > 0);
    for (int s = 0; s < seqs.n; ++s) {
        const auto& r = seqs.row[s];
        if (r.tokens <= 0 || r.capacity <= 0) continue;
        if (r.capacity > max_cap) max_cap = r.capacity;
        if (r.tokens > max_width) max_width = r.tokens;
        const int row_sp = r.score_stride / kRecord;
        if (row_sp < max_splits_cap) max_splits_cap = row_sp;
        if (!r.qg_gate) all_qg = false;
    }
    if (max_cap <= 0 || max_width <= 0 || max_splits_cap <= 0) return;
    const int splits = std::max(1, std::min(saw_splits(max_cap, kSkinnySplits), max_splits_cap));
    const auto st = reinterpret_cast<hipStream_t>(stream);
    const unsigned nz = unsigned(seqs.n * max_width);
    const bool use_dp4a = ov_musa_qsa_cold_dp4a_enabled();
    const bool use_cold16 = ov_musa_qsa_selected_cold16_enabled();
    if (use_cold16) {
        if (use_dp4a) {
            ov_saw_selected_seqs<true, true><<<dim3(kv_heads, splits, nz), 128, 0, st>>>(
                seqs, heads, kv_heads, max_width, splits, scale);
        } else {
            ov_saw_selected_seqs<false, true><<<dim3(kv_heads, splits, nz), 128, 0, st>>>(
                seqs, heads, kv_heads, max_width, splits, scale);
        }
    } else if (use_dp4a) {
        ov_saw_selected_seqs<true, false><<<dim3(kv_heads, splits, nz), 128, 0, st>>>(
            seqs, heads, kv_heads, max_width, splits, scale);
    } else {
        ov_saw_selected_seqs<false, false><<<dim3(kv_heads, splits, nz), 128, 0, st>>>(
            seqs, heads, kv_heads, max_width, splits, scale);
    }
    if (splits >= 32) {
        ov_saw_selected_merge_seqs<4, 2><<<dim3(heads, nz), 128, 0, st>>>(
            seqs, heads, max_width, splits, all_qg ? ph128_out : nullptr, all_qg ? ph128_total_rows : 0);
    } else {
        ov_saw_selected_merge_seqs<1><<<dim3(heads, nz), 128, 0, st>>>(
            seqs, heads, max_width, splits, all_qg ? ph128_out : nullptr, all_qg ? ph128_total_rows : 0);
    }
    if (all_qg && out_ph128_done) *out_ph128_done = true;
    ov_check("attend_saw4_selected_seqs_musa");
}
#endif
