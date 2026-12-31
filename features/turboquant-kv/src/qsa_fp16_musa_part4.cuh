// ---------------------------------------------------------------------------
// 5. Public Host APIs
// ---------------------------------------------------------------------------

inline int calc_fp16_split_count(int bound, int max_splits) noexcept {
    const int cap = std::min(kFp16MaxSplits, max_splits);
    if (cap <= 1 || bound <= 0) return 1;
    const int env_step = fp16_split_step_env();
    if (env_step > 0) {
        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    // Wave X7-B3 (X7-0 S80 A/B verified): step-32 up to bound<=2560 gives 40 splits @ 1280 and 64-split
    // zero-tail-wave @ 2051/2200 (all 4 batch cases faster: -23..-118 us/beat, b2_288 +9.5, b2_1280 +9.8, b4_mix +7.4).
    if (bound <= 2560) return std::max(1, std::min(cap, (bound - 1) / 32 + 1));
    return std::max(1, std::min(cap, (bound - 1) / 64 + 1));
}

inline int calc_fp16_seqs_split_count(int bound, int max_splits, int /*seq_count*/) noexcept {
    return calc_fp16_split_count(bound, max_splits);
}

int calc_fp16_splits(int bound, int max_splits) noexcept {
    return calc_fp16_split_count(bound, max_splits);
}


void q4_prep_fp16_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm,
                       float* q_out,
                       uint16_t* k_fp16, uint16_t* v_fp16,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool,
                       int idx_block, int n_rot, float theta_scale,
                       long long pos, long long turn0, float eps,
                       const long long* at, void* stream,
                       int n_head, int n_kv,
                       const float* idx_qraw, const float* idx_q_norm,
                       float* idx_q_out, int idx_heads) {
    if (!qg || !kraw || !vraw || !q_out || !k_fp16 || !v_fp16 || n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_musa arguments\n");
        std::abort();
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_musa", [&](auto h_c, auto kv_c) {
        constexpr int NH = decltype(h_c)::value;
        constexpr int NKV = decltype(kv_c)::value;
        q4_prep_fp16_musa_kernel<NH, NKV><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    });
#else
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_musa");
    if (is_half) {
        q4_prep_fp16_musa_kernel<8, 1><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    } else {
        q4_prep_fp16_musa_kernel<16, 2><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    }
#endif
    fp16_check("q4_prep_fp16_musa");
}

void q4_prep_fp16_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm,
                              float* q_out,
                              uint16_t* k_fp16, uint16_t* v_fp16,
                              const float* idx_kraw, const float* idx_k_norm,
                              float* idx_raw_ring, float* idx_pool,
                              int idx_block, int n_rot, float theta_scale,
                              long long pos, long long turn0, int rows, float eps,
                              const long long* at, void* stream,
                              int n_head, int n_kv,
                              const float* idx_qraw, const float* idx_q_norm,
                              float* idx_q_out, int idx_heads,
                              bool idx_q_last_only) {
    if (!qg || !kraw || !vraw || !q_out || !k_fp16 || !v_fp16 || rows < 1 || rows > 8 ||
        n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_window_musa arguments\n");
        std::abort();
    }
    if (rows == 1) {
        q4_prep_fp16_musa(qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
                          idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                          n_rot, theta_scale, pos, turn0, eps, at, stream, n_head, n_kv,
                          idx_qraw, idx_q_norm, idx_q_out, idx_heads);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_window_musa", [&](auto h_c, auto kv_c) {
        constexpr int NH = decltype(h_c)::value;
        constexpr int NKV = decltype(kv_c)::value;
        q4_prep_fp16_window_musa_kernel<NH, NKV><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, rows, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0, idx_q_last_only ? 1 : 0);
    });
#else
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_window_musa");
    if (is_half) {
        q4_prep_fp16_window_musa_kernel<8, 1><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, rows, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0, idx_q_last_only ? 1 : 0);
    } else {
        q4_prep_fp16_window_musa_kernel<16, 2><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, rows, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0, idx_q_last_only ? 1 : 0);
    }
#endif
    fp16_check("q4_prep_fp16_window_musa");
}

void q4_prep_fp16_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm,
                                 float* q_out,
                                 const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Fp16IdxRowPtrs& idx_rows,
                                 int idx_block, int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head, int n_kv,
                                 const float* idx_qraw, const float* idx_q_norm,
                                 float* idx_q_out, int idx_heads) {
    if (!qg || !kraw || !vraw || !q_out || !at || rows < 1 || rows > Fp16RowCaches::kMax ||
        n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_rows_host_musa arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!kc.ptr[r] || !vc.ptr[r]) {
            std::fprintf(stderr, "QSA-FP16: null kv cache pointer in q4_prep_fp16_rows_host_musa\n");
            std::abort();
        }
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const size_t qg_stride = size_t(n_head) * 512u;
    const size_t kv_stride = size_t(n_kv) * 256u;
    const size_t q_stride = size_t(n_head) * 256u;
    const size_t iq_stride = has_idx_q ? (size_t(idx_heads) * kIdxDim) : 0u;
    const hipStream_t st = fp16_stream(stream);

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_rows_host_musa");
    for (int off = 0; off < rows;) {
        int chunk = std::min(4, rows - off);
        // Never split a same-sequence pair across chunk boundaries so prev_same sees its mate.
        if (idx_kraw && idx_block > 0 && chunk == 4 && off + 4 < rows &&
            idx_rows.raw_ring[off + 3] != nullptr &&
            idx_rows.raw_ring[off + 3] == idx_rows.raw_ring[off + 4]) {
            chunk = 3;
        }
        auto pick_kc = [&](int i) -> uint16_t* { return (i < chunk) ? kc.ptr[off + i] : kc.ptr[off]; };
        auto pick_vc = [&](int i) -> uint16_t* { return (i < chunk) ? vc.ptr[off + i] : vc.ptr[off]; };
        auto pick_rr = [&](int i) -> float* { return (i < chunk) ? idx_rows.raw_ring[off + i] : nullptr; };
        auto pick_pl = [&](int i) -> float* { return (i < chunk) ? idx_rows.pool[off + i] : nullptr; };
        const float* iq_in_off = has_idx_q ? (idx_qraw + size_t(off) * iq_stride) : nullptr;
        float* iq_out_off = has_idx_q ? (idx_q_out + size_t(off) * iq_stride) : nullptr;
        if (is_half) {
            q4_prep_fp16_rows_host4_musa_kernel<8, 1><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                qg + size_t(off) * qg_stride,
                kraw + size_t(off) * kv_stride,
                vraw + size_t(off) * kv_stride,
                q_norm, k_norm,
                q_out + size_t(off) * q_stride,
                pick_kc(0), pick_vc(0), pick_kc(1), pick_vc(1),
                pick_kc(2), pick_vc(2), pick_kc(3), pick_vc(3),
                idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr,
                idx_k_norm,
                pick_rr(0), pick_pl(0), pick_rr(1), pick_pl(1),
                pick_rr(2), pick_pl(2), pick_rr(3), pick_pl(3),
                idx_block, n_rot, theta_scale, eps, at + 2 * off,
                iq_in_off, idx_q_norm, iq_out_off, has_idx_q ? idx_heads : 0);
        } else {
            q4_prep_fp16_rows_host4_musa_kernel<16, 2><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                qg + size_t(off) * qg_stride,
                kraw + size_t(off) * kv_stride,
                vraw + size_t(off) * kv_stride,
                q_norm, k_norm,
                q_out + size_t(off) * q_stride,
                pick_kc(0), pick_vc(0), pick_kc(1), pick_vc(1),
                pick_kc(2), pick_vc(2), pick_kc(3), pick_vc(3),
                idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr,
                idx_k_norm,
                pick_rr(0), pick_pl(0), pick_rr(1), pick_pl(1),
                pick_rr(2), pick_pl(2), pick_rr(3), pick_pl(3),
                idx_block, n_rot, theta_scale, eps, at + 2 * off,
                iq_in_off, idx_q_norm, iq_out_off, has_idx_q ? idx_heads : 0);
        }
        off += chunk;
    }
#else
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_rows_host_musa", [](auto, auto) {});
    for (int off = 0; off < rows;) {
        const bool use_host16 = (rows - off > 4);
        if (!use_host16) {
            int chunk = std::min(4, rows - off);
            // Never split a same-sequence pair across chunk boundaries so prev_same sees its mate.
            if (idx_kraw && idx_block > 0 && chunk == 4 && off + 4 < rows &&
                idx_rows.raw_ring[off + 3] != nullptr &&
                idx_rows.raw_ring[off + 3] == idx_rows.raw_ring[off + 4]) {
                chunk = 3;
            }
            auto pick_kc = [&](int i) -> uint16_t* { return (i < chunk) ? kc.ptr[off + i] : kc.ptr[off]; };
            auto pick_vc = [&](int i) -> uint16_t* { return (i < chunk) ? vc.ptr[off + i] : vc.ptr[off]; };
            auto pick_rr = [&](int i) -> float* { return (i < chunk) ? idx_rows.raw_ring[off + i] : nullptr; };
            auto pick_pl = [&](int i) -> float* { return (i < chunk) ? idx_rows.pool[off + i] : nullptr; };
            const float* iq_in_off = has_idx_q ? (idx_qraw + size_t(off) * iq_stride) : nullptr;
            float* iq_out_off = has_idx_q ? (idx_q_out + size_t(off) * iq_stride) : nullptr;
            fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_rows_host_musa", [&](auto h_c, auto kv_c) {
                constexpr int NH = decltype(h_c)::value;
                constexpr int NKV = decltype(kv_c)::value;
                q4_prep_fp16_rows_host4_musa_kernel<NH, NKV><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                    qg + size_t(off) * qg_stride,
                    kraw + size_t(off) * kv_stride,
                    vraw + size_t(off) * kv_stride,
                    q_norm, k_norm,
                    q_out + size_t(off) * q_stride,
                    pick_kc(0), pick_vc(0), pick_kc(1), pick_vc(1),
                    pick_kc(2), pick_vc(2), pick_kc(3), pick_vc(3),
                    idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr,
                    idx_k_norm,
                    pick_rr(0), pick_pl(0), pick_rr(1), pick_pl(1),
                    pick_rr(2), pick_pl(2), pick_rr(3), pick_pl(3),
                    idx_block, n_rot, theta_scale, eps, at + 2 * off,
                    iq_in_off, idx_q_norm, iq_out_off, has_idx_q ? idx_heads : 0);
            });
            off += chunk;
            continue;
        }
        int chunk = std::min(16, rows - off);
        // Never split a same-sequence group across chunk boundaries so prev_idx sees its mate.
        if (has_idx_k && chunk == 16 && off + 16 < rows &&
            idx_rows.raw_ring[off + 15] != nullptr &&
            idx_rows.raw_ring[off + 15] == idx_rows.raw_ring[off + 16]) {
            int cut = chunk - 1;
            while (cut > 0 && idx_rows.raw_ring[off + cut - 1] == idx_rows.raw_ring[off + 16]) --cut;
            if (cut > 0) chunk = cut;
        }
        Q4PrepFp16Rows16Args args{};
        args.qg = qg + size_t(off) * qg_stride;
        args.kraw = kraw + size_t(off) * kv_stride;
        args.vraw = vraw + size_t(off) * kv_stride;
        args.q_norm = q_norm;
        args.k_norm = k_norm;
        args.q_out = q_out + size_t(off) * q_stride;
        args.idx_kraw = idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr;
        args.idx_k_norm = idx_k_norm;
        args.at = at + 2 * off;
        args.idx_qraw = has_idx_q ? (idx_qraw + size_t(off) * iq_stride) : nullptr;
        args.idx_q_norm = idx_q_norm;
        args.idx_q_out = has_idx_q ? (idx_q_out + size_t(off) * iq_stride) : nullptr;
        for (int i = 0; i < 16; ++i) {
            args.kc[i] = (i < chunk) ? kc.ptr[off + i] : kc.ptr[off];
            args.vc[i] = (i < chunk) ? vc.ptr[off + i] : vc.ptr[off];
            args.rr[i] = (i < chunk) ? idx_rows.raw_ring[off + i] : nullptr;
            args.pl[i] = (i < chunk) ? idx_rows.pool[off + i] : nullptr;
        }
        args.idx_block = idx_block;
        args.n_rot = n_rot;
        args.theta_scale = theta_scale;
        args.eps = eps;
        args.idx_heads = has_idx_q ? idx_heads : 0;
        args.rows = chunk;
        if (n_head == 8 && n_kv == 1) {
            q4_prep_fp16_rows_host16_hip_kernel<8, 1><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        } else if (n_head == 16 && n_kv == 2) {
            q4_prep_fp16_rows_host16_hip_kernel<16, 2><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        } else if (n_head == 6 && n_kv == 1) {
            q4_prep_fp16_rows_host16_hip_kernel<6, 1><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        } else if (n_head == 4 && n_kv == 2) {
            q4_prep_fp16_rows_host16_hip_kernel<4, 2><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        }
        off += chunk;
    }
#endif
    fp16_check("q4_prep_fp16_rows_host_musa");
}

void store_fp16_musa(const float* k_in, const float* v_in,
                     uint16_t* k_fp16, uint16_t* v_fp16,
                     int width, int64_t pos, int rows,
                     const long long* at, void* stream) {
    if (rows <= 0) return;
    if (!k_in || !v_in || !k_fp16 || !v_fp16 || width <= 0 || (!at && pos < 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid store_fp16_musa arguments\n");
        std::abort();
    }
    const unsigned bx = unsigned((width + 255) / 256);
    store_fp16_musa_kernel<<<dim3(bx, unsigned(rows)), dim3(256), 0, fp16_stream(stream)>>>(
        k_in, v_in, k_fp16, v_fp16, width, static_cast<long long>(pos), at);
    fp16_check("store_fp16_musa");
}

void store_fp16_rows_musa(const float* k_in, const float* v_in,
                          const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                          int width, int rows,
                          const long long* at, void* stream) {
    if (rows <= 0) return;
    if (!k_in || !v_in || !at || width <= 0 || rows > Fp16RowCaches::kMax) {
        std::fprintf(stderr, "QSA-FP16: invalid store_fp16_rows_musa arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!kc.ptr[r] || !vc.ptr[r]) {
            std::fprintf(stderr, "QSA-FP16: null kv cache pointer in store_fp16_rows_musa\n");
            std::abort();
        }
    }
    const unsigned bx = unsigned((width + 255) / 256);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const unsigned bx16 = unsigned((width + 511) / 512);
    const bool even_width = ((width & 1) == 0);
#endif
    const hipStream_t st = fp16_stream(stream);
    for (int off = 0; off < rows;) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows - off > 4 && even_width) {
            const int chunk = std::min(16, rows - off);
            bool aligned4 = true;
            for (int i = 0; i < chunk; ++i) {
                if (((reinterpret_cast<uintptr_t>(kc.ptr[off + i]) & 3u) != 0u) ||
                    ((reinterpret_cast<uintptr_t>(vc.ptr[off + i]) & 3u) != 0u)) {
                    aligned4 = false;
                    break;
                }
            }
            if (aligned4) {
                StoreFp16Rows16Args args{};
                args.k_in = k_in + size_t(off) * size_t(width);
                args.v_in = v_in + size_t(off) * size_t(width);
                args.at = at + 2 * off;
                for (int i = 0; i < 16; ++i) {
                    args.kc[i] = (i < chunk) ? kc.ptr[off + i] : kc.ptr[off];
                    args.vc[i] = (i < chunk) ? vc.ptr[off + i] : vc.ptr[off];
                }
                args.width = width;
                args.rows = chunk;
                store_fp16_rows16_hip_kernel<<<dim3(bx16, unsigned(chunk)), dim3(256), 0, st>>>(args);
                off += chunk;
                continue;
            }
        }
#endif
        const int chunk = std::min(4, rows - off);
        auto pk = [&](int i) -> uint16_t* { return (i < chunk) ? kc.ptr[off + i] : kc.ptr[off]; };
        auto pv = [&](int i) -> uint16_t* { return (i < chunk) ? vc.ptr[off + i] : vc.ptr[off]; };
        store_fp16_rows4_musa_kernel<<<dim3(bx, unsigned(chunk)), dim3(256), 0, st>>>(
            k_in + size_t(off) * size_t(width),
            v_in + size_t(off) * size_t(width),
            pk(0), pv(0), pk(1), pv(1), pk(2), pv(2), pk(3), pv(3),
            width, at + 2 * off);
        off += chunk;
    }
    fp16_check("store_fp16_rows_musa");
}

void attend_fp16_dense_musa(const float* query,
                            const uint16_t* k_fp16, const uint16_t* v_fp16,
                            float* output, int heads, int kv_heads,
                            int64_t pos, int tokens, bool whole, float scale, void* stream,
                            float* score, int score_stride,
                            const long long* at, int max_keys,
                            const float* qg_gate, void* ph128_out,
                            bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !output || tokens <= 0 ||
        !gqa_ok || (!at && pos < 0) || (at && max_keys <= 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_dense_musa arguments\n");
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
    const int bound = std::max(1, at ? room : int(pos + tokens));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);
    const int max_splits_1 = (score && score_stride >= kFp16RecordFloats)
        ? std::min(kFp16MaxSplits, score_stride / kFp16RecordFloats)
        : 1;
    const int splits = calc_fp16_split_count(bound, std::max(1, max_splits_1));
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, score_stride / rec_stride));

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_dense_window_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, nullptr, output,
                heads, kv_heads, static_cast<long long>(pos), at, room, first, tokens, whole, scale,
                1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_dense_window_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, score, output,
                heads, kv_heads, static_cast<long long>(pos), at, room, first, tokens, whole, scale,
                splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_dense_musa");
}

void attend_fp16_selected_musa(const float* query,
                               const uint16_t* k_fp16, const uint16_t* v_fp16,
                               const int32_t* ids, const int32_t* counts, int capacity,
                               int64_t total_pos, int total_rows, const long long* at,
                               float* output, int heads, int kv_heads, int tokens, float scale,
                               float* score, size_t score_floats, void* stream,
                               const float* qg_gate, void* ph128_out,
                               bool* out_ph128_done) {
    (void)total_pos;
    (void)total_rows;
    (void)at;
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !ids || !counts || !output || capacity <= 0 ||
        tokens <= 0 || !gqa_ok) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_selected_musa arguments\n");
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const size_t per_tok_max = (score && heads > 0) ? (score_floats / size_t(heads)) : 0u;
    const int max_splits_1 = (per_tok_max >= size_t(kFp16RecordFloats))
        ? int(std::min<size_t>(size_t(kFp16MaxSplits), per_tok_max / size_t(kFp16RecordFloats)))
        : 1;
    const int splits = calc_fp16_splits(capacity, std::max(1, max_splits_1));
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, int(score_floats / (size_t(heads) * size_t(rec_stride)))));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_selected_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity, nullptr, output,
                heads, kv_heads, first, tokens, scale, 1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_selected_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity, score, output,
                heads, kv_heads, first, tokens, scale, splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_selected_musa");
}

void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads,
                           float scale, void* stream,
                           const float* qg_gate, void* ph128_out,
                           int ph128_total_rows, bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    if (seqs.n <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (seqs.n > Fp16Seqs::kMax || !gqa_ok) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_seqs_musa arguments\n");
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    // Partition rows with valid score scratch vs direct-only (score == nullptr) so a multi-split
    // chunk never dereferences a null score pointer on a sibling direct-only slot.
    auto launch_group = [&](const Fp16SeqsRow* const* rows_p, int count, bool allow_split) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
        int off = 0;
        while (off < count) {
            const int rem = count - off;
            const int chunk = std::min(4, rem);
            int max_tok = 1;
            int max_sp = 1;
            int sp_m[4] = {1, 1, 1, 1};
            int str_m[4] = {kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats};
            for (int c = 0; c < chunk; ++c) {
                const auto& r = *rows_p[off + c];
                max_tok = std::max(max_tok, r.tokens);
                if (allow_split) {
                    const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                    sp_m[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);
                    str_m[c] = sp_m[c] * kFp16RecordFloats;
                    max_sp = std::max(max_sp, sp_m[c]);
                }
            }
            auto R = [&](int i) -> const Fp16SeqsRow& { return *rows_p[off + ((i < chunk) ? i : 0)]; };
            const int s0 = (0 < chunk) ? sp_m[0] : 1, s1 = (1 < chunk) ? sp_m[1] : 1;
            const int s2 = (2 < chunk) ? sp_m[2] : 1, s3 = (3 < chunk) ? sp_m[3] : 1;
            const int st0 = (0 < chunk) ? str_m[0] : kFp16RecordFloats;
            const int st1 = (1 < chunk) ? str_m[1] : kFp16RecordFloats;
            const int st2 = (2 < chunk) ? str_m[2] : kFp16RecordFloats;
            const int st3 = (3 < chunk) ? str_m[3] : kFp16RecordFloats;
            const int rb0 = R(0).row_base, rb1 = R(1).row_base, rb2 = R(2).row_base, rb3 = R(3).row_base;

            if (max_sp == 1) {
                ov_fp16_seqs4_scan_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                    chunk, max_tok, heads, kv_heads, scale,
                    R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                    R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                    R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                    R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                    do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                    do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
            } else {
                ov_fp16_seqs4_scan_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                    chunk, max_tok, heads, kv_heads, scale,
                    R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                    R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                    R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                    R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                    nullptr, nullptr, 0, 0, 0, 0, 0);
                ov_fp16_seqs4_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(
                    chunk, max_tok, heads,
                    R(0).out, R(0).score, R(0).tokens, st0, s0,
                    R(1).out, R(1).score, R(1).tokens, st1, s1,
                    R(2).out, R(2).score, R(2).tokens, st2, s2,
                    R(3).out, R(3).score, R(3).tokens, st3, s3,
                    do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                    do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
            }
            off += chunk;
        }
#else
        // ROCm HIP multi-seq path: >4 sequences use isolated 8-seq kernels; fall back to
        // 4-seq chunks when per-slot score scratch cannot hold the 8-seq partition.
        bool force_seqs4 = false;
        for (int off = 0; off < count;) {
            const bool use_seqs4 = force_seqs4 || (count - off <= 4);
            if (use_seqs4) {
                force_seqs4 = false;
                const int chunk = std::min(4, count - off);
                int max_tok = 1;
                int max_sp = 1;
                int sp[4] = {1, 1, 1, 1};
                int str[4] = {kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats};
                for (int c = 0; c < chunk; ++c) {
                    const auto& r = *rows_p[off + c];
                    max_tok = std::max(max_tok, r.tokens);
                    if (allow_split) {
                        const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                        const int room_bound = std::max(1, r.max_room());
                        const int split_cap = std::max(1, cap);
                        sp[c] = calc_fp16_seqs_split_count(room_bound, split_cap, count);
                        str[c] = sp[c] * kFp16RecordFloats;
                        max_sp = std::max(max_sp, sp[c]);
                    }
                }
                auto R = [&](int i) -> const Fp16SeqsRow& { return *rows_p[off + ((i < chunk) ? i : 0)]; };
                const int s0 = (0 < chunk) ? sp[0] : 1, s1 = (1 < chunk) ? sp[1] : 1;
                const int s2 = (2 < chunk) ? sp[2] : 1, s3 = (3 < chunk) ? sp[3] : 1;
                const int st0 = (0 < chunk) ? str[0] : kFp16RecordFloats;
                const int st1 = (1 < chunk) ? str[1] : kFp16RecordFloats;
                const int st2 = (2 < chunk) ? str[2] : kFp16RecordFloats;
                const int st3 = (3 < chunk) ? str[3] : kFp16RecordFloats;
                const int rb0 = R(0).row_base, rb1 = R(1).row_base, rb2 = R(2).row_base, rb3 = R(3).row_base;

                if (max_sp == 1) {
                    ov_fp16_seqs4_scan_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
                } else {
                    ov_fp16_seqs4_scan_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        nullptr, nullptr, 0, 0, 0, 0, 0);
                    ov_fp16_seqs4_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(
                        chunk, max_tok, heads,
                        R(0).out, R(0).score, R(0).tokens, st0, s0,
                        R(1).out, R(1).score, R(1).tokens, st1, s1,
                        R(2).out, R(2).score, R(2).tokens, st2, s2,
                        R(3).out, R(3).score, R(3).tokens, st3, s3,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
                }
                off += chunk;
                continue;
            }
            const int chunk8 = std::min(8, count - off);
            int max_tok8 = 1;
            int max_sp8 = 1;
            int sp8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            int str8[8] = {
                kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats,
                kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats,
            };
            bool seqs8_scratch_ok = true;
            size_t slot_need_bytes[8] = {};
            for (int c = 0; c < chunk8; ++c) {
                const auto& r = *rows_p[off + c];
                max_tok8 = std::max(max_tok8, r.tokens);
                if (allow_split) {
                    const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                    const int room_bound = std::max(1, r.max_room());
                    const int split_cap = std::max(1, cap);
                    sp8[c] = calc_fp16_seqs_split_count(room_bound, split_cap, count);
                    str8[c] = sp8[c] * kFp16RecordFloats;
                    max_sp8 = std::max(max_sp8, sp8[c]);
                    const size_t per_head_req = size_t(r.tokens) * size_t(str8[c]);
                    const size_t need_bytes = size_t(heads) * per_head_req * sizeof(float);
                    const size_t scratch_bytes = (r.score != nullptr && r.score_stride > 0)
                        ? (size_t(heads) * size_t(r.score_stride) * sizeof(float))
                        : 0u;
                    slot_need_bytes[c] = need_bytes;
                    if (!r.score || r.score_stride <= 0 || per_head_req > size_t(r.score_stride) ||
                        need_bytes > scratch_bytes) {
                        seqs8_scratch_ok = false;
                    }
                }
            }
            if (allow_split && seqs8_scratch_ok && max_sp8 > 1) {
                for (int a = 0; a < chunk8 && seqs8_scratch_ok; ++a) {
                    const auto pa0 = reinterpret_cast<uintptr_t>(rows_p[off + a]->score);
                    const auto pa1 = pa0 + slot_need_bytes[a];
                    if (pa1 < pa0) {
                        seqs8_scratch_ok = false;
                        break;
                    }
                    for (int b = a + 1; b < chunk8; ++b) {
                        const auto pb0 = reinterpret_cast<uintptr_t>(rows_p[off + b]->score);
                        const auto pb1 = pb0 + slot_need_bytes[b];
                        if (pb1 < pb0 || (pa0 < pb1 && pb0 < pa1)) {
                            seqs8_scratch_ok = false;
                            break;
                        }
                    }
                }
            }
            if (!seqs8_scratch_ok) {
                force_seqs4 = true;
                continue;
            }
            OvFp16Seqs8Args args{};
            args.chunk = chunk8;
            args.max_tok = max_tok8;
            args.heads = heads;
            args.kv_heads = kv_heads;
            args.scale = scale;
            for (int c = 0; c < 8; ++c) {
                const auto& r = *rows_p[off + ((c < chunk8) ? c : 0)];
                args.q[c] = r.q;
                args.o[c] = r.out;
                args.k[c] = r.k_fp16;
                args.v[c] = r.v_fp16;
                args.at[c] = r.at;
                args.sc[c] = r.score;
                args.keys[c] = r.keys;
                args.sr[c] = r.second_room;
                args.rc[c] = r.room_change;
                args.tok[c] = r.tokens;
                args.str[c] = (c < chunk8) ? str8[c] : kFp16RecordFloats;
                args.sp[c] = (c < chunk8) ? sp8[c] : 1;
                args.rb[c] = r.row_base;
            }
            if (max_sp8 == 1) {
                args.qg_gate = do_ph128 ? qg_gate : nullptr;
                args.ph128_out = do_ph128 ? ph128_out : nullptr;
                args.ph128_total_rows = do_ph128 ? ph128_total_rows : 0;
                ov_fp16_seqs8_scan_hip_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk8 * max_tok8)), dim3(128), 0, st>>>(args);
            } else {
                args.qg_gate = nullptr;
                args.ph128_out = nullptr;
                args.ph128_total_rows = 0;
                ov_fp16_seqs8_scan_hip_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp8), unsigned(chunk8 * max_tok8)), dim3(128), 0, st>>>(args);
                args.qg_gate = do_ph128 ? qg_gate : nullptr;
                args.ph128_out = do_ph128 ? ph128_out : nullptr;
                args.ph128_total_rows = do_ph128 ? ph128_total_rows : 0;
                ov_fp16_seqs8_merge_hip_kernel<<<dim3(unsigned(heads), unsigned(chunk8 * max_tok8)), dim3(256), 0, st>>>(args);
            }
            off += chunk8;
        }
#endif
    };

    const Fp16SeqsRow* split_rows[Fp16Seqs::kMax];
    const Fp16SeqsRow* direct_rows[Fp16Seqs::kMax];
    int n_split = 0, n_direct = 0;
    for (int i = 0; i < seqs.n; ++i) {
        const auto& r = seqs.row[i];
        if (!r.q || !r.out || !r.k_fp16 || !r.v_fp16 || r.tokens <= 0) {
            std::fprintf(stderr, "QSA-FP16: invalid seq row in attend_fp16_seqs_musa\n");
            std::abort();
        }
        if (r.score && r.score_stride >= r.tokens * kFp16RecordFloats) {
            split_rows[n_split++] = &r;
        } else {
            direct_rows[n_direct++] = &r;
        }
    }
    if (n_split > 0) launch_group(split_rows, n_split, true);
    if (n_direct > 0) launch_group(direct_rows, n_direct, false);
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_seqs_musa");
}

void q4_prep_fp16_sibling_tree_musa(const float*, const float*, const float*,
                                    const float*, const float*,
                                    float*, uint16_t*, uint16_t*,
                                    const float*, const float*,
                                    float*, float*,
                                    int, int, float,
                                    long long, long long, int, float,
                                    const long long*, void*,
                                    int, int,
                                    const float*, const float*,
                                    float*, int) {
    std::fprintf(stderr, "QSA-FP16: sibling tree path retired\n");
    std::abort();
}

void store_fp16_sibling_tree_musa(const float*, const float*,
                                  uint16_t*, uint16_t*,
                                  int, int64_t, int,
                                  const long long*, const long long*, void*) {
    std::fprintf(stderr, "QSA-FP16: sibling tree path retired\n");
    std::abort();
}

void attend_fp16_dense_sibling_tree_musa(const float*,
                                         const uint16_t*, const uint16_t*,
                                         float*, int, int,
                                         int64_t, int, float, void*,
                                         float*, int,
                                         const long long*, int,
                                         const float*, void*,
                                         bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    std::fprintf(stderr, "QSA-FP16: sibling tree path retired\n");
    std::abort();
}

void attend_fp16_selected_sibling_tree_musa(const float*,
                                            const uint16_t*, const uint16_t*,
                                            const int32_t*, const int32_t*, int,
                                            int64_t, int, const long long*,
                                            float*, int, int, int, float,
                                            float*, size_t, void*,
                                            const float*, void*,
                                            bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    std::fprintf(stderr, "QSA-FP16: sibling tree path retired\n");
    std::abort();
}

void compact_kv_fp16_sibling_tree_musa(const Fp16SiblingCompactArgs&,
                                       int, int64_t, int64_t,
                                       int, int, float,
                                       float, void*) {
    std::fprintf(stderr, "QSA-FP16: sibling tree path retired\n");
    std::abort();
}

