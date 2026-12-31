void q4_prep_5in1_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm,
                       float* q_out,
                       void* k_codes, uint16_t* k_scales,
                       void* v_codes, uint16_t* v_scales,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool, int idx_block,
                       int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                       float eps, const long long* at, void* stream,
                       uint16_t* hot_k, uint16_t* hot_v,
                       int n_head, int n_kv,
                       int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_musa");
    const bool has_idx = (idx_kraw && idx_raw_ring && idx_pool && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    auto st = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_hot, auto tag_half) {
        constexpr bool kHot = decltype(tag_hot)::value;
        constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
        constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
        q4_prep_5in1_musa_kernel<kHot, kNH, kNK><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out,
            static_cast<uint8_t*>(k_codes), k_scales,
            static_cast<uint8_t*>(v_codes), v_scales,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0),
            eps, at, kHot ? hot_k : nullptr, kHot ? hot_v : nullptr, idx_pool_fmt, ring_mask);
    };
    const bool use_hot = (hot_k && hot_v);
    if (use_hot) {
        if (is_half) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (is_half) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    check_launch();
}

void q4_prep_5in1_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm,
                              float* q_out,
                              void* k_codes, uint16_t* k_scales,
                              void* v_codes, uint16_t* v_scales,
                              const float* idx_kraw, const float* idx_k_norm,
                              float* idx_raw_ring, float* idx_pool, int idx_block,
                              int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                              int rows, float eps, const long long* at, void* stream,
                              uint16_t* hot_k, uint16_t* hot_v,
                              int n_head, int n_kv,
                              int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_window_musa");
    if (rows <= 0 || rows > 8) return;
    if (rows == 1) {
        q4_prep_5in1_musa(qg, kraw, vraw, q_norm, k_norm, q_out,
                          k_codes, k_scales, v_codes, v_scales,
                          idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                          n_rot, theta_scale, pos, turn0, eps, at, stream, hot_k, hot_v,
                          n_head, n_kv, idx_pool_fmt, ring_mask);
        return;
    }
    const bool has_idx = (idx_kraw && idx_raw_ring && idx_pool && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    auto st = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_hot, auto tag_half) {
        constexpr bool kHot = decltype(tag_hot)::value;
        constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
        constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
        q4_prep_5in1_window_musa_kernel<kHot, kNH, kNK><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out,
            static_cast<uint8_t*>(k_codes), k_scales,
            static_cast<uint8_t*>(v_codes), v_scales,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0),
            rows, eps, at, kHot ? hot_k : nullptr, kHot ? hot_v : nullptr, idx_pool_fmt, ring_mask);
    };
    const bool use_hot = (hot_k && hot_v);
    if (use_hot) {
        if (is_half) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (is_half) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    check_launch();
}

void q4_prep_5in1_rows_device_musa(const float* qg, const float* kraw, const float* vraw,
                                   const float* q_norm, const float* k_norm,
                                   float* q_out,
                                   const RowCaches* kc, const RowCaches* vc,
                                   const float* idx_kraw, const float* idx_k_norm,
                                   const Q4IdxRowPtrs& idx_rows, int idx_block,
                                   int n_rot, float theta_scale, float eps,
                                   int rows, const long long* at, void* stream,
                                   int n_head, int n_kv,
                                   int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_rows_device_musa");
    if (rows <= 0 || rows > 8) return;
    const bool has_idx = (idx_kraw && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    auto rr = [&](int i) { return i < rows ? idx_rows.raw_ring[i] : nullptr; };
    auto pl = [&](int i) { return i < rows ? idx_rows.pool[i] : nullptr; };
    auto st = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_half) {
        constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
        constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
        q4_prep_5in1_rows_device_musa_kernel<kNH, kNK><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out,
            kc, vc, idx_kraw, idx_k_norm,
            rr(0), pl(0), rr(1), pl(1), rr(2), pl(2), rr(3), pl(3),
            rr(4), pl(4), rr(5), pl(5), rr(6), pl(6), rr(7), pl(7),
            idx_block, n_rot, theta_scale, eps, at, idx_pool_fmt, ring_mask);
    };
    if (is_half) launch(std::true_type{});
    else launch(std::false_type{});
    check_launch();
}

void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm,
                                 float* q_out,
                                 const RowCaches& kc, const RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Q4IdxRowPtrs& idx_rows, int idx_block,
                                 int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head, int n_kv,
                                 int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_rows_host_musa");
    if (rows <= 0 || rows > 8 || !qg || !kraw || !vraw || !q_norm || !k_norm || !q_out || !at) {
        std::fprintf(stderr, "SAW4: invalid q4_prep_5in1_rows_host_musa arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!kc.codes[r] || !kc.scales[r] || !vc.codes[r] || !vc.scales[r]) {
            std::fprintf(stderr, "SAW4: null kv row cache in q4_prep_5in1_rows_host_musa\n");
            std::abort();
        }
    }
    const bool has_idx = (idx_kraw && idx_k_norm && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    const size_t qg_stride = size_t(n_head) * 512u;
    const size_t kv_stride = size_t(n_kv) * 256u;
    const size_t qout_stride = size_t(n_head) * 256u;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    for (int base = 0; base < rows; ) {
        int chunk = (rows - base) >= 4 ? 4 : (rows - base);
        // Never split a 2-row same-sequence pair across a 4-row chunk boundary so
        // prev_same inside q4_prep_5in1_rows_host4_musa_kernel always sees its pair mate.
        if (base + chunk < rows) {
            const bool same_kv = (kc.codes[base + chunk] == kc.codes[base + chunk - 1]);
            const bool same_idx = has_idx &&
                idx_rows.raw_ring[base + chunk] &&
                idx_rows.raw_ring[base + chunk] == idx_rows.raw_ring[base + chunk - 1];
            if (same_kv || same_idx) {
                chunk = 3;
            }
        }
        auto kcp = [&](int off) -> uint8_t* {
            return static_cast<uint8_t*>(kc.codes[off < chunk ? (base + off) : base]);
        };
        auto ksp = [&](int off) -> uint16_t* {
            return kc.scales[off < chunk ? (base + off) : base];
        };
        auto vcp = [&](int off) -> uint8_t* {
            return static_cast<uint8_t*>(vc.codes[off < chunk ? (base + off) : base]);
        };
        auto vsp = [&](int off) -> uint16_t* {
            return vc.scales[off < chunk ? (base + off) : base];
        };
        auto rr = [&](int off) -> float* {
            return (has_idx && off < chunk) ? idx_rows.raw_ring[base + off] : nullptr;
        };
        auto pl = [&](int off) -> float* {
            return (has_idx && off < chunk) ? idx_rows.pool[base + off] : nullptr;
        };
        auto launch = [&](auto tag_half) {
            constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
            constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
            q4_prep_5in1_rows_host4_musa_kernel<kNH, kNK><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                qg + size_t(base) * qg_stride,
                kraw + size_t(base) * kv_stride,
                vraw + size_t(base) * kv_stride,
                q_norm, k_norm,
                q_out + size_t(base) * qout_stride,
                kcp(0), ksp(0), vcp(0), vsp(0),
                kcp(1), ksp(1), vcp(1), vsp(1),
                kcp(2), ksp(2), vcp(2), vsp(2),
                kcp(3), ksp(3), vcp(3), vsp(3),
                has_idx ? (idx_kraw + size_t(base) * 128u) : nullptr,
                has_idx ? idx_k_norm : nullptr,
                rr(0), pl(0), rr(1), pl(1), rr(2), pl(2), rr(3), pl(3),
                has_idx ? idx_block : 0, n_rot, theta_scale, eps, at + 2 * base, idx_pool_fmt, ring_mask);
        };
        if (is_half) launch(std::true_type{});
        else launch(std::false_type{});
        check_launch();
        base += chunk;
    }
}

void saw4_flush_hot_range_musa(const uint16_t* hot_k, const uint16_t* hot_v,
                               void* k_codes, uint16_t* k_scales,
                               void* v_codes, uint16_t* v_scales,
                               int kv_heads, int64_t first, int rows, void* stream) {
    if (rows <= 0) return;
    if (kv_heads <= 0 || first < 0 || !hot_k || !hot_v ||
        !k_codes || !k_scales || !v_codes || !v_scales) {
        std::fprintf(stderr, "SAW4: invalid saw4_flush_hot_range_musa arguments\n");
        std::abort();
    }
    hipLaunchKernelGGL(saw4_flush_hot_range_musa_kernel,
                       dim3(unsigned(kv_heads * 2), unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       hot_k, hot_v,
                       static_cast<uint8_t*>(k_codes), k_scales,
                       static_cast<uint8_t*>(v_codes), v_scales,
                       kv_heads, static_cast<long long>(first));
    check_launch();
}

void saw4_fill_hot_from_kv_musa(const float* k, const float* v,
                                uint16_t* hot_k, uint16_t* hot_v,
                                int kv_heads, int64_t pos, int rows,
                                const long long* at, void* stream) {
    if (rows <= 0) return;
    if (kv_heads <= 0 || (!at && pos < 0) || !k || !v || !hot_k || !hot_v) {
        std::fprintf(stderr, "SAW4: invalid saw4_fill_hot_from_kv_musa arguments\n");
        std::abort();
    }
    const int skip = rows > kHotTailSlots ? (rows - kHotTailSlots) : 0;
    const int cnt = rows - skip;
    hipLaunchKernelGGL(saw4_fill_hot_from_kv_musa_kernel,
                       dim3(unsigned(kv_heads * 2), unsigned(cnt)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       k, v, hot_k, hot_v, kv_heads, static_cast<long long>(pos), skip, at);
    check_launch();
}

void saw4_restore_hot_from_saw_musa(const void* k_codes, const uint16_t* k_scales,
                                    const void* v_codes, const uint16_t* v_scales,
                                    uint16_t* hot_k, uint16_t* hot_v,
                                    int kv_heads, int64_t first, int rows, void* stream) {
    if (rows <= 0) return;
    if (kv_heads <= 0 || first < 0 || !k_codes || !k_scales || !v_codes || !v_scales ||
        !hot_k || !hot_v) {
        std::fprintf(stderr, "SAW4: invalid saw4_restore_hot_from_saw_musa arguments\n");
        std::abort();
    }
    if (rows > kHotTailSlots) {
        first += int64_t(rows - kHotTailSlots);
        rows = kHotTailSlots;
    }
    hipLaunchKernelGGL(saw4_restore_hot_from_saw_musa_kernel,
                       dim3(unsigned(kv_heads * 2), unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(k_codes), k_scales,
                       static_cast<const uint8_t*>(v_codes), v_scales,
                       hot_k, hot_v, kv_heads, static_cast<long long>(first));
    check_launch();
}

// ============================================================================
// Wave CDM-15B + Wave X2: 0-Shfl SMEM 2-Row-Shared QSA Indexer Score + 0-Ballot Top-K
// ============================================================================

// Wave X17-C: 64-thread (2 warps, 2 blocks/CTA) 2-barrier 2-row QSA indexer scorer.
// s_red[2][2][4][32] = 2,048 B raw SMEM, 0-shfl / 0-ballot / 0-atomic.
// CTA-uniform Graph-safe zero-barrier early exit when both blocks are >= nv_max.
__global__ void __launch_bounds__(64, 4)
q4_qsa_score_r2_64t_2bar_musa_kernel(const float* __restrict__ idx_q,
                                     const float* __restrict__ idx_pool,
                                     float* __restrict__ score, int score_stride,
                                     int max_blocks, int idx_block, long long pos,
                                     int rows, const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[2][2][4][32]; // 2,048 B (<= 3,072 B cliff)
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_cta0 = int(blockIdx.x) * 2;
    const int b = b_cta0 + warp;
    const bool in_bounds = (b < max_blocks);

    const int t0 = int(blockIdx.y) * 2;
    const int t1 = t0 + 1;
    const bool has_t1 = (t1 < rows);
    const long long p_base = at ? at[0] : pos;
    const long long nv0 = (p_base + t0 + 1) / idx_block;
    const long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
    const long long nv_max = (nv1 > nv0) ? nv1 : nv0;

    // CTA-uniform Graph-safe zero-barrier early exit for blocks >= nv_max.
    if (b_cta0 >= nv_max) {
        if (in_bounds) {
            if (lane == 0) {
                score[size_t(t0) * size_t(score_stride) + size_t(b)] = -INFINITY;
            }
            if (lane == 1 && has_t1) {
                score[size_t(t1) * size_t(score_stride) + size_t(b)] = -INFINITY;
            }
        }
        return;
    }

    const bool v0 = in_bounds && (b < nv0);
    const bool v1 = in_bounds && has_t1 && (b < nv1);
    const bool need = (v0 || v1);

    const float4 k4 = need
        ? *reinterpret_cast<const float4*>(idx_pool + size_t(b) * 128u + size_t(lane) * 4u)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float* qt0 = idx_q + size_t(t0) * 512u;
    const float* qt1 = idx_q + size_t(t1) * 512u;

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    if (v0) {
        const float4 q00 = *reinterpret_cast<const float4*>(qt0 + 0u   + size_t(lane) * 4u);
        const float4 q01 = *reinterpret_cast<const float4*>(qt0 + 128u + size_t(lane) * 4u);
        const float4 q02 = *reinterpret_cast<const float4*>(qt0 + 256u + size_t(lane) * 4u);
        const float4 q03 = *reinterpret_cast<const float4*>(qt0 + 384u + size_t(lane) * 4u);
        d0_0 = k4.x * q00.x + k4.y * q00.y + k4.z * q00.z + k4.w * q00.w;
        d0_1 = k4.x * q01.x + k4.y * q01.y + k4.z * q01.z + k4.w * q01.w;
        d0_2 = k4.x * q02.x + k4.y * q02.y + k4.z * q02.z + k4.w * q02.w;
        d0_3 = k4.x * q03.x + k4.y * q03.y + k4.z * q03.z + k4.w * q03.w;
    }
    if (v1) {
        const float4 q10 = *reinterpret_cast<const float4*>(qt1 + 0u   + size_t(lane) * 4u);
        const float4 q11 = *reinterpret_cast<const float4*>(qt1 + 128u + size_t(lane) * 4u);
        const float4 q12 = *reinterpret_cast<const float4*>(qt1 + 256u + size_t(lane) * 4u);
        const float4 q13 = *reinterpret_cast<const float4*>(qt1 + 384u + size_t(lane) * 4u);
        d1_0 = k4.x * q10.x + k4.y * q10.y + k4.z * q10.z + k4.w * q10.w;
        d1_1 = k4.x * q11.x + k4.y * q11.y + k4.z * q11.z + k4.w * q11.w;
        d1_2 = k4.x * q12.x + k4.y * q12.y + k4.z * q12.z + k4.w * q12.w;
        d1_3 = k4.x * q13.x + k4.y * q13.y + k4.z * q13.z + k4.w * q13.w;
    }

    s_red[0][warp][0][lane] = d0_0;
    s_red[0][warp][1][lane] = d0_1;
    s_red[0][warp][2][lane] = d0_2;
    s_red[0][warp][3][lane] = d0_3;
    s_red[1][warp][0][lane] = d1_0;
    s_red[1][warp][1][lane] = d1_1;
    s_red[1][warp][2][lane] = d1_2;
    s_red[1][warp][3][lane] = d1_3;
    __syncthreads();

    if (lane < 4) {
        const float r0 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[0][warp][lane]);
        s_red[0][warp][0][lane] = (r0 > 0.0f ? r0 : 0.0f);
    } else if (lane < 8) {
        const int h = lane - 4;
        const float r1 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[1][warp][h]);
        s_red[1][warp][0][h] = (r1 > 0.0f ? r1 : 0.0f);
    }
    __syncthreads();

    if (in_bounds) {
        constexpr float inv_sqrt_d = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
        if (lane == 0) {
            const float s0 = s_red[0][warp][0][0];
            const float s1 = s_red[0][warp][0][1];
            const float s2 = s_red[0][warp][0][2];
            const float s3 = s_red[0][warp][0][3];
            const float tot0 = ((s0 + s1) + s2) + s3;
            score[size_t(t0) * size_t(score_stride) + size_t(b)] = v0 ? (tot0 * inv_sqrt_d) : -INFINITY;
        }
        if (lane == 1 && has_t1) {
            const float s0 = s_red[1][warp][0][0];
            const float s1 = s_red[1][warp][0][1];
            const float s2 = s_red[1][warp][0][2];
            const float s3 = s_red[1][warp][0][3];
            const float tot1 = ((s0 + s1) + s2) + s3;
            score[size_t(t1) * size_t(score_stride) + size_t(b)] = v1 ? (tot1 * inv_sqrt_d) : -INFINITY;
        }
    }
}

// 0-shfl general scorer (rows == 1 or arbitrary idx_heads / idx_dim).
// Strictly convergent across all 256 threads (zero warp/block early return before __syncthreads).
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_r1_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                            float* __restrict__ score, int score_stride, int max_blocks,
                            int idx_heads, int idx_dim, int idx_block, long long pos,
                            const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B (+20 B base = 1,044 B <= 3,072 B cliff)
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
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

__device__ __forceinline__ uint32_t q4_qsa_order_key_musa(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Wave X8-A: 0-atomic, 0-shfl, 0-ballot 4-bit SWAR 7-element chunk radix top-k + mathematical
// exact early exit (83 -> 14..17 barriers on b2_2200) + SMEM coalesced writeback (top_blocks <= 512).
// Raw static SMEM = 2,048 + 128 + 64 + 12 = 2,252 B (<= 2,500 B budget, 4-Cluster on mp_21, 0 LMEM).
// Exact element-for-element match vs upstream q4_qsa_topk_kernel (ascending order, tie-break, NaN, -0.0, tail).
__global__ void __launch_bounds__(256, 4)
q4_qsa_topk_musa_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos,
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
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = int(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        if (tid < n_tail) out[tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = n_tail;
        return;
    }
    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    const int cnt_local = (b1 > b0) ? (b1 - b0) : 0;

    // Register-cache up to 4 order_keys/thread for nv <= 1024 (1 DRAM read of score total; 0 LMEM).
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

    // 1-pass merged exclusive prefix sum over (gt, eq) using 8 parallel warps (32 + 8 steps).
    // Algebraic identity: total blocks selected before tid == excl_gt + min(eq_budget, excl_eq).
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

    if (top_blocks <= 512) {
        // Convergent WAR guard: all warps finish reading sm.scan before reusing union-aliased sm.sel_b!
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
        const int total_sel = top_blocks * idx_block;
        if (idx_block == 4) {
            for (int idx = tid; idx < total_sel; idx += 256) {
                out[idx] = (sm.sel_b[idx >> 2] << 2) + (idx & 3);
            }
        } else {
            for (int idx = tid; idx < total_sel; idx += 256) {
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
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}


// >4K QSA prefill tiled scorer (BM_q=16, BN=64, BK=4): 256 threads (16x16),
// sQ[64][4] + sK[64][4] = 2,048 B static SMEM (<= 2,500 B), 16 scalar FP32 accumulators/thread,
// 0 B LMEM, 0 shfl, 0 ballot, 0 atomic.
__global__ void __launch_bounds__(256, 4)
q4_qsa_prefill_tiled_score_musa_kernel(const float* __restrict__ idx_q,
                                       const float* __restrict__ idx_pool,
                                       float* __restrict__ score, int score_stride,
                                       int max_blocks, int idx_block, long long pos,
                                       int rows) {
    alignas(16) __shared__ float sQ[64][4]; // 1,024 B
    alignas(16) __shared__ float sK[64][4]; // 1,024 B (total 2,048 B <= 2,500 B)
    const int tid = int(threadIdx.x);
    const int ty = tid >> 4;   // 0..15 query within tile
    const int tx = tid & 15;   // 0..15 block-stripe within tile
    const int q_base = int(blockIdx.y) * 16;
    const int b_base = int(blockIdx.x) * 64;
    const int last_t = (q_base + 15 < rows) ? (q_base + 15) : (rows - 1);
    const long long nv_max = (last_t >= q_base) ? ((pos + last_t + 1) / idx_block) : 0;

    const int t = q_base + ty;
    const int b0 = b_base + tx;
    const int b1 = b0 + 16;
    const int b2 = b0 + 32;
    const int b3 = b0 + 48;

    // CTA-uniform zero-barrier early exit when all 64 blocks are >= nv_max.
    if (b_base >= nv_max) {
        if (t < rows) {
            float* sc_row = score + size_t(t) * size_t(score_stride);
            if (b0 < max_blocks) sc_row[b0] = -INFINITY;
            if (b1 < max_blocks) sc_row[b1] = -INFINITY;
            if (b2 < max_blocks) sc_row[b2] = -INFINITY;
            if (b3 < max_blocks) sc_row[b3] = -INFINITY;
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    const int load_r = tid >> 2;  // 0..63
    const int load_k = tid & 3;   // 0..3
    const int q_t = q_base + (load_r >> 2);
    const int q_h = load_r & 3;
    const bool q_in = (q_t < rows);
    const int k_b = b_base + load_r;
    const bool k_in = (k_b < max_blocks && k_b < nv_max);
    const float* q_ptr = q_in ? (idx_q + (size_t(q_t) * 4u + size_t(q_h)) * 128u) : nullptr;
    const float* k_ptr = k_in ? (idx_pool + size_t(k_b) * 128u) : nullptr;
    const int q_row_base = ty * 4;

#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 4) {
        sQ[load_r][load_k] = q_in ? q_ptr[k0 + load_k] : 0.0f;
        sK[load_r][load_k] = k_in ? k_ptr[k0 + load_k] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float q0 = sQ[q_row_base + 0][kk];
            const float q1 = sQ[q_row_base + 1][kk];
            const float q2 = sQ[q_row_base + 2][kk];
            const float q3 = sQ[q_row_base + 3][kk];
            const float k0v = sK[tx +  0][kk];
            const float k1v = sK[tx + 16][kk];
            const float k2v = sK[tx + 32][kk];
            const float k3v = sK[tx + 48][kk];
            a00 = fmaf(q0, k0v, a00);
            a01 = fmaf(q0, k1v, a01);
            a02 = fmaf(q0, k2v, a02);
            a03 = fmaf(q0, k3v, a03);
            a10 = fmaf(q1, k0v, a10);
            a11 = fmaf(q1, k1v, a11);
            a12 = fmaf(q1, k2v, a12);
            a13 = fmaf(q1, k3v, a13);
            a20 = fmaf(q2, k0v, a20);
            a21 = fmaf(q2, k1v, a21);
            a22 = fmaf(q2, k2v, a22);
            a23 = fmaf(q2, k3v, a23);
            a30 = fmaf(q3, k0v, a30);
            a31 = fmaf(q3, k1v, a31);
            a32 = fmaf(q3, k2v, a32);
            a33 = fmaf(q3, k3v, a33);
        }
        if (k0 + 4 < 128) __syncthreads();
    }

    if (t < rows) {
        const long long nv = (pos + t + 1) / idx_block;
        constexpr float inv_sqrt_d = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
        float* sc_row = score + size_t(t) * size_t(score_stride);
        if (b0 < max_blocks) {
            const float s0 = (a00 > 0.0f ? a00 : 0.0f);
            const float s1 = (a10 > 0.0f ? a10 : 0.0f);
            const float s2 = (a20 > 0.0f ? a20 : 0.0f);
            const float s3 = (a30 > 0.0f ? a30 : 0.0f);
            sc_row[b0] = (b0 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b1 < max_blocks) {
            const float s0 = (a01 > 0.0f ? a01 : 0.0f);
            const float s1 = (a11 > 0.0f ? a11 : 0.0f);
            const float s2 = (a21 > 0.0f ? a21 : 0.0f);
            const float s3 = (a31 > 0.0f ? a31 : 0.0f);
            sc_row[b1] = (b1 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b2 < max_blocks) {
            const float s0 = (a02 > 0.0f ? a02 : 0.0f);
            const float s1 = (a12 > 0.0f ? a12 : 0.0f);
            const float s2 = (a22 > 0.0f ? a22 : 0.0f);
            const float s3 = (a32 > 0.0f ? a32 : 0.0f);
            sc_row[b2] = (b2 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b3 < max_blocks) {
            const float s0 = (a03 > 0.0f ? a03 : 0.0f);
            const float s1 = (a13 > 0.0f ? a13 : 0.0f);
            const float s2 = (a23 > 0.0f ? a23 : 0.0f);
            const float s3 = (a33 > 0.0f ? a33 : 0.0f);
            sc_row[b3] = (b3 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
    }
}

// >4K QSA wide coalesced radix top-k: 256 threads/CTA, 1 CTA/query row qi.
// 0 shfl, 0 ballot, 0 atomic, 0 B LMEM, static SMEM = 2,304 B (<= 2,500 B).
// Exact 0-ULP match to upstream qwen4.cu:600-710 (ascending order, tie-break, NaN, -0.0, tail).
__global__ void __launch_bounds__(256, 4)
q4_qsa_topk_wide_musa_kernel(const float* __restrict__ score, int score_stride,
                             int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                             int top_blocks, int idx_block, long long pos,
                             const long long* __restrict__ at) {
    alignas(16) __shared__ uint32_t s_lo[256];  // 1,024 B
    alignas(16) __shared__ uint32_t s_hi[256];  // 1,024 B
    alignas(16) __shared__ uint32_t s_ctrl[64]; //   256 B (total = 2,304 B <= 2,500 B)

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = int(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        const int emit_tail = (n_tail < sel_cap) ? n_tail : sel_cap;
        for (int idx = tid; idx < emit_tail; idx += 256) {
            out[idx] = nv * idx_block + idx;
        }
        if (tid == 0) sel_count[qi] = emit_tail;
        return;
    }
    if (nv <= top_blocks) {
        const int emit_kv = (n_kv < sel_cap) ? n_kv : sel_cap;
        if (tid == 0) sel_count[qi] = emit_kv;
        for (int j = tid; j < emit_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);

    // Unpack and reduce 2 packed 16-bit counter pairs (4 bins) across all 256 threads into s_ctrl[out_base..+3].
    auto reduce4_packed = [&](uint32_t pa, uint32_t pb, int out_base) {
        s_lo[tid] = pa;
        s_hi[tid] = pb;
        __syncthreads();
        if (tid < 32) {
            const int w = tid >> 2;
            const int c = tid & 3;
            const uint32_t* src = (c < 2) ? (s_lo + (w << 5)) : (s_hi + (w << 5));
            uint32_t sum = 0u;
            if ((c & 1) == 0) {
#pragma unroll
                for (int u = 0; u < 32; ++u) sum += (src[u] & 0xFFFFu);
            } else {
#pragma unroll
                for (int u = 0; u < 32; ++u) sum += (src[u] >> 16);
            }
            s_ctrl[32 + tid] = sum;
        }
        __syncthreads();
        if (tid < 4) {
            uint32_t tot = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_ctrl[32 + (w << 2) + tid];
            s_ctrl[out_base + tid] = tot;
        }
        __syncthreads();
    };

    // Pass 0: coalesced striped scan tracking 4-bit top bins h0..h7, speculative 9-bit exponent
    // window [0x178..0x187] (e0..e7), and hi_cnt (key >= 0xC4000000u).
    uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u;
    uint32_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u, e4 = 0u, e5 = 0u, e6 = 0u, e7 = 0u;
    uint32_t hi_cnt = 0u;
#pragma unroll 1
    for (int b = tid; b < nv; b += 256) {
        const uint32_t k = q4_qsa_order_key_musa(sc[b]);
        const uint32_t hb = (k >> 28) & 15u;
        const uint32_t h_inc = (hb & 1u) ? 0x00010000u : 0x00000001u;
        const uint32_t hp = hb >> 1;
        h0 += (hp == 0u) ? h_inc : 0u;
        h1 += (hp == 1u) ? h_inc : 0u;
        h2 += (hp == 2u) ? h_inc : 0u;
        h3 += (hp == 3u) ? h_inc : 0u;
        h4 += (hp == 4u) ? h_inc : 0u;
        h5 += (hp == 5u) ? h_inc : 0u;
        h6 += (hp == 6u) ? h_inc : 0u;
        h7 += (hp == 7u) ? h_inc : 0u;

        if (k >= 0xC4000000u) {
            ++hi_cnt;
        } else if (k >= 0xBC000000u) {
            const uint32_t eb = (k >> 23) - 0x178u;
            const uint32_t e_inc = (eb & 1u) ? 0x00010000u : 0x00000001u;
            const uint32_t ep = eb >> 1;
            e0 += (ep == 0u) ? e_inc : 0u;
            e1 += (ep == 1u) ? e_inc : 0u;
            e2 += (ep == 2u) ? e_inc : 0u;
            e3 += (ep == 3u) ? e_inc : 0u;
            e4 += (ep == 4u) ? e_inc : 0u;
            e5 += (ep == 5u) ? e_inc : 0u;
            e6 += (ep == 6u) ? e_inc : 0u;
            e7 += (ep == 7u) ? e_inc : 0u;
        }
    }

    reduce4_packed(h0, h1,  0);
    reduce4_packed(h2, h3,  4);
    reduce4_packed(h4, h5,  8);
    reduce4_packed(h6, h7, 12);
    reduce4_packed(e0, e1, 16);
    reduce4_packed(e2, e3, 20);
    reduce4_packed(e4, e5, 24);
    reduce4_packed(e6, e7, 28);

    // Reduce hi_cnt across all 256 threads via 8 warps.
    s_lo[tid] = hi_cnt;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* src = s_lo + (tid << 5);
        uint32_t sum = 0u;
#pragma unroll
        for (int u = 0; u < 32; ++u) sum += src[u];
        s_ctrl[32 + tid] = sum;
    }
    __syncthreads();

    int shift = 32;
    uint32_t prefix = 0u;
    int above = 0;
    bool exact_ge_mode = false;

    if (tid == 0) {
        int hi_tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) hi_tot += int(s_ctrl[32 + w]);
        int sum_e = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum_e += int(s_ctrl[16 + i]);

        if (hi_tot < top_blocks && hi_tot + sum_e >= top_blocks) {
            int cum = hi_tot;
            int d = 15;
            for (; d > 0; --d) {
                if (cum + int(s_ctrl[16 + d]) >= top_blocks) break;
                cum += int(s_ctrl[16 + d]);
            }
            const uint32_t next_prefix = (0x178u + uint32_t(d)) << 23;
            if (cum + int(s_ctrl[16 + d]) == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 0u;
            } else {
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 23u;
            }
        } else {
            int cum = 0;
            int d = 15;
            for (; d > 0; --d) {
                if (cum + int(s_ctrl[d]) >= top_blocks) break;
                cum += int(s_ctrl[d]);
            }
            const uint32_t next_prefix = uint32_t(d) << 28;
            if (cum + int(s_ctrl[d]) == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 0u;
            } else {
                shift -= 4;
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = uint32_t(shift);
            }
        }
    }
    __syncthreads();
    exact_ge_mode = (s_ctrl[48] != 0u);
    above = int(s_ctrl[49]);
    prefix = s_ctrl[50];
    shift = int(s_ctrl[51]);
    __syncthreads();

    // Subsequent 5-bit passes (step = min(5, shift)) with scalar 16-bit packed counters r0..r15.
#pragma unroll 1
    while (shift > 0 && !exact_ge_mode) {
        const int step = (shift >= 5) ? 5 : shift;
        const int next_shift = shift - step;
        const int nbins = 1 << step;
        const uint32_t bin_mask = uint32_t(nbins - 1);
        const uint32_t hi_mask = 0xFFFFFFFFu << shift;

        uint32_t r0 = 0u,  r1 = 0u,  r2 = 0u,  r3 = 0u;
        uint32_t r4 = 0u,  r5 = 0u,  r6 = 0u,  r7 = 0u;
        uint32_t r8 = 0u,  r9 = 0u,  r10 = 0u, r11 = 0u;
        uint32_t r12 = 0u, r13 = 0u, r14 = 0u, r15 = 0u;
#pragma unroll 1
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = q4_qsa_order_key_musa(sc[b]);
            if ((k & hi_mask) == prefix) {
                const uint32_t rb = (k >> next_shift) & bin_mask;
                const uint32_t r_inc = (rb & 1u) ? 0x00010000u : 0x00000001u;
                const uint32_t rp = rb >> 1;
                r0  += (rp ==  0u) ? r_inc : 0u;
                r1  += (rp ==  1u) ? r_inc : 0u;
                r2  += (rp ==  2u) ? r_inc : 0u;
                r3  += (rp ==  3u) ? r_inc : 0u;
                r4  += (rp ==  4u) ? r_inc : 0u;
                r5  += (rp ==  5u) ? r_inc : 0u;
                r6  += (rp ==  6u) ? r_inc : 0u;
                r7  += (rp ==  7u) ? r_inc : 0u;
                r8  += (rp ==  8u) ? r_inc : 0u;
                r9  += (rp ==  9u) ? r_inc : 0u;
                r10 += (rp == 10u) ? r_inc : 0u;
                r11 += (rp == 11u) ? r_inc : 0u;
                r12 += (rp == 12u) ? r_inc : 0u;
                r13 += (rp == 13u) ? r_inc : 0u;
                r14 += (rp == 14u) ? r_inc : 0u;
                r15 += (rp == 15u) ? r_inc : 0u;
            }
        }

        reduce4_packed(r0,  r1,   0);
        reduce4_packed(r2,  r3,   4);
        if (nbins > 8) {
            reduce4_packed(r4,  r5,   8);
            reduce4_packed(r6,  r7,  12);
            reduce4_packed(r8,  r9,  16);
            reduce4_packed(r10, r11, 20);
            reduce4_packed(r12, r13, 24);
            reduce4_packed(r14, r15, 28);
        }

        if (tid == 0) {
            int cum = above;
            int d = nbins - 1;
            for (; d > 0; --d) {
                if (cum + int(s_ctrl[d]) >= top_blocks) break;
                cum += int(s_ctrl[d]);
            }
            const uint32_t next_prefix = prefix | (uint32_t(d) << next_shift);
            if (cum + int(s_ctrl[d]) == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 0u;
            } else {
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = uint32_t(next_shift);
            }
        }
        __syncthreads();
        exact_ge_mode = (s_ctrl[48] != 0u);
        above = int(s_ctrl[49]);
        prefix = s_ctrl[50];
        shift = int(s_ctrl[51]);
        __syncthreads();
    }

    // Coalesced 4096-wide super-tile ascending extraction.
    const uint32_t thr = prefix;
    int total_taken = 0;
    int rem_eq = exact_ge_mode ? 0 : (top_blocks - above);

#pragma unroll 1
    for (int super_base = 0; super_base < nv && total_taken < top_blocks; super_base += 4096) {
        if (tid < 16) s_ctrl[tid] = 0u;
        __syncthreads();

        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;
#pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const int b = super_base + (j << 8) + tid;
            if (b < nv) {
                const uint32_t k = q4_qsa_order_key_musa(sc[b]);
                const bool is_gt = exact_ge_mode ? (k >= thr) : (k > thr);
                const bool is_eq = (!exact_ge_mode) && (k == thr);
                if (is_gt) {
                    gt_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                } else if (is_eq && rem_eq > 0) {
                    eq_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                }
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int j = 0; j < 16 && total_taken < top_blocks; ++j) {
            if (s_ctrl[j] == 0u) continue;
            const uint32_t g = (gt_mask >> j) & 1u;
            const uint32_t e = (eq_mask >> j) & 1u;
            s_lo[tid] = (g << 16) | e;
            __syncthreads();

            // 8-warp parallel exclusive prefix sum of packed ((is_gt << 16) | is_eq) in s_lo[256].
            if (lane == 0) {
                uint32_t acc = 0u;
                const int base_i = wave << 5;
#pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const uint32_t v = s_lo[base_i + i];
                    s_lo[base_i + i] = acc;
                    acc += v;
                }
                s_ctrl[32 + wave] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = s_ctrl[32 + w];
                    s_ctrl[32 + w] = acc;
                    acc += v;
                }
                s_ctrl[40] = acc;
            }
            __syncthreads();

            const uint32_t pref = s_lo[tid] + s_ctrl[32 + wave];
            const int gt_off = int(pref >> 16);
            const int eq_off = int(pref & 0xFFFFu);
            const bool take = (g != 0u) || (e != 0u && eq_off < rem_eq);
            if (take) {
                const int take_off = gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq);
                const int blk_slot = total_taken + take_off;
                const int b = super_base + (j << 8) + tid;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t tile_tot = s_ctrl[40];
            const int tile_gt = int(tile_tot >> 16);
            const int tile_eq = int(tile_tot & 0xFFFFu);
            const int eq_used = (tile_eq < rem_eq) ? tile_eq : rem_eq;
            total_taken += tile_gt + eq_used;
            rem_eq -= eq_used;
            __syncthreads();
        }
        __syncthreads();
    }

    const int base_sel = top_blocks * idx_block;
    for (int c = tid; c < n_tail; c += 256) {
        if (base_sel + c < sel_cap) {
            out[base_sel + c] = nv * idx_block + c;
        }
    }
    if (tid == 0) {
        const int tot = base_sel + n_tail;
        sel_count[qi] = (tot < sel_cap) ? tot : sel_cap;
    }
}


// Quantized idx_pool MUSA QSA score kernels (Q4G32 / Q8G16), 0-shfl, 0-ballot, 0-atomic, <= 2,048 B SMEM.
template <int Fmt>
__global__ void __launch_bounds__(64, 4)
q4_qsa_score_r2_64t_2bar_quant_musa_kernel(const float* __restrict__ idx_q,
                                           const uint8_t* __restrict__ idx_pool,
                                           float* __restrict__ score, int score_stride,
                                           int max_blocks, int idx_block, long long pos,
                                           int rows, const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[2][2][4][32]; // 2,048 B
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_cta0 = int(blockIdx.x) * 2;
    const int b = b_cta0 + warp;
    const bool in_bounds = (b < max_blocks);

    const int t0 = int(blockIdx.y) * 2;
    const int t1 = t0 + 1;
    const bool has_t1 = (t1 < rows);
    const long long p_base = at ? at[0] : pos;
    const long long nv0 = (p_base + t0 + 1) / idx_block;
    const long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
    const long long nv_max = (nv1 > nv0) ? nv1 : nv0;

    if (b_cta0 >= nv_max) {
        if (in_bounds) {
            if (lane == 0) score[size_t(t0) * size_t(score_stride) + size_t(b)] = -INFINITY;
            if (lane == 1 && has_t1) score[size_t(t1) * size_t(score_stride) + size_t(b)] = -INFINITY;
        }
        return;
    }

    const bool v0 = in_bounds && (b < nv0);
    const bool v1 = in_bounds && has_t1 && (b < nv1);
    const bool need = (v0 || v1);

    const float4 k4 = need
        ? herd::idx_pool_quant::decode_lane4(idx_pool + size_t(b) * kBlkBytes, lane, kFmt)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float* qt0 = idx_q + size_t(t0) * 512u;
    const float* qt1 = idx_q + size_t(t1) * 512u;

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    if (v0) {
        const float4 q00 = *reinterpret_cast<const float4*>(qt0 + 0u   + size_t(lane) * 4u);
        const float4 q01 = *reinterpret_cast<const float4*>(qt0 + 128u + size_t(lane) * 4u);
        const float4 q02 = *reinterpret_cast<const float4*>(qt0 + 256u + size_t(lane) * 4u);
        const float4 q03 = *reinterpret_cast<const float4*>(qt0 + 384u + size_t(lane) * 4u);
        d0_0 = k4.x * q00.x + k4.y * q00.y + k4.z * q00.z + k4.w * q00.w;
        d0_1 = k4.x * q01.x + k4.y * q01.y + k4.z * q01.z + k4.w * q01.w;
        d0_2 = k4.x * q02.x + k4.y * q02.y + k4.z * q02.z + k4.w * q02.w;
        d0_3 = k4.x * q03.x + k4.y * q03.y + k4.z * q03.z + k4.w * q03.w;
    }
    if (v1) {
        const float4 q10 = *reinterpret_cast<const float4*>(qt1 + 0u   + size_t(lane) * 4u);
        const float4 q11 = *reinterpret_cast<const float4*>(qt1 + 128u + size_t(lane) * 4u);
        const float4 q12 = *reinterpret_cast<const float4*>(qt1 + 256u + size_t(lane) * 4u);
        const float4 q13 = *reinterpret_cast<const float4*>(qt1 + 384u + size_t(lane) * 4u);
        d1_0 = k4.x * q10.x + k4.y * q10.y + k4.z * q10.z + k4.w * q10.w;
        d1_1 = k4.x * q11.x + k4.y * q11.y + k4.z * q11.z + k4.w * q11.w;
        d1_2 = k4.x * q12.x + k4.y * q12.y + k4.z * q12.z + k4.w * q12.w;
        d1_3 = k4.x * q13.x + k4.y * q13.y + k4.z * q13.z + k4.w * q13.w;
    }

    s_red[0][warp][0][lane] = d0_0;
    s_red[0][warp][1][lane] = d0_1;
    s_red[0][warp][2][lane] = d0_2;
    s_red[0][warp][3][lane] = d0_3;
    s_red[1][warp][0][lane] = d1_0;
    s_red[1][warp][1][lane] = d1_1;
    s_red[1][warp][2][lane] = d1_2;
    s_red[1][warp][3][lane] = d1_3;
    __syncthreads();

    if (lane < 4) {
        const float r0 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[0][warp][lane]);
        s_red[0][warp][0][lane] = (r0 > 0.0f ? r0 : 0.0f);
    } else if (lane < 8) {
        const int h = lane - 4;
        const float r1 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[1][warp][h]);
        s_red[1][warp][0][h] = (r1 > 0.0f ? r1 : 0.0f);
    }
    __syncthreads();

    if (in_bounds) {
        constexpr float inv_sqrt_d = 0.08838834764831845f;
        if (lane == 0) {
            const float tot0 = ((s_red[0][warp][0][0] + s_red[0][warp][0][1]) +
                                s_red[0][warp][0][2]) + s_red[0][warp][0][3];
            score[size_t(t0) * size_t(score_stride) + size_t(b)] = v0 ? (tot0 * inv_sqrt_d) : -INFINITY;
        }
        if (lane == 1 && has_t1) {
            const float tot1 = ((s_red[1][warp][0][0] + s_red[1][warp][0][1]) +
                                s_red[1][warp][0][2]) + s_red[1][warp][0][3];
            score[size_t(t1) * size_t(score_stride) + size_t(b)] = v1 ? (tot1 * inv_sqrt_d) : -INFINITY;
        }
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_r1_quant_musa_kernel(const float* __restrict__ idx_q, const uint8_t* __restrict__ idx_pool,
                                  float* __restrict__ score, int score_stride, int max_blocks,
