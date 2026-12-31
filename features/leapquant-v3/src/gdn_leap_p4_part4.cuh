float* g_fp32_scratch_buf = nullptr;
std::size_t g_fp32_scratch_bytes = 0;
void* g_fp32_scratch_last_stream = nullptr;
bool g_fp32_scratch_pinned_by_graph = false;

}  // namespace

Config parse_config_from_env() {
    Config cfg{};
    cfg.enabled = herd::parse_strict_toggle_getenv("leapquant", "HERD_LEAP", false);
    parse_int_env("HERD_LEAP_WINDOW", 1, kMaxWindow, cfg.window);
    parse_int_env("HERD_LEAP_RANK", 0, kMaxRank, cfg.rank);
    return cfg;
}

void leap_gdn_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* s,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg,
    void* out_q8) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_step: requires dim == 128");
    require_arg(n_head > 0 && k_heads > 0, "leap_gdn_step: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const unsigned sn = snap ? snaps : 0u;
    const hipStream_t st = as_stream(stream);

    if (rows == 1 && !sn && n_head >= 16) {
        // A valid journal can't reach the maximum configured window on
        // entry, so the common preparation needs no dense repair tile.
        if (window == kMaxWindow)
            leap_gdn_prepare_heads<kHeadDim><<<std::max(n_head, k_heads), kHeadDim, 0, st>>>(
                s, qkv, alpha, beta, dt, a, n_head, k_heads, window, rank, norm_eps);
        else
            leap_gdn_prepare_heads<kStateThreads><<<std::max(n_head, k_heads), kStateThreads, 0, st>>>(
                s, qkv, alpha, beta, dt, a, n_head, k_heads, window, rank, norm_eps);
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_slice_musa_kernel<<<n_head * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, s, out, k_heads, window, rank, out_q8);
        leap_gdn_skinny_finish_musa_kernel<<<n_head, kHeadDim, 0, st>>>(
            qkv, alpha, s, out, k_heads, window, rank, z, o_norm, norm_eps, cfg.output_sigmoid, out_q8);
#else
        leap_gdn_skinny_kernel<<<n_head * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, s, out, k_heads, window, rank, z, o_norm, norm_eps, cfg.output_sigmoid,
            out_q8);
#endif
    } else {
        leap_gdn_norm_kernel<true><<<rows * k_heads, kHeadDim, 0, st>>>(
            qkv, k_heads, row_n, norm_eps, alpha, beta, dt, a, n_head);
        leap_gdn_state_kernel<<<n_head, kStateThreads, 0, st>>>(
            qkv, alpha, beta, s, out, n_head, k_heads, rows, snap, stride, sn, window, rank,
            cfg.output_sigmoid);
        leap_gdn_out_kernel<<<rows * n_head, kHeadDim, 0, st>>>(
            out, z, o_norm, norm_eps, cfg.output_sigmoid, out_q8);
    }
    check_hip(hipGetLastError(), "leap_gdn_step");
}

template <bool InitHead>
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_l2_gates_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, float* __restrict__ past,
    float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    int k_heads, int v_heads, int rows, float eps,
    float* __restrict__ snap_past, std::size_t stride, unsigned snaps,
    float* __restrict__ state = nullptr, int rank = 0) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (b >= conv_heads) return;

    __shared__ float part[4];
    const int conv_dim = conv_heads * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const int c = b * kHeadDim + d;
    const bool is_q = b < k_heads;
    const bool is_qk = b < 2 * k_heads;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    const float* wc = conv_w + std::size_t(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + std::size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[std::size_t(t) * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = leap_snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + std::size_t(c) * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * dev_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[std::size_t(t) * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;

    if (b == 2 * k_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += int(blockDim.x)) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = dev_sigmoid(raw_b);
        }
    }

    if constexpr (InitHead) {
        if (b < v_heads) {
            auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(b) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (d == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[d] = dev_bits_half(1.0f);
                for (int i = d; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

__global__ void __launch_bounds__(kStateThreads) leap_q4_repair_heads_kernel(
    float* __restrict__ state, int heads, int window, int rank) {
    const int h = blockIdx.x, tid = threadIdx.x;
    if (h >= heads) return;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic == kPackMagic) {
        if (header.j_count < static_cast<unsigned>(window) || header.j_count >= kMaxWindow ||
            header.rank > kMaxRank) return;
        __shared__ CommitTile tile;
        float c[kTileKeys];
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
        commit_window<false>(ph, c, rank, tile);
        if (tid == 0) ph->hdr.j_count = 0;
        return;
    }
    if (!zero_slot(reinterpret_cast<const float*>(ph))) return;
    if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
    if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
    for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kStateThreads)
        ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
}

__global__ void __launch_bounds__(kStateThreads) leap_q4_repair_seqs_heads_kernel(
    const SeqBatch seqs, int heads, int window, int rank) {
    const int h = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
    if (seq >= seqs.n || h >= heads) return;
    float* state = seqs.state[seq];
    if (!state) return;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic == kPackMagic) {
        if (header.j_count < static_cast<unsigned>(window) || header.j_count >= kMaxWindow ||
            header.rank > kMaxRank) return;
        __shared__ CommitTile tile;
        float c[kTileKeys];
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
        commit_window<false>(ph, c, rank, tile);
        if (tid == 0) ph->hdr.j_count = 0;
        return;
    }
    if (!zero_slot(reinterpret_cast<const float*>(ph))) return;
    if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
    if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
    for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kStateThreads)
        ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
}

template <bool QUANT>
__global__ void __launch_bounds__(kHeadDim) leap_q4_out_sigmoid_quant_kernel(
    float* __restrict__ out, const float* __restrict__ qkv_gate,
    const float* __restrict__ o_norm, LeapQ8Block* __restrict__ out_xq,
    int v_heads, int conv_dim, float eps, bool output_sigmoid) {
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);

    const std::size_t at = std::size_t(bh) * kHeadDim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[std::size_t(t) * qg_stride + std::size_t(conv_dim) + std::size_t(h) * kHeadDim + d];
    const float y = o / sqrtf(os / float(kHeadDim) + eps) * o_norm[d] * dev_output_gate(z, output_sigmoid);
    out[at] = y;
    if constexpr (QUANT) {
        LeapQ8Block* q_row = out_xq + std::size_t(t) * (d_inner >> 5);
#if defined(__MUSA_BUILD__)
        leap_q8_put_128_musa(q_row, h * kHeadDim + d, y);
#else
        leap_q8_put(q_row, h * kHeadDim + d, y);
#endif
    }
}

void leap_q4_gdn_decode_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* past,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    float* state,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_past,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg,
    bool need_repair) {
    if (rows <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_decode_fused: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_decode_fused: heads must be positive");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);

    if (rows == 1 && !sn_s && v_heads >= 16 && (window == kMaxWindow || !need_repair)) {
#if defined(__MUSA_BUILD__)
        leap_q4_conv_l2_gates_shfl_musa_kernel<true><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, eps, snap_past, stride, sn_p, state, rank);
        leap_gdn_skinny_slice_musa_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank, out_xq);
        leap_gdn_skinny_finish_shfl_musa_kernel<<<v_heads, kHeadDim, 0, st>>>(
            qkv_tmp, alpha_tmp, state, out, k_heads, window, rank,
            qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
#else
        leap_q4_conv_l2_gates_kernel<true><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p, state, rank);
        leap_gdn_skinny_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank,
            qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
#endif
    } else if (rows == 1 && !sn_s && v_heads >= 16) {
        leap_q4_conv_l2_gates_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
        leap_q4_repair_heads_kernel<<<v_heads, kStateThreads, 0, st>>>(state, v_heads, window, rank);
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_slice_musa_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank, out_xq);
        leap_gdn_skinny_finish_musa_kernel<<<v_heads, kHeadDim, 0, st>>>(
            qkv_tmp, alpha_tmp, state, out, k_heads, window, rank,
            qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
#else
        leap_gdn_skinny_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank,
            qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
#endif
#if defined(__MUSA_BUILD__)
    } else if (rows >= 2 && rows <= 8 && v_heads >= 16 && (window == kMaxWindow || !need_repair)) {
        leap_q4_conv_l2_gates_shfl_window_musa_kernel<<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p, state, rank);
        leap_q4_gdn_window_head32_512_musa_kernel<<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, v_heads, rows, window, rank,
            qkv_gate, conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq, snap_state, stride, sn_s);
#endif
    } else {
        leap_q4_conv_l2_gates_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
        leap_gdn_state_kernel<<<v_heads, kStateThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, v_heads, k_heads, rows,
            snap_state, stride, sn_s, window, rank, cfg.output_sigmoid);
        if (out_xq)
            leap_q4_out_sigmoid_quant_kernel<true><<<rows * v_heads, kHeadDim, 0, st>>>(
                out, qkv_gate, o_norm, static_cast<LeapQ8Block*>(out_xq),
                v_heads, conv_dim, eps, cfg.output_sigmoid);
        else
            leap_q4_out_sigmoid_quant_kernel<false><<<rows * v_heads, kHeadDim, 0, st>>>(
                out, qkv_gate, o_norm, nullptr,
                v_heads, conv_dim, eps, cfg.output_sigmoid);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_decode_fused");
}

void leap_gdn_step_seqs(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg,
    void* out_q8,
    bool need_repair) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_step_seqs: requires dim == 128");
    require_arg(seqs.n >= 1 && seqs.n <= SeqBatch::kMax, "leap_gdn_step_seqs: 1 to 32 sequences");
    require_arg(n_head > 0 && k_heads > 0, "leap_gdn_step_seqs: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const hipStream_t st = as_stream(stream);

    bool skinny_seqs = (n_head >= 16);
    for (int i = 0; i < seqs.n && skinny_seqs; ++i) {
        if (seqs.rows[i] != 1 || seqs.snap[i] != nullptr) skinny_seqs = false;
    }
    if (skinny_seqs) {
        leap_gdn_prepare_seqs_heads<<<
            dim3(static_cast<unsigned>(std::max(n_head, k_heads)), static_cast<unsigned>(seqs.n)),
            kHeadDim, 0, st>>>(
            seqs, qkv, k_heads, row_n, norm_eps, alpha, beta, dt, a, n_head, rank);
        if (window < kMaxWindow && need_repair) {
            leap_q4_repair_seqs_heads_kernel<<<
                dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
                kStateThreads, 0, st>>>(seqs, n_head, window, rank);
        }
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_seqs_slice_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, seqs, out, n_head, k_heads, window, rank, out_q8);
        leap_gdn_skinny_seqs_finish_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
            kHeadDim, 0, st>>>(
            qkv, alpha, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8);
#else
        leap_gdn_skinny_seqs_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8);
#endif
    } else {
        leap_gdn_norm_kernel<true><<<static_cast<unsigned>(rows * k_heads), kHeadDim, 0, st>>>(
            qkv, k_heads, row_n, norm_eps, alpha, beta, dt, a, n_head);
        const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n));
        leap_gdn_state_seqs_kernel<<<grid, kStateThreads, 0, st>>>(
            qkv, alpha, beta, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8);
    }
    check_hip(hipGetLastError(), "leap_gdn_step_seqs");
}

void leap_q4_gdn_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg,
    void* out_q8,
    bool need_repair) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_q4_gdn_step_seqs_fused: requires dim == 128");
    require_arg(seqs.n >= 1 && seqs.n <= SeqBatch::kMax, "leap_q4_gdn_step_seqs_fused: 1 to 32 sequences");
    require_arg(n_head > 0 && k_heads > 0, "leap_q4_gdn_step_seqs_fused: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const int conv_heads = 2 * k_heads + n_head;
    const std::size_t conv_dim = std::size_t(conv_heads) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);

    SeqConvBatch conv_batch{};
    for (int i = 0; i < seqs.n; ++i) {
        conv_batch.past[i] = past[i];
        conv_batch.snap[i] = past_snap ? past_snap[i] : nullptr;
    }

    bool skinny_seqs = (n_head >= 16);
    for (int i = 0; i < seqs.n && skinny_seqs; ++i) {
        if (seqs.rows[i] != 1 || seqs.snap[i] != nullptr) skinny_seqs = false;
    }
    const dim3 conv_grid(static_cast<unsigned>(conv_heads), static_cast<unsigned>(seqs.n));
    if (skinny_seqs) {
#if defined(__MUSA_BUILD__)
        if (seqs.n >= 2 && n_head == 2 * k_heads && (window == kMaxWindow || !need_repair)) {
            leap_q4_gdn_mega_seqs_musa_kernel<<<
                dim3(static_cast<unsigned>(k_heads), static_cast<unsigned>(seqs.n)),
                512, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv_batch, seqs, dt, a, o_norm, out, out_q8,
                k_heads, window, rank, norm_eps, cfg.output_sigmoid);
            check_hip(hipGetLastError(), "leap_q4_gdn_step_seqs_fused");
            return;
        }
        if (seqs.n == 1 && (window == kMaxWindow || !need_repair)) {
            const std::size_t row0 = static_cast<std::size_t>(seqs.first[0]);
            const float* qg0 = qkv_gate + row0 * qg_stride;
            const float* ba0 = beta_alpha + row0 * (2 * std::size_t(n_head));
            const float* z0 = z + row0 * qg_stride;
            float* out0 = out + row0 * d_inner;
            auto* q8_0 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
            const unsigned sn0 = conv_batch.snap[0] ? 1u : 0u;
            leap_q4_conv_l2_gates_shfl_musa_kernel<true><<<conv_heads, kHeadDim, 0, st>>>(
                qg0, ba0, conv_w, conv_batch.past[0], qkv_tmp, alpha_tmp, beta_tmp, dt, a,
                k_heads, n_head, norm_eps, conv_batch.snap[0], 0u, sn0, seqs.state[0], rank);
            leap_gdn_skinny_slice_musa_kernel<<<n_head * kDecodeSlices, kDecodeThreads, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], out0, k_heads, window, rank, q8_0);
            leap_gdn_skinny_finish_shfl_musa_kernel<<<n_head, kHeadDim, 0, st>>>(
                qkv_tmp, alpha_tmp, seqs.state[0], out0, k_heads, window, rank,
                z0, o_norm, norm_eps, cfg.output_sigmoid, q8_0);
            check_hip(hipGetLastError(), "leap_q4_gdn_step_seqs_fused");
            return;
        }
#endif
        if (window == kMaxWindow || !need_repair) {
            leap_q4_conv_norm_gates_seqs_kernel<true><<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, n_head, k_heads, norm_eps, rank);
        } else {
            leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, n_head, k_heads, norm_eps, rank);
            leap_q4_repair_seqs_heads_kernel<<<
                dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
                kStateThreads, 0, st>>>(seqs, n_head, window, rank);
        }
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_seqs_slice_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs, out, n_head, k_heads, window, rank, out_q8);
        leap_gdn_skinny_seqs_finish_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
            kHeadDim, 0, st>>>(
            qkv_tmp, alpha_tmp, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8, qg_stride);
#else
        leap_gdn_skinny_seqs_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8, qg_stride);
#endif
    } else {
        leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, n_head, k_heads, norm_eps, rank);
        const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n));
        leap_gdn_state_seqs_kernel<<<grid, kStateThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8, qg_stride);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_step_seqs_fused");
}

std::size_t leap_gdn_verify_bytes(int max_offers, int heads, int channels) {
    require_arg(max_offers >= 0 && max_offers <= VerifyBatch::kMax && heads > 0 && channels > 0 &&
                    channels % 4 == 0, "leap_gdn_verify_bytes: invalid geometry");
    return max_offers * verify_stride(heads, channels) * sizeof(float);
}

template<class Batch>
static void launch_verify_layer(Batch batch, int slots, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    const int channels = (2 * keys + heads) * kHeadDim;
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const auto st = as_stream(stream);
    const bool sliced = window == kMaxWindow;
    const int z_stride = proj_stride;
    leap_verify_prepare_kernel<<<dim3(std::max(heads, keys), slots), kHeadDim, 0, st>>>(
        batch, workspace, proj, conv, qkv, alpha, beta, dt, a, heads, keys, channels, rank, eps, sliced,
        proj_stride, alpha_in, beta_in, gate_stride);
    if (sliced) {
#if defined(__MUSA_BUILD__)
        leap_verify_sliced_slice_musa_kernel<<<dim3(heads * kDecodeSlices, slots), kDecodeThreads, 0, st>>>(
            batch, workspace, qkv, alpha, beta, out, heads, keys, channels, rank, out_q8);
        leap_verify_sliced_finish_musa_kernel<<<dim3(heads, slots), kDecodeThreads, 0, st>>>(
            batch, qkv, alpha, z, o_norm, out, heads, keys, channels, rank, eps,
            cfg.output_sigmoid, out_q8, z_stride);
#else
        leap_verify_sliced_kernel<<<dim3(heads * kDecodeSlices, slots), kDecodeThreads, 0, st>>>(
            batch, workspace, qkv, alpha, beta, z, o_norm, out, heads, keys, channels, rank, eps,
            cfg.output_sigmoid, out_q8, z_stride);
#endif
    } else {
        leap_verify_state_kernel<<<dim3(heads, slots), kStateThreads, 0, st>>>(
            batch, workspace, qkv, alpha, beta, z, o_norm, out, heads, keys, channels, window, rank, eps,
            cfg.output_sigmoid, out_q8, z_stride);
    }
    check_hip(hipGetLastError(), "leap_gdn_verify_layer");
}

void leap_gdn_verify_layer(const VerifyBatch& batch, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    require_arg(batch.n > 0 && batch.n <= VerifyBatch::kMax && !(batch.offers >> batch.n) &&
                    heads > 0 && keys > 0 && (!batch.offers || workspace), "leap_gdn_verify_layer: invalid batch");
    launch_verify_layer(batch, batch.n, workspace, proj, conv, qkv, alpha, beta, dt, a, z,
                        o_norm, out, heads, keys, eps, stream, cfg, out_q8,
                        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_layer_device(const VerifyBatch* batch, int slots, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    launch_verify_layer(batch, slots, workspace, proj, conv, qkv, alpha, beta, dt, a, z,
                        o_norm, out, heads, keys, eps, stream, cfg, out_q8,
                        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_keep(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, void* stream, const Config& cfg) {
    require_arg(!(kept & ~batch.offers), "leap_gdn_verify_keep: kept slot did not offer");
    if (!kept) return;
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const int channels = (2 * keys + heads) * kHeadDim;
    const auto st = as_stream(stream);
    if (window == kMaxWindow) {
#if defined(__MUSA_BUILD__)
        leap_verify_keep_sliced_slice_musa_kernel<<<dim3(heads * kDecodeSlices, batch.n), kDecodeThreads, 0, st>>>(
            batch, workspace, kept, heads, channels, rank, 0, 0);
        leap_verify_keep_sliced_finish_musa_kernel<<<dim3(heads, batch.n), kHeadDim, 0, st>>>(
            batch, workspace, kept, heads, channels, rank, 0, 0);
#else
        leap_verify_keep_sliced_kernel<<<dim3(heads * kDecodeSlices, batch.n), kDecodeThreads, 0, st>>>(
            batch, workspace, kept, heads, channels, rank, 0, 0);
#endif
    } else {
        leap_verify_keep_kernel<<<dim3(heads, batch.n), kStateThreads, 0, st>>>(
            batch, workspace, kept, heads, channels, window, rank);
    }
    check_hip(hipGetLastError(), "leap_gdn_verify_keep");
}

void leap_gdn_verify_keep_layers(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, int layers, std::size_t layer_floats, std::size_t workspace_floats,
    void* stream, const Config& cfg) {
    require_arg(!(kept & ~batch.offers) && layers > 0 && cfg.window == kMaxWindow,
                "leap_gdn_verify_keep_layers: invalid batch or window");
    if (!kept) return;
    const int channels = (2 * keys + heads) * kHeadDim;
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const auto st = as_stream(stream);
#if defined(__MUSA_BUILD__)
    leap_verify_keep_sliced_slice_musa_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
    leap_verify_keep_sliced_finish_musa_kernel<<<dim3(heads, batch.n, layers), kHeadDim, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#else
    leap_verify_keep_sliced_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#endif
    check_hip(hipGetLastError(), "leap_gdn_verify_keep_layers");
}

std::size_t leap_gdn_verify_bytes_v2(int layers, int heads, int channels) {
    return layers * leap_gdn_verify_bytes(VerifyBatch::kMax, heads, channels) +
           (VerifyBatch::kMax / 2) * heads * kPackedHeadBytes;
}

static int chain_steps(const VerifyBatch& batch, unsigned kept) {
    require_arg(batch.n > 0 && batch.n <= VerifyBatch::kMax &&
                !((batch.offers | kept) >> (2 * batch.n)), "leap_gdn_verify_v2: invalid slot mask");
    int total = 0, steps = 0;
    for (int i = 0; i < batch.n; ++i) {
        const int n = (batch.offers >> (2 * i)) & 3u;
        require_arg(int((kept >> (2 * i)) & 3u) <= n, "leap_gdn_verify_v2: kept exceeds offer");
        total += n;
        steps = std::max(steps, n);
    }
    require_arg(total <= VerifyBatch::kMax, "leap_gdn_verify_v2: more than eight drafts");
    return steps;
}

template<class Batch>
static void launch_chain_layer(Batch batch, int slots, float* workspace, PackedHead* virtual_heads,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    require_arg(slots > 0 && slots <= VerifyBatch::kMax && heads > 0 && keys > 0 && cfg.window == kMaxWindow,
        "leap_gdn_verify_v2: invalid geometry or window");
    const int channels = (2 * keys + heads) * kHeadDim;
    const int rank = std::clamp(cfg.rank, 0, kMaxRank);
    const auto st = as_stream(stream);
    const int z_stride = proj_stride;
    const dim3 grid(heads * kDecodeSlices, slots);
    leap_chain_prepare_kernel<<<dim3(std::max(heads, keys), slots), kHeadDim, 0, st>>>(
        batch, workspace, proj, conv, qkv, alpha, beta, dt, a, heads, keys, channels, rank, eps,
        proj_stride, alpha_in, beta_in, gate_stride);
#if defined(__MUSA_BUILD__)
    leap_verify_chain_slice_musa_kernel<<<grid, kDecodeThreads, 0, st>>>(
        batch, workspace, virtual_heads, qkv, alpha, beta, out, heads, keys, channels, rank, out_q8);
    leap_verify_chain_finish_musa_kernel<<<dim3(heads, slots), kDecodeThreads, 0, st>>>(
        batch, qkv, alpha, z, o_norm, out, heads, keys, channels, rank, eps,
        cfg.output_sigmoid, out_q8, z_stride);
#else
    leap_verify_chain_kernel<<<grid, kDecodeThreads, 0, st>>>(
        batch, workspace, virtual_heads, qkv, alpha, beta, z, o_norm, out, heads, keys, channels, rank, eps,
        cfg.output_sigmoid, out_q8, z_stride);
#endif
    check_hip(hipGetLastError(), "leap_gdn_verify_layer_v2");
}

void leap_gdn_verify_layer_v2(const VerifyBatch& batch, float* workspace, PackedHead* virtual_heads,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    const int steps = chain_steps(batch, 0);
    require_arg((!steps || workspace) && (steps < 2 || virtual_heads), "leap_gdn_verify_v2: missing workspace");
    launch_chain_layer(batch, batch.n, workspace, virtual_heads, proj, conv, qkv,
        alpha, beta, dt, a, z, o_norm, out, heads, keys, eps, stream, cfg, out_q8,
        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_layer_device_v2(const VerifyBatch* batch, int slots, float* workspace,
    PackedHead* virtual_heads, const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    launch_chain_layer(batch, slots, workspace, virtual_heads, proj, conv, qkv, alpha, beta,
        dt, a, z, o_norm, out, heads, keys, eps, stream, cfg, out_q8,
        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_keep_layers_v2(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, int layers, std::size_t layer_floats, std::size_t workspace_floats,
    void* stream, const Config& cfg) {
    if (!kept) return;
    chain_steps(batch, kept);
    require_arg(cfg.window == kMaxWindow && layers > 0, "leap_gdn_verify_keep_layers_v2: invalid geometry or window");
    const int channels = (2 * keys + heads) * kHeadDim;
    const int rank = std::clamp(cfg.rank, 0, kMaxRank);
    const auto st = as_stream(stream);
#if defined(__MUSA_BUILD__)
    leap_chain_keep_slice_musa_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
    leap_chain_keep_finish_musa_kernel<<<dim3(heads, batch.n, layers), kHeadDim, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#else
    leap_chain_keep_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#endif
    check_hip(hipGetLastError(), "leap_gdn_verify_keep_layers_v2");
}

namespace {
__device__ const PleVerifyPlan& ple_plan_ref(const PleVerifyPlan& plan) { return plan; }
__device__ const PleVerifyPlan& ple_plan_ref(const PleVerifyPlan* plan) { return *plan; }

template<class Plan>
__global__ void __launch_bounds__(256) leap_q4_ple_conv_verify_kernel(
    Plan source, float* __restrict__ ple_ws,
    const float* __restrict__ conv_in, const float* __restrict__ gated,
    const float* __restrict__ w_conv, float* __restrict__ hidden,
    int channels, int conv_k, int dil, bool v2) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const auto& plan = ple_plan_ref(source);
    const int slot = blockIdx.y;
    if (slot >= plan.n) return;
    const int hlen = (conv_k - 1) * dil;
    const int record = v2 ? chain_position(plan.offers, slot).record
                          : __popc(plan.offers & ((1u << slot) - 1u));
    const int drafts = v2 ? chain_position(plan.offers, slot).count
                          : int((plan.offers >> slot) & 1u);
    const int row0 = slot + record;

    float h[16];
    float* hc_ptr = plan.hist[slot] + std::size_t(c) * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + std::size_t(c) * conv_k;
    for (int t = 0; t <= drafts; ++t) {
        const std::size_t idx = std::size_t(row0 + t) * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * dev_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (t == 0) {
            for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
        } else {
            ple_ws[std::size_t(record + t - 1) * channels + c] = x_cur;
        }
    }
}

__global__ void __launch_bounds__(256) leap_q4_ple_keep_kernel(
    PleVerifyPlan plan, const float* __restrict__ ple_ws, std::uint32_t kept_packed,
    int channels, int hlen, bool v2) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = blockIdx.y;
    if (c >= channels || slot >= plan.n) return;
    const int kept = v2 ? int((kept_packed >> (2 * slot)) & 3u)
                        : int((kept_packed >> slot) & 1u);
    if (kept <= 0) return;
    const int record = v2 ? chain_position(plan.offers, slot).record
                          : __popc(plan.offers & ((1u << slot) - 1u));
    float* hc_ptr = plan.hist[slot] + std::size_t(c) * hlen;
    float h[16];
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t = 0; t < kept; ++t) {
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = ple_ws[std::size_t(record + t) * channels + c];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}
} // namespace

void leap_q4_ple_conv_res_verify(const PleVerifyPlan& plan, float* ple_ws,
    const float* conv_in, const float* gated, const float* w_conv, float* hidden,
    int channels, int conv_k, int dil, void* stream, bool v2) {
    require_arg(plan.n > 0 && plan.n <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_conv_res_verify: invalid plan or hist_len");
    leap_q4_ple_conv_verify_kernel<<<dim3(grid_div(channels, 256), unsigned(plan.n)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, conv_in, gated, w_conv, hidden, channels, conv_k, dil, v2);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_verify");
}

void leap_q4_ple_conv_res_verify_device(const PleVerifyPlan* plan, int slots, float* ple_ws,
    const float* conv_in, const float* gated, const float* w_conv, float* hidden,
    int channels, int conv_k, int dil, void* stream, bool v2) {
    require_arg(slots > 0 && slots <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_conv_res_verify_device: invalid slots or hist_len");
    leap_q4_ple_conv_verify_kernel<<<dim3(grid_div(channels, 256), unsigned(slots)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, conv_in, gated, w_conv, hidden, channels, conv_k, dil, v2);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_verify_device");
}

namespace {
__device__ __forceinline__ float ple_block_sum_256(float v, float* part) {
    v += leap_shfl_xor32(v, 16);
    v += leap_shfl_xor32(v, 8);
    v += leap_shfl_xor32(v, 4);
    v += leap_shfl_xor32(v, 2);
    v += leap_shfl_xor32(v, 1);
    const int tid = int(threadIdx.x);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = part[tid];
    tot += leap_shfl_xor32(tot, 4);
    tot += leap_shfl_xor32(tot, 2);
    tot += leap_shfl_xor32(tot, 1);
    if (tid == 0) part[0] = tot;
    __syncthreads();
    return part[0];
}

// Wave CDM-2 (O-11): 2->1 fused q4_ple_gate_norm + leap_q4_ple_conv_res_verify (v2==false, drafts<=1).
// Eliminates 1 launch + 4 global GDDR6 passes (ple_gated W/R, ple_conv_in W/R), 0 LMEM, <=48 VGPR!
template<class Plan>
__global__ void __launch_bounds__(256, 4) leap_q4_ple_gate_norm_conv_verify_kernel(
    Plan source, float* __restrict__ ple_ws,
    const float* __restrict__ ple_k, const float* __restrict__ ple_v,
    const float* __restrict__ w_nk, const float* __restrict__ w_nq, const float* __restrict__ w_nc,
    const float* __restrict__ w_conv, float* __restrict__ hidden,
    int n_embd, int hc, int conv_k, int dil, float eps) {
    __shared__ float part[8];
    const int hc_i = int(blockIdx.x);
    const int slot = int(blockIdx.y);
    const auto& plan = ple_plan_ref(source);
    if (hc_i >= hc || slot >= plan.n) return;
    const int tid = int(threadIdx.x);
    const int channels = hc * n_embd;
    const int hlen = (conv_k - 1) * dil;
    const int record = __popc(plan.offers & ((1u << slot) - 1u));
    const int drafts = int((plan.offers >> slot) & 1u);
    const int row0 = slot + record;
    const std::size_t w_off = std::size_t(hc_i) * std::size_t(n_embd);

    for (int t = 0; t <= drafts; ++t) {
        const int row = row0 + t;
        const std::size_t row_off = (std::size_t(row) * std::size_t(hc) + std::size_t(hc_i)) * std::size_t(n_embd);
        const float* kr = ple_k + row_off;
        float* hr = hidden + row_off;
        const float* vr = ple_v + std::size_t(row) * std::size_t(n_embd);

        float ssk = 0.0f, ssq = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float kv = kr[d], hv = hr[d];
            ssk = fmaf(kv, kv, ssk);
            ssq = fmaf(hv, hv, ssq);
        }
        const float inv_k = rsqrtf(ple_block_sum_256(ssk, part) / float(n_embd) + eps);
        const float inv_q = rsqrtf(ple_block_sum_256(ssq, part) / float(n_embd) + eps);

        float dot = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float kn = kr[d] * inv_k * w_nk[w_off + d];
            const float qn = hr[d] * inv_q * w_nq[w_off + d];
            dot = fmaf(kn, qn, dot);
        }
        const float s = ple_block_sum_256(dot, part) / sqrtf(float(n_embd));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float g = dev_sigmoid(sgn * mag);

        float ssg = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float gv = vr[d] * g;
            ssg = fmaf(gv, gv, ssg);
        }
        const float inv_g = rsqrtf(ple_block_sum_256(ssg, part) / float(n_embd) + eps);

        for (int d = tid; d < n_embd; d += 256) {
            const int c = hc_i * n_embd + d;
            const float gv = vr[d] * g;
            const float x_cur = gv * inv_g * w_nc[w_off + d];
            float* hc_ptr = plan.hist[slot] + std::size_t(c) * std::size_t(hlen);
            const float* wc = w_conv + std::size_t(c) * std::size_t(conv_k);
            float sum = 0.0f;
            for (int k = 0; k < conv_k - 1; ++k) {
                sum = fmaf(hc_ptr[k * dil], wc[k], sum);
            }
            sum = fmaf(x_cur, wc[conv_k - 1], sum);
            const float act = sum * dev_sigmoid(sum);
            hr[d] += gv + act;
            if (t == 0) {
                for (int r = 0; r < hlen - 1; ++r) hc_ptr[r] = hc_ptr[r + 1];
                hc_ptr[hlen - 1] = x_cur;
            } else {
                ple_ws[std::size_t(record + t - 1) * std::size_t(channels) + std::size_t(c)] = x_cur;
            }
        }
        __syncthreads();
    }
}
} // namespace

void leap_q4_ple_gate_norm_conv_verify(const PleVerifyPlan& plan, float* ple_ws,
    const float* ple_k, const float* ple_v, const float* w_nk, const float* w_nq, const float* w_nc,
    const float* w_conv, float* hidden, int n_embd, int hc, int conv_k, int dil, float eps, void* stream) {
    require_arg(plan.n > 0 && plan.n <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_gate_norm_conv_verify: invalid plan or hist_len");
    leap_q4_ple_gate_norm_conv_verify_kernel<<<dim3(unsigned(hc), unsigned(plan.n)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, ple_k, ple_v, w_nk, w_nq, w_nc, w_conv, hidden, n_embd, hc, conv_k, dil, eps);
    check_hip(hipGetLastError(), "leap_q4_ple_gate_norm_conv_verify");
}

void leap_q4_ple_gate_norm_conv_verify_device(const PleVerifyPlan* plan, int slots, float* ple_ws,
    const float* ple_k, const float* ple_v, const float* w_nk, const float* w_nq, const float* w_nc,
    const float* w_conv, float* hidden, int n_embd, int hc, int conv_k, int dil, float eps, void* stream) {
    require_arg(slots > 0 && slots <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_gate_norm_conv_verify_device: invalid slots or hist_len");
    leap_q4_ple_gate_norm_conv_verify_kernel<<<dim3(unsigned(hc), unsigned(slots)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, ple_k, ple_v, w_nk, w_nq, w_nc, w_conv, hidden, n_embd, hc, conv_k, dil, eps);
    check_hip(hipGetLastError(), "leap_q4_ple_gate_norm_conv_verify_device");
}

void leap_q4_ple_keep(const PleVerifyPlan& plan, const float* ple_ws, std::uint32_t kept_packed,
    int channels, int hist_len, void* stream, bool v2) {
    if (!kept_packed) return;
    require_arg(plan.n > 0 && plan.n <= PleVerifyPlan::kMax && hist_len > 0 && hist_len <= 16,
        "leap_q4_ple_keep: invalid plan or hist_len");
    leap_q4_ple_keep_kernel<<<dim3(grid_div(channels, 256), unsigned(plan.n)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, kept_packed, channels, hist_len, v2);
    check_hip(hipGetLastError(), "leap_q4_ple_keep");
}

void leap_gdn_materialize(
    const float* src_compact,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_materialize: requires dim == 128");
    require_arg(src_compact != nullptr && dst_fp32 != nullptr && src_compact != dst_fp32,
                "leap_gdn_materialize: requires non-null non-aliasing src_compact and dst_fp32");
    const hipStream_t st = as_stream(stream);
    leap_materialize_kernel<<<static_cast<unsigned>(v_heads), kStateThreads, 0, st>>>(src_compact, dst_fp32);
    check_hip(hipGetLastError(), "leap_gdn_materialize");
}

void leap_gdn_upgrade_from_fp32(
    const float* src_fp32,
    float* dst_compact,
    int v_heads,
    int dim,
    const Config& cfg,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_upgrade_from_fp32: requires dim == 128");
    require_arg(src_fp32 != nullptr && dst_compact != nullptr && src_fp32 != dst_compact,
                "leap_gdn_upgrade_from_fp32: requires non-null non-aliasing src_fp32 and dst_compact");
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const hipStream_t st = as_stream(stream);
    leap_upgrade_from_fp32_kernel<<<static_cast<unsigned>(v_heads), kStateThreads, 0, st>>>(
        src_fp32, dst_compact, rank);
    check_hip(hipGetLastError(), "leap_gdn_upgrade_from_fp32");
}

#include "gdn_leap_host_dispatch.cuh"

bool leap_gdn_stream_is_capturing(void* stream) {
    if (!stream) return false;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(as_stream(stream), &cap), "leap_gdn capture query");
    return cap != hipStreamCaptureStatusNone;
}

float* leap_gdn_fp32_scratch_acquire(int v_heads, int dim, void* stream) {
    require_arg(v_heads > 0 && dim == kHeadDim, "leap_gdn_fp32_scratch_acquire: invalid geometry");
    const std::uintptr_t self = reinterpret_cast<std::uintptr_t>(pthread_self());
    // An atomic spinlock that cannot tell a recursive acquire from a concurrent one
    // self-deadlocks; record the owner so a re-entrant acquire fails closed instead.
    if (g_fp32_scratch_owner.load(std::memory_order_relaxed) == self) {
        std::fprintf(stderr, "leapquant: recursive fp32 scratch acquire on one thread (bug)\n");
        std::abort();
    }
    while (g_fp32_scratch_lock.exchange(true, std::memory_order_acquire)) {
        if (g_fp32_scratch_owner.load(std::memory_order_relaxed) == self) {
            std::fprintf(stderr, "leapquant: recursive fp32 scratch acquire would self-deadlock\n");
            std::abort();
        }
    }
    g_fp32_scratch_owner.store(self, std::memory_order_release);
    // Reserve the fixed WY tail up front: a later graph may pin the base
    // address while using only the FP32 matrix for gdn_block_pass.
    const std::size_t bytes = static_cast<std::size_t>(v_heads) * (kFp32HeadBytes + kWyChunks * sizeof(WyChunk));
    const bool capturing = leap_gdn_stream_is_capturing(stream);
    if ((capturing && (!g_fp32_scratch_buf || bytes > g_fp32_scratch_bytes ||
                       stream != g_fp32_scratch_last_stream)) ||
        (g_fp32_scratch_pinned_by_graph &&
         (bytes > g_fp32_scratch_bytes || stream != g_fp32_scratch_last_stream))) {
        std::fprintf(stderr, "leapquant: graph-pinned fp32 scratch cannot be reallocated or moved to another stream\n");
        std::abort();
    }
    if (capturing) g_fp32_scratch_pinned_by_graph = true;
    if (g_fp32_scratch_last_stream &&
        (g_fp32_scratch_last_stream != stream || bytes > g_fp32_scratch_bytes)) {
        check_hip(hipStreamSynchronize(as_stream(g_fp32_scratch_last_stream)),
                  "leap_gdn_fp32_scratch handoff sync");
        g_fp32_scratch_last_stream = nullptr;
    }
    if (g_fp32_scratch_bytes < bytes) {
        if (g_fp32_scratch_buf != nullptr) {
            check_hip(hipFree(g_fp32_scratch_buf), "leap_gdn_fp32_scratch free");
            g_fp32_scratch_buf = nullptr;
            g_fp32_scratch_bytes = 0;
        }
        check_hip(hipMalloc(&g_fp32_scratch_buf, bytes), "leap_gdn_fp32_scratch alloc");
        g_fp32_scratch_bytes = bytes;
    }
    return g_fp32_scratch_buf;
}

void leap_gdn_fp32_scratch_release(void* stream) {
    const std::uintptr_t self = reinterpret_cast<std::uintptr_t>(pthread_self());
    if (g_fp32_scratch_owner.load(std::memory_order_relaxed) != self) {
        std::fprintf(stderr, "leapquant: fp32 scratch release without a matching acquire\n");
        std::abort();
    }
    if (stream == nullptr) {
        check_hip(hipStreamSynchronize(nullptr), "leap_gdn_fp32_scratch default stream sync");
    }
    g_fp32_scratch_last_stream = stream;
    g_fp32_scratch_owner.store(0, std::memory_order_release);
    g_fp32_scratch_lock.store(false, std::memory_order_release);
}

void leap_gdn_prefill_fp32(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                           float* state, const float* z, const float* o_norm, float* out,
                          int heads, int keys, int rows, float eps, void* stream, void* workspace,
                          bool output_sigmoid) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_kernel<<<grid_div(gates, 256), 256, 0, st>>>(alpha, beta, dt, a, heads, gates);
    auto* coeff = static_cast<WyChunk*>(workspace);
    for (int first = 0; first < rows;) {
        const int count = std::min(rows - first, kWyRows * kWyChunks);
        const float* x = qkv + first * row_n;
        const float* dc = alpha + std::size_t(first) * heads;
        const float* sh = beta + std::size_t(first) * heads;
        float* o = out + std::size_t(first) * heads * kHeadDim;
        leap_wy_coefficients<<<dim3(keys, grid_div(count, kWyRows), 3), kWyGramThreads, 0, st>>>(
            x, dc, sh, coeff, count, heads, keys);
        const dim3 grid(heads, kHeadDim / kWyValues);
        if (count % kWyRows == 0)
            leap_wy_state<true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        else
            leap_wy_state<false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        first += count;
    }
    leap_gdn_out_kernel<<<rows * heads, kHeadDim, 0, st>>>(out, z, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_prefill_fp32");
}

void leap_gdn_prefill_raw_fp16(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                               float* raw_fp16_state, float* fp32_state_scratch,
                               const float* z, const float* o_norm, float* out,
                               int heads, int keys, int rows, float eps, void* stream, void* workspace,
                               bool output_sigmoid) {
    if (rows <= 0) return;
    static_assert(kRawFp16HeadFloats * sizeof(float) == std::size_t(kHeadDim) * kHeadDim * sizeof(__half),
                  "raw_fp16 state layout must match [D][D] half per head");
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_kernel<<<grid_div(gates, 256), 256, 0, st>>>(alpha, beta, dt, a, heads, gates);
    auto* coeff = static_cast<WyChunk*>(workspace);
    for (int first = 0; first < rows;) {
        const int count = std::min(rows - first, kWyRows * kWyChunks);
        const float* x = qkv + first * row_n;
        const float* dc = alpha + std::size_t(first) * heads;
        const float* sh = beta + std::size_t(first) * heads;
        float* o = out + std::size_t(first) * heads * kHeadDim;
        leap_wy_coefficients<<<dim3(keys, grid_div(count, kWyRows), 3), kWyGramThreads, 0, st>>>(
            x, dc, sh, coeff, count, heads, keys);
        const dim3 grid(heads, kHeadDim / kWyValues);
        const bool is_full = (count % kWyRows == 0);
        const bool is_first = (first == 0);
        const bool is_last = (first + count >= rows);
        if (is_first && is_last) {
            if (is_full)
                leap_wy_state<true, true, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, true, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        } else if (is_first) {
            if (is_full)
                leap_wy_state<true, true, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, true, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        } else if (is_last) {
            if (is_full)
                leap_wy_state<true, false, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, false, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        } else {
            if (is_full)
                leap_wy_state<true, false, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, false, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        }
        first += count;
    }
    leap_gdn_out_kernel<<<rows * heads, kHeadDim, 0, st>>>(out, z, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_prefill_raw_fp16");
}

std::size_t leap_gdn_prefill_workspace_bytes(int heads) {
    return std::size_t(heads) * kWyChunks * sizeof(WyChunk);
}

std::size_t leap_gdn_prefill_state_workspace_bytes(int heads) {
    return static_cast<std::size_t>(heads) * (kFp32HeadBytes + kWyChunks * sizeof(WyChunk));
}

void* leap_gdn_alloc_prefill_workspace(int heads) {
    require_arg(heads > 0, "leap_gdn_alloc_prefill_workspace: heads must be positive");
    void* ptr = nullptr;
    check_hip(hipMalloc(&ptr, leap_gdn_prefill_state_workspace_bytes(heads)), "leap_gdn_alloc_prefill_workspace");
    return ptr;
}

void leap_gdn_free_prefill_workspace(void* ptr) noexcept {
    if (ptr) (void)hipFree(ptr);
}

void leap_gdn_prefill_with_workspace(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                                     float* compact, const float* z, const float* o_norm, float* out,
                                     int heads, int keys, int rows, float eps, void* stream, const Config& cfg,
                                     void* state_and_workspace, std::size_t bytes) {
    if (rows <= 0) return;
    require_arg(state_and_workspace && bytes >= leap_gdn_prefill_state_workspace_bytes(heads),
                "leap_gdn_prefill_with_workspace: insufficient workspace");
    auto* state = static_cast<float*>(state_and_workspace);
    leap_gdn_materialize(compact, state, heads, kHeadDim, stream);
    leap_gdn_prefill_fp32(qkv, alpha, beta, dt, a, state, z, o_norm, out, heads, keys, rows, eps,
                         stream, state + std::size_t(heads) * kFp32HeadFloats, cfg.output_sigmoid);
    leap_gdn_upgrade_from_fp32(state, compact, heads, kHeadDim, cfg, stream);
}

void leap_gdn_prefill(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                      float* compact, const float* z, const float* o_norm, float* out,
                      int heads, int keys, int rows, float eps, void* stream, const Config& cfg) {
    if (rows <= 0) return;
    float* state = leap_gdn_fp32_scratch_acquire(heads, kHeadDim, stream);
    leap_gdn_prefill_with_workspace(qkv, alpha, beta, dt, a, compact, z, o_norm, out,
                                    heads, keys, rows, eps, stream, cfg,
                                    state, leap_gdn_prefill_state_workspace_bytes(heads));
    leap_gdn_fp32_scratch_release(stream);
}

void leap_gdn_d2h_async(void* dst_host, const void* src_dev, std::size_t bytes, void* stream) {
    if (bytes == 0) return;
    check_hip(hipMemcpyAsync(dst_host, src_dev, bytes, hipMemcpyDeviceToHost, as_stream(stream)),
              "leap_gdn_d2h_async");
}

void leap_gdn_stream_sync(void* stream) {
    const hipStream_t st = as_stream(stream);
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (st != nullptr) {
        check_hip(hipStreamIsCapturing(st, &cap), "leap_gdn_stream_sync capture query");
    }
    if (st != nullptr && cap != hipStreamCaptureStatusNone) {
        std::fprintf(stderr, "leapquant: save-layer sync requested while capturing a stream\n");
        std::abort();
    }
    check_hip(hipStreamSynchronize(st), "leap_gdn_stream_sync");
}


__global__ void leap_gdn_conv4_silu_strided_rows_kernel(const float* __restrict__ x, int x_stride,
                                                        const float* __restrict__ state,
                                                        const float* __restrict__ w,
                                                        float* __restrict__ out,
                                                        int channels, int row0) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int row = row0 + blockIdx.y;
    const float* wc = w + 4 * std::size_t(c);
    const float* st = state + std::size_t(c) * 3;
    auto in = [&](int r) { return r >= 0 ? x[std::size_t(r) * x_stride + c] : st[3 + r]; };
    const float s0 = in(row - 3), s1 = in(row - 2), s2 = in(row - 1), v = x[std::size_t(row) * x_stride + c];
    const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
    out[std::size_t(row) * channels + c] = y * dev_sigmoid(y);
}

__global__ void leap_gdn_conv4_silu_strided_state_kernel(const float* __restrict__ x, int x_stride,
                                                         float* __restrict__ state,
                                                         int channels, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = state + std::size_t(c) * 3;
    float old0 = st[0], old1 = st[1], old2 = st[2];
