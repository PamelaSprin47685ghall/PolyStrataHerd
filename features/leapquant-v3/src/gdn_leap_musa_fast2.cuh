#if defined(__MUSA_BUILD__)
// Wave X11-A: 4-Byte d_parity 2-Bank GDN FP16 state ping-pong kernel (0 cold-record penalty, 0-ULP).
// When rows == 1 (even with parity == 1 and non-null bank1), reads/writes cur_base in-place and
// NEVER touches alt_base (eliminates wlen==1 && parity==1 stale-bank0 pitfall).
template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false,
          int FIXED_ROWS = 0, bool PARK_ARGS = false, bool INT8_STATE = false,
          bool R34_SNAPS = false, bool PRED_O_0SHFL = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0,
    std::size_t snap_stride = 0u) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel requires FIXED_ROWS in {0, 2, 3, 4}");
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq4_first(seqs4, s);
    const int rows = seq4_rows(seqs4, s);
    float* bank0 = seq4_state(seqs4, s);
    float* bank1 = seq4_snap(seqs4, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    const unsigned snaps = R34_SNAPS
        ? leap_dparity_r34_snaps(rows, alt_base != nullptr, snap_stride)
        : ((rows == 2 && alt_base != nullptr) ? 1u : 0u);
    float* state_h = cur_base + std::size_t(h) * kRawFp16HeadFloats;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out + std::size_t(first) * d_inner);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, INLINE_L2_QK, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE, false, PRED_O_0SHFL>(
        qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
        h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, R34_SNAPS ? snap_stride : 0u, snaps,
        first, total_rows);
}

// Wave X11-A: GPU0 1-layer PLE ple_hist 4-Byte d_parity 2-Bank kernel (0-shfl, 0-ULP).
// Preserves exact q4_ple_conv_res arithmetic; writes alt_base ONLY when rows == 2 && t == 0.
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_seqs4_dparity_musa_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ hidden,
    int channels, int conv_k, int dil) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) return;

    const int first = seq4_first(seqs4, s);
    const int rows = seq4_rows(seqs4, s);
    float* bank0 = seq4_state(seqs4, s);
    float* bank1 = seq4_snap(seqs4, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    float* cur_hc = cur_base + std::size_t(c) * std::size_t(hlen);
    float* alt_hc = alt_base ? (alt_base + std::size_t(c) * std::size_t(hlen)) : nullptr;

    float h[16];
    for (int r = 0; r < hlen; ++r) h[r] = cur_hc[r];
    const float* wc = w_conv + std::size_t(c) * std::size_t(conv_k);
    for (int t = 0; t < rows; ++t) {
        const std::size_t idx = std::size_t(first + t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        // Strict 0-ULP parity with upstream q4_ple_conv_res (expf, NOT fast __expf): eliminates 1-ULP
        // layer-0 PLE argmax drift between d_parity=1 and d_parity=0 across B=8 and B=16.
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (t == 0 && rows == 2 && alt_hc != nullptr) {
            for (int r = 0; r < hlen; ++r) alt_hc[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) cur_hc[r] = h[r];
}

// Wave X20-B: 8-slot PLE ple_hist 2-bank d_parity ping-pong kernel.
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_seqs8_dparity_musa_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ hidden,
    int channels, int conv_k, int dil) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) return;

    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* bank0 = seq8_state(seqs8, s);
    float* bank1 = seq8_snap(seqs8, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    float* cur_hc = cur_base + std::size_t(c) * std::size_t(hlen);
    float* alt_hc = alt_base ? (alt_base + std::size_t(c) * std::size_t(hlen)) : nullptr;

    float h[16];
    for (int r = 0; r < hlen; ++r) h[r] = cur_hc[r];
    const float* wc = w_conv + std::size_t(c) * std::size_t(conv_k);
    for (int t = 0; t < rows; ++t) {
        const std::size_t idx = std::size_t(first + t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        // Strict 0-ULP parity with upstream q4_ple_conv_res (expf, NOT fast __expf).
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (t == 0 && rows == 2 && alt_hc != nullptr) {
            for (int r = 0; r < hlen; ++r) alt_hc[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) cur_hc[r] = h[r];
}

// Wave X93: Standalone O-24 0-ULP single-seq PLE conv_res kernel (conv_k=4, dil=3, hlen=9)
// with .has_barrier=true to eliminate GPU0 node#18 +29us forceSplitKick(localBarrier).
// Uses scalar registers h0..h8 (0 B LMEM / .private_memory_size=0, 0 atomics, <=32V).
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_bar_safe_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    float* __restrict__ hist,
    float* __restrict__ hidden,
    int channels,
    int rows,
    float* __restrict__ snap,
    std::size_t stride,
    unsigned snaps) {
    // Convergent dead barrier: guarantees ELF .has_barrier=true with 0 runtime barrier cost.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;

    float* const hc_ptr = hist + std::size_t(c) * 9u;
    float h0 = hc_ptr[0];
    float h1 = hc_ptr[1];
    float h2 = hc_ptr[2];
    float h3 = hc_ptr[3];
    float h4 = hc_ptr[4];
    float h5 = hc_ptr[5];
    float h6 = hc_ptr[6];
    float h7 = hc_ptr[7];
    float h8 = hc_ptr[8];

    const float* const wc = w_conv + std::size_t(c) * 4u;
    const float w0 = wc[0];
    const float w1 = wc[1];
    const float w2 = wc[2];
    const float w3 = wc[3];

    for (int t = 0; t < rows; ++t) {
        const std::size_t idx = std::size_t(t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        sum = fmaf(h0, w0, sum);
        sum = fmaf(h3, w1, sum);
        sum = fmaf(h6, w2, sum);
        sum = fmaf(x_cur, w3, sum);
        // Strict 0-ULP parity with upstream q4_sigmoid (expf, NOT __expf).
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x_cur;

        if (snap != nullptr && t < 32 && (snaps & (1u << t))) {
            float* const sp = snap + std::size_t(__popc(snaps & ((1u << t) - 1u))) * stride;
            float* const dst = sp + std::size_t(c) * 9u;
            dst[0] = h0;
            dst[1] = h1;
            dst[2] = h2;
            dst[3] = h3;
            dst[4] = h4;
            dst[5] = h5;
            dst[6] = h6;
            dst[7] = h7;
            dst[8] = h8;
        }
    }

    hc_ptr[0] = h0;
    hc_ptr[1] = h1;
    hc_ptr[2] = h2;
    hc_ptr[3] = h3;
    hc_ptr[4] = h4;
    hc_ptr[5] = h5;
    hc_ptr[6] = h6;
    hc_ptr[7] = h7;
    hc_ptr[8] = h8;
}

// Wave X96 (Campaign 3 Stage 2, O-24): Standalone sibling-tree (.has_barrier=true, 0-ULP)
// single-seq PLE conv_res kernel (conv_k=4, dil=3, hlen=9, rows in {3, 4}, parent = {-1, 0, 0[, 0]}).
// Reloads post-row0 h0..h8 from snap_slot[0] for t >= 2 (+0 VGPR, hot SLC hit, priv=0, atom=0).
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_sibling_bar_safe_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    float* __restrict__ hist,
    float* __restrict__ hidden,
    int channels,
    int rows,
    float* __restrict__ snap,
    std::size_t stride) {
    // Convergent dead barrier: guarantees ELF .has_barrier=true with 0 runtime barrier cost.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;

    float* const hc_ptr = hist + std::size_t(c) * 9u;
    float* const snap0_c = snap + std::size_t(c) * 9u;
    float h0 = hc_ptr[0];
    float h1 = hc_ptr[1];
    float h2 = hc_ptr[2];
    float h3 = hc_ptr[3];
    float h4 = hc_ptr[4];
    float h5 = hc_ptr[5];
    float h6 = hc_ptr[6];
    float h7 = hc_ptr[7];
    float h8 = hc_ptr[8];

    const float* const wc = w_conv + std::size_t(c) * 4u;
    const float w0 = wc[0];
    const float w1 = wc[1];
    const float w2 = wc[2];
    const float w3 = wc[3];

    for (int t = 0; t < rows; ++t) {
        if (t >= 2) {
            h0 = snap0_c[0];
            h1 = snap0_c[1];
            h2 = snap0_c[2];
            h3 = snap0_c[3];
            h4 = snap0_c[4];
            h5 = snap0_c[5];
            h6 = snap0_c[6];
            h7 = snap0_c[7];
            h8 = snap0_c[8];
        }
        const std::size_t idx = std::size_t(t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        sum = fmaf(h0, w0, sum);
        sum = fmaf(h3, w1, sum);
        sum = fmaf(h6, w2, sum);
        sum = fmaf(x_cur, w3, sum);
        // Strict 0-ULP parity with upstream q4_sigmoid (expf, NOT __expf).
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x_cur;

        if (t < rows - 1) {
            float* const dst = snap + std::size_t(t) * stride + std::size_t(c) * 9u;
            dst[0] = h0;
            dst[1] = h1;
            dst[2] = h2;
            dst[3] = h3;
            dst[4] = h4;
            dst[5] = h5;
            dst[6] = h6;
            dst[7] = h7;
            dst[8] = h8;
        }
    }

    hc_ptr[0] = h0;
    hc_ptr[1] = h1;
    hc_ptr[2] = h2;
    hc_ptr[3] = h3;
    hc_ptr[4] = h4;
    hc_ptr[5] = h5;
    hc_ptr[6] = h6;
    hc_ptr[7] = h7;
    hc_ptr[8] = h8;
}

#endif
