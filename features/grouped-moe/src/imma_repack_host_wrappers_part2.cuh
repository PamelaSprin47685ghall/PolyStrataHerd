#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    return false;
#endif
}

uint8_t* imma_rocm_gr_pf_u8_scratch_ensure(size_t need_bytes) noexcept {
#if defined(__MUSA_BUILD__)
    (void)need_bytes;
    return nullptr;
#else
    return imma_rocm_gr_pf_u8_scratch(need_bytes);
#endif
}

bool imma_gr_pf_down_silu_up_tiled(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                   const float* gr_xn, float* gr_lo, float* out_inj,
                                   float* gr_gate, int hc_lr, int hc, bool fused_inj,
                                   int rows, void* stream,
                                   const ImmaCompactX* pre_cx_xn) {
#if defined(__MUSA_BUILD__)
    (void)w_down; (void)w_up; (void)gr_xn; (void)gr_lo; (void)out_inj;
    (void)gr_gate; (void)hc_lr; (void)hc; (void)fused_inj; (void)rows; (void)stream; (void)pre_cx_xn;
    return false;
#else
    if (!w_down.base || !w_up.base || !gr_xn || !gr_lo || !gr_gate || !stream) return false;
    if (w_down.is_u4 || w_up.is_u4 || w_down.is_u3 || w_up.is_u3) return false;
    if (w_up.smooth_off != 0u) return false;
    if (rows < 512 || hc < 1 || hc > 8 || hc_lr < 16 || hc_lr > 256 || (hc_lr & 15) != 0) return false;
    const int d_n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    const int u_n_pad = (w_up.n_out_padded > 0) ? w_up.n_out_padded : w_up.n_out;
    if (w_down.n_in != 8192 || d_n_pad < w_down.n_out || (d_n_pad & 63) != 0 || d_n_pad < 64) return false;
    if (w_up.n_in != hc_lr || (w_up.n_in & 63) != 0 || u_n_pad < w_up.n_out || (u_n_pad & 63) != 0 || u_n_pad < 64) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t xn_b = imma_align16(imma_compact_x_bytes(w_down.n_in, rows));
    const size_t lo_codes_b = imma_align16(size_t(rows) * size_t(hc_lr));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    uint8_t* sb = imma_rocm_gr_pf_u8_scratch(xn_b + lo_codes_b + lo_sc_b + lo_su_b);
    if (!sb) return false;

    constexpr int kSk = 4;
    const size_t part_elems = size_t(kSk) * size_t(rows) * size_t(d_n_pad);
    uint32_t* partials = imma_rocm_gr_sk_partials(part_elems);
    if (!partials) return false;

    const uint16_t* wd_smooth =
        (w_down.smooth_off != 0u)
            ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w_down.base) + w_down.smooth_off)
            : nullptr;
    ImmaCompactX cx_xn{};
    if (pre_cx_xn && pre_cx_xn->x_u32 && pre_cx_xn->x_scales && pre_cx_xn->x_sums &&
        pre_cx_xn->n_in == w_down.n_in && pre_cx_xn->rows == rows && wd_smooth == nullptr) {
        cx_xn = *pre_cx_xn;
    } else {
        if (!imma_quant_compact_u8(gr_xn, nullptr, w_down.n_in, rows, sb, xn_b, stream, &cx_xn, wd_smooth))
            return false;
    }

    uint8_t* lo_sb = sb + xn_b;
    auto* lo_u32 = reinterpret_cast<uint32_t*>(lo_sb);
    auto* lo_scales = reinterpret_cast<float*>(lo_sb + lo_codes_b);
    auto* lo_sums = reinterpret_cast<uint32_t*>(lo_sb + lo_codes_b + lo_sc_b);

    const auto* dwb = static_cast<const uint8_t*>(w_down.base);
    const auto* dw64 = reinterpret_cast<const uint4*>(dwb);
    const auto* dw_sc = reinterpret_cast<const float*>(dwb + w_down.scales_off);
    const auto* dw_su = reinterpret_cast<const uint32_t*>(dwb + w_down.wsums_off);

    const auto* uwb = static_cast<const uint8_t*>(w_up.base);
    const auto* uw64 = reinterpret_cast<const uint4*>(uwb);
    const auto* uw_sc = reinterpret_cast<const float*>(uwb + w_up.scales_off);
    const auto* uw_su = reinterpret_cast<const uint32_t*>(uwb + w_up.wsums_off);

    auto s = static_cast<cudaStream_t>(stream);

    const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), unsigned(kSk));
    imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, false><<<grid_sk, 256, 0, s>>>(
        dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
        w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
    imma_gr_down_k4_finish_silu_quant_kernel<false, true, 4><<<unsigned(rows), 256, 0, s>>>(
        partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
        gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
        w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);

    const dim3 grid_up(unsigned(u_n_pad / 64), unsigned((rows + 63) / 64));
    imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, false><<<grid_up, 256, 0, s>>>(
        uw64, uw_sc, uw_su, lo_u32, lo_scales, lo_sums, gr_gate, nullptr,
        w_up.out_scale, w_up.n_out, u_n_pad, w_up.n_in, rows);

    return true;
#endif
}

bool imma_gr_down_k4_seg_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                          const ImmaSegCompactX& seg_cx,
                                          const float* gr_xn, float* gr_lo, float* out_inj,
                                          float* out_mixed, int hc_lr, int n_embd, int hc,
                                          bool fused_inj, void* partials_scratch, size_t partials_bytes,
                                          void* stream) {
    if (!w_down.base || !w_up.base || !seg_cx.seg_u32 || !seg_cx.seg_scales || !seg_cx.seg_sums ||
        !gr_xn || !out_mixed || !partials_scratch || !stream) return false;
    if (hc != 4 || n_embd != 2048 || seg_cx.n_embd != 2048 || seg_cx.hc != 4 ||
        seg_cx.rows < 1 || seg_cx.rows > 32) return false;
    if (w_down.n_in != 8192 || hc_lr < 16 || hc_lr > 256 || (hc_lr & 15) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != hc * n_embd || (w_up.n_in & 127) != 0) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t need_b = imma_align16(size_t(seg_cx.rows) * 4u * size_t(n_pad) * sizeof(float));
    if (need_b > partials_bytes) return false;

    auto* partials = static_cast<float*>(partials_scratch);
    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(seg_cx.rows));
    if (w_down.is_u4) {
        imma_gr_down_k4_seg_partial_kernel<true><<<pgrid, 256, 0, s>>>(
            wd_u4, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums, partials, w_down.n_in, n_pad);
    } else {
        imma_gr_down_k4_seg_partial_kernel<false><<<pgrid, 256, 0, s>>>(
            wd_u4, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums, partials, w_down.n_in, n_pad);
    }

    const dim3 ugrid(unsigned(n_embd >> 5), unsigned(seg_cx.rows));
    if (w_up.is_u4) {
        imma_gr_finish_up_gate_mean_kernel<true><<<ugrid, 128, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, n_embd, hc);
    } else {
        imma_gr_finish_up_gate_mean_kernel<false><<<ugrid, 128, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, n_embd, hc);
    }
    return true;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R16-C: Fail-closed HIP toggle enabling fused 128-CTA finish+up for U8 GR
// (eliminates 6x imma_gr_finish_lo_quant_kernel launches per step on gfx1030, 0-ULP exact).

static inline bool imma_rocm_u8_gr_fuse_finish_enabled() noexcept {
    return true;
}
#endif

// Wave X70: In-graph 1-thread clock64() per-subkernel probe for rows==2 2xGR (HERD_MUSA_PROFILE_GR_GRAPH=1, default OFF, 0-atomics).
static inline bool imma_gr_graph_prof_enabled() noexcept {
    static const bool on = herd::parse_strict_01_getenv("herd", "HERD_MUSA_PROFILE_GR_GRAPH", false);
    return on;
}

__global__ void __launch_bounds__(1)
imma_gr_ts_mark_kernel(uint64_t* __restrict__ dst) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        *dst = static_cast<uint64_t>(wall_clock64());
#else
        *dst = static_cast<uint64_t>(clock64());
#endif
    }
#if defined(__MUSA_ARCH__)
    // Wave X83: Keep .has_barrier=true so profiling marks do not inject ~29 us 0->1 barrier-mode flushes.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

struct ImmaGrGraphProfDev {
    uint64_t* d_ts = nullptr;
    int calls = 0;
    static constexpr int kMaxCalls = 48;
    static constexpr int kCalMarks = 6;
    static constexpr int kTotalMarks = kCalMarks + kMaxCalls * 5;
};

static ImmaGrGraphProfDev& imma_gr_graph_prof_state(int dev) noexcept {
    static ImmaGrGraphProfDev st[4];
    return st[(dev >= 0 && dev < 4) ? dev : 0];
}

static uint64_t* imma_gr_graph_prof_ensure(int dev) noexcept {
    if (dev < 0 || dev >= 4) return nullptr;
    auto& st = imma_gr_graph_prof_state(dev);
    if (!st.d_ts) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(dev);
        if (cudaMalloc(&st.d_ts, size_t(ImmaGrGraphProfDev::kTotalMarks) * sizeof(uint64_t)) != cudaSuccess) {
            st.d_ts = nullptr;
        } else {
            (void)cudaMemset(st.d_ts, 0, size_t(ImmaGrGraphProfDev::kTotalMarks) * sizeof(uint64_t));
        }
        (void)cudaSetDevice(prev_dev);
    }
    return st.d_ts;
}

void imma_gr_graph_prof_dump(int dev, void* stream) noexcept {
    if (!imma_gr_graph_prof_enabled() || dev < 0 || dev >= 4) return;
    auto& st = imma_gr_graph_prof_state(dev);
    if (!st.d_ts || st.calls <= 0) return;
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(dev);
    uint64_t h[ImmaGrGraphProfDev::kTotalMarks] = {};
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    (void)cudaMemcpyAsync(h, st.d_ts, sizeof(h), cudaMemcpyDeviceToHost, s);
    (void)cudaStreamSynchronize(s);
    int clk_khz = 0;
    (void)cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev);
#if defined(__HIP_PLATFORM_AMD__)
    const double ticks_per_us = 100.0;
#else
    const double ticks_per_us = (clk_khz > 0) ? (double(clk_khz) * 1e-3) : 1800.0;
#endif
    const int n = (st.calls < ImmaGrGraphProfDev::kMaxCalls) ? st.calls : ImmaGrGraphProfDev::kMaxCalls;
    double cal_ticks = 0.0;
    int cal_n = 0;
    for (int i = 1; i < ImmaGrGraphProfDev::kCalMarks; ++i) {
        if (h[i] > h[i - 1]) { cal_ticks += double(h[i] - h[i - 1]); ++cal_n; }
    }
    const double oh_us = (cal_n > 0) ? (cal_ticks / double(cal_n) / ticks_per_us) : 0.0;
    double raw_us[4] = {0.0, 0.0, 0.0, 0.0};
    int valid = 0;
    for (int c = 0; c < n; ++c) {
        const uint64_t* t = h + ImmaGrGraphProfDev::kCalMarks + c * 5;
        if (t[4] > t[0] && t[1] >= t[0] && t[2] >= t[1] && t[3] >= t[2] && t[4] >= t[3]) {
            for (int k = 0; k < 4; ++k) raw_us[k] += double(t[k + 1] - t[k]) / ticks_per_us;
            ++valid;
        }
    }
    if (valid > 0) {
        double deb_us[4] = {};
        double raw_sum = 0.0, deb_sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            raw_sum += raw_us[k];
            deb_us[k] = std::max(0.0, raw_us[k] - oh_us * double(valid));
            deb_sum += deb_us[k];
        }
        std::fprintf(stderr,
                     "[x70-gr-graph-prof] dev=%d clk_khz=%d calls=%d valid=%d mark_oh=%.2fus "
                     "raw_ms(prep=%.3f down=%.3f finish=%.3f up=%.3f sum=%.3f) "
                     "deb_ms(prep=%.3f down=%.3f finish=%.3f up=%.3f sum=%.3f) "
                     "deb_us_per_gr(prep=%.1f down=%.1f finish=%.1f up=%.1f sum=%.1f)\n",
                     dev, clk_khz, n, valid, oh_us,
                     raw_us[0] * 1e-3, raw_us[1] * 1e-3, raw_us[2] * 1e-3, raw_us[3] * 1e-3, raw_sum * 1e-3,
                     deb_us[0] * 1e-3, deb_us[1] * 1e-3, deb_us[2] * 1e-3, deb_us[3] * 1e-3, deb_sum * 1e-3,
                     deb_us[0] / valid, deb_us[1] / valid, deb_us[2] / valid, deb_us[3] / valid, deb_sum / valid);
        std::fflush(stderr);
    }
    (void)cudaSetDevice(prev_dev);
}

// Wave X71 (Item 2a): Forward declaration for N_TILE=8 128-CTA down_prequant launcher.
static void imma_gr_launch_down_128cta_tile(
    const uint4* wd_u4, const uint32_t* seg_u32, const float* seg_sc, const uint32_t* seg_su,
    float* partials, int n_in, int n_pad, int rows, int n_act, bool is_u4, cudaStream_t s) noexcept;

bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                              float* r_io, const float* block_out, const float* prev_inj,
                                              const float* w_norm, float* gr_xn, float* gr_lo,
                                              float* out_inj, float* out_mixed,
                                              int hc_lr, int n_embd, int hc, int rows, float eps,
                                              bool write_prev, bool fused_inj,
                                              const ImmaGrFusedMoeCombine* moe_combine,
                                              void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const auto* ar = moe_combine ? moe_combine->tp3 : nullptr;
    if (ar && (rows != 4 || hc_lr != 256 || !fused_inj || !out_inj || !gr_lo ||
               w_down.is_u4 || w_up.is_u4 || w_down.is_u3 || w_up.is_u3 || w_down.smooth_off || w_up.smooth_off ||
               ar->moe == write_prev || ar->inject == out_inj || ar->ao != block_out ||
               (write_prev && ar->inject != prev_inj))) return false;
    const bool do_moe = moe_combine && !ar;
#else
    const bool do_moe = (moe_combine != nullptr);
#endif
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        // Poka-yoke: prev_inj (gr_inj_ffn_) must never alias out_inj (gr_inj_attn_).
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    if (part_b + comb_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    static const bool prof_gr = herd::env_flag_01("HERD_MUSA_PROFILE_GR", false);
    static int prof_gr_cnt[16] = {};
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool uncaptured = prof_gr && (rows == 4 || rows == 8) &&
                            (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                            (cap_st == cudaStreamCaptureStatusNone);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (ar && uncaptured) return false;
#endif
    const bool do_pgr = uncaptured && (prof_gr_cnt[rows]++ < 44);
    cudaEvent_t pev0 = nullptr, pev1 = nullptr, pev2 = nullptr;
    if (do_pgr) {
        cudaEventCreate(&pev0); cudaEventCreate(&pev1); cudaEventCreate(&pev2);
        cudaEventRecord(pev0, s);
    }

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;

    // Wave M6-A: Skip zero-padded tail CTAs beyond n_act (260 vs 320 -> -15% down traffic even at B=1!),
    // while keeping `partials` stride strictly `n_pad`. Share GR weights across rows>=2 by default!
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    constexpr bool share_weights = true;
    constexpr bool decouple_moe_combine = false;
    constexpr int gr_fast_mode = 1;
    static const int gr_fast_min_rows = herd::env_int("HERD_MUSA_GR_FAST_MIN_ROWS", 1, 1, 8);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr bool gr_fuse_finish = true;
#else
    constexpr bool gr_fuse_finish = false;
#endif
    constexpr bool gr_inplace_r = true;
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const bool use_fast_down = (gr_fast_mode == 1 || gr_fast_mode == 3) && share_weights && rows >= gr_fast_min_rows && rows <= 8 &&
                               (part_b + comb_b + seg_u32_b + seg_meta_b <= work_bytes);
    const bool use_fast_up = (gr_fast_mode == 1 || gr_fast_mode == 2) && share_weights && rows >= gr_fast_min_rows && rows <= 8 &&
                             (gr_fuse_finish || (part_b + comb_b + 4096u <= work_bytes));
    const bool inplace_r_in_prep = use_fast_down && (gr_fuse_finish || gr_inplace_r) && (do_moe || write_prev);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (ar && (!use_fast_down || !use_fast_up || !gr_fuse_finish)) return false;
#endif

    uint64_t* gp_ts = nullptr;
    if (imma_gr_graph_prof_enabled() && rows == 2 && use_fast_down && use_fast_up && !gr_fuse_finish) {
        int gp_dev = 0;
        if (cudaGetDevice(&gp_dev) == cudaSuccess) {
            if (uint64_t* base_ts = imma_gr_graph_prof_ensure(gp_dev)) {
                auto& pst = imma_gr_graph_prof_state(gp_dev);
                const int slot = pst.calls % ImmaGrGraphProfDev::kMaxCalls;
                ++pst.calls;
                if (slot == 0) {
                    for (int k = 0; k < ImmaGrGraphProfDev::kCalMarks; ++k) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(base_ts + k);
                }
                gp_ts = base_ts + ImmaGrGraphProfDev::kCalMarks + slot * 5;
                imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 0);
            }
        }
    }

    if (use_fast_down) {
        auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
        auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
        auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 32u * sizeof(float));
        const dim3 prep_grid(4u, unsigned(rows));
        const bool prep_0shfl = imma_gr_prep_0shfl_enabled();
        const bool prep_t512 = imma_gr_prep_t512_enabled();
        const bool use_noq_4k_r34 = imma_musa_trunk_r34_fast_enabled() && imma_gr_noq_smem4k_enabled()
            && rows >= 3 && rows <= 4 && w_down.n_in == 8192
            && use_fast_up && !gr_fuse_finish && hc_lr == 256 && (!w_down.is_u4 || !wd_sm);
        const bool use_noq_4k = (imma_gr_noq_smem4k_enabled() && rows >= 1 && rows <= 2 && w_down.n_in == 8192
            && use_fast_up && !gr_fuse_finish && hc_lr == 256 && (!w_down.is_u4 || !wd_sm)) || use_noq_4k_r34;
        if (use_noq_4k) {
            static bool logged_noq = false;
            if (!logged_noq) {
                logged_noq = true;
                std::fprintf(stderr, "[herd-gr-noq-smem4k] active (w_down.is_u4=%d, w_up.is_u4=%d, rows=%d)\n",
                             w_down.is_u4 ? 1 : 0, w_up.is_u4 ? 1 : 0, rows);
            }
            const bool prep_noq_0shfl = imma_gr_prep_noq_0shfl_enabled();
            const int prep_noq_bar32 = (rows == 2) ? imma_gr_prep_noq_bar32_mode() : 0;
            uint32_t* prep_bar_buf = nullptr;
            if (prep_noq_bar32 > 0) {
                int pdev = 0;
                if (cudaGetDevice(&pdev) == cudaSuccess) {
                    prep_bar_buf = imma_gr_prep_bar32_buf(pdev, s);
                }
            }
            auto launch_prep_noq = [&](auto t_moe, auto t_wp, auto t_ip,
                                       const float* bo, const float* fo_p, const float* sg_p,
                                       const float* d_p, const float* w_p, const float* inj_p,
                                       float* co_p, int nu) {
                constexpr bool DM = decltype(t_moe)::value;
                constexpr bool WP = decltype(t_wp)::value;
                constexpr bool IP = decltype(t_ip)::value;
                if (prep_bar_buf && ((DM && prep_noq_bar32 >= 1) || (WP && prep_noq_bar32 >= 2))) {
                    imma_gr_prep_noq_bar32_32cta_kernel<DM, WP, IP><<<dim3(16u, 2u), 128, 0, s>>>(
                        r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm, gr_xn, co_p, prep_bar_buf, nu, eps);
                } else if (prep_noq_0shfl) {
                    imma_gr_prep_norm_noq_t512_kernel<DM, WP, IP, true><<<prep_grid, 512, 0, s>>>(
                        r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm, gr_xn, co_p, nu, eps);
                } else {
                    imma_gr_prep_norm_noq_t512_kernel<DM, WP, IP, false><<<prep_grid, 512, 0, s>>>(
                        r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm, gr_xn, co_p, nu, eps);
                }
            };
            if (do_moe) {
                if (inplace_r_in_prep) {
                    launch_prep_noq(std::true_type{}, std::false_type{}, std::true_type{},
                                    nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                                    moe_combine->w, moe_combine->inject, nullptr, moe_combine->n_used);
                    update_r = false;
                } else {
                    launch_prep_noq(std::true_type{}, std::false_type{}, std::false_type{},
                                    nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                                    moe_combine->w, moe_combine->inject, comb_buf, moe_combine->n_used);
                    upd_ao = comb_buf; upd_inj = moe_combine->inject; update_r = true;
                }
            } else if (write_prev) {
                if (inplace_r_in_prep) {
                    launch_prep_noq(std::false_type{}, std::true_type{}, std::true_type{},
                                    block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                    update_r = false;
                } else {
                    launch_prep_noq(std::false_type{}, std::true_type{}, std::false_type{},
                                    block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                    upd_ao = block_out; upd_inj = prev_inj; update_r = true;
                }
            } else {
                launch_prep_noq(std::false_type{}, std::false_type{}, std::false_type{},
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 1);
            const dim3 dgrid_noq(unsigned(2 * ((n_act + 15) / 16)), 4u, 1u);
            const int noq_dn_v2 = w_down.is_u4 ? 0 : imma_gr_noq_down_v2_mode();
            const bool noq_vec4 = imma_gr_noq_vec4_enabled();
            bool gr_prescale_r2 = false;
#if defined(__MUSA_BUILD__)
            gr_prescale_r2 = imma_gr_down_prescale_r2_enabled() && !use_noq_4k_r34 && !w_down.is_u4 && !w_up.is_u4
                             && noq_vec4 && (noq_dn_v2 == 0) && (rows == 2)
                             && !(imma_gr_pmax_quant_enabled() || imma_musa_gdn_inline_pmax_r2_enabled());
#else
            gr_prescale_r2 = imma_gr_down_prescale_r2_enabled() && !use_noq_4k_r34 && !w_down.is_u4 && !w_up.is_u4
                             && noq_vec4 && (noq_dn_v2 == 0) && (rows == 2);
#endif
            if (use_noq_4k_r34) {
                const dim3 dgrid_noq_r34(unsigned(2 * ((n_act + 15) / 16)), 4u, 2u);
                if (w_down.is_u4) {
                    imma_gr_down_136_f32m_smem4k_r34_kernel<true><<<dgrid_noq_r34, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                } else if (noq_vec4) {
                    imma_gr_down_136_f32m_smem4k_vec4_r34_kernel<<<dgrid_noq_r34, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                } else {
                    imma_gr_down_136_f32m_smem4k_r34_kernel<false><<<dgrid_noq_r34, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                }
            } else if (w_down.is_u4) {
                imma_gr_down_136_f32m_smem4k_r2_kernel<true><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (noq_dn_v2 == 1) {
                imma_gr_down_136_f32m_smem4k_pf_r2_kernel<false><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (noq_dn_v2 == 2) {
                imma_gr_down_136_f32m_smem4k_h16p2_r2_kernel<false><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (noq_dn_v2 == 3) {
                const dim3 dgrid_reg(unsigned((n_act + 15) / 16), 4u, 1u);
                imma_gr_down_68_f32m_reg_r2_kernel<false><<<dgrid_reg, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            } else if (gr_prescale_r2) {
                imma_gr_down_136_f32m_smem4k_vec4_prescale_r2_kernel<<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, wd_sc, w_down.out_scale, partials, w_down.n_in, n_pad, rows);
            } else if (noq_vec4) {
                if (imma_gr_down_ld128_cache_enabled()) {
                    imma_gr_down_136_f32m_smem4k_vec4_ldg_r2_kernel<<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                } else {
                    imma_gr_down_136_f32m_smem4k_vec4_r2_kernel<<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
                }
            } else {
                imma_gr_down_136_f32m_smem4k_r2_kernel<false><<<dgrid_noq, 256, 0, s>>>(wd_u4, gr_xn, partials, w_down.n_in, n_pad, rows);
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 2);
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 3);
#if defined(__MUSA_BUILD__)
            int udev = -1;
            {
                int d_tmp = 0;
                if (cudaGetDevice(&d_tmp) == cudaSuccess && d_tmp >= 0 && d_tmp < 8) {
                    udev = d_tmp;
                    g_last_pmax_x_ptr[udev] = nullptr;
                    g_last_pmax_rows[udev] = 0;
                    g_last_pmax_n[udev] = 0;
                    g_last_pmax_stream[udev] = nullptr;
                }
            }
#endif
            if (use_noq_4k_r34) {
                const dim3 ugrid_r34(128u, 2u);
                if (w_up.is_u4) {
                    if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<true, true><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    else imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<true, false><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                } else if (noq_vec4) {
                    if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r34_kernel<true><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r34_kernel<false><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                } else {
                    if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<false, true><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    else imma_gr_up_gate_mean_128cta_f32magic_r34_kernel<false, false><<<ugrid_r34, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                }
            } else if (w_up.is_u4) {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, false);
                else imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, false);
            } else if (gr_prescale_r2) {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_prescale_r2_kernel<true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_prescale_r2_kernel<false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            } else if (noq_vec4) {
                float* pmax_buf = nullptr;
#if defined(__MUSA_BUILD__)
                if (rows == 2 && udev >= 0 && (imma_gr_pmax_quant_enabled() || imma_musa_gdn_inline_pmax_r2_enabled())) {
                    pmax_buf = imma_gr_pmax_buf(udev, s);
                }
#endif
                const bool opt_warp = imma_gr_up_opt_warp_enabled();
                if (pmax_buf) {
                    if (imma_gr_pmax_tail_vec_enabled()) {
                        if (opt_warp) {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        } else {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        }
                    } else {
                        if (opt_warp) {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        } else {
                            if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, pmax_buf);
                            else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, pmax_buf);
                        }
                    }
#if defined(__MUSA_BUILD__)
                    g_last_pmax_x_ptr[udev] = out_mixed;
                    g_last_pmax_rows[udev] = rows;
                    g_last_pmax_n[udev] = 2048;
                    g_last_pmax_stream[udev] = static_cast<void*>(s);
#endif
                } else {
                    if (opt_warp) {
                        if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<true, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                        else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    } else {
                        if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<true, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                        else imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                }
            } else if (imma_gr_up_f32m_v2_enabled()) {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                else imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            } else {
                if (update_r) imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, true><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, false);
                else imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, false><<<128u, 256, 0, s>>>(partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, false);
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 4);
            if (do_pgr) {
                cudaEventRecord(pev2, s);
                cudaEventSynchronize(pev2);
                float dt_dn = 0.0f, dt_up = 0.0f;
                cudaEventElapsedTime(&dt_dn, pev0, pev1);
                cudaEventElapsedTime(&dt_up, pev1, pev2);
                cudaEventDestroy(pev0); cudaEventDestroy(pev1); cudaEventDestroy(pev2);
                std::fprintf(stderr, "[GR-PROF] rows=%d do_moe=%d wr_prev=%d noq4k=1 dn=%.4fms up=%.4fms tot=%.4fms\n",
                             rows, do_moe ? 1 : 0, write_prev ? 1 : 0, dt_dn, dt_up, dt_dn + dt_up);
            }
            return true;
        }
        auto launch_prep = [&](auto t_moe, auto t_wp, auto t_ip,
                               const float* bo, const float* fo_p, const float* sg_p,
                               const float* d_p, const float* w_p, const float* inj_p,
                               float* co_p, int nu) {
            constexpr bool DM = decltype(t_moe)::value;
            constexpr bool WP = decltype(t_wp)::value;
            constexpr bool IP = decltype(t_ip)::value;
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_kernel<DM, WP, IP, true><<<prep_grid, 256, 0, s>>>(
                    r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm,
                    w_down.is_u4 ? wd_sm : nullptr, gr_xn, co_p,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, nu, eps);
            } else if (prep_t512 && rows <= 8) {
                imma_gr_prep_norm_quant_t512_kernel<DM, WP, IP><<<prep_grid, 512, 0, s>>>(
                    r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm,
                    w_down.is_u4 ? wd_sm : nullptr, gr_xn, co_p,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, nu, eps);
            } else {
                imma_gr_prep_norm_quant_kernel<DM, WP, IP, false><<<prep_grid, 256, 0, s>>>(
                    r_io, bo, fo_p, sg_p, d_p, w_p, inj_p, w_norm,
                    w_down.is_u4 ? wd_sm : nullptr, gr_xn, co_p,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, nu, eps);
            }
        };
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (ar) {
            if (prep_0shfl || prep_t512) return false;
            auto p = *ar;
            p.r_io = r_io;
            p.w_norm = w_norm;
            p.gr_xn = gr_xn;
            p.seg_u32 = fast_seg_u32;
            p.seg_sc = fast_seg_sc;
            p.seg_su = fast_seg_su;
            p.eps = eps;
            if (!try_rocm_tp3_gr_u8(p, stream)) return false;
        } else
#endif
        if (do_moe) {
            if (inplace_r_in_prep) {
                launch_prep(std::true_type{}, std::false_type{}, std::true_type{},
                            nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                            moe_combine->w, moe_combine->inject, nullptr, moe_combine->n_used);
                update_r = false;
            } else {
                launch_prep(std::true_type{}, std::false_type{}, std::false_type{},
                            nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                            moe_combine->w, moe_combine->inject, comb_buf, moe_combine->n_used);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            }
        } else if (write_prev) {
            if (inplace_r_in_prep) {
                launch_prep(std::false_type{}, std::true_type{}, std::true_type{},
                            block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                update_r = false;
            } else {
                launch_prep(std::false_type{}, std::true_type{}, std::false_type{},
                            block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, nullptr, 0);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            }
        } else {
            launch_prep(std::false_type{}, std::false_type{}, std::false_type{},
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
        }
        if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 1);
        const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
        // Wave X71 (Item 2a): Default OFF + fail-closed N_TILE=8 136/72-CTA down_prequant.
        if (imma_gr_down_128cta_tile_enabled()) {
            imma_gr_launch_down_128cta_tile(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su,
                partials, w_down.n_in, n_pad, rows, n_act, w_down.is_u4, s);
        } else if (rows >= 5) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<8, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<8, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else if (rows >= 4) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<4, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool gr_down_fullsmem = true;
                constexpr bool gr_down_splitsm = true;
#else
                constexpr bool gr_down_fullsmem = false;
                constexpr bool gr_down_splitsm = false;
#endif
                if (gr_down_fullsmem && rows == 4 && w_down.n_in == 8192) {
                    if (gr_down_splitsm) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                        constexpr bool gr_down_epi64 = true;
#else
                        constexpr bool gr_down_epi64 = false;
#endif
                        if (gr_down_epi64) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, false, false, true><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, false, false><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        }
                    } else {
                        imma_gr_down_prequant_rN_kernel<4, false, true, false><<<dgrid, 256, 0, s>>>(
                            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                    }
                } else {
                    imma_gr_down_prequant_rN_kernel<4, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                }
            }
        } else if (rows == 3) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<3, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<3, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<2, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<2, false, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (ar) check_tp3_launch("TP3 U8 GR down launch failed after collective");
#endif
        if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 2);
    } else if (do_moe) {
        if (decouple_moe_combine && share_weights && rows >= 3) {
            imma_gr_moe_combine_only_kernel<256><<<dim3(8u, unsigned(rows)), 256, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
        } else if (decouple_moe_combine && share_weights && rows == 2) {
            imma_gr_moe_combine_only_kernel<128><<<dim3(16u, 2u), 128, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
        } else if (share_weights && rows >= 3) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
            }
        } else if (share_weights && rows == 2) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    n_pad, moe_combine->n_used, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    n_pad, moe_combine->n_used, eps);
            }
        } else {
            const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<false><<<pgrid, 512, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, eps);
            }
        }
        upd_ao = comb_buf;
        upd_inj = moe_combine->inject;
        update_r = true;
    } else if (share_weights && rows >= 3) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
        }
    } else if (share_weights && rows == 2) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 1) >> 1));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
        }
    } else {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned(rows));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
            }
        }
    }

    if (do_pgr) cudaEventRecord(pev1, s);
    constexpr bool gr_up_r4_for_r8 = false;
    if (use_fast_up) {
        if (gr_fuse_finish) {
            if (rows >= 5) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<8, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<8, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<8, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<8, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            } else if (rows == 3) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<3, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<3, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<3, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<3, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            } else if (rows >= 4) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<4, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<4, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<4, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                        constexpr bool gr_finish_p1_par4 = true;
                        constexpr bool gr_finish_up_splitbuf = true;
#else
                        constexpr bool gr_finish_p1_par4 = false;
                        constexpr bool gr_finish_up_splitbuf = false;
#endif
                        if (gr_finish_p1_par4 && rows == 4 && hc_lr == 256) {
                            if (gr_finish_up_splitbuf) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                constexpr int gr_finish_p1_pf_split = 2;
#else
                                constexpr int gr_finish_p1_pf_split = 0;
#endif
                                if (gr_finish_p1_pf_split == 1) {
                                    imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true, true, false, false><<<128u, 256, 0, s>>>(
                                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                } else if (gr_finish_p1_pf_split == 2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                    constexpr bool gr_finish_p2_pf_meta = true;
#else
                                    constexpr bool gr_finish_p2_pf_meta = false;
#endif
                                    if (gr_finish_p2_pf_meta) {
                                        imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true, true, false, true, true><<<128u, 256, 0, s>>>(
                                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                    } else {
                                        imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true, true, false, true, false><<<128u, 256, 0, s>>>(
                                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                    }
                                } else
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            }
                        } else {
                            imma_gr_finish_up_128cta_rN_kernel<4, false, false, false><<<128u, 256, 0, s>>>(
                                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                        }
                    }
                }
            } else {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<2, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<2, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<2, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<2, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            }
        } else {
            auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
            auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 2048u);
            auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 2048u + 32u);
            // Wave X71 (Item 2b): Default OFF + fail-closed Graph overlap schedule hook.
            // Without an independent side branch + graph-lifecycle-owned aux stream/events,
            // imma_gr_build_overlap_schedule falls back cleanly to serial main_stream execution.
            const bool use_graph_overlap = use_fast_down && imma_gr_graph_overlap_enabled();
            if (use_graph_overlap) {
                struct GrOvCtx {
                    const float* partials; const float* wd_sc; float wd_out_scale; int n_pad;
                    float* gr_lo; float* out_inj; bool fused_inj; uint32_t* lo_u32; float* lo_sc_buf;
                    uint32_t* lo_su_buf; const uint4* wu_u4; const float* wu_sc; const uint32_t* wu_su;
                    const float* gr_xn; float* out_mixed; float* r_io; const float* upd_ao;
                    const float* upd_inj; float wu_out_scale; int hc_lr; int rows; bool wu_u4_flag;
                    bool update_r; uint64_t* gp_ts;
                } ov_ctx{partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                         lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                         r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows, w_up.is_u4,
                         update_r, gp_ts};
                auto noop_fn = +[](void*, void*) {};
                auto finish_fn = +[](void* st, void* c) {
                    auto* o = static_cast<GrOvCtx*>(c);
                    auto cs = static_cast<cudaStream_t>(st);
                    imma_gr_finish_lo_quant_kernel<<<unsigned(o->rows), 256, 0, cs>>>(
                        o->partials, o->wd_sc, o->wd_out_scale, o->n_pad, o->gr_lo, o->out_inj, o->fused_inj,
                        o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_out_scale, o->hc_lr);
                    if (o->gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, cs>>>(o->gp_ts + 3);
                };
                auto up_fn = +[](void* st, void* c) {
                    auto* o = static_cast<GrOvCtx*>(c);
                    auto cs = static_cast<cudaStream_t>(st);
                    const int up_ctas = imma_gr_up_ctas_mode();
                    auto launch_up = [&](auto tag) {
                        constexpr int R = decltype(tag)::value;
                        auto call_up = [&](auto u4_tag, auto ur_tag) {
                            constexpr bool U4 = decltype(u4_tag)::value;
                            constexpr bool UR = decltype(ur_tag)::value;
                            const float* p_ao = UR ? o->upd_ao : nullptr;
                            const float* p_inj = UR ? o->upd_inj : nullptr;
                            if (up_ctas == 256) {
                                imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 256><<<256u, 128, 0, cs>>>(o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_u4, o->wu_sc, o->wu_su, o->gr_xn, o->out_mixed, o->r_io, p_ao, p_inj, o->hc_lr, o->rows);
                            } else if (up_ctas == 512) {
                                imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 512><<<512u, 64, 0, cs>>>(o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_u4, o->wu_sc, o->wu_su, o->gr_xn, o->out_mixed, o->r_io, p_ao, p_inj, o->hc_lr, o->rows);
                            } else {
                                imma_gr_up_gate_mean_128cta_rN_kernel<R, U4, UR><<<128u, 256, 0, cs>>>(o->lo_u32, o->lo_sc_buf, o->lo_su_buf, o->wu_u4, o->wu_sc, o->wu_su, o->gr_xn, o->out_mixed, o->r_io, p_ao, p_inj, o->hc_lr, o->rows);
                            }
                        };
                        if (o->wu_u4_flag) {
                            if (o->update_r) call_up(std::true_type{}, std::true_type{});
                            else call_up(std::true_type{}, std::false_type{});
                        } else {
                            if (o->update_r) call_up(std::false_type{}, std::true_type{});
                            else call_up(std::false_type{}, std::false_type{});
                        }
                    };
                    if (o->rows >= 5) launch_up(std::integral_constant<int, 8>{});
                    else if (o->rows == 3) launch_up(std::integral_constant<int, 3>{});
                    else if (o->rows >= 4) launch_up(std::integral_constant<int, 4>{});
                    else launch_up(std::integral_constant<int, 2>{});
                    if (o->gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, cs>>>(o->gp_ts + 4);
                };
                const ImmaGrOverlapSchedule sched =
                    imma_gr_build_overlap_schedule(stream, nullptr, nullptr, nullptr);
                (void)imma_gr_dispatch_overlap_schedule(
                    sched, noop_fn, noop_fn, finish_fn, up_fn, nullptr, &ov_ctx);
                goto gr_fast_up_done;
            }
            if (use_fast_down && imma_gr_up_f32magic_enabled() && hc_lr == 256 && rows >= 1 && rows <= 2) {
                static bool logged_f32m = false;
                const bool qsim = imma_gr_up_f32magic_qsim_enabled();
                if (!logged_f32m) {
                    logged_f32m = true;
                    std::fprintf(stderr, "[herd-gr-f32magic] active (w_up.is_u4=%d, rows=%d, hc_lr=%d, qsim=%d)\n",
                                 w_up.is_u4 ? 1 : 0, rows, hc_lr, qsim ? 1 : 0);
                }
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, qsim);
                    } else {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, qsim);
                    }
                } else {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows, qsim);
                    } else {
                        imma_gr_up_gate_mean_128cta_f32magic_r2_kernel<false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows, qsim);
                    }
                }
                if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 4);
                goto gr_fast_up_done;
            }
            imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 3);
            {
                const int up_ctas = imma_gr_up_ctas_mode();
                auto launch_up = [&](auto tag) {
                    constexpr int R = decltype(tag)::value;
                    auto call_up = [&](auto u4_tag, auto ur_tag) {
                        constexpr bool U4 = decltype(u4_tag)::value;
                        constexpr bool UR = decltype(ur_tag)::value;
                        const float* p_ao = UR ? upd_ao : nullptr;
                        const float* p_inj = UR ? upd_inj : nullptr;
                        if (up_ctas == 256) {
                            imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 256><<<256u, 128, 0, s>>>(
                                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, p_ao, p_inj, hc_lr, rows);
                        } else if (up_ctas == 512) {
                            imma_gr_up_gate_mean_ncta_rN_kernel<R, U4, UR, 512><<<512u, 64, 0, s>>>(
                                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, p_ao, p_inj, hc_lr, rows);
                        } else {
                            imma_gr_up_gate_mean_128cta_rN_kernel<R, U4, UR><<<128u, 256, 0, s>>>(
                                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, p_ao, p_inj, hc_lr, rows);
                        }
                    };
                    if (w_up.is_u4) {
                        if (update_r) call_up(std::true_type{}, std::true_type{});
                        else call_up(std::true_type{}, std::false_type{});
                    } else {
                        if (update_r) call_up(std::false_type{}, std::true_type{});
                        else call_up(std::false_type{}, std::false_type{});
                    }
                };
                if (rows >= 5) launch_up(std::integral_constant<int, 8>{});
                else if (rows == 3) launch_up(std::integral_constant<int, 3>{});
                else if (rows >= 4) launch_up(std::integral_constant<int, 4>{});
                else launch_up(std::integral_constant<int, 2>{});
            }
            if (gp_ts) imma_gr_ts_mark_kernel<<<1, 1, 0, s>>>(gp_ts + 4);
gr_fast_up_done:
            (void)0;
        }
    } else if (share_weights && rows >= 5 && !gr_up_r4_for_r8) {
        const dim3 ugrid(64u, unsigned((rows + 7) / 8));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else if (share_weights && rows >= 3) {
        const dim3 ugrid(64u, unsigned((rows + 3) / 4));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else if (share_weights && rows == 2) {
        const dim3 ugrid(64u, 1u);
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else {
        const dim3 ugrid(64u, unsigned(rows));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_kernel<true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr);
            } else {
                imma_gr_finish_up_gate_mean_32x256_kernel<true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_kernel<false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr);
            } else {
                imma_gr_finish_up_gate_mean_32x256_kernel<false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr);
            }
        }
    }
    if (do_pgr) {
        cudaEventRecord(pev2, s);
        cudaEventSynchronize(pev2);
        float dt_dn = 0.0f, dt_up = 0.0f;
        cudaEventElapsedTime(&dt_dn, pev0, pev1);
        cudaEventElapsedTime(&dt_up, pev1, pev2);
        cudaEventDestroy(pev0); cudaEventDestroy(pev1); cudaEventDestroy(pev2);
        std::fprintf(stderr, "[GR-PROF] rows=%d do_moe=%d wr_prev=%d u4_dn=%d u4_up=%d hc_lr=%d dn=%.4fms up=%.4fms tot=%.4fms\n",
                     rows, do_moe ? 1 : 0, write_prev ? 1 : 0, w_down.is_u4 ? 1 : 0, w_up.is_u4 ? 1 : 0, hc_lr,
                     dt_dn, dt_up, dt_dn + dt_up);
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (ar) check_tp3_launch("TP3 U8 GR finish launch failed after collective");
#endif
    return true;
}

bool imma_gr_singlepass_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                   float* r_io, const float* block_out, const float* prev_inj,
                                                   const float* w_norm, float* gr_xn, float* gr_lo,
                                                   float* out_inj, float* out_mixed,
                                                   int hc_lr, int n_embd, int hc, int rows, float eps,
                                                   bool write_prev, bool fused_inj,
                                                   const ImmaGrFusedMoeCombine* moe_combine,
                                                   void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const size_t lo_scratch_b = (gr_lo == nullptr) ? imma_align16(size_t(rows) * size_t(hc_lr) * sizeof(float)) : 0u;
    if (seg_u32_b + seg_meta_b + lo_scratch_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + seg_u32_b + 32u * sizeof(float));
    float* gr_lo_use = gr_lo ? gr_lo : reinterpret_cast<float*>(sb + seg_u32_b + seg_meta_b);
    if ((reinterpret_cast<uintptr_t>(gr_lo_use) & 15u) != 0u) return false;

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;
    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    // Launch 1: 8-32 CTA prep + in-place r_io update + 4-segment quantize
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
    } else if (write_prev) {
        imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: 32-CTA (1.000 full wave for hc_lr=256) Single-Pass No-Split-K Down -> gr_lo + out_inj
    const unsigned d_ctas = unsigned(hc_lr >> 3);
    auto launch_down_up = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_singlepass_rN_kernel<R, true><<<d_ctas, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, wd_sc, w_down.out_scale,
                gr_lo_use, out_inj, fused_inj, w_down.n_in, hc_lr, rows);
        } else {
            imma_gr_down_singlepass_rN_kernel<R, false><<<d_ctas, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, wd_sc, w_down.out_scale,
                gr_lo_use, out_inj, fused_inj, w_down.n_in, hc_lr, rows);
        }
        // Launch 3: 128-CTA 0-shfl Inline-Lo-Quant + Up-Gate-Mean (0 finish_lo_quant launch!)
        if (w_up.is_u4) {
            imma_gr_up_inline_lo_128cta_rN_kernel<R, true><<<128u, 256, 0, s>>>(
                gr_lo_use, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_up_inline_lo_128cta_rN_kernel<R, false><<<128u, 256, 0, s>>>(
                gr_lo_use, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}

// Wave X10-C1 + Wave X15-B1: Fail-closed toggle for 2-launch DO_MOE=false 64-CTA fused prep+down (hc_ffn, 40x/beat).
// Default = 1 (R==2 only). The R==4 fused instance is retired: its static SMEM was 4724B > 3072B hard limit
// (sx alone 1024 words = 4096B), so rows>=3 must take the 3-launch fallback below. Explicit "2" is kept only
// as a compatibility alias and now maps to the same R==2-only behavior as "1" (it no longer opens R==4).
// 0 = off (3-launch fallback for all rows), 1 = R==2 only, 2 = compat alias of 1; invalid value aborts.
static inline int imma_musa_gr_fuse_prep_down_mode() noexcept {
    return 1;
}

// Wave X65-D2: Fail-closed opt-in toggle for DO_MOE=false 64-CTA 2-launch fused_prep_down
// on rows in {3, 4} (uses 4-pass imma_gr_fpd_r34_down_64cta_kernel, SMEM = 2,656 B <= 3,072 B).
// Default OFF (0); explicit "1" enables; invalid value aborts (fail-closed).
static inline bool imma_musa_gr_fpd_r34_enabled() noexcept {
    return false;
}

bool imma_gr_64cta_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                    float* r_io, const float* block_out, const float* prev_inj,
                                                    const float* w_norm, float* gr_xn, float* gr_lo,
                                                    float* out_inj, float* out_mixed,
                                                    int hc_lr, int n_embd, int hc, int rows, float eps,
                                                    bool write_prev, bool fused_inj,
                                                    const ImmaGrFusedMoeCombine* moe_combine,
                                                    void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 2 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    if (gr_lo != nullptr && (reinterpret_cast<uintptr_t>(gr_lo) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    if (part_b + seg_u32_b + seg_meta_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + seg_u32_b + 32u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;
    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 dgrid(unsigned(hc_lr >> 4), 4u, 1u);
    const int inj_row_base = fused_inj ? hc_lr : 0;

    // Wave X10-C1 split path for DO_MOE=false (hc_ffn 40x/beat + Layer 0/Draft), rows==2 only:
    //   Launch 0: 8-CTA 0-shfl prep (imma_gr_fused_prep_r2_kernel; r_io read-only, writes gr_xn + seg_*)
    //   Launch 1: 64-CTA 0-shfl down (imma_gr_fused_prep_down_64cta; consumes seg_* scratch)
    //   Launch 2: 128-CTA 0-shfl finish_up + optional deferred r_io update (0 cross-CTA race!)
    // (Formerly a single fused prep+down launch; split for VGPR relief -- fused R2 was 75/79.)
    // rows>=3 never enter here (R==4 fused prep+down retired, SMEM 4724B > 3072B); they take the 3-launch fallback.
    const int fpd_mode = imma_musa_gr_fuse_prep_down_mode();
    const bool use_2launch_fpd = (!do_moe) && (fpd_mode > 0) && (rows == 2);
    if (use_2launch_fpd) {
        auto launch_fpd_up = [&](auto r_tag) {
            constexpr int R = decltype(r_tag)::value;
            static_assert(R == 2, "launch_fpd_up: fused prep+down is R==2 only (R==4 retired, SMEM 4724B > 3072B)");
            const dim3 prep_grid(4u, unsigned(rows));
            if (w_down.is_u4) {
                if (write_prev) {
                    imma_gr_fused_prep_r2_kernel<true><<<prep_grid, 256, 0, s>>>(
                        r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                } else {
                    imma_gr_fused_prep_r2_kernel<false><<<prep_grid, 256, 0, s>>>(
                        r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                }
                imma_gr_fused_prep_down_64cta_rN_kernel<R, true, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                    w_down.n_in, n_pad, rows, inj_row_base);
            } else {
                if (write_prev) {
                    imma_gr_fused_prep_r2_kernel<true><<<prep_grid, 256, 0, s>>>(
                        r_io, block_out, prev_inj, w_norm, nullptr, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                } else {
                    imma_gr_fused_prep_r2_kernel<false><<<prep_grid, 256, 0, s>>>(
                        r_io, nullptr, nullptr, w_norm, nullptr, gr_xn,
                        fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
                }
                imma_gr_fused_prep_down_64cta_rN_kernel<R, false, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                    w_down.n_in, n_pad, rows, inj_row_base);
            }
            if (w_up.is_u4) {
                if (write_prev) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                }
            } else {
                if (write_prev) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                }
            }
        };
        // use_2launch_fpd already guarantees rows==2; the retired R==4 fused dispatch is gone,
        // so rows>=3 fall through to the 3-launch fallback below.
        launch_fpd_up(std::integral_constant<int, 2>{});
        return true;
    }

    // Wave X65-D2 + X66-D2: opt-in rows in {3, 4} split FPD path (default OFF via musa_gr_fpd_r34=1).
    // Covers both !do_moe (41/80) and do_moe (39/80 -> 80/80 total); do_moe uses in-place prep so finish_up keeps UPDATE_R=false.
    // Uses distinct prep_r34_grid to keep R==2 contract anchors untouched.
    const bool use_fpd_r34 = (fpd_mode > 0) && imma_musa_gr_fpd_r34_enabled() && (rows == 3 || rows == 4);
    if (use_fpd_r34) {
        const dim3 prep_r34_grid(4u, unsigned(rows));
        if (do_moe) {
            imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_r34_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
        } else if (write_prev) {
            imma_gr_fused_prep_r2_kernel<true><<<prep_r34_grid, 256, 0, s>>>(
                r_io, block_out, prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn,
                fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
        } else {
            imma_gr_fused_prep_r2_kernel<false><<<prep_r34_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn,
                fast_seg_u32, fast_seg_sc, fast_seg_su, eps);
        }
        if (w_down.is_u4) {
            imma_gr_fpd_r34_down_64cta_kernel<true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        } else {
            imma_gr_fpd_r34_down_64cta_kernel<false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        }
        const bool upd_r_in_finish = (!do_moe) && write_prev;
        if (w_up.is_u4) {
            if (upd_r_in_finish) {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, true, true><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                    r_io, block_out, prev_inj);
            } else {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, true, false><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (upd_r_in_finish) {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, false, true><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                    r_io, block_out, prev_inj);
            } else {
                imma_gr_finish_up_0shfl_128cta_rN_kernel<4, false, false><<<128u, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
            }
        }
        return true;
    }

    // Launch 1: 8-32 CTA prep + in-place r_io update + 4-segment quantize
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
    } else if (write_prev) {
        imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: Zero-Tail 64-CTA (hc_lr=256) / 32-CTA (hc_lr=128) Down Prequant with LPT out_inj
    // Launch 3: 128-CTA 0-shfl/64T-float4/SFU Fused Finish + Lo-Quant + Up-Gate-Mean (0 finish_lo launch!)
    auto launch_down_up = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_prequant_64cta_rN_kernel<R, true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        } else {
            imma_gr_down_prequant_64cta_rN_kernel<R, false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        }
        if (w_up.is_u4) {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}

#if defined(__MUSA_BUILD__)
// Wave X23-A: Fail-closed toggle selecting 0-loop 4-Cluster grid 2-half GR R=16 kernels (default ON).
static inline bool musa_gr_r16_2half_grid_enabled() noexcept {
    return true;
}

// Wave X25-A: Fail-closed toggle splitting fused 4 out_inj columns into 8-CTA 16-way kernel
// so down_grid runs an exact 128-CTA single 4-Cluster wave (default OFF; opt-in =1 after dual-S80 A/B).
static inline bool musa_gr_r16_split_inj4_enabled() noexcept {
    return false;
}

// Wave X30-B: Fail-closed toggle selecting 0-shfl SMEM-tree prep_r16 kernel (default ON, 4-Cluster safe).
static inline bool musa_gr_prep_r16_0shfl_enabled() noexcept {
    return true;
}

// Wave X33-E: Fail-closed toggle enabling CTA-uniform piggyback of the 4 fused out_inj columns inside
// down_grid (128 CTAs, V=45/48, +0 B SMEM, strict 0-ULP; default OFF after S80 A/B showed +0.53 ms/beat
// regression from 32-CTA serial 2x K-loop stragglers vs 8-CTA tail wave; retained opt-in).
static inline bool musa_gr_r16_piggyback_inj_enabled() noexcept {
    return false;
}

// Wave X37-A: Fail-closed opt-in toggle selecting 16-row single-pass 4-Cluster GR up_gate_mean (default OFF:
// S80 A/B showed +0.46..+0.97 ms/beat regression from 2-wave 256-CTA -> 1-wave 128-CTA + SH=114 occupancy drop).
static inline bool musa_gr_r16_up_16row_enabled() noexcept {
    return false;
}

// Wave X37-A: Fail-closed opt-in toggle selecting 16-row single-pass 4-Cluster GR down_prequant (default OFF:
// S80 A/B showed +0.52..+0.58 ms/beat regression on b16_16uniq from 68-CTA under-occupancy vs 128-CTA wave).
static inline bool musa_gr_r16_down_16row_enabled() noexcept {
    return false;
}

// Wave X38-3: Fail-closed toggle enabling 128T 4-Cluster native IMMA GR R16 down_prequant (U8 Contig64,
// 2x1024 B DBUF SMEM + 0-bank-conflict XOR swizzle, 1x weight read, 1 barrier/kt, strict 0-ULP). Default ON.
static inline bool musa_gr_r16_imma_down_enabled() noexcept {
    return true;
}

// Wave X38-3 / X39-1: Fail-closed toggle enabling 128T 4-Cluster native IMMA GR R16 up_gate_mean (U8 Contig64,
// 128 CTAs 1.0 full wave, 1x weight read, 3 total barriers, 0 s_mix, 128T parallel epilogue, strict 0-ULP).
// Default OFF after X38 isolated S80 A/B showed -0.98 tok/s vs 256T 2-half path; opt-in via =1.
static inline bool musa_gr_r16_imma_up_enabled() noexcept {
    return false;
}

// Wave X37-A: 16-row Single-Pass 4-Cluster GR Down Prequant.
// Grid = dim3((n_act + 15) / 16, 4, 1) (68 CTAs for hc_lr=256, fused_inj=true), 256T, 0 shfl, 0 atomic.
// Each 64-thread group handles one (half, k_pair): half in {0,1} selects rows 0..7 / 8..15; k_pair in {0,1}
// splits K tiles inside the ks segment. Both halves share the weight tiles and 16x32 activation SMEM;
// strict 0-ULP vs imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4, false>.
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r16_singlepass_kernel(const uint4* __restrict__ w,
                                            const uint32_t* __restrict__ seg_u32,
                                            const float* __restrict__ seg_sc,
                                            const uint32_t* __restrict__ seg_su,
                                            float* __restrict__ partials,
                                            int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;        // 0..3
    const int half = k_sub >> 1;       // 0 or 1
    const int k_pair = k_sub & 1;      // 0 or 1
    const int k4 = tid & 3;
    const int col = lane64 >> 2;       // 0..15

    __shared__ union {
        uint32_t sx[512];              // 16 rows x 32 u32 = 2,048 B
        unsigned int sr_a[16][32];     // 16 rows x (2 k_pair x 16 cols) = 2,048 B
    } sm;
    __shared__ unsigned int sr_w[32];
    __shared__ volatile int s_ep[8];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_ep) <= 2560u,
                  "gr_down_prequant_r16_singlepass raw SMEM must stay <= 2,560 B");

    constexpr int kStride = 32;

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    if (tid == 0) {
        s_ep[0] = sub_g;
        s_ep[1] = ks;
        s_ep[2] = rows;
        s_ep[3] = n_out_padded;
    }

    auto load_chunk = [&](int p) {
        const int ri = tid >> 4;      // 0..15
        const int wi = tid & 15;      // 0..15
        const int r_half = ri >> 3;
        const int rl = ri & 7;
        const uint32_t* src = seg_u32 + (size_t(r_half) * 32u + size_t(ks) * 8u + size_t(rl)) * 512u;
        const int base = p * 32 + wi;
        sm.sx[ri * 32 + wi]      = (ri < rows) ? src[size_t(base)]      : 0x80808080u;
        sm.sx[ri * 32 + wi + 16] = (ri < rows) ? src[size_t(base + 16)] : 0x80808080u;
    };

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int k128 = n_in >> 7;
    const int k128_seg = k128 >> 2;
    const int kPasses = IS_U4 ? k128_seg : (k64_seg >> 1);

    load_chunk(0);
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
        if (p > 0) {
            __syncthreads();
            load_chunk(p);
            __syncthreads();
        }
        if constexpr (IS_U4) {
            const int kt_beg = ks * k128_seg;
            const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                + size_t(lane64) + size_t(kt_beg + p) * 256u;
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + half * 256 + k4;
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp[1 * kStride], acc1);
                acc2 = __dp4a(lo, xp[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp[3 * kStride], acc3);
                acc4 = __dp4a(lo, xp[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp[7 * kStride], acc7);
                wsum = __dp4a(lo, 0x01010101u, wsum);
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(hi, xp[0 * kStride + 4], acc0);
                acc1 = __dp4a(hi, xp[1 * kStride + 4], acc1);
                acc2 = __dp4a(hi, xp[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp[3 * kStride + 4], acc3);
                acc4 = __dp4a(hi, xp[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp[7 * kStride + 4], acc7);
                wsum = __dp4a(hi, 0x01010101u, wsum);
            };
            if (k_pair == 0) {
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
            } else {
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
            }
        } else {
            const int kt_beg = ks * k64_seg;
            const int kt = kt_beg + p * 2 + k_pair;
            const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                                + size_t(lane64) + size_t(kt) * 256u;
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + half * 256 + k_pair * 16 + k4;
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp) {
                acc0 = __dp4a(ww, xp[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp[1 * kStride], acc1);
                acc2 = __dp4a(ww, xp[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp[3 * kStride], acc3);
                acc4 = __dp4a(ww, xp[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp[7 * kStride], acc7);
                wsum = __dp4a(ww, 0x01010101u, wsum);
            };
            dp_u8_w(wv.x, xp0 + 0);
            dp_u8_w(wv.y, xp0 + 4);
            dp_u8_w(wv.z, xp0 + 8);
            dp_u8_w(wv.w, xp0 + 12);
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int r0 = half * 8;
        const int cr = k_pair * 16 + col;
        sm.sr_a[r0 + 0][cr] = acc0;
        sm.sr_a[r0 + 1][cr] = acc1;
        sm.sr_a[r0 + 2][cr] = acc2;
        sm.sr_a[r0 + 3][cr] = acc3;
        sm.sr_a[r0 + 4][cr] = acc4;
        sm.sr_a[r0 + 5][cr] = acc5;
        sm.sr_a[r0 + 6][cr] = acc6;
        sm.sr_a[r0 + 7][cr] = acc7;
        if (half == 0) sr_w[cr] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const int ep_sub_g = s_ep[0];
        const int ep_ks = s_ep[1];
        const int ep_rows = s_ep[2];
        const int ep_npad = s_ep[3];
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid];
#pragma unroll
        for (int r16 = 0; r16 < 16; ++r16) {
            if (r16 < ep_rows) {
                const uint32_t dot_u = sm.sr_a[r16][tid] + sm.sr_a[r16][16 + tid];
                const size_t seg_idx = size_t(r16 >> 3) * 32u + size_t(ep_ks) * 8u + size_t(r16 & 7);
                const uint32_t xsu_r = seg_su[seg_idx];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(r16) * 4u + size_t(ep_ks)) * size_t(ep_npad) + size_t(ep_sub_g * 16 + tid)] =
                    float(sd) * seg_sc[seg_idx];
            }
        }
    }
}

// Wave X38-3: 128T 4-Cluster Native IMMA GR R16 Down Prequant (U8 Contig64 weights, single-pass 16 rows).
// Grid = dim3((n_act + 15) / 16, 4, 1) (68 CTAs for hc_lr=256, fused_inj=true), 128T, 2048 B DBUF SMEM,
// 0-__shfl, 0-atomic, 0-bank-conflict XOR swizzle, 1 barrier/kt, halves weight traffic vs 2-half grid, strict 0-ULP.
__global__ void __launch_bounds__(128, 4)
imma_gr_down_imma_r16_kernel(const uint4* __restrict__ w,
                             const uint32_t* __restrict__ seg_u32,
                             const float* __restrict__ seg_sc,
                             const uint32_t* __restrict__ seg_su,
                             float* __restrict__ partials,
                             int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int kt_beg = ks * k64_seg;
    const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(lane & 63) + size_t(kt_beg) * 256u;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int sw_r = (b_c8 >> 1) & 3;

    const int bx_r = lane >> 2;
    const int bx_q = lane & 3;
    const bool in_tile = (bx_r < 16);
    const bool act_x = in_tile && (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const int half_x = bx_r_safe >> 3;
    const int ri_x = bx_r_safe & 7;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(
        seg_u32 + (size_t(half_x) * 32u + size_t(ks) * 8u + size_t(ri_x)) * 512u) + size_t(bx_q);
    const int wr_idx = (bx_r << 2) | (bx_q ^ ((bx_r >> 1) & 3));

    __shared__ union {
        uint4 s_x[128];
        uint32_t s_w[64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "gr_down_imma_r16 raw SMEM must stay == 2,048 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(sm.s_x);

    int32_t acc[2] = {0, 0};
    uint32_t wsum = 0u;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64_seg > 0 && act_a) wc = wp[0];
    uint4 xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (k64_seg > 0 && act_x) xc = xp_vec[0];
    if (k64_seg > 0) {
        if (in_tile) sm.s_x[wr_idx] = xc;
        __syncthreads();
    }

    for (int kt = 0; kt < k64_seg; ++kt) {
        const int cur_off = (kt & 1) * 64;
        uint4 wn = {0u, 0u, 0u, 0u};
        if (kt + 1 < k64_seg && act_a) wn = wp[size_t(kt + 1) * 256u];
        xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (kt + 1 < k64_seg && act_x) xc = xp_vec[size_t(kt + 1) * 4u];

        if (act_a) {
            wsum = __dp4a(wc.x, 0x01010101u, wsum);
            wsum = __dp4a(wc.y, 0x01010101u, wsum);
            wsum = __dp4a(wc.z, 0x01010101u, wsum);
            wsum = __dp4a(wc.w, 0x01010101u, wsum);
        }

        int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int rb = cur_off + ((nb * 8 + b_c8) << 2);
                bx = int(sx_u32[((rb | (0 ^ sw_r)) << 2) | b_k4]);
                by = int(sx_u32[((rb | (1 ^ sw_r)) << 2) | b_k4]);
                bz = int(sx_u32[((rb | (2 ^ sw_r)) << 2) | b_k4]);
                bw = int(sx_u32[((rb | (3 ^ sw_r)) << 2) | b_k4]);
            }
            __musa_imma_m16n8k16_mma(&acc[nb], &ax, &bx, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &ay, &by, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &az, &bz, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &aw, &bw, &acc[nb], 0, 0, 0, false, 0, 1);
        }

        if (kt + 1 < k64_seg) {
            const int nxt_off = ((kt & 1) ^ 1) * 64;
            if (in_tile) sm.s_x[nxt_off + wr_idx] = xc;
            __syncthreads();
        }
        wc = wn;
    }

    __syncthreads(); // WAR barrier before reusing sm.s_x for 64-lane weight-sum reduction.
    if (act_a) sm.s_w[lane] = wsum;
    __syncthreads();

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_g * 16 + r16;
    const uint32_t ws_u = sm.s_w[r16 * 4 + 0] + sm.s_w[r16 * 4 + 1]
                        + sm.s_w[r16 * 4 + 2] + sm.s_w[r16 * 4 + 3];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        const int r = nb * 8 + c8;
        if (r < rows && mr < n_out_padded) {
            const size_t sc_idx = size_t(nb) * 32u + size_t(ks) * 8u + size_t(c8);
            const int32_t sd = int32_t(uint32_t(acc[nb]) - ((ws_u + seg_su[sc_idx]) << 7) + 2048u * 16384u);
            partials[(size_t(r) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = float(sd) * seg_sc[sc_idx];
        }
    }
}

// Wave X37-A: 16-row Single-Pass 4-Cluster GR Up-Gate-Mean.
// Grid = 128 CTAs (1.000 full 4-Cluster wave), 256T, 0 shfl, 0 atomic; 2 K-passes of 16 rows x 32 u32
// (2,048 B s_lo) halve weight reads vs the 2-half 256-CTA grid; strict 0-ULP vs
// imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<IS_U4_UP, UPDATE_R>.
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r16_singlepass_kernel(const uint32_t* __restrict__ lo_u32,
                                                  const float* __restrict__ lo_sc_in,
                                                  const uint32_t* __restrict__ lo_su_in,
                                                  const uint4* __restrict__ w_up,
                                                  const float* __restrict__ wu_scales,
                                                  const uint32_t* __restrict__ wu_sums,
                                                  const float* __restrict__ gr_xn,
                                                  float* __restrict__ out_mixed,
                                                  float* __restrict__ r_io,
                                                  const float* __restrict__ prev_ao,
                                                  const float* __restrict__ prev_inj,
                                                  int hc_lr, int rows) {
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[16 * 32]; // 2,048 B
        float s_mix[8 * 64];    // 2,048 B
        uint32_t s_red[512];    // 2,048 B
    } buf;
    __shared__ float s_lo_sc[16];
    __shared__ uint32_t s_lo_su[16];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2240u,
                  "gr_up_gate_mean_r16_singlepass raw SMEM must stay <= 2,240 B");

    if (tid < 16) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }

    auto load_pass = [&](int kp) {
        const int r16 = tid >> 4;   // 0..15
        const int c32 = tid & 15;   // 0..15
        const int base = kp * 32 + c32;
        buf.s_lo[r16 * 32 + c32]      = (r16 < rows) ? lo_u32[size_t(r16) * 64u + size_t(base)]      : 0x80808080u;
        buf.s_lo[r16 * 32 + c32 + 16] = (r16 < rows) ? lo_u32[size_t(r16) * 64u + size_t(base + 16)] : 0x80808080u;
    };
    load_pass(0);

    if constexpr (UPDATE_R) {
#pragma unroll
        for (int rq = 0; rq < 4; ++rq) {
            const int r = rq * 4 + k4;
            if (r < rows) {
                const int rg = r;
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    unsigned int a8 = 0u, a9 = 0u, a10 = 0u, a11 = 0u;
    unsigned int a12 = 0u, a13 = 0u, a14 = 0u, a15 = 0u;
    const int n_pass = (hc_lr > 128) ? 2 : 1;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
            a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
            a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
            a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
            a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
        };
#pragma unroll 1
        for (int kp = 0; kp < n_pass; ++kp) {
            if (kp > 0) {
                __syncthreads();
                load_pass(kp);
                __syncthreads();
            }
            const uint4 wv = wp[size_t(kp) * 256u];
            const uint32_t* xb = buf.s_lo + k4;
            dp_u4_row(wv, xb + 0 * 32,  a0);
            dp_u4_row(wv, xb + 1 * 32,  a1);
            dp_u4_row(wv, xb + 2 * 32,  a2);
            dp_u4_row(wv, xb + 3 * 32,  a3);
            dp_u4_row(wv, xb + 4 * 32,  a4);
            dp_u4_row(wv, xb + 5 * 32,  a5);
            dp_u4_row(wv, xb + 6 * 32,  a6);
            dp_u4_row(wv, xb + 7 * 32,  a7);
            dp_u4_row(wv, xb + 8 * 32,  a8);
            dp_u4_row(wv, xb + 9 * 32,  a9);
            dp_u4_row(wv, xb + 10 * 32, a10);
            dp_u4_row(wv, xb + 11 * 32, a11);
            dp_u4_row(wv, xb + 12 * 32, a12);
            dp_u4_row(wv, xb + 13 * 32, a13);
            dp_u4_row(wv, xb + 14 * 32, a14);
            dp_u4_row(wv, xb + 15 * 32, a15);
        }
    } else {
        const int k64 = hc_lr >> 6;
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
            a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
            a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
        };
#pragma unroll 1
        for (int kp = 0; kp < n_pass; ++kp) {
            if (kp > 0) {
                __syncthreads();
                load_pass(kp);
                __syncthreads();
            }
            const int kt0 = kp * 2;
            {
                const uint4 wv = wp[size_t(kt0) * 256u];
                const uint32_t* xb = buf.s_lo + k4;
                dp_u8_row(wv, xb + 0 * 32,  a0);
                dp_u8_row(wv, xb + 1 * 32,  a1);
                dp_u8_row(wv, xb + 2 * 32,  a2);
                dp_u8_row(wv, xb + 3 * 32,  a3);
                dp_u8_row(wv, xb + 4 * 32,  a4);
                dp_u8_row(wv, xb + 5 * 32,  a5);
                dp_u8_row(wv, xb + 6 * 32,  a6);
                dp_u8_row(wv, xb + 7 * 32,  a7);
                dp_u8_row(wv, xb + 8 * 32,  a8);
                dp_u8_row(wv, xb + 9 * 32,  a9);
                dp_u8_row(wv, xb + 10 * 32, a10);
                dp_u8_row(wv, xb + 11 * 32, a11);
                dp_u8_row(wv, xb + 12 * 32, a12);
                dp_u8_row(wv, xb + 13 * 32, a13);
                dp_u8_row(wv, xb + 14 * 32, a14);
                dp_u8_row(wv, xb + 15 * 32, a15);
            }
            {
                const uint4 wv = wp[size_t(kt0 + 1) * 256u];
                const uint32_t* xb = buf.s_lo + k4 + 16;
                dp_u8_row(wv, xb + 0 * 32,  a0);
                dp_u8_row(wv, xb + 1 * 32,  a1);
                dp_u8_row(wv, xb + 2 * 32,  a2);
                dp_u8_row(wv, xb + 3 * 32,  a3);
                dp_u8_row(wv, xb + 4 * 32,  a4);
                dp_u8_row(wv, xb + 5 * 32,  a5);
                dp_u8_row(wv, xb + 6 * 32,  a6);
                dp_u8_row(wv, xb + 7 * 32,  a7);
                dp_u8_row(wv, xb + 8 * 32,  a8);
                dp_u8_row(wv, xb + 9 * 32,  a9);
                dp_u8_row(wv, xb + 10 * 32, a10);
                dp_u8_row(wv, xb + 11 * 32, a11);
                dp_u8_row(wv, xb + 12 * 32, a12);
                dp_u8_row(wv, xb + 13 * 32, a13);
                dp_u8_row(wv, xb + 14 * 32, a14);
                dp_u8_row(wv, xb + 15 * 32, a15);
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
    imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    imma_reduce4_u32_pair_smem(a8, a9, buf.s_red);
    imma_reduce4_u32_pair_smem(a10, a11, buf.s_red);
    imma_reduce4_u32_pair_smem(a12, a13, buf.s_red);
    imma_reduce4_u32_pair_smem(a14, a15, buf.s_red);

    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const int rg = r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        store_stream(2, a2);
        store_stream(3, a3);
        store_stream(4, a4);
        store_stream(5, a5);
        store_stream(6, a6);
        store_stream(7, a7);
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
    __syncthreads();
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream_hi = [&](int r8, uint32_t dot) {
            const int r = 8 + r8;
            if (r >= rows) return;
            const int rg = r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r8 * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r8 * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream_hi(0, a8);
        store_stream_hi(1, a9);
        store_stream_hi(2, a10);
        store_stream_hi(3, a11);
        store_stream_hi(4, a12);
        store_stream_hi(5, a13);
        store_stream_hi(6, a14);
        store_stream_hi(7, a15);
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
            const int r = 8 + r8;
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r8 * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X38-3: 128T 4-Cluster Native IMMA GR R16 Up-Gate-Mean (U8 Contig64 weights, single-pass 16 rows).
// Grid = 128 CTAs (1.000 full wave), 128T, 2176 B SMEM, 0-__shfl, 0-atomic, 0 s_mix, 3 total barriers (hc_lr=256),
// 1x weight read, 128T full-parallel epilogue with exact fmaf order (strict 0-ULP vs 2half_grid).
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_up_gate_mean_imma_r16_kernel(const uint32_t* __restrict__ lo_u32,
                                     const float* __restrict__ lo_sc_in,
                                     const uint32_t* __restrict__ lo_su_in,
                                     const uint4* __restrict__ w_up,
                                     const float* __restrict__ wu_scales,
                                     const uint32_t* __restrict__ wu_sums,
                                     const float* __restrict__ gr_xn,
                                     float* __restrict__ out_mixed,
                                     float* __restrict__ r_io,
                                     const float* __restrict__ prev_ao,
                                     const float* __restrict__ prev_inj,
                                     int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;

    const int k64 = hc_lr >> 6;
    const int n_pass = hc_lr >> 7;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    const int bx_r = lane >> 3;
    const int bx_q = lane & 7;
    const bool act_x = (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(lo_u32) + size_t(bx_r_safe) * 16u + size_t(bx_q);
    const int wr_idx = (bx_r << 3) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_lo[128];
    __shared__ float s_lo_sc[16];
    __shared__ uint32_t s_lo_su[16];
    static_assert(sizeof(s_lo) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2240u,
                  "gr_up_gate_mean_imma_r16 raw SMEM must stay <= 2,240 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_lo);

    if (lane < 16) {
        s_lo_sc[lane] = (lane < rows) ? lo_sc_in[lane] : 0.0f;
        s_lo_su[lane] = (lane < rows) ? lo_su_in[lane] : 0u;
    }

    int32_t a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    int32_t a20 = 0, a21 = 0, a30 = 0, a31 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));
    const int rb0 = b_c8 << 3;
    const int rb1 = (8 + b_c8) << 3;

#pragma unroll 1
    for (int kp = 0; kp < n_pass; ++kp) {
        if (kp > 0) __syncthreads();
        uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (act_x) xv = xp_vec[size_t(kp) * 8u];
        s_lo[wr_idx] = xv;
        __syncthreads();

#pragma unroll 1
        for (int kt_sub = 0; kt_sub < 2; ++kt_sub) {
            const int kt = kp * 2 + kt_sub;
            const int q0 = kt_sub * 4;
            const uint4* wkt = w_base + size_t(kt) * 256u;
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                uint4 wc = {0u, 0u, 0u, 0u};
                if (act_a) wc = wkt[size_t(c) * w_c_stride];
                int32_t x0 = (c == 0) ? a00 : (c == 1) ? a10 : (c == 2) ? a20 : a30;
                int32_t x1 = (c == 0) ? a01 : (c == 1) ? a11 : (c == 2) ? a21 : a31;
#pragma unroll 1
                for (int q = 0; q < 4; ++q) {
                    int ax = int((q == 0) ? wc.x : (q == 1) ? wc.y : (q == 2) ? wc.z : wc.w);
                    int b0 = int(0x80808080u), b1 = int(0x80808080u);
                    if (act_b) {
                        const int qi = (q0 + q) ^ b_c8;
                        b0 = int(sx_u32[((rb0 | qi) << 2) | b_k4]);
                        b1 = int(sx_u32[((rb1 | qi) << 2) | b_k4]);
                    }
                    __musa_imma_m16n8k16_mma(&x0, &ax, &b0, &x0, 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&x1, &ax, &b1, &x1, 0, 0, 0, false, 0, 1);
                }
                if (c == 0)      { a00 = x0; a01 = x1; }
                else if (c == 1) { a10 = x0; a11 = x1; }
                else if (c == 2) { a20 = x0; a21 = x1; }
                else             { a30 = x0; a31 = x1; }
            }
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
#pragma unroll 1
        for (int nb = 0; nb < 2; ++nb) {
            const int rg = nb * 8 + c8;
            if (rg < rows) {
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
#pragma unroll 1
                for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                    const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                    const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
#pragma unroll 1
    for (int nb = 0; nb < 2; ++nb) {
        const int rg = nb * 8 + c8;
        if (rg < rows) {
            const float lo_sc = s_lo_sc[rg];
            const uint32_t lo_su = s_lo_su[rg];
            auto eval_sig = [&](int c, int32_t a) -> float {
                const int mr = c * 2048 + d;
                const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
                const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
                return herd::musa_math::sigmoidf_fast(gate);
#else
                return 1.0f / (1.0f + __expf(-gate));
#endif
            };
            const float m0 = fmaf(gr_xn[(size_t(rg) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, nb == 0 ? a00 : a01), 0.0f);
            const float mh01 = fmaf(gr_xn[(size_t(rg) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, nb == 0 ? a10 : a11), m0);
            const float m2 = fmaf(gr_xn[(size_t(rg) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, nb == 0 ? a20 : a21), 0.0f);
            const float mh23 = fmaf(gr_xn[(size_t(rg) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, nb == 0 ? a30 : a31), m2);
            out_mixed[size_t(rg) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
        }
    }
}

bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                          float* r_io, const float* block_out, const float* prev_inj,
                                                          const float* w_norm, float* gr_xn, float* gr_lo,
                                                          float* out_inj, float* out_mixed,
                                                          int hc_lr, int n_embd, int hc, int rows, float eps,
                                                          bool write_prev, bool fused_inj,
                                                          const ImmaGrFusedMoeCombine* moe_combine,
                                                          void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 9 || rows > 16) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    constexpr bool gr_inplace_r = true;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t seg_u32_b = imma_align16(2u * 4u * 8u * 512u * sizeof(uint32_t)); // 128 KiB (2 halves)
    const size_t seg_meta_b = imma_align16(2u * 4u * 8u * (sizeof(float) + sizeof(uint32_t))); // 512 B
    const size_t lo_buf_b = 4096u + 64u + 64u; // 16 rows x 64 u32 + 16 floats + 16 u32 = 4,224 B
    const size_t tail_b = (seg_u32_b + seg_meta_b > lo_buf_b) ? (seg_u32_b + seg_meta_b) : lo_buf_b;
    if (part_b + comb_b + tail_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 64u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    const bool inplace_r_in_prep = gr_inplace_r && (do_moe || write_prev);

    // Wave X30-B: optional uncaptured 4-stage profiling + 0-shfl prep selection.
    static const bool prof_gr = herd::env_flag_01("HERD_MUSA_PROFILE_GR", false);
    static int prof_r16_cnt = 0;
    cudaEvent_t pev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool do_pgr = prof_gr &&
                        (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                        (cap_st == cudaStreamCaptureStatusNone) &&
                        (prof_r16_cnt++ < 44);
    if (do_pgr) {
        for (int pi = 0; pi < 5; ++pi) cudaEventCreate(&pev[pi]);
        cudaEventRecord(pev[0], s);
    }
    const bool prep_0shfl = musa_gr_prep_r16_0shfl_enabled();

    // Launch 1: 64-CTA Single-Launch Prep for all rows in [9..16] (Wave X30-B 0-shfl toggle)
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        if (inplace_r_in_prep) {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<true, false, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<true, false, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            }
            update_r = false;
        } else {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<true, false, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, comb_buf,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<true, false, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, comb_buf,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            }
            upd_ao = comb_buf;
            upd_inj = moe_combine->inject;
            update_r = true;
        }
    } else if (write_prev) {
        if (inplace_r_in_prep) {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<false, true, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<false, true, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            }
            update_r = false;
        } else {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<false, true, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<false, true, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        }
    } else {
        if (prep_0shfl) {
            imma_gr_prep_norm_quant_r16_kernel<false, false, false, true><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
        } else {
            imma_gr_prep_norm_quant_r16_kernel<false, false, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
        }
    }
    if (do_pgr) cudaEventRecord(pev[1], s);

    // Launch 2: Single-Launch 2-Half Down Prequant (Wave X23-A 4-Cluster grid default, X22-C loop fallback;
    // Wave X25-A splits 4 fused out_inj columns into an 8-CTA 16-way kernel to eliminate the 8-CTA tail wave!)
    const bool gr_r16_2half_grid = musa_gr_r16_2half_grid_enabled();
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
    if (gr_r16_2half_grid) {
        const dim3 dgrid_2half_notail(2u * unsigned(hc_lr / 16), 4u, 1u);
        if (musa_gr_r16_split_inj4_enabled() && fused_inj) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, false><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
                imma_gr_down_inj4_r8_2half_kernel<true><<<dim3(2u, 4u, 1u), 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, hc_lr, rows);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, false><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
                imma_gr_down_inj4_r8_2half_kernel<false><<<dim3(2u, 4u, 1u), 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, hc_lr, rows);
            }
        } else if (musa_gr_r16_piggyback_inj_enabled() && fused_inj) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, true><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    wd_u4, fast_seg_u32, w_down.n_in);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, true><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    wd_u4, fast_seg_u32, w_down.n_in);
            }
        } else if (musa_gr_r16_down_16row_enabled()) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r16_singlepass_kernel<true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_r16_singlepass_kernel<false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else if (!w_down.is_u4 && ((reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u) == 0u) &&
                   musa_gr_r16_imma_down_enabled()) {
            imma_gr_down_imma_r16_kernel<<<dgrid, 128, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        } else {
            const dim3 dgrid_2half_grid(2u * unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, false><<<dgrid_2half_grid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, false><<<dgrid_2half_grid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
            }
        }
    } else {
        if (w_down.is_u4) {
            imma_gr_down_prequant_r8_2half_kernel<true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        } else {
            imma_gr_down_prequant_r8_2half_kernel<false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        }
    }
    if (do_pgr) cudaEventRecord(pev[2], s);

    // Launch 3: 16-CTA Finish + Lo-Quant (reuses sb + part_b + comb_b with 4,096 B lo_u32 stride)
    auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 4096u);
    auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 4096u + 64u);
    imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
        lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
    if (do_pgr) cudaEventRecord(pev[3], s);

    // Launch 4: Single-Launch 2-Half Up-Gate-Mean (Wave X23-A 256-CTA 4-Cluster grid default, X22-C loop fallback)
    if (gr_r16_2half_grid && musa_gr_r16_up_16row_enabled()) {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<true, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<true, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<false, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<false, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    } else if (gr_r16_2half_grid && !w_up.is_u4 && ((reinterpret_cast<uintptr_t>(lo_u32) & 15u) == 0u) &&
               musa_gr_r16_imma_up_enabled()) {
        if (update_r) {
            imma_gr_up_gate_mean_imma_r16_kernel<true><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
        } else {
            imma_gr_up_gate_mean_imma_r16_kernel<false><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
        }
    } else if (gr_r16_2half_grid) {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<true, true><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<true, false><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<false, true><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<false, false><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    } else {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<false, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<false, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    }
    if (do_pgr) {
        cudaEventRecord(pev[4], s);
        cudaEventSynchronize(pev[4]);
        float t_prep = 0.0f, t_down = 0.0f, t_fin = 0.0f, t_up = 0.0f, t_tot = 0.0f;
        cudaEventElapsedTime(&t_prep, pev[0], pev[1]);
        cudaEventElapsedTime(&t_down, pev[1], pev[2]);
        cudaEventElapsedTime(&t_fin, pev[2], pev[3]);
        cudaEventElapsedTime(&t_up, pev[3], pev[4]);
        cudaEventElapsedTime(&t_tot, pev[0], pev[4]);
        std::fprintf(stderr,
                     "[herd-prof-gr-r16] rows=%d do_moe=%d write_prev=%d split_inj4=%d prep0shfl=%d: "
                     "tot=%.3fms (prep=%.3fms down=%.3fms finish=%.3fms up=%.3fms)\n",
                     rows, do_moe ? 1 : 0, write_prev ? 1 : 0,
                     (musa_gr_r16_split_inj4_enabled() && fused_inj) ? 1 : 0,
                     prep_0shfl ? 1 : 0, t_tot, t_prep, t_down, t_fin, t_up);
        for (int pi = 0; pi < 5; ++pi) cudaEventDestroy(pev[pi]);
    }
    return true;
}

// ============================================================================
// Wave X39-1b: 128T 4-Cluster Native IMMA GR for rows in [2..8] (U8 Contig64)
//   - musa_gr_r8_imma_enabled():             musa_gr_r8_imma (default ON)
//   - musa_gr_r8_imma_fuse_finish_mode():    musa_gr_r8_imma_fuse_finish (0|1|2|3, default 0; explicit 1/2/3 opt-in rows<=2/4/8)
//   - musa_gr_r8_imma_down_enabled():        musa_gr_r8_imma_down (default OFF)
//   - Standalone host entry imma_gr_r8_imma_norm_down_and_up_gate_mean() leaves
//     imma_gr_fused_norm_down_and_up_gate_mean() 100% untouched.
// ============================================================================
static inline bool musa_gr_r8_imma_enabled() noexcept {
    return true;
}

static inline int musa_gr_r8_imma_fuse_finish_mode() noexcept {
    return 0;
}

static inline bool musa_gr_r8_imma_down_enabled() noexcept {
    return false;
}

// Wave X39-1b: 128T 4-Cluster 4-kt-per-pass Native IMMA GR R8 Down Prequant (U8 Contig64, opt-in).
// Grid = dim3((n_act + 15) / 16, 4, 1), 128T, 2048 B union SMEM (s_x[128] / s_w[64]),
// 0-bank-conflict XOR swizzle, 0-__shfl, 0-atomic, strict 0-ULP vs imma_gr_down_prequant_rN_kernel.
__global__ void __launch_bounds__(128, 4)
imma_gr_down_imma_r8_kernel(const uint4* __restrict__ w,
                            const uint32_t* __restrict__ seg_u32,
                            const float* __restrict__ seg_sc,
                            const uint32_t* __restrict__ seg_su,
                            float* __restrict__ partials,
                            int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int k_u4_seg = k64_seg << 2;
    const int kt_beg = ks * k64_seg;
    const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(lane & 63) + size_t(kt_beg) * 256u;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    const int bx_r = lane >> 4;
    const int bx_q = lane & 15;
    const bool act_x = (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_row = reinterpret_cast<const uint4*>(
        seg_u32 + (size_t(ks) * 8u + size_t(bx_r_safe)) * 512u);
    const int wr_idx = (bx_r << 4) | (bx_q ^ (bx_r & 7));

    __shared__ union {
        uint4 s_x[128];
        uint32_t s_w[64];
    } sm;
    static_assert(sizeof(sm) <= 2048u, "gr_down_imma_r8 raw SMEM must stay <= 2,048 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(sm.s_x);

    int32_t acc = 0;
    uint32_t wsum = 0u;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64_seg > 0 && act_a) wc = wp[0];

#pragma unroll 1
    for (int kt0 = 0; kt0 < k64_seg; kt0 += 4) {
        if (kt0 > 0) __syncthreads(); // WAR barrier before refilling sm.s_x for the next 4-kt pass.
        const int q_abs = (kt0 << 2) + bx_q;
        uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (act_x && q_abs < k_u4_seg) xv = xp_row[size_t(q_abs)];
        sm.s_x[wr_idx] = xv;
        __syncthreads(); // RAW barrier before IMMA B-operand reads.

        const int kt_rem = k64_seg - kt0;
        const int kt_cnt = (kt_rem < 4) ? kt_rem : 4;
#pragma unroll 1
        for (int ks_i = 0; ks_i < kt_cnt; ++ks_i) {
            const int kt = kt0 + ks_i;
            uint4 wn = {0u, 0u, 0u, 0u};
            if (kt + 1 < k64_seg && act_a) wn = wp[size_t(kt + 1) * 256u];

            if (act_a) {
                wsum = __dp4a(wc.x, 0x01010101u, wsum);
                wsum = __dp4a(wc.y, 0x01010101u, wsum);
                wsum = __dp4a(wc.z, 0x01010101u, wsum);
                wsum = __dp4a(wc.w, 0x01010101u, wsum);
            }

            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int q0 = ks_i << 2;
                bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
                by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
                bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
                bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
            }
            __musa_imma_m16n8k16_mma(&acc, &ax, &bx, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &ay, &by, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &az, &bz, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &aw, &bw, &acc, 0, 0, 0, false, 0, 1);
            wc = wn;
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.s_x as sm.s_w for 64-lane weight-sum reduction.
    if (act_a) sm.s_w[lane] = wsum;
    __syncthreads();

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_g * 16 + r16;
    const uint32_t ws_u = sm.s_w[r16 * 4 + 0] + sm.s_w[r16 * 4 + 1]
                        + sm.s_w[r16 * 4 + 2] + sm.s_w[r16 * 4 + 3];
    if (c8 < rows && mr < n_out_padded) {
        const size_t sc_idx = size_t(ks) * 8u + size_t(c8);
        const int32_t sd = int32_t(uint32_t(acc) - ((ws_u + seg_su[sc_idx]) << 7) + 2048u * 16384u);
        partials[(size_t(c8) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = float(sd) * seg_sc[sc_idx];
    }
}

// Wave X39-1b: 128T 4-Cluster Native IMMA GR R8 Up-Gate-Mean (U8 Contig64, 1-pass s_lo, 1 barrier total).
// Grid = 128 CTAs (1.000 full 4-Cluster wave), 128T, 2,112 B SMEM (<= 2,176 B), 0 s_mix, 0-__shfl,
// 0-atomic, 0-bank-conflict XOR swizzle, 4 int32_t accumulators, 128T parallel exact fmaf epilogue, 0-ULP.
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_up_gate_mean_imma_r8_kernel(const uint32_t* __restrict__ lo_u32,
                                    const float* __restrict__ lo_sc_in,
                                    const uint32_t* __restrict__ lo_su_in,
                                    const uint4* __restrict__ w_up,
                                    const float* __restrict__ wu_scales,
                                    const uint32_t* __restrict__ wu_sums,
                                    const float* __restrict__ gr_xn,
                                    float* __restrict__ out_mixed,
                                    float* __restrict__ r_io,
                                    const float* __restrict__ prev_ao,
                                    const float* __restrict__ prev_inj,
                                    int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int k64 = hc_lr >> 6;
    const int q_lim = hc_lr >> 4;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    const int bx_r = lane >> 4;
    const int bx_q = lane & 15;
    const bool act_x = (bx_r < rows) && (bx_q < q_lim);
    const int bx_r_safe = act_x ? bx_r : 0;
    const int bx_q_safe = act_x ? bx_q : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(lo_u32) + size_t(bx_r_safe) * 16u + size_t(bx_q_safe);
    const int wr_idx = (bx_r << 4) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_lo[128];
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(s_lo) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2176u,
                  "gr_up_gate_mean_imma_r8 raw SMEM must stay <= 2,176 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_lo);

    uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (act_x) xv = xp_vec[0];
    s_lo[wr_idx] = xv;
    if (lane < 8) {
        s_lo_sc[lane] = (lane < rows) ? lo_sc_in[lane] : 0.0f;
        s_lo_su[lane] = (lane < rows) ? lo_su_in[lane] : 0u;
    }
    __syncthreads();

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));

#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const int q0 = kt << 2;
        int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
        if (act_b) {
            bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
            by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
            bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
            bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
        }
        const uint4* wkt = w_base + size_t(kt) * 256u;
        uint4 wc = {0u, 0u, 0u, 0u};
        if (act_a) wc = wkt[0];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            uint4 wn = {0u, 0u, 0u, 0u};
            if (c + 1 < 4 && act_a) wn = wkt[size_t(c + 1) * w_c_stride];
            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int32_t acc_c = (c == 0) ? a0 : (c == 1) ? a1 : (c == 2) ? a2 : a3;
            __musa_imma_m16n8k16_mma(&acc_c, &ax, &bx, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &ay, &by, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &az, &bz, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &aw, &bw, &acc_c, 0, 0, 0, false, 0, 1);
            if (c == 0)      a0 = acc_c;
            else if (c == 1) a1 = acc_c;
            else if (c == 2) a2 = acc_c;
            else             a3 = acc_c;
            wc = wn;
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
        if (c8 < rows) {
            const float ao = prev_ao[size_t(c8) * 2048u + size_t(d)];
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f)));
#endif
                const size_t r_off = (size_t(c8) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
    if (c8 < rows) {
        const float lo_sc = s_lo_sc[c8];
        const uint32_t lo_su = s_lo_su[c8];
        auto eval_sig = [&](int c, int32_t a) -> float {
            const int mr = c * 2048 + d;
            const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
            return herd::musa_math::sigmoidf_fast(gate);
#else
            return 1.0f / (1.0f + __expf(-gate));
#endif
        };
        const float m0 = fmaf(gr_xn[(size_t(c8) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, a0), 0.0f);
        const float mh01 = fmaf(gr_xn[(size_t(c8) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, a1), m0);
        const float m2 = fmaf(gr_xn[(size_t(c8) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, a2), 0.0f);
        const float mh23 = fmaf(gr_xn[(size_t(c8) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, a3), m2);
        out_mixed[size_t(c8) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
    }
}

// Wave X39-1b: 128T 4-Cluster Fused Finish + Lo-Quant + Native IMMA GR R8 Up-Gate-Mean.
// Phase 1 writes packed uint32_t directly into XOR-swizzled s_lo[128] (0 extra copy, 0 extra barrier).
// Grid = 128 CTAs, 128T, 2,656 B SMEM (<= 2,700 B), 0-__shfl, 0-atomic, strict 0-ULP vs finish_lo + up.
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_finish_up_imma_r8_kernel(const float* __restrict__ partials,
                                 const float* __restrict__ wd_scales,
                                 float down_out_scale, int down_n_pad,
                                 float* __restrict__ gr_lo,
                                 float* __restrict__ out_inj, bool fused_inj,
                                 const uint4* __restrict__ w_up,
                                 const float* __restrict__ wu_scales,
                                 const uint32_t* __restrict__ wu_sums,
                                 const float* __restrict__ gr_xn,
                                 float* __restrict__ out_mixed,
                                 float up_out_scale, int hc_lr, int rows,
                                 float* __restrict__ r_io = nullptr,
                                 const float* __restrict__ prev_ao = nullptr,
                                 const float* __restrict__ prev_inj = nullptr) {
    if (rows <= 0) return;
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int k64 = hc_lr >> 6;
    const int n4 = hc_lr >> 2;

    __shared__ uint4 s_lo[128];
    __shared__ float s_qf[64];
    __shared__ uint32_t s_qu[64];
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(s_lo) + sizeof(s_qf) + sizeof(s_qu) + sizeof(s_q8) +
                  sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_finish_up_imma_r8 raw SMEM must stay <= 2,700 B");
    uint32_t* const sx_u32 = reinterpret_cast<uint32_t*>(s_lo);

    // Initialize full s_lo/meta before Sync A so inactive rows (r >= rows) and hc_lr=128 upper half are clean.
    s_lo[lane] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    if (lane < 8) {
        s_lo_sc[lane] = 0.0f;
        s_lo_su[lane] = 0u;
    }

    const size_t pad_s = size_t(down_n_pad);
    float4 wds4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < n4) {
        const float4 raw_wds = reinterpret_cast<const float4*>(wd_scales)[lane];
        wds4 = make_float4(raw_wds.x * down_out_scale, raw_wds.y * down_out_scale,
                           raw_wds.z * down_out_scale, raw_wds.w * down_out_scale);
    }
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && lane < 4)
                              ? (wd_scales[hc_lr + lane] * down_out_scale)
                              : 0.0f;

    auto silu_eval = [](float v) -> float {
#if defined(__MUSA_ARCH__)
        return v * herd::musa_math::sigmoidf_fast(v);
#else
        return v / (1.0f + __expf(-v));
#endif
    };

    // Phase 1: 64T float4 0-shfl fused finish_lo_quant writing directly into XOR-swizzled s_lo.
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * pad_s;
        if (b16 == 0 && fused_inj && out_inj && lane < 4) {
            const size_t mr = size_t(hc_lr + lane);
            const float sum4_inj = ((pbase[0u * pad_s + mr] + pbase[1u * pad_s + mr])
                                  + pbase[2u * pad_s + mr]) + pbase[3u * pad_s + mr];
            out_inj[size_t(r) * 4u + size_t(lane)] = sum4_inj * wds_inj;
        }
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane < n4) {
            const float4 p0 = reinterpret_cast<const float4*>(pbase + 0u * pad_s)[lane];
            const float4 p1 = reinterpret_cast<const float4*>(pbase + 1u * pad_s)[lane];
            const float4 p2 = reinterpret_cast<const float4*>(pbase + 2u * pad_s)[lane];
            const float4 p3 = reinterpret_cast<const float4*>(pbase + 3u * pad_s)[lane];
            const float vx = ((((p0.x + p1.x) + p2.x) + p3.x) * wds4.x) * 0.25f;
            const float vy = ((((p0.y + p1.y) + p2.y) + p3.y) * wds4.y) * 0.25f;
            const float vz = ((((p0.z + p1.z) + p2.z) + p3.z) * wds4.z) * 0.25f;
            const float vw = ((((p0.w + p1.w) + p2.w) + p3.w) * wds4.w) * 0.25f;
            y4 = make_float4(silu_eval(vx), silu_eval(vy), silu_eval(vz), silu_eval(vw));
            if (b16 == 0 && gr_lo) {
                reinterpret_cast<float4*>(gr_lo + size_t(r) * size_t(hc_lr))[lane] = y4;
            }
            s_qf[lane] = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
        }
        __syncthreads(); // Sync A: s_lo zero-init done (r==0), s_qf ready, previous s_qu ready.
        if (lane < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = lane * 8 + k;
                if (idx < n4) m = fmaxf(m, s_qf[idx]);
            }
            s_q8[lane] = m;
        }
        if (r > 0 && lane == 0) {
            uint32_t prev_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) prev_su += s_qu[k];
            s_lo_su[r - 1] = prev_su;
        }
        __syncthreads(); // Sync B: s_q8 ready, s_qf retired, previous s_qu retired.
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (lane < n4) {
            uint32_t lsum = 0u;
            uint32_t packed = 0x80808080u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                packed = pack4_u8_from_f4(y4, lo_inv, lsum);
            } else {
                lsum = 4u * 128u;
            }
            const int sw_idx = ((((r << 4) | ((lane >> 2) ^ (r & 7))) << 2) | (lane & 3));
            sx_u32[sw_idx] = packed;
            s_qu[lane] = lsum;
        }
        if (lane == 0) {
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        }
    }
    __syncthreads(); // Final row s_lo + s_qu ready.
    if (lane == 0) {
        uint32_t last_su = 0u;
#pragma unroll 1
        for (int k = 0; k < n4; ++k) last_su += s_qu[k];
        s_lo_su[rows - 1] = last_su;
    }
    __syncthreads(); // Ensure s_lo_su[rows - 1] visible to all lanes.

    // Phase 2: 128T Native IMMA w_up + exact fmaf gate_mean epilogue.
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));

#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const int q0 = kt << 2;
        int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
        if (act_b) {
            bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
            by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
            bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
            bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
        }
        const uint4* wkt = w_base + size_t(kt) * 256u;
        uint4 wc = {0u, 0u, 0u, 0u};
        if (act_a) wc = wkt[0];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            uint4 wn = {0u, 0u, 0u, 0u};
            if (c + 1 < 4 && act_a) wn = wkt[size_t(c + 1) * w_c_stride];
            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int32_t acc_c = (c == 0) ? a0 : (c == 1) ? a1 : (c == 2) ? a2 : a3;
            __musa_imma_m16n8k16_mma(&acc_c, &ax, &bx, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &ay, &by, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &az, &bz, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &aw, &bw, &acc_c, 0, 0, 0, false, 0, 1);
            if (c == 0)      a0 = acc_c;
            else if (c == 1) a1 = acc_c;
            else if (c == 2) a2 = acc_c;
            else             a3 = acc_c;
            wc = wn;
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
        if (c8 < rows) {
            const float ao = prev_ao[size_t(c8) * 2048u + size_t(d)];
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f)));
#endif
                const size_t r_off = (size_t(c8) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
    if (c8 < rows) {
        const float lo_sc = s_lo_sc[c8];
        const uint32_t lo_su = s_lo_su[c8];
        auto eval_sig = [&](int c, int32_t a) -> float {
            const int mr = c * 2048 + d;
            const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
            return herd::musa_math::sigmoidf_fast(gate);
#else
            return 1.0f / (1.0f + __expf(-gate));
#endif
        };
        const float m0 = fmaf(gr_xn[(size_t(c8) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, a0), 0.0f);
        const float mh01 = fmaf(gr_xn[(size_t(c8) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, a1), m0);
        const float m2 = fmaf(gr_xn[(size_t(c8) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, a2), 0.0f);
        const float mh23 = fmaf(gr_xn[(size_t(c8) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, a3), m2);
        out_mixed[size_t(c8) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
    }
}

bool imma_gr_r8_imma_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                               float* r_io, const float* block_out, const float* prev_inj,
                                               const float* w_norm, float* gr_xn, float* gr_lo,
                                               float* out_inj, float* out_mixed,
                                               int hc_lr, int n_embd, int hc, int rows, float eps,
                                               bool write_prev, bool fused_inj,
                                               const ImmaGrFusedMoeCombine* moe_combine,
                                               void* work_scratch, size_t work_bytes, void* stream) {
    if (!musa_gr_r8_imma_enabled()) return false;
    if (w_down.is_u4 || w_up.is_u4) return false;
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 2 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn) | reinterpret_cast<uintptr_t>(work_scratch)) & 15u) != 0u)
        return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    constexpr bool gr_inplace_r = true;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t));
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    if (part_b + comb_b + seg_u32_b + seg_meta_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 32u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    const bool inplace_r_in_prep = gr_inplace_r && (do_moe || write_prev);

    // Launch 1: 4*rows-CTA Prep + Norm + Segmented Quant (U8 weights -> no smooth scale).
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        if (inplace_r_in_prep) {
            imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            update_r = false;
        } else {
            imma_gr_prep_norm_quant_kernel<true, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            upd_ao = comb_buf;
            upd_inj = moe_combine->inject;
            update_r = true;
        }
    } else if (write_prev) {
        if (inplace_r_in_prep) {
            imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                prev_inj, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            update_r = false;
        } else {
            imma_gr_prep_norm_quant_kernel<false, true, false><<<prep_grid, 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                prev_inj, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        }
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: Down Prequant (opt-in 128T 4-kt IMMA down vs proven 256T down_prequant_rN<2/4/8>).
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
    if (musa_gr_r8_imma_down_enabled() && ((reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u) == 0u)) {
        imma_gr_down_imma_r8_kernel<<<dgrid, 128, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows <= 2) {
        imma_gr_down_prequant_rN_kernel<2, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows == 3) {
        imma_gr_down_prequant_rN_kernel<3, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows <= 4) {
        imma_gr_down_prequant_rN_kernel<4, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else {
        imma_gr_down_prequant_rN_kernel<8, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    }

    // Launch 3 (fused) or Launch 3+4 (split): Finish + Lo-Quant + 128T Native IMMA Up-Gate-Mean.
    const int fuse_mode = musa_gr_r8_imma_fuse_finish_mode();
    const bool fuse_fin = ((fuse_mode == 1 && rows <= 2) ||
                           (fuse_mode == 2 && rows <= 4) ||
                           (fuse_mode == 3 && rows <= 8)) &&
                          (!gr_lo || ((reinterpret_cast<uintptr_t>(gr_lo) & 15u) == 0u)) &&
                          ((reinterpret_cast<uintptr_t>(wd_sc) & 15u) == 0u);
    if (fuse_fin) {
        if (update_r) {
            imma_gr_finish_up_imma_r8_kernel<true><<<128u, 128, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                r_io, upd_ao, upd_inj);
        } else {
            imma_gr_finish_up_imma_r8_kernel<false><<<128u, 128, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                nullptr, nullptr, nullptr);
        }
    } else {
        auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
        auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 2048u);
        auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 2048u + 32u);
        imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
        if (update_r) {
            imma_gr_up_gate_mean_imma_r8_kernel<true><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                r_io, upd_ao, upd_inj, hc_lr, rows);
        } else {
            imma_gr_up_gate_mean_imma_r8_kernel<false><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                r_io, nullptr, nullptr, hc_lr, rows);
        }
    }
    return true;
}
#else
bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                                          float*, const float*, const float*, const float*,
                                                          float*, float*, float*, float*, int, int, int, int,
                                                          float, bool, bool, const ImmaGrFusedMoeCombine*,
                                                          void*, size_t, void*) {
    return false;
}
bool imma_gr_r8_imma_norm_down_and_up_gate_mean(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                                float*, const float*, const float*, const float*,
                                                float*, float*, float*, float*, int, int, int, int,
                                                float, bool, bool, const ImmaGrFusedMoeCombine*,
                                                void*, size_t, void*) {
    return false;
}
#endif // defined(__MUSA_BUILD__)

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream) {
    if (!mats || !ys || !x || !stream) return false;
    if (rows < 1 || rows > 8) return false;
    if (count < 2 || count > 5) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    int nb[5]{};
    int total_nb = 0;
    bool any_u3 = false;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
        if (m.is_u3) any_u3 = true;
    }
    if (total_nb <= 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    if (any_u3) {
        // Wave I: Dedicated 0-LMEM U3_g256 + U8 2-matrix kernel (GDN wqkv_gate U3 + ssm_beta_alpha U8).
        // Any other U3 combination (or rows > 2) fails closed cleanly to prequant loop.
        if (rows <= 2 && count == 2 && mats[0].is_u3 && !mats[1].is_u3 && !mats[1].is_u4) {
            if (rows == 1) {
                imma_mixed2_u3u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            } else {
                imma_mixed2_u3u8_r2_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x, rows,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            }
            return true;
        }
        return false;
    }
    // Wave L5 (P0-3): Stable host-side U8-first partition for non-U3 mixed projections.
    // Places 32-step U8 small matrices (GDN ba, QSA wk/wv) at blk 0.. so the final partial wave
    // on 32 MPs executes 2x shorter 16-step U4 blocks (wqkv_gate/wq) instead of a lone slow U8 CTA!
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    }
    if (rows == 1) {
        if (count == 2) {
            imma_mixed2_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
            x,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    }
    auto launch_rN = [&](auto r_tag, const float* xp, float* const* yp) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid_rN(unsigned(total_nb), (R == 4) ? unsigned((rows + 3) >> 2) : 1u);
        if constexpr (R == 1) {
            if (count == 2) {
                imma_mixed2_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    xp,
                    om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
                return true;
            }
            if (count == 3) {
                imma_mixed3_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    xp,
                    om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
                return true;
            }
            if (count == 4) {
                imma_mixed4_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    xp,
                    om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                    om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                return true;
            }
            imma_mixed5_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                xp,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
                om[4].base, om[4].scales_off, om[4].wsums_off, yp[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
            return true;
        } else if (count == 2) {
            imma_mixed2_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        } else if (count == 3) {
            imma_mixed3_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        } else if (count == 4) {
            imma_mixed4_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        } else {
            imma_mixed5_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                xp, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, yp[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, yp[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, yp[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, yp[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
                om[4].base, om[4].scales_off, om[4].wsums_off, yp[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
            return true;
        }
    };
    if (rows == 3) {
        // 2+1 decomposition: rows 0..1 via the R2 kernel (only 2 accumulators are
        // emitted there), row 2 via the R1 kernel on offset pointers (input row 2,
        // output row 2 at +2*n_out). Weight tiles are re-read by the tail leg
        // (SLC-hot on the same stream); per-row quantize/dot order matches the
        // r2/r1 paths exactly.
        launch_rN(std::integral_constant<int, 2>{}, x, oy);
        float* toy[5]{};
        for (int i = 0; i < count; ++i) toy[i] = oy[i] + size_t(2) * size_t(om[i].n_out);
        return launch_rN(std::integral_constant<int, 1>{}, x + size_t(2) * 2048, toy);
    }
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{}, x, oy);
    return launch_rN(std::integral_constant<int, 4>{}, x, oy);
}

bool imma_mixed_u4u8_decode_r1(const ImmaGrMatDesc* mats, float* const* ys, int count,
                               const float* x, void* stream) {
    return imma_mixed_u4u8_decode(mats, ys, count, x, 1, stream);
}

bool imma_mixed_u4u8_decode_prequant(const ImmaGrMatDesc* mats, float* const* ys, int count,
                                     const ImmaCompactX& cx, void* stream) {
    if (!mats || !ys || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !stream) return false;
    if (cx.n_in != 2048 || cx.rows < 1 || cx.rows > 16) return false;
    if (count < 2 || count > 5) return false;
    int nb[5]{};
    int total_nb = 0;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1 || m.is_u3) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
    }
    if (total_nb <= 0) return false;
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
