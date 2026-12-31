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
