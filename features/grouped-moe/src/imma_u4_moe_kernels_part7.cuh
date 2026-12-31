#if defined(__MUSA_BUILD__)
static inline bool imma_try_launch_moe_dedup_subr4_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    if (!imma_musa_moe_r16_subr4_enabled()) return false;
    if (imma_musa_moe_subr2_layout() != 3u) return false;
    if (!imma_musa_moe_down_prequant_enabled()) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 9 || n > 16 || rr != n * 8) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    const int tot_h = rr + (append_sh ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
    if (tot_h <= 0 || (u32_b + sc_b + su_b) > (size_t(128) << 10)) return false;

    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }

    const bool use_sh_imma1x =
        imma_musa_moe_r16_sh_imma1x_enabled() &&
        run_sh_gu && append_sh &&
        (info.n_embd & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u;
    const bool use_dn1p = imma_musa_moe_r16_subr4_dn1p_enabled();

    const int sh_slots = (n + 3) >> 2;
    const bool fused_sh_gu = run_sh_gu && !use_sh_imma1x;
    const bool fused_sh_dn = append_sh && !use_sh_imma1x;
    const int y_gu = fused_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn = fused_sh_dn ? (rr + sh_slots) : rr;
    const bool gu_prefetch_w = imma_musa_moe_gu_r16_prefetch_enabled();

    if (use_sh_imma1x) {
        // Wave X41-C1: 1x-weight-read native IMMA Shared GU (32 CTAs x 128T) eliminates 4x Shared weight reread.
        imma_u4_shared_gate_up_swiglu_kernel<false, 2>
            <<<unsigned(info.n_ff >> 4), 128, 0, st>>>(
                reinterpret_cast<const uint4*>(sh_g),
                reinterpret_cast<const float*>(sh_g + sh_g_sc),
                reinterpret_cast<const uint32_t*>(sh_g + sh_g_su),
                reinterpret_cast<const uint4*>(sh_u),
                reinterpret_cast<const float*>(sh_u + sh_u_sc),
                reinterpret_cast<const uint32_t*>(sh_u + sh_u_su),
                cx.x_u32, cx.x_scales, cx.x_sums,
                sh_h, info.n_embd, info.n_ff, n,
                sh_cl, sh_gs, sh_us);
    }

    if (gu_prefetch_w) {
        if (fused_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<true, true>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<false, true>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    } else {
        if (fused_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<true, false>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<false, false>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    }

    auto* h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
    imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
        h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
        h_u32_preq, h_sc_preq, h_su_preq);

    if (use_sh_imma1x) {
        // Wave X41-C1: 1x-weight-read 4-Cluster native IMMA Shared DOWN (128 CTAs = 1.000 full wave!).
        const auto* sh_dn_base = static_cast<const uint8_t*>(shared_append->w_down->base);
        const auto* sh_dn_w = reinterpret_cast<const uint4*>(sh_dn_base);
        const auto* sh_dn_sc = reinterpret_cast<const float*>(sh_dn_base + shared_append->w_down->scales_off);
        const auto* sh_dn_su = reinterpret_cast<const uint32_t*>(sh_dn_base + shared_append->w_down->wsums_off);
        if (n == 16) {
            imma_u4_c64_souter_decode_n8_kernel<2, true>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    h_u32_preq + size_t(rr) * 128u, h_sc_preq + rr, h_su_preq + rr,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        } else {
            imma_u4_c64_souter_decode_n8_kernel<2, false>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    h_u32_preq + size_t(rr) * 128u, h_sc_preq + rr, h_su_preq + rr,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        }
    }

    if (use_dn1p) {
        if (fused_sh_dn) {
            imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel<true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_out, shared_append->down_scale,
                    h_u32_preq, h_sc_preq, h_su_preq);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel<false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, 1.0f,
                    h_u32_preq, h_sc_preq, h_su_preq);
        }
    } else if (fused_sh_dn) {
        imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel<true>
            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                d_slots_layer, ids_use, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_out, shared_append->down_scale,
                h_u32_preq, h_sc_preq, h_su_preq);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel<false>
            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                d_slots_layer, ids_use, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, 1.0f,
                h_u32_preq, h_sc_preq, h_su_preq);
    }
    return true;
}
#endif


// Wave R10-A2: Fail-closed SUB_R selector for HIP R16 MoE dedup (2 or 4; default 4 on HIP, 2 on non-HIP).
static inline int imma_rocm_moe_r16_subr() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    return 4;
#else
    return 2;
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R16-B: Fail-closed opt-in toggle for HIP R16 MoE PerGroup32 H fusion.
// Defaults to OFF on RX 6800 (128 MiB Infinity Cache absorbs h_buf; 512-dim pure dp4a wins by +1.7 ms/step);
// set [collapsed-switch]=1 to opt into higher-precision per-32 H quantization.

static inline bool imma_rocm_moe_r16_per32_h_enabled() noexcept { return false; }
#endif

// Wave X18-A + Wave R5-B + Wave R10-A: Dedicated R=16 U4 MoE dedup launcher (n in [9..16], rr = n*8 <= 128).
// Kept outside imma_launch_moe_dedup_rN so legacy launch-set audits stay 100% undisturbed.
static inline void imma_launch_moe_dedup_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
#if defined(__MUSA_BUILD__)
    if (imma_try_launch_moe_dedup_plan_r16(
            d_slots_layer, info, cx, inline_route, do_inline_route,
            shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
            clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, st)) {
        return;
    }
    if (imma_try_launch_moe_dedup_subr4_r16(
            d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
            shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr,
            clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, st)) {
        return;
    }
#endif
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int sub_r = imma_rocm_moe_r16_subr();
    const int sh_rows_gu = (sh_n_ff == 256) ? (2 * sub_r) : sub_r;
    const int sh_slots_gu = (n + sh_rows_gu - 1) / sh_rows_gu;
    const int sh_slots_dn = (n + sub_r - 1) / sub_r;
    const int y_gu = run_sh_gu ? (rr + sh_slots_gu) : rr;
    const int y_dn = append_sh ? (rr + sh_slots_dn) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R16-B: HIP R16 PerGroup32 H fast path (0 quant_h512 launches, 0 h_buf FP32 round-trip).
    if (imma_rocm_moe_r16_per32_h_enabled() &&
        n > 0 && n <= 16 && rr > 0 && rr <= 128 &&
        info.n_ff == 512 && (info.n_embd & 127) == 0 && info.n_embd > 0 &&
        (run_sh_gu == append_sh) &&
        (!append_sh || (shared_append && shared_append->w_down &&
                        shared_append->sh_out &&
                        (sh_n_ff == 512 || sh_n_ff == 256)))) {
        const int tot_h = rr + ((run_sh_gu || append_sh) ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 128u * sizeof(uint32_t));
        const size_t sc_b = imma_align16(size_t(tot_h) * 16u * sizeof(float));
        const size_t bi_b = imma_align16(size_t(tot_h) * 16u * sizeof(int32_t));
        int dev_p32 = 0;
        uint8_t* h_p32_sb = (tot_h > 0 && (u32_b + sc_b + bi_b <= (size_t(128) << 10)) &&
                             cudaGetDevice(&dev_p32) == cudaSuccess)
                                ? imma_moe_h_preq_scratch(dev_p32, st)
                                : nullptr;
        if (h_p32_sb) {
            auto* h_u32_p = reinterpret_cast<uint32_t*>(h_p32_sb);
            auto* h_sc_p = reinterpret_cast<float*>(h_p32_sb + u32_b);
            auto* h_bi_p = reinterpret_cast<int32_t*>(h_p32_sb + u32_b + sc_b);
            auto launch_gu_p32 = [&](auto tag_sp, auto tag_sr) {
                constexpr bool split_proj = decltype(tag_sp)::value;
                constexpr int kSR = decltype(tag_sr)::value;
                if (run_sh_gu) {
                    imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel<true, split_proj, kSR>
                        <<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, ids_use,
                            cx.x_u32, cx.x_scales, cx.x_sums,
                            h_u32_p, h_sc_p, h_bi_p,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                            sh_cl, sh_gs, sh_us, sh_n_ff);
                } else {
                    imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel<false, split_proj, kSR>
                        <<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, ids_use,
                            cx.x_u32, cx.x_scales, cx.x_sums,
                            h_u32_p, h_sc_p, h_bi_p,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0,
                            0.0f, 1.0f, 1.0f, 512);
                }
            };
            auto dispatch_gu_p32 = [&](auto tag_sr) {
                if (layout & 1u) launch_gu_p32(std::true_type{}, tag_sr);
                else launch_gu_p32(std::false_type{}, tag_sr);
            };
            if (sub_r == 4) dispatch_gu_p32(std::integral_constant<int, 4>{});
            else dispatch_gu_p32(std::integral_constant<int, 2>{});

            auto launch_dn_p32 = [&](auto tag_st, auto tag_sr) {
                constexpr bool serial_tile = decltype(tag_st)::value;
                constexpr int kSR = decltype(tag_sr)::value;
                if (append_sh) {
                    imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel<true, serial_tile, kSR>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                            info.down_off, info.d_scales_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off,
                            shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                } else {
                    imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel<false, serial_tile, kSR>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                            info.down_off, info.d_scales_off, info.n_embd, n, rr,
                            nullptr, 0, nullptr, 1.0f, 512);
                }
            };
            auto dispatch_dn_p32 = [&](auto tag_sr) {
                if (layout & 2u) launch_dn_p32(std::true_type{}, tag_sr);
                else launch_dn_p32(std::false_type{}, tag_sr);
            };
            if (sub_r == 4) dispatch_dn_p32(std::integral_constant<int, 4>{});
            else dispatch_dn_p32(std::integral_constant<int, 2>{});
            return;
        }
    }
#endif
    bool gu_prefetch_w = true;
#if defined(__MUSA_BUILD__)
    gu_prefetch_w = imma_musa_moe_gu_r16_prefetch_enabled();
#endif
    auto launch_gu = [&](auto tag_sp, auto tag_sr, auto tag_pf) {
        constexpr bool split_proj = decltype(tag_sp)::value;
        constexpr int kSR = decltype(tag_sr)::value;
        constexpr bool kPrefetchW = decltype(tag_pf)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, split_proj, kSR, kPrefetchW>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<false, split_proj, kSR, kPrefetchW>
                <<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, ids_use,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
        }
    };
    auto dispatch_gu = [&](auto tag_sr) {
        auto go = [&](auto tag_sp) {
            if (gu_prefetch_w) launch_gu(tag_sp, tag_sr, std::true_type{});
            else launch_gu(tag_sp, tag_sr, std::false_type{});
        };
        if (layout & 1u) go(std::true_type{});
        else go(std::false_type{});
    };
    if (sub_r == 4) dispatch_gu(std::integral_constant<int, 4>{});
    else dispatch_gu(std::integral_constant<int, 2>{});

    int dev_preq = 0;
    uint8_t* h_preq_sb = (imma_musa_moe_down_prequant_enabled() && cudaGetDevice(&dev_preq) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (h_preq_sb) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
        h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
        h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
        imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
            h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff, ids_use);
    }
    auto launch_down = [&](auto tag_st, auto tag_sr) {
        constexpr bool serial_tile = decltype(tag_st)::value;
        constexpr int kSR = decltype(tag_sr)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, serial_tile, true, kSR>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff);
            } else {
                imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<false, serial_tile, true, kSR>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq, 512);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, serial_tile, false, kSR>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr, sh_n_ff);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<false, serial_tile, false, kSR>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr, 512);
        }
    };
    auto dispatch_down = [&](auto tag_sr) {
        if (layout & 2u) launch_down(std::true_type{}, tag_sr);
        else launch_down(std::false_type{}, tag_sr);
    };
    if (sub_r == 4) dispatch_down(std::integral_constant<int, 4>{});
    else dispatch_down(std::integral_constant<int, 2>{});
}

inline void check_tp3_plan_launch(const char* operation) {
    if (const auto error = cudaGetLastError(); error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

template <int R>
static inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,
                                            const ImmaU4ExpertLayer& info,
                                            const ImmaCompactX& cx,
                                            const int32_t* ids_use,
                                            const ImmaU4InlineRoute* inline_route,
                                            bool do_inline_route,
                                            const ImmaU4SharedAppend* shared_append,
                                            bool append_sh,
                                            bool run_sh_gu,
                                            float* h_buf,
                                            float* d_buf,
                                            int n,
                                            int rr,
                                            float clamp_limit,
                                            const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
                                            const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
                                            float* sh_h, float sh_cl, float sh_gs, float sh_us,
                                            cudaStream_t st, bool gu_only = false,
                                            const RocmRouteSlot* plan = nullptr) {
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    // Wave L5: Pre-route Top-8 in lightweight n-CTA kernel, then run dedup_gu with INLINE_TOP8 = false
    // so duplicate CTAs early-exit immediately on 64B d_ids without 16x __syncthreads() or Top-8 VGPR bloat!
    // Wave M5-B2: Opt-in [collapsed-switch]=1 tests 0-extra-SMEM double-buffered inline Top-8 for R==2.
    const unsigned r2_layout = R == 2 && n == 2 && rr == 16 && info.n_embd == 2048 && info.n_ff == 512
        ? imma_musa_moe_r2_layout() : 0u;
    if (R == 2 && do_inline_route && imma_musa_moe_dedup_inline_route_enabled()) {
        if constexpr (R == 2) {
            imma_launch_moe_dedup_gu_inline_r2(
                d_slots_layer, info, cx, inline_route, run_sh_gu, h_buf,
                n, rr, y_gu, clamp_limit,
                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, st, (r2_layout & 1u) != 0u, sh_n_ff);
        }
    } else {
        if (do_inline_route) {
            imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
                inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
        }
        // R==3: per32 kernels support only R in {2,4,8}; skip via compile-time guard.
        if constexpr (R != 3) {
            if (imma_try_launch_moe_dedup_per32<R>(
                    d_slots_layer, info, cx, ids_use, shared_append, append_sh, run_sh_gu,
                    d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_cl, sh_gs, sh_us, r2_layout, gu_only, st)) {
                return;
            }
        }
        if constexpr (R >= 3) {
            if (imma_musa_moe_dedup_subr2_enabled()) {
                imma_launch_moe_dedup_subr2_compute<R>(
                    d_slots_layer, info, cx, ids_use, shared_append, append_sh, run_sh_gu,
                    h_buf, d_buf, n, rr, y_gu, y_dn, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
                return;
            }
        }
        const bool use_256cta_lpt = (R == 2) && imma_musa_moe_256cta_lpt_enabled();
        const int gy_gu = (use_256cta_lpt && run_sh_gu && y_gu == 17) ? 16 : y_gu;
        constexpr bool gu_r4_lowvgpr_on = false;
        auto launch_gu = [&](auto tag) {
            constexpr bool split_proj = decltype(tag)::value;
            if constexpr (R == 4 && !split_proj) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool gu_r4_fullsmem_on = true;
#else
                constexpr bool gu_r4_fullsmem_on = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool gu_r4_splitsp_on = true;
#else
                constexpr bool gu_r4_splitsp_on = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr int gu_r4_fs_lv64 = 2;
#else
                constexpr int gu_r4_fs_lv64 = 0;
#endif
                constexpr bool gu_r4_serial_on = false;
                constexpr bool gu_r4_epi2_on = false;
                constexpr bool gu_r4_mt2_on = false;
                if (gu_r4_fullsmem_on) {
                    if (gu_r4_splitsp_on) {
                        if (gu_r4_fs_lv64 == 1) {
                            if (run_sh_gu) {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); }
                            } else {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); }
                            }
                        } else if (gu_r4_fs_lv64 == 2) {
                            constexpr bool gu_r4_fs_pf_gu = false;
                            if (gu_r4_fs_pf_gu) {
                                if (run_sh_gu) {
                                    if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); }
                                } else {
                                    if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                        d_slots_layer, const_cast<int32_t*>(ids_use),
                                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); }
                                }
                            } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                constexpr bool gu_r4_pf_meta = true;
#else
                                constexpr bool gu_r4_pf_meta = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                const bool gu_r4_mt2_ok = gu_r4_mt2_on && info.n_ff == 512 && (!run_sh_gu || sh_n_ff == 512);
#else
                                const bool gu_r4_mt2_ok = false;
#endif
                                if (gu_r4_pf_meta) {
                                    if (plan && !gu_r4_serial_on && !gu_r4_epi2_on && !gu_r4_mt2_ok) {
                                        auto launch_planned = [&](auto shared) {
                                            imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<decltype(shared)::value, false, false, true>
                                                <<<dim3(16, y_gu), 256, 0, st>>>(
                                                    d_slots_layer, plan, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                                        };
                                        if (run_sh_gu) launch_planned(std::true_type{});
                                        else launch_planned(std::false_type{});
                                        check_tp3_plan_launch("TP3 planned GU launch failed");
                                        return;
                                    }
                                    if (run_sh_gu) {
                                        if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { if (gu_r4_epi2_on && !gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_epi2_kernel<true, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { if (gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_mt2_kernel<true, false, false, true><<<dim3(8, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } } }
                                    } else {
                                        if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { if (gu_r4_epi2_on && !gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_epi2_kernel<false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { if (gu_r4_mt2_ok) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_mt2_kernel<false, false, false, true><<<dim3(8, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                            d_slots_layer, const_cast<int32_t*>(ids_use),
                                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } } }
                                    }
                                } else if (run_sh_gu) {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<true, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<true, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff); }
                            } else {
                                if (gu_r4_serial_on) { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel<false, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); } else { imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel<false, false, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                                    d_slots_layer, const_cast<int32_t*>(ids_use),
                                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512); }
                                }
                            }
                        } else if (run_sh_gu) {
                            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, false, false, false, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                d_slots_layer, nullptr, 0,
                                const_cast<int32_t*>(ids_use), nullptr,
                                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                        } else {
                            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, false, false, false, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                                d_slots_layer, nullptr, 0,
                                const_cast<int32_t*>(ids_use), nullptr,
                                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
                        }
                    } else if (run_sh_gu) {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, false, false, false, true, false><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, false, false, false, true, false><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
                    }
                    return;
                }
                if (gu_r4_lowvgpr_on) {
                    if (run_sh_gu) {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, false, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                            d_slots_layer, nullptr, 0,
                            const_cast<int32_t*>(ids_use), nullptr,
                            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
                    }
                    return;
                }
            }
            if (run_sh_gu) {
                if (gy_gu < y_gu) {
                    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, split_proj, true><<<dim3(16, gy_gu), 256, 0, st>>>(
                        d_slots_layer, nullptr, 0,
                        const_cast<int32_t*>(ids_use), nullptr,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, y_gu);
                } else {
                    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, split_proj, false><<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, nullptr, 0,
                        const_cast<int32_t*>(ids_use), nullptr,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, 0);
                }
            } else {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, split_proj><<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512, y_gu);
            }
        };
        if constexpr (R == 2) {
            if (r2_layout & 1u) launch_gu(std::true_type{});
            else launch_gu(std::false_type{});
        } else {
            launch_gu(std::false_type{});
        }
    }
    if constexpr (R == 2) {
        if (gu_only) return;
    }
    // R==3: down_r64 kernel supports only R in {2,4,8}; skip via compile-time guard.
    if constexpr (R != 3) {
        if (imma_musa_moe_dedup_down_r64_enabled() &&
            imma_launch_moe_dedup_down_r64<R>(
                d_slots_layer, info, ids_use, shared_append, append_sh,
                h_buf, d_buf, n, rr, st)) {
            return;
        }
    }
    if constexpr (R == 2) {
        if (imma_try_launch_moe_dedup_down_fast_inline_r2(
                d_slots_layer, info, ids_use, shared_append, append_sh,
                h_buf, d_buf, n, rr, y_dn, sh_n_ff, r2_layout, st)) {
            return;
        }
    }
    uint32_t* h_u32_preq_r2 = nullptr;
    float* h_sc_preq_r2 = nullptr;
    uint32_t* h_su_preq_r2 = nullptr;
    if constexpr (R == 2 || R == 4) {
        if (R == 2 || imma_rocm_moe_r4_prequant_enabled()) {
            (void)imma_maybe_prequant_h512_r2(
                h_buf, shared_append, append_sh, n, rr, st,
                &h_u32_preq_r2, &h_sc_preq_r2, &h_su_preq_r2);
        }
    }
    const bool use_256cta_lpt_dn = (R == 2) && imma_musa_moe_256cta_lpt_enabled();
    const int gy_dn = (use_256cta_lpt_dn && append_sh && y_dn == 17) ? 16 : y_dn;
    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if constexpr (R == 2 || R == 4) {
            if (h_u32_preq_r2) {
                if (append_sh) {
                    if (gy_dn < y_dn) {
                        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, true, true>
                            <<<dim3(info.n_embd / 128, gy_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, y_dn);
                    } else if (!serial_tile && y_dn == 17 && (info.n_embd == 2048) && (imma_musa_moe_2bx_136_mode() & 2)) {
                        imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_2bx136_kernel<<<dim3(8, 17), 256, 0, st>>>(
                            d_slots_layer, ids_use, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                            shared_append->sh_out, shared_append->down_scale,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff);
                    } else if (!serial_tile && y_dn == 17 && (info.n_embd == 2048) && imma_musa_moe_persist128_enabled()) {
                        imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_persist128_kernel<<<128u, 256, 0, st>>>(
                            d_slots_layer, ids_use, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                            shared_append->sh_out, shared_append->down_scale,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, y_dn);
                    } else {
                        if (!serial_tile && imma_musa_moe_down_batch_red_enabled()) {
                            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, false, true, false, true>
                                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    static_cast<const uint8_t*>(shared_append->w_down->base),
                                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                    h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, 0);
                        } else {
                            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, true, false, false>
                                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    static_cast<const uint8_t*>(shared_append->w_down->base),
                                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                    h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, sh_n_ff, 0);
                        }
                    }
                } else {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, serial_tile, true>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            nullptr, 0, 0, nullptr, nullptr, 1.0f,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2, 512, y_dn);
                }
                return;
            }
        }
        if constexpr (R == 4 && !serial_tile) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr bool down_r4_parq_on = true;
#else
            constexpr bool down_r4_parq_on = false;
#endif
            constexpr bool down_r4_pf4_on = false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr int down_r4_lv64 = 1;
#else
            constexpr int down_r4_lv64 = 0;
#endif
            if (down_r4_parq_on) {
                if (down_r4_lv64 == 1) {
                    constexpr bool down_r4_pf_meta = false;
                    constexpr bool down_r4_sc_on = false;
                    // DOWN_R4_SC is intentionally limited to LV64==1 and 64-row-aligned shapes.
                    if (down_r4_sc_on && (info.n_embd % 64) == 0) {
                        if (down_r4_pf_meta) {
                            if (append_sh) {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<true, true, true><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    static_cast<const uint8_t*>(shared_append->w_down->base),
                                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                            } else {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<false, true, true><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                    d_slots_layer, ids_use, h_buf, d_buf,
                                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                    nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                            }
                        } else if (append_sh) {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<true, true, false><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                        } else {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel<false, true, false><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                        }
                        return;
                    }
                    if (down_r4_pf_meta) {
                        if (append_sh) {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<true, true, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                        } else {
                            imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<false, true, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                        }
                    } else {
                        auto launch_lv64 = [&](const auto* routes) {
                            if (append_sh) {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<true, true, false>
                                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                        d_slots_layer, routes, h_buf, d_buf,
                                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                        static_cast<const uint8_t*>(shared_append->w_down->base),
                                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                            } else {
                                imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<false, true>
                                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                        d_slots_layer, routes, h_buf, d_buf,
                                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                        nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                            }
                        };
                        if (plan) {
                            launch_lv64(plan);
                            check_tp3_plan_launch("TP3 planned DOWN launch failed");
                        } else launch_lv64(ids_use);
                    }
                    return;
                }
                if (down_r4_lv64 == 2) {
                    if (append_sh) {
                        imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<true, false>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel<false, false>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f, 512);
                    }
                    return;
                }
                if (down_r4_pf4_on) {
                    if (append_sh) {
                        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, false, false, false, false, true, true>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                static_cast<const uint8_t*>(shared_append->w_down->base),
                                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                                nullptr, nullptr, nullptr, sh_n_ff);
                    } else {
                        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, false, false, false, false, true, true>
                            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                                d_slots_layer, ids_use, h_buf, d_buf,
                                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                                nullptr, 0, 0, nullptr, nullptr, 1.0f,
                                nullptr, nullptr, nullptr, 512);
                    }
                    return;
                }
                if (append_sh) {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, false, false, false, false, true, false>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                            nullptr, nullptr, nullptr, sh_n_ff);
                } else {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, false, false, false, false, true, false>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            nullptr, 0, 0, nullptr, nullptr, 1.0f,
                            nullptr, nullptr, nullptr, 512);
                }
                return;
            }
        }
        if (append_sh) {
            if (gy_dn < y_dn) {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, false, true>
                    <<<dim3(info.n_embd / 128, gy_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        nullptr, nullptr, nullptr, sh_n_ff, y_dn);
            } else {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, false, false>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        nullptr, nullptr, nullptr, sh_n_ff, 0);
            }
        } else {
            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, serial_tile, false, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr, 512, y_dn);
        }
    };
    if constexpr (R == 2) {
        if (r2_layout & 2u) launch_down(std::true_type{});
        else launch_down(std::false_type{});
    } else {
        launch_down(std::false_type{});
    }
}

// ============================================================================
// Wave K (Roads 2B + 3 + 4B): 32-CTA x 512T Single-Launch Micro-Mega U4 MoE
//   - Strictly grid == 32 (16,384 threads -> saturates all 32 mp_21 MPs, deadlock-free!)
//   - slot = blockIdx.x >> 2 (8 routed experts), sub = blockIdx.x & 3 (4 CTAs/expert)
//   - Phase 0: Inline Top-8 softmax routing + load sx[512]
//   - Phase 1: 4 CTAs x 128 rows/CTA Gate + Up + SwiGLU (2x uint4 double-buffer) -> h_buf[slot]
//   - Barrier: 4-CTA cache-line-aligned slot_bar[slot * 16] atomicAdd (1.97 us on mp_21;
//              pre-cleared by 33-CTA Router CTA 0 for 100% MUSA Graph replay idempotency!)
//   - Phase 2A: 4 CTAs x 512 rows/CTA Routed Down (inline q512 + 2x uint4 double-buffer) -> d_buf[slot]
//   - Phase 2B: 32 CTAs x 64 rows/CTA Shared_DOWN (b64 = blockIdx.x, Split-K=2) -> sh_out
//   - Zero local arrays -> 0 B/thread LMEM!
// ============================================================================
__global__ void __launch_bounds__(512)
imma_u4_moe_micro_mega_32cta_512_kernel(const void* const* __restrict__ d_slots_layer,
                                        const float* __restrict__ rl, int n_expert,
                                        int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ x_scales,
                                        const uint32_t* __restrict__ x_sums,
                                        float* __restrict__ h_buf,
                                        float* __restrict__ d_buf,
                                        size_t gate_off, size_t up_off,
                                        size_t gu_scales_off, size_t gu_wsums_off,
                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                        float clamp_limit,
                                        const uint8_t* __restrict__ sh_down_base,
                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                        const float* __restrict__ sh_h_buf,
                                        float* __restrict__ sh_out, float sh_d_scale,
                                        uint32_t* __restrict__ slot_bar) {
    // Strictly requires gridDim.x == 32, blockDim.x == 512, n_embd == 2048, n_ff == 512, n_used == 8.
    const int blk = int(blockIdx.x);
    const int slot = blk >> 2;  // 0..7
    const int sub = blk & 3;    // 0..3
    const int tid = int(threadIdx.x);

    __shared__ uint32_t sx[512];
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    __shared__ int32_t s_ti[8];
    __shared__ int32_t s_eid;

    // Phase 0: 512T coalesced sx[512] load + exact inline Top-8 softmax routing
    sx[tid] = x_u32[tid];
    {
        float v0 = -3.4e38f, v1 = -3.4e38f;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (tid < 128) {
            if (tid < n_expert) {
                v0 = rl[tid];
                k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
            }
            if (tid + 128 < n_expert) {
                v1 = rl[tid + 128];
                k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
            }
        }
        auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
        for (int j = 0; j < 8; ++j) {
            if (tid < 128) sk[tid] = mx2(k0, k1);
            __syncthreads();
            if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
            __syncthreads();
            if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
            __syncthreads();
            if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
            __syncthreads();
            const uint64_t win = mx2(sk[0], sk[1]);
            const int win_id = 255 - int(win & 0xFFu);
            if (tid == 0) s_ti[j] = win_id;
            if (tid < 128) {
                if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
            }
            __syncthreads();
        }
        if (blk == 0) {
            if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
            __syncthreads();
            if (tid < 8) {
                const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                  ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                const float denom = fmaxf(sum, 6.103515625e-5f);
                d_ids[tid] = s_ti[tid];
                d_wts[tid] = s_e[tid] / denom;
            }
        }
        if (tid == 0) s_eid = s_ti[slot];
        __syncthreads();
    }

    const int eid = s_eid;
    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    float* h_row_ptr = h_buf + size_t(slot) * 512u;
    float* d_row_ptr = d_buf + size_t(slot) * 2048u;

    const int half = tid >> 8;     // 0..1
    const int l256 = tid & 255;    // 0..255
    const int k4 = l256 & 3;       // 0..3

    // Phase 1: Routed Gate + Up + SwiGLU (each CTA computes 2 b64 blocks = 128 rows of this expert)
    if (exp_base) {
        const uint8_t* g_ptr = exp_base + gate_off;
        const uint8_t* u_ptr = exp_base + up_off;
        const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
        const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);

        const int b64_gu = sub * 2 + half; // 0..7 -> 512 rows across 4 CTAs
        const size_t w_base = size_t(b64_gu) * 16u * 256u + size_t(l256);

        unsigned int ag = 0u, au = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const size_t o = w_base + size_t(kt) * 256u;
            const uint4 g_cur = wg_u4[o];
            const uint4 u_cur = wu_u4[o];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
            ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
            ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
            ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
            au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
            au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
            au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
            au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        }
        ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
        if (k4 == 0) {
            const int row = b64_gu * 64 + (l256 >> 2);
            const uint32_t xsu = x_sums[0];
            const float xs = x_scales[0];
            const int32_t sg_i = int32_t(ag - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(au - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wg_sc[row] * xs);
            float uv = float(su_i) * (wu_sc[row] * xs);
            if (clamp_limit > 0.0f) {
                gv = fminf(gv, clamp_limit);
                uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
            }
            h_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }

    // 4-CTA local slot micro-barrier (64B cache-line aligned slot_bar[slot * 16]).
    // Verified on mp_21: single-thread (tid == 0) enter+exit __musa_barrier_slc() + atomicAdd is 3.92 us
    // (putting __musa_barrier_slc() outside tid==0 issued 32,768 flushes/layer and cost +516 us!).
    // Adding 8-tick (~0.64 us) clock64() backoff inside the L2 spin prevents atomic storms stalling slow peers.
    __syncthreads();
    if (tid == 0) {
#if defined(__MUSA_BUILD__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
        atomicAdd(&slot_bar[slot * 16], 1u);
        while (atomicAdd(&slot_bar[slot * 16], 0u) < 4u) {
#if defined(__MUSA_BUILD__)
            const long long t0 = clock64();
            while (clock64() - t0 < 8LL) { asm volatile("" ::: "memory"); }
#endif
        }
#if defined(__MUSA_BUILD__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
    }
    __syncthreads();

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    // Phase 2A: Routed Down (each CTA quantizes h_buf[slot] once and computes 512 rows = 4 rounds x 128 rows)
    if (exp_base) {
        float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float am = 0.0f;
        if (tid < 128) {
            const volatile float* vh = h_row_ptr + tid * 4;
            v0.x = vh[0];
            v0.y = vh[1];
            v0.z = vh[2];
            v0.w = vh[3];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
        const float row_amax = u4_block_max_512_shfl(am, s_wmax);
        const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < 128) {
            if (row_amax > 0.0f) {
                sh[tid] = u4_pack4_u8(v0, hinv, lsum);
            } else {
                sh[tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
        const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);

        const uint8_t* d_ptr = exp_base + down_off;
        const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int b64_dn = sub * 8 + p * 2 + half; // 32 b64 blocks total across 4 CTAs = 2048 rows
            const uint4* wp = wd_u4 + size_t(b64_dn) * 4u * 256u + size_t(l256);
            unsigned int acc = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 w_nxt{};
                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
                const uint32_t* xp = sh + kt * 32 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
                acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
                acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
                acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
                w_cur = w_nxt;
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            if (k4 == 0) {
                const int row = b64_dn * 64 + (l256 >> 2);
                const int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
                d_row_ptr[row] = float(sd) * (wd_sc[row] * hsc);
            }
        }
    }

    // Phase 2B: Piggybacked Shared_DOWN (32 CTAs x 64 rows/CTA = 2048 rows, Split-K=2 -> 0 extra launch!)
    __syncthreads();
    {
        float4 sv0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float sam = 0.0f;
        if (tid < 128) {
            sv0 = reinterpret_cast<const float4*>(sh_h_buf)[tid];
            sam = fmaxf(fmaxf(fabsf(sv0.x), fabsf(sv0.y)), fmaxf(fabsf(sv0.z), fabsf(sv0.w)));
        }
        const float sh_amax = u4_block_max_512_shfl(sam, s_wmax);
        const float sh_sc = (sh_amax > 0.0f) ? (sh_amax * (1.0f / 127.0f)) : 0.0f;
        const float sh_inv = (sh_amax > 0.0f) ? (127.0f / sh_amax) : 0.0f;
        uint32_t slsum = 0u;
        if (tid < 128) {
            if (sh_amax > 0.0f) {
                sh[tid] = u4_pack4_u8(sv0, sh_inv, slsum);
            } else {
                sh[tid] = 0x80808080u;
                slsum = 4u * 128u;
            }
        }
        const uint32_t sh_su = u4_block_sum_512_shfl(slsum, s_wsum);

        const uint4* wsd = reinterpret_cast<const uint4*>(sh_down_base);
        const float* wsd_sc = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off);
        const uint32_t* wsd_sum = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off);
        const uint4* wp = wsd + size_t(blk) * 4u * 256u + size_t(l256);

        const int kt_beg = half * 2;
        const int kt_end = kt_beg + 2;
        unsigned int acc = 0u;
        uint4 w_cur = wp[size_t(kt_beg) * 256u];
#pragma unroll 1
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < kt_end) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sh + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
            w_cur = w_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        __shared__ unsigned int sp_sh[64];
        if (half == 1 && k4 == 0) sp_sh[l256 >> 2] = acc;
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int col = l256 >> 2;
            const int row = blk * 64 + col;
            const uint32_t tot = acc + sp_sh[col];
            const int32_t sd = int32_t(tot - (wsd_sum[row] << 7) - (sh_su << 3) + (512u << 10));
            sh_out[row] = float(sd) * (wsd_sc[row] * sh_d_scale * sh_sc);
        }
    }
}

// ============================================================================
// Wave K (Road 2B Full): Zero-Barrier 1-CTA-per-(tok,slot) Fused U4 MoE Kernel
//   for n in 2..4 (W2/W4 speculative verify & B=4/8 Tik-Tok beats, 18..36 CTAs):
//   - Each CTA owns 1 complete routed expert (or 1 shared expert when blk >= rr):
//     Gate + Up + SwiGLU (512 rows -> SMEM s_h[512]) -> inline q512 (SMEM sh[128])
//     -> complete Down (2048 rows -> d_buf[blk] or sh_out[tok]) in ONE launch!
//   - ZERO inter-CTA barriers, ZERO atomics, ZERO h_buf/sh_h_buf DRAM traffic, 0 B/thread LMEM!
// ============================================================================
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(512)
imma_u4_moe_zero_bar_fused_512_kernel(const void* const* __restrict__ d_slots_layer,
                                      const float* __restrict__ rl, int n_expert,
                                      int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ d_buf,
                                      size_t gate_off, size_t up_off,
                                      size_t gu_scales_off, size_t gu_wsums_off,
                                      size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                      int rr, float clamp_limit,
                                      const uint8_t* __restrict__ sh_g_base,
                                      size_t sh_g_sc_off, size_t sh_g_su_off,
                                      const uint8_t* __restrict__ sh_u_base,
                                      size_t sh_u_sc_off, size_t sh_u_su_off,
                                      const uint8_t* __restrict__ sh_d_base,
                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                      float* __restrict__ sh_out,
                                      float sh_cl, float sh_gs, float sh_us, float sh_ds) {
    // Strictly requires blockDim.x == 512, n_embd == 2048, n_ff == 512, n_used == 8.
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (blk >= rr);
    const int tok = is_sh ? (blk - rr) : (blk >> 3);
    const int slot = is_sh ? 0 : (blk & 7);

    __shared__ uint32_t sx[512];
    __shared__ float s_h[512];
    __shared__ uint32_t sh[128];
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    __shared__ int32_t s_ti[8];
    __shared__ int32_t s_eid;

    // Phase 0: Coalesced 512T load of tok's compact U8 input + optional exact inline Top-8 routing
    sx[tid] = x_u32[size_t(tok) * 512u + size_t(tid)];
    if constexpr (INLINE_TOP8) {
        if (!is_sh) {
            const float* rl_row = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = rl_row[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = rl_row[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t a, uint64_t b) { return (a > b) ? a : b; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sk[0], sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (slot == 0) {
                if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                      ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[tok * 8 + tid] = s_ti[tid];
                    d_wts[tok * 8 + tid] = s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = s_ti[slot];
        }
    } else {
        if (!is_sh && tid == 0) s_eid = d_ids[blk];
    }
    __syncthreads();

    const uint8_t *g_ptr = nullptr, *u_ptr = nullptr, *d_ptr = nullptr;
    size_t g_sc_off = 0u, g_su_off = 0u, u_sc_off = 0u, u_su_off = 0u, dn_sc_off = 0u, dn_su_off = 0u;
    float gs = 1.0f, us = 1.0f, ds = 1.0f, cl = clamp_limit;
    float* out_ptr = nullptr;
    if (is_sh) {
        g_ptr = sh_g_base; g_sc_off = sh_g_sc_off; g_su_off = sh_g_su_off;
        u_ptr = sh_u_base; u_sc_off = sh_u_sc_off; u_su_off = sh_u_su_off;
        d_ptr = sh_d_base; dn_sc_off = sh_d_sc_off; dn_su_off = sh_d_su_off;
        gs = sh_gs; us = sh_us; ds = sh_ds; cl = sh_cl;
        out_ptr = sh_out + size_t(tok) * 2048u;
    } else {
        if (s_eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        if (!exp_base) return;
        g_ptr = exp_base + gate_off; g_sc_off = gu_scales_off; g_su_off = gu_wsums_off;
        u_ptr = exp_base + up_off;   u_sc_off = gu_scales_off; u_su_off = gu_wsums_off;
        d_ptr = exp_base + down_off; dn_sc_off = d_scales_off; dn_su_off = d_wsums_off;
        out_ptr = d_buf + size_t(blk) * 2048u;
    }

    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    const float xs = x_scales[tok];
    const uint32_t xsu = x_sums[tok];

    // Phase 1: Complete Gate + Up + SwiGLU (512 rows = 4 rounds x 2 halves x 64 rows -> SMEM s_h[512])
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);

#pragma unroll 1
    for (int round = 0; round < 4; ++round) {
        const int b64_gu = round * 2 + half;
        const size_t w_base = size_t(b64_gu) * 16u * 256u + size_t(l256);
        unsigned int ag = 0u, au = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const size_t o = w_base + size_t(kt) * 256u;
            const uint4 g_cur = wg_u4[o];
            const uint4 u_cur = wu_u4[o];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
            ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
            ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
            ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
            au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
            au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
            au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
            au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        }
        ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
        if (k4 == 0) {
            const int row = b64_gu * 64 + (l256 >> 2);
            const int32_t sg_i = int32_t(ag - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(au - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wg_sc[row] * gs * xs);
            float uv = float(su_i) * (wu_sc[row] * us * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            s_h[row] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }
    __syncthreads();

    // Phase 2: In-SMEM quantization of s_h[512] -> sh[128] + Complete Down (2048 rows, 2x uint4 double-buffer)
    float4 hv0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float ham = 0.0f;
    if (tid < 128) {
        hv0 = reinterpret_cast<const float4*>(s_h)[tid];
        ham = fmaxf(fmaxf(fabsf(hv0.x), fabsf(hv0.y)), fmaxf(fabsf(hv0.z), fabsf(hv0.w)));
    }
    const float row_amax = u4_block_max_512_shfl(ham, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (tid < 128) {
        if (row_amax > 0.0f) {
            sh[tid] = u4_pack4_u8(hv0, hinv, lsum);
        } else {
            sh[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
    }
    const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + dn_sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + dn_su_off);

#pragma unroll 1
    for (int round = 0; round < 16; ++round) {
        const int b64_dn = round * 2 + half;
        const uint4* wp = wd_u4 + size_t(b64_dn) * 4u * 256u + size_t(l256);
        unsigned int acc = 0u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sh + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
            w_cur = w_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (k4 == 0) {
            const int row = b64_dn * 64 + (l256 >> 2);
            const int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
            out_ptr[row] = float(sd) * (wd_sc[row] * ds * hsc);
        }
    }
}

