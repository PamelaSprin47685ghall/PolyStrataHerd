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
