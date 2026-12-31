#if defined(__MUSA_BUILD__)
    if (cx.rows >= 9 && cx.rows <= 16 && count <= 4 && imma_musa_mixed_r16_souter_enabled()) {
        const int ns[4] = {onb[0] * 4, onb[1] * 4, onb[2] * 4, onb[3] * 4};
        const unsigned total_ns = unsigned(total_nb * 4);
        if (count == 2) {
            if (cx.rows == 16) {
                imma_mixed2_u4u8_souter_n8_2_kernel<true><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4);
            } else {
                imma_mixed2_u4u8_souter_n8_2_kernel<false><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4);
            }
            return true;
        }
        if (count == 3) {
            if (cx.rows == 16) {
                imma_mixed3_u4u8_souter_n8_2_kernel<true><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4);
            } else {
                imma_mixed3_u4u8_souter_n8_2_kernel<false><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4);
            }
            return true;
        }
        if (count == 4) {
            if (cx.rows == 16) {
                imma_mixed4_u4u8_souter_n8_2_kernel<true><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4,
                    om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, ns[3], om[3].out_scale, om[3].is_u4);
            } else {
                imma_mixed4_u4u8_souter_n8_2_kernel<false><<<total_ns, 128, 0, s>>>(
                    cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                    om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, ns[0], om[0].out_scale, om[0].is_u4,
                    om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, ns[1], om[1].out_scale, om[1].is_u4,
                    om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, ns[2], om[2].out_scale, om[2].is_u4,
                    om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, ns[3], om[3].out_scale, om[3].is_u4);
            }
            return true;
        }
    }
#endif
    auto launch_preq = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid(unsigned(total_nb), unsigned((cx.rows + R - 1) / R));
        if (count == 2) {
            imma_mixed2_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            if constexpr (R == 2) {
                if (cx.x_part_sums && cx.n_part_sums == 16) {
                    if (total_nb > 128 && imma_mixed_persist128_enabled()) {
                        const dim3 pgrid(128u, grid.y);
                        imma_mixed4_u4u8_prequant_pxsum_r2_persist128_kernel<<<pgrid, 256, 0, s>>>(
                            cx.x_u32, cx.x_scales, cx.x_part_sums, cx.rows,
                            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                        return true;
                    }
                    imma_mixed4_u4u8_prequant_pxsum_r2_kernel<<<grid, 256, 0, s>>>(
                        cx.x_u32, cx.x_scales, cx.x_part_sums, cx.rows,
                        om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                        om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                        om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                        om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                    return true;
                }
                if (total_nb > 128 && imma_mixed_persist128_enabled()) {
                    const dim3 pgrid(128u, grid.y);
                    imma_mixed4_u4u8_prequant_r2_persist128_kernel<<<pgrid, 256, 0, s>>>(
                        cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                        om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                        om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                        om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                        om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                    return true;
                }
                if (imma_mixed4_1pass_4k_r2_enabled()) {
                    imma_mixed4_u4u8_prequant_r2_1pass4k_kernel<<<grid, 256, 0, s>>>(
                        cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                        om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                        om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                        om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                        om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
                    return true;
                }
            }
            imma_mixed4_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    };
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 16>{});
#endif
    if (cx.rows >= 5) return launch_preq(std::integral_constant<int, 8>{});
#if defined(__MUSA_BUILD__)
    if (cx.rows == 3) return launch_preq(std::integral_constant<int, 3>{});
#endif
    if (cx.rows >= 3) return launch_preq(std::integral_constant<int, 4>{});
    return launch_preq(std::integral_constant<int, 2>{});
}

// Wave M10-S4A: GDN O-07 serpentine grouping toggle (musa_gdn_mixed2_group):
//   0 = legacy 192-CTA 4-lane ba fallback
//   1 = 192-CTA + Warp-0 32T 8x-parallel ba (default: 30/58 VGPR on r1/r2, 2x S80 verified winner)
//   2 =  96-CTA (G=2) serpentine + Warp-0 32T ba (opt-in)
//   3 =  64-CTA (G=3) serpentine + 1:1 symmetric Warp-0 32T ba (opt-in)
static inline int imma_musa_gdn_mixed2_group() noexcept {
    return 1;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_r1(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if ((nb_wqkv % grp) != 0) return false;
    const int grid_cta = nb_wqkv / grp;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out) || grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_r2(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_rN(
    int rows, const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (rows == 3) {
        if (grp == 3) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 3><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else if (grp == 2) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 2><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 1><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else if (rows == 4) {
        if (grp == 3) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 3><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else if (grp == 2) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 2><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 1><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else {
        return false;
    }
    return true;
}

bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_launch_gdn_mixed2_conv_gates_serp_r1(
            wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
        return true;
    }
    imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_u4u8_prequant_gdn_conv_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if (cx.rows != 2 || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (cx.x_part_sums && cx.n_part_sums == 16) {
        if (imma_musa_gdn_pxsum_smem_reduce_r2_enabled()) {
            imma_mixed2_u4u8_prequant_gdn_conv_smemred_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_part_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_pxsum_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_part_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else {
        if (imma_musa_gdn_prequant_1pass_4k_r2_enabled()) {
            imma_mixed2_u4u8_prequant_gdn_conv_1pass_4k_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    }
    return true;
}

bool imma_mixed2_u4u8_prequant_gdn_conv_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if ((cx.rows != 3 && cx.rows != 4) || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_gdn_conv_sibling_tree_armed_match(cx.rows, snap_past, sn_p)) {
        if (cx.rows == 3) {
            imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
        return true;
    }
    if (cx.rows == 3) {
        imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

#if defined(__MUSA_BUILD__)
// Wave X40-2a: Host dispatch for single-seq 192-CTA SLC-Direct fused GDN U4/U8 + conv4 + snaps (rows in [5..8]).
bool imma_mixed2_u4u8_prequant_gdn_conv_r8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if (cx.rows < 5 || cx.rows > 8 || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_gdn_conv_gates_r8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (rows < 5 || rows > 8 || !x || !stream) return false;
    if (!wqkv.base || !ba.base || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx)) return false;
    return imma_mixed2_u4u8_prequant_gdn_conv_r8(
        wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}
#else
bool imma_mixed2_u4u8_prequant_gdn_conv_r8(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                           const ImmaCompactX&, float*, const float*, float*,
                                           float*, const float*, const float*, float*, float*,
                                           int, int, float*, size_t, unsigned, void*) {
    return false;
}
bool imma_mixed2_gdn_conv_gates_r8(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                   const float*, int, float*, const float*, float*, float*,
                                   const float*, const float*, float*, float*,
                                   int, int, float*, size_t, unsigned, void*) {
    return false;
}
#endif // defined(__MUSA_BUILD__)

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    if (imma_musa_gdn_prequant_r2_enabled()) {
#if defined(__MUSA_BUILD__)
        if (imma_musa_gdn_inline_pmax_r2_enabled() &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 8 &&
                g_last_pmax_x_ptr[dev] == x && g_last_pmax_rows[dev] == 2 &&
                g_last_pmax_n[dev] == 2048 &&
                g_last_pmax_stream[dev] == static_cast<void*>(s)) {
                float* partial_amax = imma_gr_pmax_buf(dev, s);
                if (partial_amax &&
                    ((reinterpret_cast<uintptr_t>(partial_amax) & 15u) == 0u)) {
                    g_last_pmax_x_ptr[dev] = nullptr;
                    g_last_pmax_rows[dev] = 0;
                    g_last_pmax_n[dev] = 0;
                    g_last_pmax_stream[dev] = nullptr;
                    imma_mixed2_u4u8_pmax_inline_gdn_conv_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                        x, partial_amax,
                        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                        conv_dim, v_heads, snap_past, snap_stride, sn_p);
                    return true;
                }
            }
        }
#endif
        if (imma_musa_gdn_inline_0shfl_mode() >= 1 &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                x,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
            return true;
        }
        if (imma_musa_gdn_inline_r2_enabled() &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            imma_mixed2_u4u8_inline_gdn_conv_r2_kernel<<<unsigned(nb_wqkv + 1), 256, 0, s>>>(
                x,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
            return true;
        }
        ImmaCompactX cx{};
        if (imma_quant_compact_u8_gdn_scratch(x, 2048, 2, stream, &cx) &&
            imma_mixed2_u4u8_prequant_gdn_conv_r2(
                wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, k_heads, v_heads,
                snap_past, snap_stride, sn_p, stream)) {
            return true;
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_launch_gdn_mixed2_conv_gates_serp_r2(
            wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
        return true;
    }
    imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_gdn_conv_gates_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (rows == 1) {
        return imma_mixed2_gdn_conv_gates_r1(
            wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, k_heads, v_heads,
            snap_past, snap_stride, snaps, stream);
    }
    if (rows == 2) {
        return imma_mixed2_gdn_conv_gates_r2(
            wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, k_heads, v_heads,
            snap_past, snap_stride, snaps, stream);
    }
    if (rows != 3 && rows != 4) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    if (imma_musa_gdn_prequant_r2_enabled()) {
        ImmaCompactX cx{};
        if (imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx) &&
            imma_mixed2_u4u8_prequant_gdn_conv_rN(
                wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, k_heads, v_heads,
                snap_past, snap_stride, sn_p, stream)) {
            return true;
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_gdn_conv_sibling_tree_armed_match(rows, snap_past, sn_p)) {
        if (rows == 3) {
            imma_mixed2_gdn_conv_gates_sibling_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
                x,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_sibling_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                x,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
        return true;
    }
    if (rows == 3) {
        if (imma_launch_gdn_mixed2_conv_gates_serp_rN(
                3, wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
            return true;
        }
        imma_mixed2_gdn_conv_gates_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        if (imma_launch_gdn_mixed2_conv_gates_serp_rN(
                4, wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
            return true;
        }
        imma_mixed2_gdn_conv_gates_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

template <int R>
static inline bool imma_launch_gdn_mixed2_conv_gates_seqs4_typed(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv, int grp,
    const float* x, float* qkv_gate_out, const float* conv_w,
    const ImmaGdnSeqConv4& sc, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads, cudaStream_t s) {
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
}

bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                      const float* x, int rows, float* qkv_gate_out,
                                      const float* conv_w,
                                      const ImmaGdnSeqConv4& sc,
                                      float* qkv_out,
                                      const float* dt, const float* a,
                                      float* alpha_out, float* beta_out,
                                      int k_heads, int v_heads,
                                      void* stream) {
    if (rows < 2 || rows > 4 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;

    // Validate exact disjoint partition of [0..rows) across sc.n_seq sequences (fail-closed)
    unsigned covered = 0u;
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) grp = 1;
    while (grp > 1 && !((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) --grp;

    auto s = static_cast<cudaStream_t>(stream);
    if (rows == 2) {
        return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<2>(
            wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
    }
    if (rows == 3) {
        return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<3>(
            wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
    }
    return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<4>(
        wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
        dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
}

bool imma_quant_compact_u8_gdn_scratch(const float* x, int n_in, int rows,
                                       void* stream, ImmaCompactX* out_cx) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kMaxGdnScratchRows = 16;
#else
    constexpr int kMaxGdnScratchRows = 8;
#endif
    if (!x || !stream || !out_cx || n_in != 2048 || rows < 1 || rows > kMaxGdnScratchRows) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* sb = imma_repack_gdn_cx_scratch(dev, static_cast<cudaStream_t>(stream));
    if (!sb) return false;
    return imma_quant_compact_u8(x, nullptr, n_in, rows, sb, kRepackGdnCxScratchBytes, stream, out_cx);
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static bool imma_pack_gdn_seq_conv8_groups(const ImmaGdnSeqConv8& sc, int rows,
                                           ImmaGdnSeqConv8Groups* out_groups) noexcept {
    if (!out_groups || rows < 2 || rows > 16 || sc.n_seq < 1 || sc.n_seq > 8) return false;

    unsigned covered = 0u;
    float* seen_past[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = sc.first[i];
        const int c = sc.rows[i];
        float* p = sc.past[i];
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
        order[i] = i;
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    // Sort sequences by ascending first row so group partitioning follows strict contiguous sequence boundaries.
    bool reordered = false;
    for (int i = 1; i < sc.n_seq; ++i) {
        const int key = order[i];
        const int key_f = sc.first[key];
        int j = i - 1;
        while (j >= 0 && sc.first[order[j]] > key_f) {
            order[j + 1] = order[j];
            --j;
            reordered = true;
        }
        order[j + 1] = key;
    }
    if (sc.d_parity != nullptr && reordered) return false;

    ImmaGdnSeqConv8Groups groups{};
    auto push_seq = [](ImmaGdnSeqConv4& dst, int loc_f, int c, float* past_p, float* snap_p) -> bool {
        const int idx = dst.n_seq;
        if (idx < 0 || idx >= 4) return false;
        if (idx == 0)      { dst.first0 = loc_f; dst.rows0 = c; dst.past0 = past_p; dst.snap0 = snap_p; }
        else if (idx == 1) { dst.first1 = loc_f; dst.rows1 = c; dst.past1 = past_p; dst.snap1 = snap_p; }
        else if (idx == 2) { dst.first2 = loc_f; dst.rows2 = c; dst.past2 = past_p; dst.snap2 = snap_p; }
        else               { dst.first3 = loc_f; dst.rows3 = c; dst.past3 = past_p; dst.snap3 = snap_p; }
        ++dst.n_seq;
        return true;
    };

    bool in_grp1 = false;
    for (int k = 0; k < sc.n_seq; ++k) {
        const int idx = order[k];
        const int f = sc.first[idx];
        const int c = sc.rows[idx];
        float* p = sc.past[idx];
        float* sn = sc.snap[idx];
        if (!in_grp1 && groups.grp0.n_seq < 4 && groups.grp_rows0 + c <= 8) {
            if (groups.grp0.n_seq == 0) {
                if (f != 0) return false;
                groups.row_base0 = 0;
            } else if (f != groups.row_base0 + groups.grp_rows0) {
                return false;
            }
            const int loc_f = f - groups.row_base0;
            if (loc_f < 0 || loc_f + c > 8) return false;
            if (!push_seq(groups.grp0, loc_f, c, p, sn)) return false;
            groups.grp_rows0 += c;
        } else {
            in_grp1 = true;
            if (groups.grp1.n_seq >= 4 || groups.grp_rows1 + c > 8) return false;
            if (groups.grp1.n_seq == 0) {
                if (f != groups.row_base0 + groups.grp_rows0) return false;
                groups.row_base1 = f;
            } else if (f != groups.row_base1 + groups.grp_rows1) {
                return false;
            }
            const int loc_f = f - groups.row_base1;
            if (loc_f < 0 || loc_f + c > 8) return false;
            if (!push_seq(groups.grp1, loc_f, c, p, sn)) return false;
            groups.grp_rows1 += c;
        }
    }
    if (groups.grp0.n_seq <= 0 || groups.grp_rows0 + groups.grp_rows1 != rows) return false;
    groups.n_groups = (groups.grp1.n_seq > 0) ? 2 : 1;
    if (sc.d_parity != nullptr) {
        groups.grp0.d_parity = sc.d_parity;
        if (groups.grp1.n_seq > 0) {
            groups.grp1.d_parity = sc.d_parity + groups.grp0.n_seq;
        }
    }
    *out_groups = groups;
    return true;
}
#endif // STRATA_USE_HIP || __HIP_PLATFORM_AMD__

bool imma_mixed2_u4u8_prequant_gdn_conv_seqs8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv8& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    const int rows = cx.rows;
    if (rows < 2 || rows > 16 || cx.n_in != 2048 || sc.n_seq < 1 || sc.n_seq > 8) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0) return false;

    ImmaGdnSeqConv8Groups groups{};
    if (!imma_pack_gdn_seq_conv8_groups(sc, rows, &groups)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(unsigned(nb_wqkv + 1), unsigned(groups.n_groups));
    const int max_grp_rows =
        (groups.n_groups > 1 && groups.grp_rows1 > groups.grp_rows0) ? groups.grp_rows1 : groups.grp_rows0;
    if (max_grp_rows <= 4) {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<4><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, groups, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, groups, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
#else
    (void)wqkv; (void)ba; (void)cx; (void)qkv_gate_out; (void)conv_w; (void)sc;
    (void)qkv_out; (void)dt; (void)a; (void)alpha_out; (void)beta_out;
    (void)k_heads; (void)v_heads; (void)stream;
    return false;
#endif
}

bool imma_mixed2_u4u8_prequant_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv4& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (cx.rows < 2 || cx.rows > 8 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    ImmaGdnSeqConv8 sc8{};
    sc8.n_seq = sc.n_seq;
    sc8.d_parity = sc.d_parity;
    if (sc.n_seq > 0) { sc8.first[0] = sc.first0; sc8.rows[0] = sc.rows0; sc8.past[0] = sc.past0; sc8.snap[0] = sc.snap0; }
    if (sc.n_seq > 1) { sc8.first[1] = sc.first1; sc8.rows[1] = sc.rows1; sc8.past[1] = sc.past1; sc8.snap[1] = sc.snap1; }
    if (sc.n_seq > 2) { sc8.first[2] = sc.first2; sc8.rows[2] = sc.rows2; sc8.past[2] = sc.past2; sc8.snap[2] = sc.snap2; }
    if (sc.n_seq > 3) { sc8.first[3] = sc.first3; sc8.rows[3] = sc.rows3; sc8.past[3] = sc.past3; sc8.snap[3] = sc.snap3; }
    return imma_mixed2_u4u8_prequant_gdn_conv_seqs8(
        wqkv, ba, cx, qkv_gate_out, conv_w, sc8,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
#else
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    const int rows = cx.rows;
    if (rows < 2 || rows > 8 || cx.n_in != 2048 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0) return false;

    unsigned covered = 0u;
    float* seen_past[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    if (imma_musa_gdn_slc_direct_enabled()) {
        if (rows <= 4) {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<8><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        }
    } else if (rows <= 4) {
        if (rows <= 2 && imma_gdn_seqs4_r2_enabled()) {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<2><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        } else {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, rows,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
        }
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, rows,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
#endif
}

bool imma_mixed2_u4u8_inline_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                            const float* x, int rows, float* qkv_gate_out,
                                            const float* conv_w,
                                            const ImmaGdnSeqConv4& sc,
                                            float* qkv_out,
                                            const float* dt, const float* a,
                                            float* alpha_out, float* beta_out,
                                            int k_heads, int v_heads,
                                            void* stream) {
    if (imma_musa_gdn_inline_0shfl_mode() < 2) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    if (rows < 1 || rows > 4 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;

    unsigned covered = 0u;
    float* seen_past[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x, rows,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    return true;
}

bool imma_u8_decode(const ImmaU8Meta& w, const float* x, float* y, int rows, void* stream,
                    void* x_scratch, size_t x_scratch_bytes,
                    const ImmaU8Meta* w2, float* y2, const void* xq,
                    float scale1, float scale2) {
    if (!w.base || (!x && !xq) || !y || rows < 1 || rows > 32 || !x_scratch) return false;
    // Wave F4/F5.1/J2: Single-matrix inline 8 KiB/row FP32 quant for rows in {1..4}, n_in==2048.
    // For rows in {3, 4}, restrict to small matrices (n_pad <= 512, <= 8 CTAs, e.g. idx_k_proj) so large
    // projections use 1x fast_quant + Native IMMA Tensor Core m16n8k16 instead of redundant inline quant.
    if (rows >= 1 && rows <= 4 && !xq && x && !w2 && w.n_in == 2048 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        if ((n_pad & 63) == 0 && n_pad >= w.n_out && (rows <= 2 || n_pad <= 512)) {
            auto st = static_cast<cudaStream_t>(stream);
            if (rows == 1) {
                imma_u8_c64_fw256_inline_q2048_r1_kernel<<<unsigned(n_pad >> 6), 256, 0, st>>>(
                    w.base, w.scales_off, w.wsums_off, x, y, w.n_out, scale1);
            } else if (rows == 2) {
                imma_u8_c64_fw256_inline_q2048_rN_kernel<2><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                    w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
            } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                constexpr bool u8_fw256_sn8_on = true;
#else
                constexpr bool u8_fw256_sn8_on = false;
#endif
                if (u8_fw256_sn8_on && n_pad == 64) {
                    imma_u8_c64_fw256_inline_q2048_r4_sn8_sk8_kernel<<<unsigned(n_pad >> 3), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                } else {
                    imma_u8_c64_fw256_inline_q2048_rN_kernel<4><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                }
            }
            return true;
        }
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    if (!imma_u8_decode_prequant(w, cx, y, stream, scale1)) return false;
    if (w2 && y2 && w2->base && w2->n_in == w.n_in) {
        if (!imma_u8_decode_prequant(*w2, cx, y2, stream, scale2)) return false;
    }
    return true;
}

bool imma_u8_decode_mixed(const ImmaU8Meta* const* ws, float* const* ys, int count,
                          const float* x, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq,
                          const float* out_scales) {
    if (!ws || !ys || count < 1 || count > 8 || (!x && !xq) || rows < 1 || rows > 32 || !x_scratch) {
        return false;
    }
    const int k = ws[0] ? ws[0]->n_in : 0;
    if (k < kImmaGroupK || k > kImmaMaxK || (k % kImmaGroupK) != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (!ws[i] || !ws[i]->base || !ys[i] || ws[i]->n_in != k) return false;
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, k, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    for (int i = 0; i < count; ++i) {
        if (!imma_u8_decode_prequant(*ws[i], cx, ys[i], stream, out_scales ? out_scales[i] : 1.0f)) return false;
    }
    return true;
}

bool imma_u8_prefill_multi(const ImmaU8Meta* const* ws, float* const* ys, int count,
                           const float* x, int rows, void* scratch, size_t scratch_bytes,
                           void* stream, const float* out_scales) {
    if (!ws || !ys || count < 1 || count > 8 || !x || !scratch || !stream || rows < 1) return false;
    const int k = ws[0] ? ws[0]->n_in : 0;
    if (k < kImmaGroupK || k > kImmaMaxK || (k % kImmaGroupK) != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (!ws[i] || !ws[i]->base || !ys[i] || ws[i]->n_in != k) return false;
    }

#if defined(__MUSA_BUILD__)
    const size_t need = imma_u8_x_scratch_bytes(k, rows);
    if (need == 0 || need > scratch_bytes) return false;

    const int n_b64 = (rows + 63) / 64;
    const size_t codes_b = imma_align16(size_t(n_b64 * 64) * size_t(k));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));

    auto* base = static_cast<uint8_t*>(scratch);
    auto* x64 = reinterpret_cast<uint4*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);

    auto s = static_cast<cudaStream_t>(stream);
    quantize_x_perrow_pack_kernel<true><<<n_b64 * 64, 256, 0, s>>>(
        x, nullptr, 0, x64, x_scales, x_sums, k, rows);

    for (int i = 0; i < count; ++i) {
        launch_prefill_one(*ws[i], x64, x_scales, x_sums, ys[i],
                           out_scales ? out_scales[i] : 1.0f, rows, s);
    }
#else
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, nullptr, k, rows, scratch, scratch_bytes, stream, &cx)) return false;
    auto s = static_cast<cudaStream_t>(stream);
    const bool use_sx = (k <= 4096);
    for (int i = 0; i < count; ++i) {
        const ImmaU8Meta& w = *ws[i];
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w64 = reinterpret_cast<const uint4*>(wb);
        const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        const float oscale = out_scales ? out_scales[i] : 1.0f;
        if (rows == 1) {
            if (n_pad >= 2048) {
                if (use_sx) {
                    imma_u8_c64_fw_r1_kernel<256, true><<<n_pad / 64, 256, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                } else {
                    imma_u8_c64_fw_r1_kernel<256, false><<<n_pad / 64, 256, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                }
            } else {
                if (use_sx) {
                    imma_u8_c64_fw_r1_kernel<128, true><<<n_pad / 32, 128, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                } else {
                    imma_u8_c64_fw_r1_kernel<128, false><<<n_pad / 32, 128, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                }
            }
        } else {
            launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                                  ys[i], oscale, w.n_out, n_pad, k, rows, s);
        }
    }
#endif

    if (const auto err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "grouped-moe: imma_u8_prefill: %s\n", cudaGetErrorString(err));
        std::abort();
    }
    return true;
}

bool imma_u8_prefill(const ImmaU8Meta& w, const float* x, float* y, int rows,
                     void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    const ImmaU8Meta* wp = &w;
    float* yp = y;
    return imma_u8_prefill_multi(&wp, &yp, 1, x, rows, scratch, scratch_bytes, stream, &out_scale);
}

// =============================================================================
// Wave M6-C: 1-Launch Zero-Barrier QSA Mixed3/4 Projection + q4_prep_5in1 Fusion
// (rows in {1, 2}, 87/86-CTA U8-first, Pass-Outer 2-Pass, 2,080 B static SMEM,
//  0-LMEM, 0-atomic, 0-ballot, 0-ULP bit-exact vs 2-kernel path)
// =============================================================================
namespace {

constexpr float kQsaInvSqrt128 = 0.08838834764831845f;
constexpr float kQsaRmsStepMult = 0.3356f;

__device__ __constant__ int8_t kQsaSign1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
__device__ __constant__ int8_t kQsaSign2[128] = {
  1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
  1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};

__device__ __forceinline__ int qsa_quantize_s4(float y, float stored_scale) {
    const float mag = fminf(fabsf(y) / stored_scale, 7.0f);
    const int q = min(7, __float2int_rn(mag));
    return (y < 0.0f) ? -q : q;
}

// Wave M8-A: Slim kernel-internal parameter carrier (252 B vs 392 B ImmaQsaMixedPrepDesc -> -35 SGPR,
// zero changes to host ImmaQsaMixedPrepDesc ABI in imma_repack.hpp!).
struct QsaMatSlim {
    const void* base;
    uint32_t scales_off;
    uint32_t wsums_off;
    float out_scale;
    uint32_t is_u4;
};

struct QsaKernelArgs {
    QsaMatSlim wq, wk, wv, widx;
    const float* x;
    float* qg_out;
    float* q_out;
    const float* q_norm;
    const float* k_norm;
    uint8_t* k_codes;
    uint16_t* k_scales;
    uint8_t* v_codes;
    uint16_t* v_scales;
    const float* idx_k_norm;
    float* idx_raw_ring;
    float* idx_pool;
    const long long* at;
    uint16_t* hot_k;
    uint16_t* hot_v;
    long long pos;
    long long turn0;
    float theta_scale;
    float eps;
    uint32_t cfg; // bit 0: has_idx, bits 1..3: idx_pool_fmt, bits 8..15: idx_block, bits 16..31: n_rot
};

