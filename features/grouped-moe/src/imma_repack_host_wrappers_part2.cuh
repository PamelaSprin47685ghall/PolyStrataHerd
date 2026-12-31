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
#include "imma_repack_hw2_part1.cuh"
#include "imma_repack_hw2_part2.cuh"
#include "imma_repack_hw2_part3.cuh"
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
