#if defined(HERD_IMMA_REPACK_ENGINE)
// Zero-fence Qwen4 Gated Residual decode finish (rows 1..8):
// Upstream q4_gr_down_silu_quant(..., QUANT=true) and q4_gr_up_gate_mean_quant(..., QUANT=true)
// synchronize across CTAs with 2x __threadfence() + atomicAdd(), causing L2 flush stalls.
// When IMMA repack is active, dispatch fused U4/U8 GR kernels; on HIP default-OFF, passthrough.
void q4_gr_finish(Qwen4* e, const Qwen4::GrWeights& w, bool q_first,
                  float* out_mixed, void* out_xq, float* out_inj, int n,
                  const gm::ImmaCompactX* pre_cx_xn = nullptr) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
        return;
    }
#endif
    g_moe_xn_cache.valid = false;
    auto make_gr_desc = [](const Dev& d, gm::ImmaGrMatDesc* out) noexcept -> bool {
        if (!d.p || !out) return false;
        if (const auto* u4 = gm::imma_lookup_u4_dense(d.p)) {
            if (u4->asym_group != 0) return false;
            out->base = u4->base;
            out->scales_off = u4->scales_off;
            out->wsums_off = u4->wsums_off;
            out->n_in = u4->n_in;
            out->n_out = u4->n_out;
            out->n_out_padded = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
            out->is_u4 = true;
            out->out_scale = d.scale;
            return true;
        }
        if (const auto* u8 = gm::imma_lookup_u8(d.p)) {
            out->base = u8->base;
            out->scales_off = u8->scales_off;
            out->wsums_off = u8->wsums_off;
            out->n_in = u8->n_in;
            out->n_out = u8->n_out;
            out->n_out_padded = (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out;
            out->is_u4 = false;
            out->out_scale = d.scale;
            return true;
        }
        return false;
    };
    auto is_imma_ptr = [](const void* p) noexcept -> bool {
        return p && (gm::imma_lookup_u8(p) != nullptr || gm::imma_lookup_u4_dense(p) != nullptr);
    };

    gm::ImmaGrMatDesc wd{}, wu{};
    const bool fused_inj = (w.down_inject.p != nullptr);
    const bool has_down_imma = fused_inj ? make_gr_desc(w.down_inject, &wd)
                                         : (!w.inject.p && make_gr_desc(w.down, &wd));
    const bool has_up_imma = make_gr_desc(w.up, &wu);

    // Wave F2: 2-launch fused IMMA/DP4A Hyper-Connection GR (rows 1..31):
    //   1) K4-Split (80 CTAs, 0 atomic) hc_down + SiLU(v/hc) + raw inject + inline CompactX(gr_lo_)
    //   2) 64-CTA full-width hc_up + sigmoid(gate)*gr_xn + stream mean (zero gr_gate_ write, kills 80x 1-CTA __shfl!)
    if (n >= 1 && n < 32 && has_down_imma && has_up_imma && e->gr_xn_ && e->gr_lo_ && out_mixed) {
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
        gm::ImmaCompactX lo_cx{};
        if (ds &&
            gm::imma_gr_down_silu_split_compact(wd, e->gr_xn_, e->gr_lo_, out_inj,
                                                e->hc_lr_, e->hc_, fused_inj, n,
                                                ds, work_bytes, e->st_, &lo_cx) &&
            gm::imma_gr_up_gate_mean(wu, lo_cx, e->gr_xn_, out_mixed,
                                     e->n_embd_, e->hc_, n, e->st_)) {
            if (out_xq && e->n_embd_ % 32 == 0) {
                // Poka-Yoke: skip redundant Q8_1 quantization into out_xq ONLY when every downstream
                // consumer of e->xn_ for this exact hc_attn / hc_ffn site is verified IMMA-repacked.
                bool skip_out_xq = false;
                if (out_mixed == e->xn_) {
                    const int il_lo = std::max(0, e->lo_);
                    const int il_hi = std::min<int>(int(e->blocks_.size()), e->hi_);
                    for (int il = il_lo; il < il_hi; ++il) {
                        const auto& B = e->blocks_[size_t(il)];
                        if (&B.hc_attn == &w) {
                            if (B.gdn) {
                                skip_out_xq =
                                    (!B.wqkv_gate.p || is_imma_ptr(B.wqkv_gate.p)) &&
                                    (!B.wqkv.p || is_imma_ptr(B.wqkv.p)) &&
                                    (!B.wz.p || is_imma_ptr(B.wz.p)) &&
                                    (!B.beta_alpha.p || is_imma_ptr(B.beta_alpha.p)) &&
                                    (!B.alpha.p || is_imma_ptr(B.alpha.p)) &&
                                    (!B.beta.p || is_imma_ptr(B.beta.p));
                            } else {
                                skip_out_xq =
                                    (!B.wq.p || is_imma_ptr(B.wq.p)) &&
                                    (!B.wk.p || is_imma_ptr(B.wk.p)) &&
                                    (!B.wv.p || is_imma_ptr(B.wv.p)) &&
                                    (!B.idx_q_proj.p || is_imma_ptr(B.idx_q_proj.p)) &&
                                    (!B.idx_k_proj.p || is_imma_ptr(B.idx_k_proj.p));
                            }
                            break;
                        }
                        if (&B.hc_ffn == &w && il < int(e->layers_.size())) {
                            const auto& L = e->layers_[size_t(il)];
                            skip_out_xq =
                                (!L.gate_inp.p || is_imma_ptr(L.gate_inp.p)) &&
                                (!L.sh_gate.p || is_imma_ptr(L.sh_gate.p)) &&
                                (!L.sh_up.p || is_imma_ptr(L.sh_up.p)) &&
                                (!L.sh_down.p || is_imma_ptr(L.sh_down.p)) &&
                                (gm::imma_lookup_u4_experts(e, il) != nullptr);
                            break;
                        }
                    }
                }
                if (!skip_out_xq) {
                    imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
            }
            return;
        }
    }

    if (gm::imma_lookup_u8(w.down_inject.p) || gm::imma_lookup_u8(w.down.p) || gm::imma_lookup_u8(w.up.p) ||
        gm::imma_lookup_u4_dense(w.down_inject.p) || gm::imma_lookup_u4_dense(w.down.p) || gm::imma_lookup_u4_dense(w.up.p)) {
        const bool gr_pf_fuse = gm::imma_rocm_gr_pf_fuse_epilogue_enabled();
        if (gr_pf_fuse && n >= 512 && w.down_inject.p && has_down_imma && has_up_imma &&
            e->gr_xn_ && e->gr_lo_ && e->gr_gate_ &&
            gm::imma_gr_pf_down_silu_up_tiled(wd, wu, e->gr_xn_, e->gr_lo_, out_inj, e->gr_gate_,
                                              e->hc_lr_, e->hc_, fused_inj, n, e->st_, pre_cx_xn)) {
            q4_gr_gate_mean_quant(e->gr_xn_, e->gr_gate_, out_mixed, out_xq, e->n_embd_, e->hc_, n, e->st_);
            return;
        }
        if (w.down_inject.p) {
            e->lin(w.down_inject, e->gr_xn_, e->gr_lo_inj_, n, q_first ? e->q8_ : nullptr);
            q4_gr_split_silu_quant(e->gr_lo_inj_, e->gr_lo_, nullptr, out_inj, e->hc_lr_, e->hc_, n, e->st_);
        } else {
            e->lin(w.down, e->gr_xn_, e->gr_lo_, n, q_first ? e->q8_ : nullptr);
            if (w.inject.p && out_inj)
                e->lin(w.inject, e->gr_xn_, out_inj, n, q_first ? e->q8_ : nullptr);
            q4_gr_silu_quant(e->gr_lo_, nullptr, e->hc_lr_, e->hc_, n, e->st_);
        }
        e->lin(w.up, e->gr_lo_, e->gr_gate_, n, nullptr);
        q4_gr_gate_mean_quant(e->gr_xn_, e->gr_gate_, out_mixed, out_xq, e->n_embd_, e->hc_, n, e->st_);
        return;
    }
    if (n < 1 || n > 8) {
        original_q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
        return;
    }
    auto needs_q8 = [](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16;
    };
    const bool q_up = needs_q8(w.up) && (e->hc_lr_ % 32 == 0);
    void* lo_xq_buf = q_up ? e->q8_ : nullptr;

    bool down_done = false;
    bool down_quantized = false;
    void* const dst_lo_q8 = q_up ? (e->gr_lo_q8_ ? e->gr_lo_q8_ : e->q8_) : nullptr;
    // Wave 12: when w.up runs our zero-shfl q4_gr_up_nofence, skip global lo_xq write so q4_gr_down
    // launches 33 CTAs (saturating all 32 S80 MPs) and q4_gr_up quantizes 1 KiB FP32 gr_lo_ in-SMEM.
    // Inline lo_f32 quantization in q4_gr_up_*_nofence_kernel is MUSA-only; keep false on HIP to prevent
    // dereferencing lo_xq == nullptr.
#if defined(__MUSA_BUILD__)
    const bool up_direct_f32 = q_up && w.up.p && w.up.scale == 1.0f &&
                               ((w.up.type == ggml_q6_K && (e->hc_lr_ % 256) == 0) ||
                                (w.up.type == ggml_q8_0 && (e->hc_lr_ % 32) == 0)) &&
                               e->hc_lr_ > 0 && e->hc_lr_ <= 512 && (e->hc_lr_ % 8) == 0 &&
                               e->hc_ >= 1 && e->hc_ <= 8 && (e->n_embd_ % 32) == 0;
#else
    constexpr bool up_direct_f32 = false;
#endif
    void* const down_lo_q8 = up_direct_f32 ? nullptr : dst_lo_q8;
    if (q_first && e->q8_ && w.down_inject.p && w.down_inject.scale == 1.0f &&
        (!q_up || up_direct_f32 || (dst_lo_q8 && dst_lo_q8 != e->q8_))) {
        down_done = gm::q4_gr_down_nofence((int) w.down_inject.type, w.down_inject.p, e->q8_,
                                           e->gr_lo_, down_lo_q8, out_inj,
                                           e->hc_dim_, e->hc_lr_, e->hc_, true, n, e->st_);
        if (down_done) down_quantized = (down_lo_q8 != nullptr);
    } else if (q_first && e->q8_ && !w.down_inject.p && w.down.p && !w.inject.p &&
               w.down.scale == 1.0f && (!q_up || up_direct_f32 || (dst_lo_q8 && dst_lo_q8 != e->q8_))) {
        down_done = gm::q4_gr_down_nofence((int) w.down.type, w.down.p, e->q8_,
                                           e->gr_lo_, down_lo_q8, nullptr,
                                           e->hc_dim_, e->hc_lr_, e->hc_, false, n, e->st_);
        if (down_done) down_quantized = (down_lo_q8 != nullptr);
    }
    if (!down_done) {
        if (w.down_inject.p && w.down_inject.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down_inject.type, w.down_inject.p,
                                              q_first ? e->q8_ : nullptr, e->gr_xn_,
                                              e->gr_lo_, nullptr, out_inj, nullptr,
                                              e->hc_dim_, e->hc_lr_, e->hc_, true, n, e->st_);
        } else if (!w.down_inject.p && w.down.p && !w.inject.p && w.down.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down.type, w.down.p,
                                              q_first ? e->q8_ : nullptr, e->gr_xn_,
                                              e->gr_lo_, nullptr, nullptr, nullptr,
                                              e->hc_dim_, e->hc_lr_, e->hc_, false, n, e->st_);
        }
    }
    if (down_done) {
        if (q_up && up_direct_f32 && !down_quantized) {
            if (gm::q4_gr_up_nofence((int) w.up.type, w.up.p, nullptr, e->gr_xn_,
                                     out_mixed, out_xq, e->n_embd_, e->hc_, e->hc_lr_, n, e->st_,
                                     e->gr_lo_)) {
                return;
            }
        }
        if (q_up) {
            if (!down_quantized)
                imma_quantize_q8_1(e->gr_lo_, dst_lo_q8, e->hc_lr_, n, e->st_);
            lo_xq_buf = dst_lo_q8;
        }
    } else {
        if (w.down_inject.p) {
            e->lin(w.down_inject, e->gr_xn_, e->gr_lo_inj_, n, q_first ? e->q8_ : nullptr);
            q4_gr_split_silu_quant(e->gr_lo_inj_, e->gr_lo_, lo_xq_buf, out_inj, e->hc_lr_, e->hc_, n, e->st_);
        } else {
            e->lin(w.down, e->gr_xn_, e->gr_lo_, n, q_first ? e->q8_ : nullptr);
            if (w.inject.p && out_inj)
                e->lin(w.inject, e->gr_xn_, out_inj, n, (q_first && needs_q8(w.inject)) ? e->q8_ : nullptr);
            q4_gr_silu_quant(e->gr_lo_, lo_xq_buf, e->hc_lr_, e->hc_, n, e->st_);
        }
    }

    if (w.up.p && w.up.scale == 1.0f) {
        if (q_up && lo_xq_buf &&
            gm::q4_gr_up_nofence((int) w.up.type, w.up.p, lo_xq_buf, e->gr_xn_,
                                 out_mixed, out_xq, e->n_embd_, e->hc_, e->hc_lr_, n, e->st_)) {
            return;
        }
        if (q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, lo_xq_buf, e->gr_lo_, e->gr_xn_,
                                     out_mixed, nullptr, nullptr,
                                     e->n_embd_, e->hc_, e->hc_lr_, n, e->st_)) {
            if (out_xq && e->n_embd_ % 32 == 0)
                imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
            return;
        }
    }
    e->lin(w.up, e->gr_lo_, e->gr_gate_, n, lo_xq_buf);
    q4_gr_gate_mean_quant(e->gr_xn_, e->gr_gate_, out_mixed, out_xq, e->n_embd_, e->hc_, n, e->st_);
}

bool q4_gr_should_skip_out_xq(Qwen4* e, const Qwen4::GrWeights& w, float* out_mixed, void* out_xq, int n) noexcept {
    if (!out_xq || (e->n_embd_ % 32) != 0 || n >= 32 || out_mixed != e->xn_) return false;
    auto is_imma_ptr = [](const void* p) noexcept -> bool {
        return p && (gm::imma_lookup_u8(p) != nullptr || gm::imma_lookup_u4_dense(p) != nullptr);
    };
    // Wave L2A: Cover final MTP head collapse (d_hc_head_ -> output.weight) so blk.40 skips dead Q8_1 quant!
    if (&w == &e->d_hc_head_) {
        return is_imma_ptr(e->output_.p);
    }
    auto check_layer = [&](int il) noexcept -> int {
        const auto& B = e->blocks_[size_t(il)];
        if (&B.hc_attn == &w) {
            if (B.gdn) {
                return ((!B.wqkv_gate.p || is_imma_ptr(B.wqkv_gate.p)) &&
                        (!B.wqkv.p || is_imma_ptr(B.wqkv.p)) &&
                        (!B.wz.p || is_imma_ptr(B.wz.p)) &&
                        (!B.beta_alpha.p || is_imma_ptr(B.beta_alpha.p)) &&
                        (!B.alpha.p || is_imma_ptr(B.alpha.p)) &&
                        (!B.beta.p || is_imma_ptr(B.beta.p))) ? 1 : 0;
            }
            return ((!B.wq.p || is_imma_ptr(B.wq.p)) &&
                    (!B.wk.p || is_imma_ptr(B.wk.p)) &&
                    (!B.wv.p || is_imma_ptr(B.wv.p)) &&
                    (!B.idx_q_proj.p || is_imma_ptr(B.idx_q_proj.p)) &&
                    (!B.idx_k_proj.p || is_imma_ptr(B.idx_k_proj.p))) ? 1 : 0;
        }
        if (&B.hc_ffn == &w && il < int(e->layers_.size())) {
            const auto& L = e->layers_[size_t(il)];
            return ((!L.gate_inp.p || is_imma_ptr(L.gate_inp.p)) &&
                    (!L.sh_gate.p || is_imma_ptr(L.sh_gate.p)) &&
                    (!L.sh_up.p || is_imma_ptr(L.sh_up.p)) &&
                    (!L.sh_down.p || is_imma_ptr(L.sh_down.p)) &&
                    (gm::imma_lookup_u4_experts(e, il) != nullptr)) ? 1 : 0;
        }
        return -1;
    };
    const int il_lo = std::max(0, e->lo_);
    const int il_hi = std::min<int>(int(e->blocks_.size()), e->hi_);
    for (int il = il_lo; il < il_hi; ++il) {
        const int r = check_layer(il);
        if (r >= 0) return r != 0;
    }
    // Wave L2A: Also cover blk.40 (il == e->n_layer_) for MTP draft_step (eliminates 2 more dead quantize_q8_1!).
    if (e->draft_ && e->n_layer_ >= 0 && e->n_layer_ < int(e->blocks_.size())) {
        const int r = check_layer(e->n_layer_);
        if (r >= 0) return r != 0;
    }
    return false;
}

bool q4_gr_make_desc(const Dev& d, gm::ImmaGrMatDesc* out) noexcept {
    if (!d.p || !out) return false;
    if (const auto* u4 = gm::imma_lookup_u4_dense(d.p)) {
        if (u4->asym_group != 0) return false;
        out->base = u4->base;
        out->scales_off = u4->scales_off;
        out->wsums_off = u4->wsums_off;
        out->n_in = u4->n_in;
        out->n_out = u4->n_out;
        out->n_out_padded = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
        out->is_u4 = true;
        out->out_scale = d.scale;
        out->smooth_off = u4->smooth_off;
        return true;
    }
    if (const auto* u8 = gm::imma_lookup_u8(d.p)) {
        out->base = u8->base;
        out->scales_off = u8->scales_off;
        out->wsums_off = u8->wsums_off;
        out->n_in = u8->n_in;
        out->n_out = u8->n_out;
        out->n_out_padded = (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out;
        out->is_u4 = false;
        out->out_scale = d.scale;
        out->smooth_off = 0u;
        return true;
    }
    return false;
}

// Wave F3: 3-launch end-to-end fused Hyper-Connection GR (q4_gr_norm_compact_musa ->
// k4_seg_partial -> finish_up_gate_mean), eliminating BOTH 81x fast_quant_compact_u8(8192)
// AND 81x imma_gr_down_k4_finish_silu_quant_kernel (-162 Graph nodes!).
bool q4_gr_try_seg_fused(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                         const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj,
                         int n, bool write_prev, int tp2_attn_ar_rank = -1,
                         int tp3_attn_ar_rank = -1) {
    if (!e || n < 1 || n >= 32 || e->n_embd_ != 2048 || e->hc_ != 4 ||
        e->hc_lr_ < 16 || e->hc_lr_ > 256 || !e->gr_xn_ || !out_mixed || !w.norm.p) {
        return false;
    }
    const bool fused_inj = (w.down_inject.p != nullptr);
    const Dev& d_down = fused_inj ? w.down_inject : w.down;
    const auto* u4_down_asym = d_down.p ? gm::imma_lookup_u4_dense(d_down.p) : nullptr;
    const auto* u4_up_asym = w.up.p ? gm::imma_lookup_u4_dense(w.up.p) : nullptr;
    const bool has_asym_any =
        (u4_down_asym && u4_down_asym->asym_group != 0) ||
        (u4_up_asym && u4_up_asym->asym_group != 0);
    if (has_asym_any) {
        const bool both_asym =
            u4_down_asym && u4_up_asym &&
            u4_down_asym->asym_group != 0 && u4_up_asym->asym_group != 0 &&
            (fused_inj || !w.inject.p);
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
        if (both_asym && ds && n >= 1 && n <= 16 && e->gr_lo_) {
            auto to_asym_desc = [](const gm::ImmaU4DenseMeta* m, float sc) noexcept -> gm::ImmaGrAsymDesc {
                const gm::ImmaGrAsymLayout lay = gm::imma_gr_asym_layout(m->n_in, m->n_out, m->asym_group);
                return gm::imma_gr_asym_make_desc(m->base, lay, sc);
            };
            const gm::ImmaGrAsymDesc ad_down = to_asym_desc(u4_down_asym, d_down.scale);
            const gm::ImmaGrAsymDesc ad_up = to_asym_desc(u4_up_asym, w.up.scale);
#if defined(STRATA_USE_HIP)
            // TP3 Link A: Fused Per-Row Attn AllReduce + GR-Prep + skip_prep Down/Up.
            if (tp3_attn_ar_rank >= 0) {
                gm::ImmaGrAsymStage1Ptrs s1{};
                const bool valid_a =
                    write_prev && !e->opt_.dump && block_out && prev_inj &&
                    ((reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) &&
                    block_out != out_mixed &&
                    !(fused_inj && out_inj && prev_inj == out_inj) &&
                    gm::imma_gr_asym_validate_skip_prep(
                        ad_down, ad_up, r_io, static_cast<const float*>(w.norm.p),
                        e->gr_xn_, out_mixed, e->hc_lr_, e->n_embd_, e->hc_, n, fused_inj,
                        ds, work_bytes, e->st_, &s1);
                if (!valid_a) return false;
                if (!gm::sym_tp3_allreduce_gr_prep(
                        tp3_attn_ar_rank, r_io, block_out, prev_inj,
                        static_cast<const float*>(w.norm.p), e->gr_xn_,
                        s1.seg_u32, s1.seg_sc, s1.seg_gsum, s1.seg_xsum,
                        ad_down.group_size, n, e->rms_eps_, e->st_)) {
                    return false;
                }
                if (!gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                        ad_down, ad_up, r_io, nullptr, nullptr, static_cast<const float*>(w.norm.p),
                        e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                        e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, false, fused_inj,
                        nullptr, ds, work_bytes, e->st_, /*skip_prep=*/true)) {
                    throw std::runtime_error(
                        "q4_gr_try_seg_fused: skip_prep GR failed after TP3 Attn-AR+GR-Prep");
                }
                if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                    imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
                return true;
            }
            // Wave R15-A Link A: Fused Per-Row FP16 Attn AllReduce + GR-Prep + skip_prep Down/Up.
            if (tp2_attn_ar_rank >= 0) {
                gm::ImmaGrAsymStage1Ptrs s1{};
                const bool valid_a =
                    write_prev && !e->opt_.dump && block_out && prev_inj &&
                    ((reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) &&
                    block_out != out_mixed &&
                    !(fused_inj && out_inj && prev_inj == out_inj) &&
                    gm::imma_gr_asym_validate_skip_prep(
                        ad_down, ad_up, r_io, static_cast<const float*>(w.norm.p),
                        e->gr_xn_, out_mixed, e->hc_lr_, e->n_embd_, e->hc_, n, fused_inj,
                        ds, work_bytes, e->st_, &s1);
                if (!valid_a) return false;
                if (!gm::sym_tp2_allreduce_gr_prep_f32(
                        tp2_attn_ar_rank, r_io, block_out, prev_inj,
                        static_cast<const float*>(w.norm.p), e->gr_xn_,
                        s1.seg_u32, s1.seg_sc, s1.seg_gsum, s1.seg_xsum,
                        e->n_embd_, e->hc_, n, ad_down.group_size, e->rms_eps_, e->st_)) {
                    return false;
                }
                if (!gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                        ad_down, ad_up, r_io, nullptr, nullptr, static_cast<const float*>(w.norm.p),
                        e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                        e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, false, fused_inj,
                        nullptr, ds, work_bytes, e->st_, /*skip_prep=*/true)) {
                    throw std::runtime_error(
                        "q4_gr_try_seg_fused: skip_prep GR failed after fused Attn-AR+GR-Prep");
                }
                if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                    imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
                return true;
            }
            // TP3 Link B: Fused Per-Row MoE-Combine-AR + Next-Layer GR-Prep + skip_prep Down/Up.
            if (!write_prev &&
                g_pending_moe_combine.valid && g_pending_moe_combine.tp3_rank >= 0 &&
                g_pending_moe_combine.r == r_io && g_pending_moe_combine.rows == n &&
                g_pending_moe_combine.n_embd == e->n_embd_ && g_pending_moe_combine.hc == e->hc_ &&
                g_pending_moe_combine.stream == e->st_ &&
                !(fused_inj && out_inj && g_pending_moe_combine.inject == out_inj)) {
                gm::ImmaGrAsymStage1Ptrs s1{};
                if (gm::imma_gr_asym_validate_skip_prep(
                        ad_down, ad_up, r_io, static_cast<const float*>(w.norm.p),
                        e->gr_xn_, out_mixed, e->hc_lr_, e->n_embd_, e->hc_, n, fused_inj,
                        ds, work_bytes, e->st_, &s1)) {
                    const auto pm = g_pending_moe_combine;
                    g_pending_moe_combine = {};
                    if (gm::sym_tp3_moe_combine_allreduce_gr_prep(
                            pm.tp3_rank, pm.tp3_run_shared, r_io, pm.fo, pm.sg, pm.d, pm.w, pm.ids, pm.inject,
                            static_cast<const float*>(w.norm.p), e->gr_xn_,
                            s1.seg_u32, s1.seg_sc, s1.seg_gsum, s1.seg_xsum,
                            ad_down.group_size, pm.n_used, n, e->rms_eps_, e->st_)) {
                        if (!gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                                ad_down, ad_up, r_io, nullptr, nullptr, static_cast<const float*>(w.norm.p),
                                e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                                e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, false, fused_inj,
                                nullptr, ds, work_bytes, e->st_, /*skip_prep=*/true)) {
                            throw std::runtime_error(
                                "q4_gr_try_seg_fused: skip_prep GR failed after TP3 MoE-Combine-AR+GR-Prep");
                        }
                        if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                            imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                        }
                        return true;
                    }
                    g_pending_moe_combine = pm;
                }
            }
            // Wave R15-A Link B: Fused Per-Row MoE-Combine-AR + Next-Layer GR-Prep + skip_prep Down/Up.
            if (!write_prev &&
                g_pending_moe_combine.valid && g_pending_moe_combine.tp2_rank >= 0 &&
                g_pending_moe_combine.r == r_io && g_pending_moe_combine.rows == n &&
                g_pending_moe_combine.n_embd == e->n_embd_ && g_pending_moe_combine.hc == e->hc_ &&
                g_pending_moe_combine.stream == e->st_ &&
                !(fused_inj && out_inj && g_pending_moe_combine.inject == out_inj)) {
                gm::ImmaGrAsymStage1Ptrs s1{};
                if (gm::imma_gr_asym_validate_skip_prep(
                        ad_down, ad_up, r_io, static_cast<const float*>(w.norm.p),
                        e->gr_xn_, out_mixed, e->hc_lr_, e->n_embd_, e->hc_, n, fused_inj,
                        ds, work_bytes, e->st_, &s1)) {
                    const auto pm = g_pending_moe_combine;
                    g_pending_moe_combine = {};
                    if (gm::sym_tp2_moe_combine_ar_gr_prep(
                            pm.tp2_rank, r_io, pm.fo, pm.sg, pm.d, pm.w, pm.ids, pm.inject,
                            static_cast<const float*>(w.norm.p), e->gr_xn_,
                            s1.seg_u32, s1.seg_sc, s1.seg_gsum, s1.seg_xsum,
                            e->n_embd_, pm.n_used, e->hc_, n, ad_down.group_size,
                            e->rms_eps_, e->st_)) {
                        if (!gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                                ad_down, ad_up, r_io, nullptr, nullptr, static_cast<const float*>(w.norm.p),
                                e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                                e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, false, fused_inj,
                                nullptr, ds, work_bytes, e->st_, /*skip_prep=*/true)) {
                            throw std::runtime_error(
                                "q4_gr_try_seg_fused: skip_prep GR failed after fused MoE-Combine-AR+GR-Prep");
                        }
                        if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                            imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                        }
                        return true;
                    }
                    g_pending_moe_combine = pm;
                }
            }
#endif
            const bool fuse_pending_combine_asym =
                !write_prev && g_pending_moe_combine.can_fuse_local_gr(r_io, n, e->n_embd_, e->hc_, e->st_);
            const int n_embd = e->n_embd_;
            const int hc = e->hc_;
            const int hc_lr = e->hc_lr_;
            const auto pm = g_pending_moe_combine;
            if (n <= 8) {
                if (fuse_pending_combine_asym) {
                    g_pending_moe_combine = {};
                } else {
                    flush_pending_moe_combine();
                }
                bool ok_asym = true;
                for (int r0 = 0; r0 < n; r0 += 8) {
                    const int rn = std::min(8, n - r0);
                    float* r_io_c = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
                    float* gr_xn_c = e->gr_xn_ + size_t(r0) * size_t(hc) * size_t(n_embd);
                    float* gr_lo_c = e->gr_lo_ + size_t(r0) * size_t(hc_lr);
                    float* out_mixed_c = out_mixed + size_t(r0) * size_t(n_embd);
                    float* out_inj_c = out_inj ? (out_inj + size_t(r0) * size_t(hc)) : nullptr;
                    const float* block_out_c = (!fuse_pending_combine_asym && block_out) ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
                    const float* prev_inj_c = (!fuse_pending_combine_asym && prev_inj) ? (prev_inj + size_t(r0) * size_t(hc)) : nullptr;
                    gm::ImmaGrFusedMoeCombine mc{};
                    if (fuse_pending_combine_asym) {
                        mc = gm::ImmaGrFusedMoeCombine{
                            pm.fo ? (pm.fo + size_t(r0) * size_t(n_embd)) : nullptr,
                            pm.sg ? (pm.sg + size_t(r0)) : nullptr,
                            pm.d ? (pm.d + size_t(r0) * size_t(pm.n_used) * size_t(n_embd)) : nullptr,
                            pm.w ? (pm.w + size_t(r0) * size_t(pm.n_used)) : nullptr,
                            pm.inject ? (pm.inject + size_t(r0) * size_t(hc)) : nullptr,
                            pm.n_used};
                    }
                    const bool chunk_ok = gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                        ad_down, ad_up, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                        gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                        hc_lr, n_embd, hc, rn, e->rms_eps_, fuse_pending_combine_asym ? false : write_prev, fused_inj,
                        fuse_pending_combine_asym ? &mc : nullptr, ds, work_bytes, e->st_);
                    if (!chunk_ok) {
                        if (r0 > 0) {
                            std::fprintf(stderr,
                                         "[herd-gr] FATAL: asym GR 2-chunk failed on chunk r0=%d rn=%d (n=%d)\n",
                                         r0, rn, n);
                            std::abort();
                        }
                        if (fuse_pending_combine_asym) g_pending_moe_combine = pm;
                        ok_asym = false;
                        break;
                    }
                }
                if (ok_asym) {
                    if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                        imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                    }
                    return true;
                }
            } else {
                // Wave R6 (HIP) + Wave X19-B / R5-B: single-read R=16 on HIP with 2-chunk 8 + (n-8) fallback.
                flush_pending_moe_combine();
#if defined(STRATA_USE_HIP)
                if (gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                        ad_down, ad_up, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                        e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                        e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, write_prev, fused_inj,
                        nullptr, ds, work_bytes, e->st_)) {
                    if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                        imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                    }
                    return true;
                }
#endif
                const int c0 = 8;
                const int c1 = n - 8;
                const size_t r_off = size_t(c0) * size_t(e->hc_) * size_t(e->n_embd_);
                const size_t m_off = size_t(c0) * size_t(e->n_embd_);
                const size_t i_off = size_t(c0) * size_t(e->hc_);
                const bool ok0 = gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                    ad_down, ad_up, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                    e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                    e->hc_lr_, e->n_embd_, e->hc_, c0, e->rms_eps_, write_prev, fused_inj,
                    nullptr, ds, work_bytes, e->st_);
                const bool ok1 = ok0 && gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                    ad_down, ad_up, r_io + r_off,
                    block_out ? (block_out + m_off) : nullptr,
                    prev_inj ? (prev_inj + i_off) : nullptr,
                    static_cast<const float*>(w.norm.p),
                    e->gr_xn_, e->gr_lo_,
                    out_inj ? (out_inj + i_off) : nullptr,
                    out_mixed + m_off,
                    e->hc_lr_, e->n_embd_, e->hc_, c1, e->rms_eps_, write_prev, fused_inj,
                    nullptr, ds, work_bytes, e->st_);
                if (ok1) {
                    if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                        imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
                    }
                    return true;
                }
                if (ok0 && write_prev) {
                    throw std::runtime_error("q4_gr_try_seg_fused: asymmetric GR chunk 1 failed after chunk 0 mutated r_io");
                }
            }
        }
        // Explicitly return false for n > 16 or fallback so asymmetric GR NEVER enters legacy seg_compact.
        if (tp2_attn_ar_rank >= 0 || tp3_attn_ar_rank >= 0) return false;
        flush_pending_moe_combine();
        return false;
    }
    if (tp2_attn_ar_rank >= 0 || (tp3_attn_ar_rank >= 0 && n != 4)) return false;
    gm::ImmaGrMatDesc wd{}, wu{};
    const bool has_down = fused_inj ? q4_gr_make_desc(w.down_inject, &wd)
                                    : (!w.inject.p && q4_gr_make_desc(w.down, &wd));
    if (!has_down || !q4_gr_make_desc(w.up, &wu)) return false;

    size_t ds_bytes = 0;
    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
#if defined(STRATA_USE_HIP)
    if (ds && n >= 9 && n <= 16 && e->n_embd_ == 2048 && e->hc_ == 4) {
        // Wave X19-B / R5-B: 2-chunk 8 + (n - 8) fused U8 GR for n in [9..16] (avoids seg_compact scratch overflow).
        flush_pending_moe_combine();
        const int c0 = 8;
        const int c1 = n - 8;
        const size_t r_off = size_t(c0) * size_t(e->hc_) * size_t(e->n_embd_);
        const size_t m_off = size_t(c0) * size_t(e->n_embd_);
        const size_t i_off = size_t(c0) * size_t(e->hc_);
        const bool ok0 = gm::imma_gr_fused_norm_down_and_up_gate_mean(
            wd, wu, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
            e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
            e->hc_lr_, e->n_embd_, e->hc_, c0, e->rms_eps_, write_prev, fused_inj,
            nullptr, ds, work_bytes, e->st_);
        const bool ok1 = ok0 && gm::imma_gr_fused_norm_down_and_up_gate_mean(
            wd, wu, r_io + r_off,
            block_out ? (block_out + m_off) : nullptr,
            prev_inj ? (prev_inj + i_off) : nullptr,
            static_cast<const float*>(w.norm.p),
            e->gr_xn_, e->gr_lo_,
            out_inj ? (out_inj + i_off) : nullptr,
            out_mixed + m_off,
            e->hc_lr_, e->n_embd_, e->hc_, c1, e->rms_eps_, write_prev, fused_inj,
            nullptr, ds, work_bytes, e->st_);
        if (ok1) {
            if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
            }
            return true;
        }
        if (ok0 && write_prev) {
            throw std::runtime_error("q4_gr_try_seg_fused: U8 GR chunk 1 failed after chunk 0 mutated r_io");
        }
    }
#endif
    gm::ImmaSegCompactX seg_cx{};
    if (!ds || !gm::imma_carve_seg_compact_x(ds, work_bytes, e->n_embd_, e->hc_, n, &seg_cx)) {
        return false;
    }
    void* part_ptr = static_cast<uint8_t*>(ds) + seg_cx.used_bytes;
    const size_t part_bytes = work_bytes - seg_cx.used_bytes;
    const int n_pad = (wd.n_out_padded > 0) ? wd.n_out_padded : wd.n_out;
    if (n_pad < wd.n_out || gm::imma_align16(size_t(n) * 4u * size_t(n_pad) * sizeof(float)) > part_bytes) {
        return false;
    }
    const bool fuse_pending_combine =
        !write_prev && g_pending_moe_combine.can_fuse_local_gr(r_io, n, e->n_embd_, e->hc_, e->st_);

#if defined(STRATA_USE_HIP)
    const auto& pending = g_pending_moe_combine;
    const bool take_moe = !write_prev && pending.valid && pending.tp3_rank >= 0 && pending.tp2_rank < 0 &&
                          pending.r == r_io && pending.rows == n && pending.n_embd == e->n_embd_ &&
                          pending.hc == e->hc_ && pending.stream == e->st_ && pending.ids;
    if ((tp3_attn_ar_rank >= 0 || take_moe) && n == 4 &&
        !e->opt_.dump && e->rows_of_ &&
        e->n_rows_of_ == 4 && e->rows_of_[0].snap && e->rows_of_[2].snap &&
        e->rows_of_[0].snap != e->rows_of_[2].snap && !e->rows_of_[1].snap && !e->rows_of_[3].snap &&
        e->rows_of_[0].seq == e->rows_of_[1].seq && e->rows_of_[2].seq == e->rows_of_[3].seq &&
        e->rows_of_[0].seq != e->rows_of_[2].seq) {
        gm::RocmTp3GrU8 ar{};
        ar.moe = take_moe;
        ar.rank = take_moe ? pending.tp3_rank : tp3_attn_ar_rank;
        ar.inject = take_moe ? pending.inject : prev_inj;
        ar.ao = const_cast<float*>(block_out);
        if (take_moe) {
            ar.run_shared = pending.tp3_run_shared;
            ar.fo = pending.fo;
            ar.sg = pending.sg;
            ar.d = pending.d;
            ar.w = pending.w;
            ar.ids = pending.ids;
            ar.n_used = pending.n_used;
        }
        const auto* tp = gm::sym_tp3_lookup_stream(e->st_);
        gm::ImmaGrFusedMoeCombine source{};
        source.tp3 = &ar;
        if (tp && tp->rank == ar.rank && (!take_moe || tp->geom.run_shared == ar.run_shared) &&
            gm::imma_gr_fused_norm_down_and_up_gate_mean(
                wd, wu, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                e->gr_xn_, e->gr_lo_, out_inj, out_mixed, e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_,
                write_prev, fused_inj, &source, ds, work_bytes, e->st_)) {
            if (take_moe) g_pending_moe_combine = {};
            if (out_xq && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n))
                imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
            return true;
        }
    }
    // Attention fallback must reduce ao before the caller can enter ordinary GR.
    if (tp3_attn_ar_rank >= 0) return false;
#endif
    // Wave H1b/c/d/J3 + Wave X8-C + Wave X10-A + Wave X19-B + Wave X22-C: Full-fused GR for rows in 1..16
    // (1..8 single pass; 9..16 single-launch 2-half fast path by default, with 2-chunk 8+(n-8) fallback).
    if (ds && n >= 1 && n <= 16 && e->n_embd_ == 2048 && e->hc_ == 4) {
        static const bool p4_meta = []() { const char* v = ::herd::env_str("HERD_MUSA_PROFILE_STAGE"); return v && v[0] == '4' && v[1] == '\0'; }();
        if (p4_meta) {
            static std::atomic<int> gr_meta_once{0};
            if (gr_meta_once.fetch_add(1, std::memory_order_relaxed) == 0) {
                std::fprintf(stderr, "[herd-gr-meta] path=u8_fused hc_lr=%d wd(%d->%d pad=%d u4=%d) wu(%d->%d u4=%d) n=%d fused_inj=%d write_prev=%d fuse_comb=%d\n",
                             e->hc_lr_, wd.n_in, wd.n_out, wd.n_out_padded, int(wd.is_u4),
                             wu.n_in, wu.n_out, int(wu.is_u4), n, int(fused_inj), int(write_prev), int(fuse_pending_combine));
            }
        }
        const int n_embd = e->n_embd_;
        const int hc = e->hc_;
        const int hc_lr = e->hc_lr_;
        const auto pm = g_pending_moe_combine;
        if (fuse_pending_combine) {
            g_pending_moe_combine = {};
        } else {
            flush_pending_moe_combine();
        }
        bool ok_u8 = false;
        if (n >= 9) {
            const bool wp_all = fuse_pending_combine ? false : write_prev;
            const float* block_out_all = (!fuse_pending_combine && block_out) ? block_out : nullptr;
            const float* prev_inj_all = (!fuse_pending_combine && prev_inj) ? prev_inj : nullptr;
            gm::ImmaGrFusedMoeCombine mc_all{};
            if (fuse_pending_combine) {
                mc_all = gm::ImmaGrFusedMoeCombine{pm.fo, pm.sg, pm.d, pm.w, pm.inject, pm.n_used};
            }
            ok_u8 = gm::imma_gr_r16_single_launch_norm_down_and_up_gate_mean(
                wd, wu, r_io, block_out_all, prev_inj_all, static_cast<const float*>(w.norm.p),
                e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                hc_lr, n_embd, hc, n, e->rms_eps_, wp_all, fused_inj,
                fuse_pending_combine ? &mc_all : nullptr, ds, work_bytes, e->st_);
        }
        if (!ok_u8) {
            ok_u8 = true;
            for (int r0 = 0; r0 < n; r0 += 8) {
            const int rn = std::min(8, n - r0);
            float* r_io_c = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
            float* gr_xn_c = e->gr_xn_ + size_t(r0) * size_t(hc) * size_t(n_embd);
            float* gr_lo_c = e->gr_lo_ + size_t(r0) * size_t(hc_lr);
            float* out_mixed_c = out_mixed + size_t(r0) * size_t(n_embd);
            float* out_inj_c = out_inj ? (out_inj + size_t(r0) * size_t(hc)) : nullptr;
            const float* block_out_c = (!fuse_pending_combine && block_out) ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
            const float* prev_inj_c = (!fuse_pending_combine && prev_inj) ? (prev_inj + size_t(r0) * size_t(hc)) : nullptr;
            gm::ImmaGrFusedMoeCombine mc{};
            if (fuse_pending_combine) {
                mc = gm::ImmaGrFusedMoeCombine{
                    pm.fo ? (pm.fo + size_t(r0) * size_t(n_embd)) : nullptr,
                    pm.sg ? (pm.sg + size_t(r0)) : nullptr,
                    pm.d ? (pm.d + size_t(r0) * size_t(pm.n_used) * size_t(n_embd)) : nullptr,
                    pm.w ? (pm.w + size_t(r0) * size_t(pm.n_used)) : nullptr,
                    pm.inject ? (pm.inject + size_t(r0) * size_t(hc)) : nullptr,
                    pm.n_used};
            }
            const bool wp_c = fuse_pending_combine ? false : write_prev;
            const gm::ImmaGrFusedMoeCombine* mc_p = fuse_pending_combine ? &mc : nullptr;
            // §7.17.1 真机隔离：GR R8 IMMA rows 2..4 回退（b2 -5.49、b4 -7.34 tok/s），rows=8 大赢（+3.39）；门槛收窄至 rn>=5（§7.17.3 待办2）。
            const bool r8_imma_ok = rn >= 5 && rn <= 8 && !wd.is_u4 && !wu.is_u4 &&
                gm::imma_gr_r8_imma_norm_down_and_up_gate_mean(
                    wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                    gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                    hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                    mc_p, ds, work_bytes, e->st_);
            const bool chunk_ok = r8_imma_ok || gm::imma_gr_fused_norm_down_and_up_gate_mean(
                wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                mc_p, ds, work_bytes, e->st_);
            if (!chunk_ok) {
                if (r0 > 0) {
                    std::fprintf(stderr,
                                 "[herd-gr] FATAL: U8 GR 2-chunk failed on chunk r0=%d rn=%d (n=%d)\n",
                                 r0, rn, n);
                    std::abort();
                }
                if (fuse_pending_combine) g_pending_moe_combine = pm;
                ok_u8 = false;
                break;
            }
            }
        }
        if (ok_u8) {
            if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
            }
            return true;
        }
    }

    const uint16_t* wd_smooth =
        (wd.smooth_off != 0u) ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(wd.base) + wd.smooth_off)
                              : nullptr;
    if (fuse_pending_combine) {
        const auto pm = g_pending_moe_combine;
        g_pending_moe_combine = {};
        if (!gm::q4_moe_combine_gr_norm_compact_musa(
                r_io, pm.fo, pm.sg, pm.d, pm.w, pm.inject, static_cast<const float*>(w.norm.p),
                e->gr_xn_, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums,
                e->n_embd_, pm.n_used, e->hc_, n, e->rms_eps_, e->st_, wd_smooth)) {
            g_pending_moe_combine = pm;
            flush_pending_moe_combine();
            return false;
        }
    } else {
        flush_pending_moe_combine();
        if (!gm::q4_gr_norm_compact_musa(r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                                         e->gr_xn_, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums,
                                         e->n_embd_, e->hc_, n, e->rms_eps_, write_prev, e->st_, wd_smooth)) {
            return false;
        }
    }
    if (!gm::imma_gr_down_k4_seg_and_up_gate_mean(wd, wu, seg_cx, e->gr_xn_, e->gr_lo_, out_inj,
                                                  out_mixed, e->hc_lr_, e->n_embd_, e->hc_,
                                                  fused_inj, part_ptr, part_bytes, e->st_)) {
        return false;
    }
    if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
        imma_quantize_q8_1(out_mixed, out_xq, e->n_embd_, n, e->st_);
    }
    return true;
}

#if defined(STRATA_USE_HIP)
static void flush_pending_pf_moe_ar_gr_norm() {
    if (!g_pending_pf_moe_ar_gr_norm.active) return;
    const PendingPfMoeArGrNorm p = g_pending_pf_moe_ar_gr_norm;
    g_pending_pf_moe_ar_gr_norm = {};
    const int pf_ar_idx = tp3_pp_prof_begin(p.rank, kTp3ProfMoeAr, p.stream);
    tp3_kl_probe_routed(p.rank, p.layer, "pending_flush", p.d_buf, p.ids, p.wts,
                        p.n_embd, p.n_used, p.rows, p.stream);
    const bool ok = gm::sym_tp3_moe_sum_allreduce_f32(
        p.rank, p.d_buf, p.ids, p.wts, p.fo, p.n_embd, p.n_used, p.rows, p.stream, p.layer);
    if (ok) tp3_kl_probe_vec("ar_post", p.rank, p.layer, "pending_flush", p.fo, p.rows, p.n_embd, p.stream);
    tp3_pp_prof_end(p.rank, kTp3ProfMoeAr, pf_ar_idx, p.stream);
    if (!ok) {
        throw std::runtime_error("flush_pending_pf_moe_ar_gr_norm: sym_tp3_moe_sum_allreduce_f32 failed");
    }
    if (p.q4_gr_write_seen && original_q4_gr_write) {
        original_q4_gr_write(p.r, p.fo, p.inject, p.n_embd, p.hc, p.rows, p.stream);
    }
}

void q4_gr_write_seam(float* r, const float* block_out, const float* inject,
                      int n_embd, int hc, int rows, void* stream) {
    if (g_pending_pf_moe_ar_gr_norm.active && !g_pending_pf_moe_ar_gr_norm.q4_gr_write_seen &&
        block_out == g_pending_pf_moe_ar_gr_norm.fo &&
        stream == g_pending_pf_moe_ar_gr_norm.stream &&
        rows == g_pending_pf_moe_ar_gr_norm.rows &&
        n_embd == g_pending_pf_moe_ar_gr_norm.n_embd &&
        hc == 4 && r && inject) {
        g_pending_pf_moe_ar_gr_norm.r = r;
        g_pending_pf_moe_ar_gr_norm.inject = inject;
        g_pending_pf_moe_ar_gr_norm.hc = hc;
        g_pending_pf_moe_ar_gr_norm.q4_gr_write_seen = true;
        return;
    }
    flush_pending_pf_moe_ar_gr_norm();
    original_q4_gr_write(r, block_out, inject, n_embd, hc, rows, stream);
}
#endif

void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,
                     float* out_mixed, void* out_xq, float* out_inj, int n) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n);
        return;
    }
#endif
    flush_pending_eh_concat();
    g_moe_xn_cache = {};
    g_deferred_shared = {};
    g_moe_combine_already_done = {};
#if defined(STRATA_USE_HIP)
    if (g_pending_pf_moe_ar_gr_norm.active) {
        const PendingPfMoeArGrNorm p = g_pending_pf_moe_ar_gr_norm;
        if (p.q4_gr_write_seen && e == p.eng && r_in == p.r && n == p.rows &&
            e->n_embd_ == p.n_embd && e->hc_ == p.hc && e->st_ == p.stream &&
            !e->opt_.dump && e->hc_ == 4 && e->n_embd_ == gm::kSymTp3MaxDim &&
            p.r && p.inject && w.norm.p && e->gr_xn_) {
            constexpr int kMmqStageRowsPf = 32;
            const Dev& w_first_pf = w.down_inject.p ? w.down_inject : w.down;
            const bool needs_q8_first =
                w_first_pf.p && w_first_pf.type != ggml_f32 && w_first_pf.type != ggml_bf16 &&
                !gm::imma_lookup_u8(w_first_pf.p) && !gm::imma_lookup_u4_dense(w_first_pf.p) &&
                !(e->mmq_ && n >= kMmqStageRowsPf && Mmq::fits((int) w_first_pf.type, w_first_pf.n_out, w_first_pf.n_in));
            const bool q_first_pf = needs_q8_first && (e->n_embd_ % 32 == 0);
            if (!q_first_pf) {
                g_pending_pf_moe_ar_gr_norm = {};
                const int pf_ar_idx = tp3_pp_prof_begin(p.rank, kTp3ProfMoeAr, e->st_);
                const int pf_max_rows = gm::sym_tp3_prefill_max_rows();
                uint32_t* qx_u32 = nullptr;
                float* qx_sc = nullptr;
                uint32_t* qx_su = nullptr;
                gm::ImmaCompactX pre_cx_xn{};
                const bool want_qxn =
                    gm::sym_tp3_gr_norm_quant_xn_enabled() &&
                    gm::imma_rocm_gr_pf_fuse_epilogue_enabled() &&
                    n >= 512 && w.down_inject.p &&
                    gm::imma_lookup_u8(w.down_inject.p) != nullptr &&
                    gm::imma_lookup_u8(w.up.p) != nullptr &&
                    e->gr_lo_ && e->gr_gate_ &&
                    e->hc_lr_ >= 16 && e->hc_lr_ <= 256 && (e->hc_lr_ & 15) == 0;
                if (want_qxn) {
                    const size_t xn_codes_b = gm::imma_align16(size_t(n) * 8192u);
                    const size_t xn_sc_b = gm::imma_align16(size_t(n) * sizeof(float));
                    const size_t xn_su_b = gm::imma_align16(size_t(n) * sizeof(uint32_t));
                    const size_t xn_b = xn_codes_b + xn_sc_b + xn_su_b;
                    const size_t lo_codes_b = gm::imma_align16(size_t(n) * size_t(e->hc_lr_));
                    const size_t lo_sc_b = gm::imma_align16(size_t(n) * sizeof(float));
                    const size_t lo_su_b = gm::imma_align16(size_t(n) * sizeof(uint32_t));
                    if (uint8_t* sb = gm::imma_rocm_gr_pf_u8_scratch_ensure(xn_b + lo_codes_b + lo_sc_b + lo_su_b)) {
                        qx_u32 = reinterpret_cast<uint32_t*>(sb);
                        qx_sc = reinterpret_cast<float*>(sb + xn_codes_b);
                        qx_su = reinterpret_cast<uint32_t*>(sb + xn_codes_b + xn_sc_b);
                        pre_cx_xn = {qx_u32, qx_sc, qx_su, 8192, n};
                    }
                }
                bool all_ok = true;
                for (int at = 0; at < n; at += pf_max_rows) {
                    const int m = (n - at < pf_max_rows) ? (n - at) : pf_max_rows;
                    const size_t rc_off = size_t(at) * size_t(e->hc_) * size_t(e->n_embd_);
                    if (!gm::sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm(
                            p.rank,
                            p.r + rc_off,
                            p.fo + size_t(at) * size_t(e->n_embd_),
                            p.d_buf + size_t(at) * size_t(p.n_used) * size_t(e->n_embd_),
                            p.ids + size_t(at) * size_t(p.n_used),
                            p.wts + size_t(at) * size_t(p.n_used),
                            p.n_used,
                            p.inject + size_t(at) * size_t(e->hc_),
                            static_cast<const float*>(w.norm.p),
                            e->gr_xn_ + rc_off,
                            m, e->n_embd_, e->hc_, e->rms_eps_, e->st_,
                            qx_u32 ? (qx_u32 + size_t(at) * 2048u) : nullptr,
                            qx_sc ? (qx_sc + at) : nullptr,
                            qx_su ? (qx_su + at) : nullptr, p.layer)) {
                        all_ok = false;
                        if (at > 0) {
                            throw std::runtime_error("q4_gr_read_musa: sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm failed mid-chunk");
                        }
                        break;
                    }
                }
                tp3_pp_prof_end(p.rank, kTp3ProfMoeAr, pf_ar_idx, e->st_);
                if (all_ok) {
                    const int pf_gr_idx = tp3_pp_prof_begin(p.rank, kTp3ProfGr, e->st_);
                    q4_gr_finish(e, w, false, out_mixed, out_xq, out_inj, n,
                                 (qx_u32 && qx_sc && qx_su) ? &pre_cx_xn : nullptr);
                    if (pf_gr_idx >= 0) tp3_pp_prof_end(p.rank, kTp3ProfGr, pf_gr_idx, e->st_);
                    return;
                }
                // at == 0 fallback
                g_pending_pf_moe_ar_gr_norm = p;
            }
        }
        flush_pending_pf_moe_ar_gr_norm();
    }
    const auto* tp3_gr_r = (tp3_pp_prof_enabled() && n > gm::kSymTp3MaxRows) ? gm::sym_tp3_lookup_engine(e) : nullptr;
    const int pf_gr_r = tp3_gr_r ? tp3_pp_prof_begin(tp3_gr_r->rank, kTp3ProfGr, e->st_) : -1;
#endif
    if (q4_gr_try_seg_fused(e, w, const_cast<float*>(r_in), nullptr, nullptr,
                            out_mixed, out_xq, out_inj, n, false)) {
#if defined(STRATA_USE_HIP)
        if (pf_gr_r >= 0) tp3_pp_prof_end(tp3_gr_r->rank, kTp3ProfGr, pf_gr_r, e->st_);
#endif
        return;
    }
    flush_pending_moe_combine();
    constexpr int kMmqStageRows = 32;
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16 &&
               !gm::imma_lookup_u8(d.p) && !gm::imma_lookup_u4_dense(d.p) &&
               !(e->mmq_ && n >= kMmqStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (e->n_embd_ % 32 == 0);
    if (!gm::q4_gr_norm_musa(const_cast<float*>(r_in), nullptr, nullptr, static_cast<const float*>(w.norm.p),
                             e->gr_xn_, q_first ? e->q8_ : nullptr, e->n_embd_, e->hc_, n, e->rms_eps_, false, e->st_)) {
        original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n);
#if defined(STRATA_USE_HIP)
        if (pf_gr_r >= 0) tp3_pp_prof_end(tp3_gr_r->rank, kTp3ProfGr, pf_gr_r, e->st_);
#endif
        return;
    }
    q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
#if defined(STRATA_USE_HIP)
    if (pf_gr_r >= 0) tp3_pp_prof_end(tp3_gr_r->rank, kTp3ProfGr, pf_gr_r, e->st_);
#endif
}

void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                                 const float* block_out, const float* prev_inj,
                                 float* out_mixed, void* out_xq, float* out_inj, int n) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_q4_gr_read_after_write(e, w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n);
        return;
    }
#endif
    flush_pending_eh_concat();
#if defined(STRATA_USE_HIP)
    flush_pending_pf_moe_ar_gr_norm();
#endif
    g_moe_xn_cache = {};
    g_deferred_shared = {};
    g_moe_combine_already_done = {};
    flush_pending_moe_combine();
    // Wave CDM-10B + Wave R15-A: Symmetric TP+EP=2 AllReduce #1 (Attention/GDN row-parallel output ao_).
    // On HIP Sym-TP2, fuse Attn-AR + residual write + GR-Prep into 1 launch.
    if (e && block_out && n >= 1) {
#if defined(STRATA_USE_HIP)
        if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
            if (!e->opt_.dump && n <= gm::kSymTp3MaxRows &&
                q4_gr_try_seg_fused(e, w, r_io, block_out, prev_inj,
                                    out_mixed, out_xq, out_inj, n, true, -1, tp3_eng->rank)) {
                return;
            }
            if (n > gm::kSymTp3MaxRows && gm::sym_tp3_pf_ar_gr_norm_enabled() &&
                !e->opt_.dump && e->hc_ == 4 && e->n_embd_ == gm::kSymTp3MaxDim &&
                r_io && prev_inj && w.norm.p && e->gr_xn_) {
                constexpr int kMmqStageRowsPf = 32;
                const Dev& w_first_pf = w.down_inject.p ? w.down_inject : w.down;
                const bool needs_q8_first =
                    w_first_pf.p && w_first_pf.type != ggml_f32 && w_first_pf.type != ggml_bf16 &&
                    !gm::imma_lookup_u8(w_first_pf.p) && !gm::imma_lookup_u4_dense(w_first_pf.p) &&
                    !(e->mmq_ && n >= kMmqStageRowsPf && Mmq::fits((int) w_first_pf.type, w_first_pf.n_out, w_first_pf.n_in));
                const bool q_first_pf = needs_q8_first && (e->n_embd_ % 32 == 0);
                if (!q_first_pf) {
                    const int pf_attn_idx = tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfAttnAr, e->st_);
                    const int pf_max_rows = gm::sym_tp3_prefill_max_rows();
                    uint32_t* qx_u32 = nullptr;
                    float* qx_sc = nullptr;
                    uint32_t* qx_su = nullptr;
                    gm::ImmaCompactX pre_cx_xn{};
                    const bool want_qxn =
                        gm::sym_tp3_gr_norm_quant_xn_enabled() &&
                        gm::imma_rocm_gr_pf_fuse_epilogue_enabled() &&
                        n >= 512 && w.down_inject.p &&
                        gm::imma_lookup_u8(w.down_inject.p) != nullptr &&
                        gm::imma_lookup_u8(w.up.p) != nullptr &&
                        e->gr_lo_ && e->gr_gate_ &&
                        e->hc_lr_ >= 16 && e->hc_lr_ <= 256 && (e->hc_lr_ & 15) == 0;
                    if (want_qxn) {
                        const size_t xn_codes_b = gm::imma_align16(size_t(n) * 8192u);
                        const size_t xn_sc_b = gm::imma_align16(size_t(n) * sizeof(float));
                        const size_t xn_su_b = gm::imma_align16(size_t(n) * sizeof(uint32_t));
                        const size_t xn_b = xn_codes_b + xn_sc_b + xn_su_b;
                        const size_t lo_codes_b = gm::imma_align16(size_t(n) * size_t(e->hc_lr_));
                        const size_t lo_sc_b = gm::imma_align16(size_t(n) * sizeof(float));
                        const size_t lo_su_b = gm::imma_align16(size_t(n) * sizeof(uint32_t));
                        if (uint8_t* sb = gm::imma_rocm_gr_pf_u8_scratch_ensure(xn_b + lo_codes_b + lo_sc_b + lo_su_b)) {
                            qx_u32 = reinterpret_cast<uint32_t*>(sb);
                            qx_sc = reinterpret_cast<float*>(sb + xn_codes_b);
                            qx_su = reinterpret_cast<uint32_t*>(sb + xn_codes_b + xn_sc_b);
                            pre_cx_xn = {qx_u32, qx_sc, qx_su, 8192, n};
                        }
                    }
                    bool all_ok = true;
                    for (int at = 0; at < n; at += pf_max_rows) {
                        const int m = (n - at < pf_max_rows) ? (n - at) : pf_max_rows;
                        const size_t rc_off = size_t(at) * size_t(e->hc_) * size_t(e->n_embd_);
                        if (!gm::sym_tp3_allreduce_bulk_fp16_gr_norm(
                                tp3_eng->rank,
                                r_io + rc_off,
                                block_out + size_t(at) * size_t(e->n_embd_),
                                prev_inj + size_t(at) * size_t(e->hc_),
                                static_cast<const float*>(w.norm.p),
                                e->gr_xn_ + rc_off,
                                m, e->n_embd_, e->hc_, e->rms_eps_, e->st_,
                                qx_u32 ? (qx_u32 + size_t(at) * 2048u) : nullptr,
                                qx_sc ? (qx_sc + at) : nullptr,
                                qx_su ? (qx_su + at) : nullptr)) {
                            all_ok = false;
                            if (at > 0) {
                                throw std::runtime_error("q4_gr_read_after_write_musa: sym_tp3_allreduce_bulk_fp16_gr_norm failed mid-chunk");
                            }
                            break;
                        }
                    }
                    if (all_ok) {
                        if (pf_attn_idx >= 0) tp3_pp_prof_end(tp3_eng->rank, kTp3ProfAttnAr, pf_attn_idx, e->st_);
                        const int pf_gr_idx = tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfGr, e->st_);
                        q4_gr_finish(e, w, false, out_mixed, out_xq, out_inj, n,
                                     (qx_u32 && qx_sc && qx_su) ? &pre_cx_xn : nullptr);
                        if (pf_gr_idx >= 0) tp3_pp_prof_end(tp3_eng->rank, kTp3ProfGr, pf_gr_idx, e->st_);
                        return;
                    }
                    if (pf_attn_idx >= 0) tp3_pp_prof_end(tp3_eng->rank, kTp3ProfAttnAr, pf_attn_idx, e->st_);
                }
            }
            const int pf_attn_idx = (n > gm::kSymTp3MaxRows) ? tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfAttnAr, e->st_) : -1;
            const int pf_max_rows = gm::sym_tp3_prefill_max_rows();
            for (int at = 0; at < n; at += pf_max_rows) {
                const int m = (n - at < pf_max_rows) ? (n - at) : pf_max_rows;
                if (!gm::sym_tp3_allreduce_inplace(
                        tp3_eng->rank, const_cast<float*>(block_out) + size_t(at) * size_t(e->n_embd_),
                        m, e->n_embd_, e->st_)) {
                    throw std::runtime_error("q4_gr_read_after_write_musa: sym_tp3_allreduce_inplace failed");
                }
            }
            if (pf_attn_idx >= 0) tp3_pp_prof_end(tp3_eng->rank, kTp3ProfAttnAr, pf_attn_idx, e->st_);
        } else
#endif
        if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
#if defined(STRATA_USE_HIP)
            if (!e->opt_.dump && n <= 16 &&
                q4_gr_try_seg_fused(e, w, r_io, block_out, prev_inj,
                                    out_mixed, out_xq, out_inj, n, true, tp2_eng->rank)) {
                return;
            }
#endif
            if (!gm::sym_tp2_allreduce_f32_inplace(tp2_eng->rank, const_cast<float*>(block_out),
                                                   n, e->n_embd_, e->st_)) {
                throw std::runtime_error("q4_gr_read_after_write_musa: sym_tp2_allreduce_f32_inplace failed");
            }
        }
    }
#if defined(STRATA_USE_HIP)
    const auto* tp3_gr_raw = (tp3_pp_prof_enabled() && n > gm::kSymTp3MaxRows) ? gm::sym_tp3_lookup_engine(e) : nullptr;
    const int pf_gr_raw = tp3_gr_raw ? tp3_pp_prof_begin(tp3_gr_raw->rank, kTp3ProfGr, e->st_) : -1;
#endif
    if (q4_gr_try_seg_fused(e, w, r_io, block_out, prev_inj,
                            out_mixed, out_xq, out_inj, n, true)) {
#if defined(STRATA_USE_HIP)
        if (pf_gr_raw >= 0) tp3_pp_prof_end(tp3_gr_raw->rank, kTp3ProfGr, pf_gr_raw, e->st_);
#endif
        return;
    }
    constexpr int kMmqStageRows = 32;
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16 &&
               !gm::imma_lookup_u8(d.p) && !gm::imma_lookup_u4_dense(d.p) &&
               !(e->mmq_ && n >= kMmqStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (e->n_embd_ % 32 == 0);
    if (!gm::q4_gr_norm_musa(r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p), e->gr_xn_,
                             q_first ? e->q8_ : nullptr, e->n_embd_, e->hc_, n, e->rms_eps_, true, e->st_)) {
        original_q4_gr_read_after_write(e, w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n);
#if defined(STRATA_USE_HIP)
        if (pf_gr_raw >= 0) tp3_pp_prof_end(tp3_gr_raw->rank, kTp3ProfGr, pf_gr_raw, e->st_);
#endif
        return;
    }
    q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
#if defined(STRATA_USE_HIP)
    if (pf_gr_raw >= 0) tp3_pp_prof_end(tp3_gr_raw->rank, kTp3ProfGr, pf_gr_raw, e->st_);
#endif
}

#if defined(STRATA_USE_HIP)
void q4_gdn_prof_seam(Qwen4* e, Qwen4::Block& b, int n) {
    if (!tp3_pp_prof_enabled() || n <= gm::kSymTp3MaxRows) {
        original_q4_gdn_prof(e, b, n);
        return;
    }
    const auto* tp3_eng = gm::sym_tp3_lookup_engine(e);
    const int idx = tp3_eng ? tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfGdn, e->st_) : -1;
    original_q4_gdn_prof(e, b, n);
    if (idx >= 0) tp3_pp_prof_end(tp3_eng->rank, kTp3ProfGdn, idx, e->st_);
}

// Set only while recording or executing the selected TP3 verify work.
thread_local const Qwen4* tp3_pair_engine = nullptr;
// Set only while recording or executing TP3 Draft L40 2-row sparse QSA work.
thread_local const Qwen4* tp3_draft_pair_engine = nullptr;

void q4_attn_pair(Qwen4& e, Qwen4::Block& b) {
    constexpr int n = 4;
    static_assert(n < kStageRows);
    Q4IdxSeqs index{};
    gm::RocmQsaPair p{};
    for (int slot = 0; slot < 2; ++slot) {
        const int row = 2 * slot;
        const auto cache = gm::tp3_qsa_cache(e, b, e.rows_of_[row].seq);
        index.raw_ring[row] = index.raw_ring[row+1] = cache.raw;
        index.pool[row] = index.pool[row+1] = cache.pool;
        p.keys[slot] = cache.keys;
        p.vals[slot] = cache.vals;
        p.pool[slot] = cache.pool;
    }
    p.at = e.at_;
    p.idx_q = e.idx_q_;
    p.q = e.q_;
    p.k = e.k_;
    p.v = e.v_;
    p.att = e.att_;
    p.score = e.score_;
    p.ids = e.qsa_sel_ids_;
    p.count = e.qsa_sel_count_;
    p.heads = e.n_head_;
    p.kv_heads = e.n_kv_;
    p.idx_heads = e.idx_heads_;
    p.scale = e.attn_scale_;

    // Keep the indexer's previous-row lookup and both projection paths.
    // This point commits the dispatch: no later stage may retry attn_rows.
    e.lin_pair(b.idx_q_proj, b.idx_k_proj, e.xn_, e.idx_qraw_, e.idx_kraw_, n, nullptr);
    q4_idx_store_pool_seqs(e.idx_kraw_, fp(b.idx_k_norm), index, p.at, e.idx_dim_, b.idx_block,
                           e.n_rot_, e.theta_scale_, e.sections_, n, e.rms_eps_, e.st_);
    e.lin(b.wq, e.xn_, e.qg_, n, e.xq_);
    e.lin_pair(b.wk, b.wv, e.xn_, e.kraw_, e.v_, n, e.xq_);
    auto rope = [&](const float* x, int stride, const Dev& norm, float* out, int dim, int heads) {
        head_norm_rope_rows(x, stride, fp(norm), out, dim, heads, e.n_rot_, e.theta_scale_,
                            n, e.rms_eps_, e.st_, e.sections_, p.at + 1);
    };
    rope(e.idx_qraw_, e.idx_dim_, b.idx_q_norm, e.idx_q_, e.idx_dim_, e.idx_heads_);
    rope(e.qg_, 2 * e.head_dim_, b.q_norm, e.q_, e.head_dim_, e.n_head_);
    rope(e.kraw_, e.head_dim_, b.k_norm, e.k_, e.head_dim_, e.n_kv_);
    gm::rocm_qsa_pair_store(p, e.st_);
    gm::rocm_qsa_pair_score(p, e.st_);
    gm::rocm_qsa_pair_topk(p, e.st_);
    gm::rocm_qsa_pair_attend(p, e.st_);

    // n < kStageRows and head_dim == 256, so MMQ and partial blocks are excluded.
    if (b.wo.type != kTypeF32 && b.wo.type != kTypeBF16) {
        q4_mul_sigmoid_q8_1(e.att_, e.qg_, e.q8_, e.head_dim_, e.n_head_, n, e.st_);
        e.lin(b.wo, e.att_, e.ao_, n, e.q8_);
    } else {
        mul_sigmoid(e.att_, e.qg_ + e.head_dim_, e.head_dim_, n * e.n_head_, 2 * e.head_dim_, false, e.st_);
        e.lin(b.wo, e.att_, e.ao_, n);
    }
}

void q4_attn_draft_2row(Qwen4& e, Qwen4::Block& b) {
    constexpr int n = 2;
    static_assert(n < kStageRows);
    Q4IdxSeqs index{};
    gm::Tp3QsaCache caches[n]{};
    for (int slot = 0; slot < n; ++slot) {
        caches[slot] = gm::tp3_qsa_cache(e, b, e.rows_of_[slot].seq);
        index.raw_ring[slot] = caches[slot].raw;
        index.pool[slot] = caches[slot].pool;
    }
    const long long* at = e.at_;
    // Batched 2-row projections, index pool store, and RoPE (zero new GPU kernels).
    e.lin_pair(b.idx_q_proj, b.idx_k_proj, e.xn_, e.idx_qraw_, e.idx_kraw_, n, nullptr);
    q4_idx_store_pool_seqs(e.idx_kraw_, fp(b.idx_k_norm), index, at, e.idx_dim_, b.idx_block,
                           e.n_rot_, e.theta_scale_, e.sections_, n, e.rms_eps_, e.st_);
    e.lin(b.wq, e.xn_, e.qg_, n, e.xq_);
    e.lin_pair(b.wk, b.wv, e.xn_, e.kraw_, e.v_, n, e.xq_);
    auto rope = [&](const float* x, int stride, const Dev& norm, float* out, int dim, int heads) {
        head_norm_rope_rows(x, stride, fp(norm), out, dim, heads, e.n_rot_, e.theta_scale_,
                            n, e.rms_eps_, e.st_, e.sections_, at + 1);
    };
    rope(e.idx_qraw_, e.idx_dim_, b.idx_q_norm, e.idx_q_, e.idx_dim_, e.idx_heads_);
    rope(e.qg_, 2 * e.head_dim_, b.q_norm, e.q_, e.head_dim_, e.n_head_);
    rope(e.kraw_, e.head_dim_, b.k_norm, e.k_, e.head_dim_, e.n_kv_);

    const int kv_stride = e.n_kv_ * e.head_dim_;
    const int q_stride = e.n_head_ * e.head_dim_;
    const int idx_q_stride = e.idx_heads_ * e.idx_dim_;
    const int top_blocks = e.qsa_top_blocks(b.idx_block);
    const int64_t keep_pos = e.pos_;
    for (int slot = 0; slot < n; ++slot) {
        const long long* slot_at = at + 2 * slot;
        const int64_t slot_pos = e.rows_of_[slot].pos;
        e.pos_ = slot_pos;
        const int sized = e.room(1);
        const int max_blocks = sized / b.idx_block;
        const float* k_row = e.k_ + size_t(slot) * size_t(kv_stride);
        const float* v_row = e.v_ + size_t(slot) * size_t(kv_stride);
        const float* iq_row = e.idx_q_ + size_t(slot) * size_t(idx_q_stride);
        const float* q_row = e.q_ + size_t(slot) * size_t(q_stride);
        float* att_row = e.att_ + size_t(slot) * size_t(q_stride);
        store_f16_at(k_row, caches[slot].keys, kv_stride, slot_at, 1, 0, e.st_);
        store_f16_at(v_row, caches[slot].vals, kv_stride, slot_at, 1, 0, e.st_);
        q4_qsa_score(iq_row, caches[slot].pool, e.score_, max_blocks, max_blocks,
                     e.idx_heads_, e.idx_dim_, b.idx_block, slot_pos, 1, e.st_, slot_at);
        q4_qsa_topk(e.score_, max_blocks, e.qsa_sel_ids_, e.qsa_sel_cap_, e.qsa_sel_count_,
                    top_blocks, b.idx_block, slot_pos, 1, e.st_, slot_at);
        q4_qsa_attend(q_row, caches[slot].keys, caches[slot].vals, Kvq8{}, Kvq8{},
                      e.qsa_sel_ids_, e.qsa_sel_cap_, e.qsa_sel_count_, att_row,
                      e.score_, e.score_floats_, e.head_dim_, e.n_head_, e.n_kv_, 1,
                      e.attn_scale_, 0, e.st_);
    }
    e.pos_ = keep_pos;

    if (b.wo.type != kTypeF32 && b.wo.type != kTypeBF16) {
        q4_mul_sigmoid_q8_1(e.att_, e.qg_, e.q8_, e.head_dim_, e.n_head_, n, e.st_);
        e.lin(b.wo, e.att_, e.ao_, n, e.q8_);
    } else {
        mul_sigmoid(e.att_, e.qg_ + e.head_dim_, e.head_dim_, n * e.n_head_, 2 * e.head_dim_, false, e.st_);
        e.lin(b.wo, e.att_, e.ao_, n);
    }
}

void q4_attn_prof_seam(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (n == 4 && e == tp3_pair_engine && e->rows_of_ && e->n_rows_of_ == n &&
        il >= e->lo_ && il < e->hi_ && &b == &e->blocks_[size_t(il)] && !b.gdn)
        return q4_attn_pair(*e, b);
    if (n == 2 && e == tp3_draft_pair_engine && e->rows_of_ && e->n_rows_of_ == n &&
        il == e->n_layer_ && &b == &e->blocks_[size_t(il)] && !b.gdn)
        return q4_attn_draft_2row(*e, b);
    if (!tp3_pp_prof_enabled() || n <= gm::kSymTp3MaxRows) {
        original_q4_attn_prof(e, b, il, pos, n);
        return;
    }
    const auto* tp3_eng = gm::sym_tp3_lookup_engine(e);
    const int idx = tp3_eng ? tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfQsa, e->st_) : -1;
    original_q4_attn_prof(e, b, il, pos, n);
    if (idx >= 0) tp3_pp_prof_end(tp3_eng->rank, kTp3ProfQsa, idx, e->st_);
}

void rocm_gdn_step_sigmoid_seam(float* qkv, float* alpha, float* beta,
                                const float* dt, const float* a, float* s,
                                const float* z, const float* o_norm, float* out,
                                int dim, int n_head, int k_heads, int rows,
                                float norm_eps, void* stream,
                                float* snap, size_t stride, unsigned snaps) {
    if (gm::rocm_gdn_step_sigmoid_split(qkv, alpha, beta, dt, a, s, z, o_norm, out,
                                        dim, n_head, k_heads, rows, norm_eps, stream,
                                        snap, stride, snaps)) {
        return;
    }
    original_gdn_step_sigmoid(qkv, alpha, beta, dt, a, s, z, o_norm, out,
                              dim, n_head, k_heads, rows, norm_eps, stream,
                              snap, stride, snaps);
}

void rocm_gdn_step_seqs_sigmoid_seam(float* qkv, float* alpha, float* beta,
                                     const float* dt, const float* a,
                                     const strata::poly::SeqStates& seqs,
                                     const float* z, const float* o_norm, float* out,
                                     int dim, int n_head, int k_heads, int rows,
                                     float norm_eps, void* stream) {
    if (gm::rocm_gdn_step_seqs_sigmoid_split(qkv, alpha, beta, dt, a,
                                             seqs.n, seqs.first, seqs.rows, seqs.state, seqs.snap,
                                             z, o_norm, out, dim, n_head, k_heads, rows,
                                             norm_eps, stream)) {
        return;
    }
    original_gdn_step_seqs_sigmoid(qkv, alpha, beta, dt, a, seqs,
                                   z, o_norm, out, dim, n_head, k_heads, rows,
                                   norm_eps, stream);
}
#endif

void q4_mul_sigmoid_q8_1_seam(const float* att, const float* qg, void* q8,
                              int head_dim, int n_head, int rows, void* stream) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_q4_mul_sigmoid_q8_1(att, qg, q8, head_dim, n_head, rows, stream);
        return;
    }
#endif
    if (g_allow_defer_mulsig && head_dim == 256 && (n_head == 16 || n_head == 8) &&
        rows >= 1 && rows <= 31 && att && qg && q8 && stream &&
        (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) == 0u)) {
        flush_pending_mulsig();
        g_pending_mulsig = {att, qg, q8, head_dim, n_head, rows, stream, true};
        return;
    }
    flush_pending_mulsig();
    if (gm::q4_mul_sigmoid_q8_1_musa(att, qg, q8, head_dim, n_head, rows, stream)) return;
    original_q4_mul_sigmoid_q8_1(att, qg, q8, head_dim, n_head, rows, stream);
}

void q4_mtp_eh_concat_seam(const float* e, const float* h,
                           const float* w_enorm, const float* w_hnorm,
                           float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream);
        return;
    }
#endif
    flush_pending_eh_concat();
#if defined(__MUSA_BUILD__)
    if (g_allow_defer_mulsig && n_embd == 2048 && hc >= 1 && rows >= 1 && rows * hc <= 32 &&
        e && h && w_enorm && w_hnorm && eh_in && stream) {
        g_pending_eh_concat = {e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream, true};
        return;
    }
#endif
    original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream);
}

void q4_moe_combine_gr_write_seam(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_q4_moe_combine_gr_write(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,
                                         n_embd, n_used, hc, rows, stream);
        return;
    }
#endif
    // Wave CDM-10B + Wave R15-A: Symmetric TP+EP=2 AllReduce #2 (single-kernel fused MoE combine
    // skipping ids<0 to prevent 0*NaN + shared gate + zero-host BAR2 AllReduce + GR residual write).
#if defined(STRATA_USE_HIP)
    if (const auto* tp3_eng = gm::sym_tp3_lookup_stream(stream)) {
        g_moe_combine_already_done = {};
        flush_pending_moe_combine();
        if (g_allow_defer_tp2_moe_ar &&
            !tap_out && !down_scale &&
            n_embd == 2048 && hc == 4 && n_used >= 1 && rows >= 1 && rows <= gm::kSymTp3MaxRows &&
            r && d && w && ids && inject && stream &&
            (!tp3_eng->geom.run_shared || (fo && sg)) &&
            (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(d) |
               (tp3_eng->geom.run_shared ? reinterpret_cast<uintptr_t>(fo) : 0u)) & 15u) == 0u)) {
            g_pending_moe_combine = {r, fo, sg, d, w, inject, n_embd, n_used, hc, rows, stream,
                                     true, ids, -1, tp3_eng->rank, tp3_eng->geom.run_shared};
            return;
        }
        if (!down_scale &&
            gm::sym_tp3_moe_combine_allreduce_gr_write(tp3_eng->rank, tp3_eng->geom.run_shared,
                                                       r, fo, sg, d, w, ids, inject,
                                                       tap_out, tap_stride, n_embd, n_used, hc,
                                                       rows, stream)) {
            return;
        }
        throw std::runtime_error("q4_moe_combine_gr_write_seam: sym_tp3_moe_combine_allreduce_gr_write failed");
    }
#endif
    if (const auto* tp2_eng = gm::sym_tp2_lookup_stream(stream)) {
        g_moe_combine_already_done = {};
        flush_pending_moe_combine();
#if defined(STRATA_USE_HIP)
        if (g_allow_defer_tp2_moe_ar &&
            gm::sym_tp2_rocm_ar_gr_prep_ready(rows) &&
            !tap_out && !down_scale &&
            n_embd == 2048 && hc == 4 && n_used >= 1 && rows >= 1 && rows <= 16 &&
            r && fo && sg && d && w && ids && inject && stream &&
            (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(fo) |
               reinterpret_cast<uintptr_t>(d)) & 15u) == 0u)) {
            g_pending_moe_combine = {r, fo, sg, d, w, inject, n_embd, n_used, hc, rows, stream,
                                     true, ids, tp2_eng->rank};
            return;
        }
#endif
        if (!down_scale &&
            gm::sym_tp2_moe_combine_allreduce_gr_write(tp2_eng->rank, r, fo, sg, d, w, ids, inject,
                                                       tap_out, tap_stride, n_embd, n_used, hc,
                                                       rows, stream)) {
            return;
        }
        throw std::runtime_error("q4_moe_combine_gr_write_seam: sym_tp2_moe_combine_allreduce_gr_write failed");
    }
    // The warp-local DOWN path has already committed the residual.
    if (g_moe_combine_already_done.valid) {
        const auto done = g_moe_combine_already_done;
        g_moe_combine_already_done = {};
        if (!tap_out && !down_scale && done.r == r && done.rows == rows && done.stream == stream) {
            return;
        }
    }
    if (g_allow_defer_moe_combine && !tap_out && !down_scale &&
        n_embd == 2048 && hc == 4 && n_used == 8 && rows >= 1 && rows <= 31 &&
        r && fo && sg && d && w && inject && stream) {
        flush_pending_moe_combine();
        g_pending_moe_combine = {r, fo, sg, d, w, inject, n_embd, n_used, hc, rows, stream, true};
        return;
    }
    flush_pending_moe_combine();
    if (gm::q4_moe_combine_gr_write_musa(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,
                                         n_embd, n_used, hc, rows, stream)) return;
    original_q4_moe_combine_gr_write(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,
                                     n_embd, n_used, hc, rows, stream);
}

bool q4_lin_mixed(Qwen4* e, const Dev* const* ws, float* const* ys, int count, int n) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return original_q4_lin_mixed(e, ws, ys, count, n);
#endif
    flush_pending_eh_concat();
    if (e && ws && ys && count >= 2 && count <= 8) {
        const gm::ImmaU4DenseMeta* u4s[8]{};
        const gm::ImmaU8Meta* u8s[8]{};
        float oscales[8]{};
        bool any_imma = false, all_imma = true, all_u8 = true;
        for (int i = 0; i < count; ++i) {
            u4s[i] = (ws[i] && ws[i]->p) ? gm::imma_lookup_u4_dense(ws[i]->p) : nullptr;
            u8s[i] = (ws[i] && ws[i]->p) ? gm::imma_lookup_u8(ws[i]->p) : nullptr;
            oscales[i] = ws[i] ? ws[i]->scale : 1.0f;
            if (u4s[i] || u8s[i]) any_imma = true;
            else all_imma = false;
            if (!u8s[i]) all_u8 = false;
        }
        if (any_imma) {
            if (all_imma && ws[0]) {
                const int n_in = ws[0]->n_in;
                bool ok_m = (n_in > 0);
                bool any_smooth = false;
                for (int i = 0; i < count && ok_m; ++i) {
                    if (!ys[i] || ws[i]->n_in != n_in) ok_m = false;
                    if (u4s[i] && u4s[i]->smooth_off != 0u) any_smooth = true;
                }
                constexpr int max_inline_rows = 8;
#if defined(STRATA_USE_HIP)
                constexpr int max_mixed_rows = 16;
#else
                constexpr int max_mixed_rows = 8;
#endif
                if (ok_m && !any_smooth && n >= 1 && n <= max_mixed_rows && n_in == 2048 && count >= 2 && count <= 5 && e->xn_) {
                    // Wave F3/F5.1/J2 + Wave M9-D + Wave R10-C: 1-launch heterogeneous U4+U8 mixed decode.
                    // On HIP, extends prequant multi-row tiling up to n <= 16 (fuses Attn 5-way & GDN 2-way on b8_r16!).
                    gm::ImmaGrMatDesc mats[5]{};
                    for (int i = 0; i < count; ++i) {
                        if (u4s[i]) {
                            mats[i] = {u4s[i]->base, u4s[i]->scales_off, u4s[i]->wsums_off,
                                       u4s[i]->n_in, u4s[i]->n_out,
                                       (u4s[i]->n_out_padded > 0) ? u4s[i]->n_out_padded : u4s[i]->n_out,
                                       !u4s[i]->is_u3, oscales[i], u4s[i]->is_u3};
                        } else {
                            mats[i] = {u8s[i]->base, u8s[i]->scales_off, u8s[i]->wsums_off,
                                       u8s[i]->n_in, u8s[i]->n_out,
                                       (u8s[i]->n_out_padded > 0) ? u8s[i]->n_out_padded : u8s[i]->n_out,
                                       false, oscales[i], false};
                        }
                    }
                    static const int mixed_preq_min = ::herd::env_int("HERD_MUSA_MIXED_PREQ_MIN_ROWS", 2, 0, 1024);
                    if (n >= mixed_preq_min && n <= max_mixed_rows) {
                        size_t ds_bytes = 0;
                        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                        const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                        gm::ImmaCompactX cx{};
                        const bool have_cx = ds && gm::imma_quant_compact_u8(e->xn_, nullptr, n_in, n, ds, work_bytes, e->st_, &cx);
                        if (have_cx && gm::imma_mixed_u4u8_decode_prequant(mats, ys, count, cx, e->st_)) {
                            return true;
                        }
                    }
                    if (n <= max_inline_rows && gm::imma_mixed_u4u8_decode(mats, ys, count, e->xn_, n, e->st_)) {
                        return true;
                    }
                }
                if (ok_m && n >= 1 && n < 32 && e->xn_) {
                    // Wave F: Unified U4+U8 mixed decode sharing ONE compact FP32 X quantization.
                    size_t ds_bytes = 0;
                    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                    gm::ImmaCompactX cx{};
                    const bool have_cx = ds && gm::imma_quant_compact_u8(e->xn_, nullptr, n_in, n, ds, work_bytes, e->st_, &cx);
                    if (have_cx) {
                        bool ok_all = true;
                        for (int i = 0; i < count && ok_all; ++i) {
                            if (u4s[i]) ok_all = gm::imma_u4_dense_decode_prequant(*u4s[i], cx, ys[i], e->st_, oscales[i]);
                            else ok_all = gm::imma_u8_decode_prequant(*u8s[i], cx, ys[i], e->st_, oscales[i]);
                        }
                        if (ok_all) return true;
                    }
                } else if (ok_m && all_u8 && n >= 32 && e->xn_ && e->mqx_ &&
                           !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(n), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(n_in, std::min(n, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < n; r0 += step) {
                            const int m = std::min(step, n - r0);
                            float* ys_off[8]{};
                            for (int i = 0; i < count; ++i) ys_off[i] = ys[i] + size_t(r0) * size_t(ws[i]->n_out);
                            gm::imma_u8_prefill_multi(u8s, ys_off, count,
                                                      e->xn_ + size_t(r0) * size_t(n_in), m,
                                                      e->mqx_, e->mqx_bytes_, e->st_, oscales);
                        }
                        return true;
                    }
                }
            }
            return false;
        }
    }
    // On MTT S80 (mp_21, warpSize=128, l2CacheSize=0), fuse 2..8 heterogeneous Q8_0/K-quant
    // projections for n=1..8 into ONE 128-lane launch (eliminating both 1-row/CTA upstream
    // native_mmvq_mixed/many x re-reads at n=1 and multi-launch splits at n>=2).
    if (e && e->xq_ && n >= 1 && n <= 8 && count >= 2 && count <= 8 &&
        ws && ys && ws[0] && ws[0]->p && native_mmvq_multi_exact()) {
        const int n_in = ws[0]->n_in;
        gm::MixedSpec spec{};
        spec.count = count;
        bool ok = (n_in > 0);
        for (int i = 0; i < count && ok; ++i) {
            const Dev* w = ws[i];
            if (!w || !w->p || !ys[i] || w->scale != 1.0f || w->n_in != n_in || w->n_out <= 0) {
                ok = false;
                break;
            }
            const int tp = int(w->type);
            if (tp == ggml_q8_0) {
                if ((n_in % 32) != 0 || native_q8_0_packed_lookup(w->p, nullptr, nullptr, nullptr, nullptr)) ok = false;
            } else if (tp == ggml_q4_K || tp == ggml_q5_K || tp == ggml_q6_K) {
                if ((n_in % 256) != 0) ok = false;
            } else {
                ok = false;
            }
            spec.types[i] = tp;
            spec.w[i] = w->p;
            spec.y[i] = ys[i];
            spec.n_out[i] = w->n_out;
        }
        if (ok && gm::mixed_typed(spec, e->xq_, n_in, n, e->st_)) return true;
    }
    return original_q4_lin_mixed(e, ws, ys, count, n);
}
#endif
