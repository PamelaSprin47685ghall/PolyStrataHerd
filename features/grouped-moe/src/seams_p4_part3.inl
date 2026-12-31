bool routed(int type, const MmvqIds& a, int count, int k, int n, void* stream) {
    const auto fallback = [&] {
#if !defined(STRATA_USE_HIP)
        // CUDA's IdsGroups has a different layout from our Groups and a
        // previous supported call may have overwritten the shared buffer.
        if (current_route && current_route->group_consumer && a.group_buf &&
            current_route->ids == a.ids && current_route->buffer == a.group_buf) {
            MmvqIds plain = a;
            plain.group_buf = nullptr;
            plain.group_ready = false;
            return original_ids(type, plain, count, k, n, stream);
        }
#endif
        return original_ids(type, a, count, k, n, stream);
    };
#if !defined(STRATA_USE_HIP)
    // The CUDA grouping ABI is private to the audited moe_card scope.
    if (!current_route) return original_ids(type, a, count, k, n, stream);
#endif
    if (!gm::routed_supported(type, k, n, a.x_every, count) || count < 2 || count > gm::max_assignments || n <= 0 || k <= 0 ||
#if defined(STRATA_USE_HIP)
        k % 256 ||
#endif
        a.x_every < 1 || a.x_stride % 36 || !a.table || !a.ids || !a.x || !a.y || !stream)
        return fallback();
    auto* cohort = current_route && current_route->ids == a.ids ? current_route : nullptr;
#if !defined(STRATA_USE_HIP)
    if (!cohort || !cohort->group_consumer || (a.group_buf && a.group_buf != cohort->buffer)) return fallback();
#endif
    void* buffer = a.group_buf ? a.group_buf : cohort ? cohort->buffer : nullptr;
    if (cohort && cohort->buffer != buffer) cohort = nullptr;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const auto* layer = cohort ? cohort->fused_layer : nullptr;
    auto* e = cohort ? cohort->engine : nullptr;
    const bool gate_up = layer && count == cohort->assignments && (buffer || count == 8) &&
        stream == e->st_ && a.x == e->xq_ && a.x_every == 8 &&
        a.x_stride == native_q8_1_bytes(e->n_embd_) && k == e->n_embd_ && a.y_stride == size_t(2 * e->n_ff_exp_);
    // The pinned mixed path calls gate then up with the same expert table.
    // A fused gate launch already consumed both matrices from that table.
    if (gate_up && cohort->gate_up_fused && layer->mixed() && a.y == e->g_ + e->n_ff_exp_ &&
        a.offset == layer->gu_bytes && n == e->n_ff_exp_ && int(layer->u_type) == type) return true;
    const bool fused = gate_up && a.y == e->g_ && a.offset == 0 && int(layer->gu_type) == type &&
        n == (layer->mixed() ? e->n_ff_exp_ : 2 * e->n_ff_exp_);
    if (!buffer && !fused) return fallback();
#else
    if (!buffer) return fallback();
#endif
    MmvqIds grouped = a;
    grouped.group_buf = buffer;
    if (buffer && !(cohort ? cohort->ready : a.group_ready)) {
        gm::group(a.ids, count, buffer, stream);
        if (cohort) cohort->ready = true;
    }
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (fused) {
        const auto scales = e->expert_scales(*layer, a.ids);
        const float limit = e->clamp_exp_[cohort->layer_index];
        if (layer->mixed())
            gm::mixed_gate_up_q8(type, layer->u_type, grouped, count, e->n_ff_exp_, layer->gu_bytes,
                                  e->q8_, limit, scales.gate, scales.up, stream);
        else
            gm::routed_gate_up_q8(type, grouped, count, e->n_ff_exp_, e->q8_, limit, scales.gate, scales.up, stream);
        cohort->gate_up_fused = true;
#if defined(STRATA_USE_HIP)
        trace_launch_hip(family(e), 1, type, count);
#else
        trace_launch(cohort->model, 0, type, count);
#endif
        return true;
    }
#endif
    if (!gm::routed(type, grouped, count, k, n, stream)) return fallback();
#if !defined(STRATA_USE_HIP)
    trace_launch(cohort->model, 0, type, count);
#else
    trace_launch_hip(cohort ? family(cohort->engine) : Family::none, 0, type, count);
#endif
    return true;
}

bool dense_ok(const void* w, int k, int n, int rows) {
    return w && n > 0 && k > 0 && k % 32 == 0 &&
#if defined(__MUSA_BUILD__)
           rows >= 1 &&
#else
           rows >= 2 &&
#endif
           rows <= gm::max_rows &&
           native_mmvq_multi_exact() && !native_q8_0_packed_lookup(w, nullptr, nullptr, nullptr, nullptr);
}

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream) {
    if (x && y && stream && dense_ok(w, k, n, rows)) gm::dense(w, x, y, k, n, rows, stream);
    else original_dense(w, x, y, k, n, rows, stream);
}

bool pair(int type, const void* a, const void* b, const void* x, float* ya, float* yb,
          int k, int n, int rows, void* stream, int n2) {
    const int n_second = n2 > 0 ? n2 : n;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if ((type == ggml_q4_K || type == ggml_q5_K || type == ggml_q6_K) &&
        a && b && x && ya && yb && stream &&
#if defined(__MUSA_BUILD__)
        rows >= 1 && rows <= gm::max_rows &&
#else
        rows >= 2 && rows <= gm::max_rows &&
#endif
        native_mmvq_multi_exact() &&
        gm::kquant_supported(type, k, n, rows) && gm::kquant_supported(type, k, n_second, rows)) {
        gm::dense_typed(type, a, x, ya, k, n, rows, stream, b, yb, n_second);
        return true;
    }
#endif
    if (type != ggml_q8_0 || !x || !ya || !yb || !stream ||
        !dense_ok(a, k, n, rows) || !dense_ok(b, k, n_second, rows))
        return original_pair(type, a, b, x, ya, yb, k, n, rows, stream, n2);
    gm::dense(a, x, ya, k, n, rows, stream, b, yb, n_second);
    return true;
}

template<class E, class Orig>
void shared_impl(E* e, const Layer& layer, int index, int rows, Orig orig, bool defer_sum) {
    const auto& down = layer.sh_down;
    const auto& gate = e->blocks_[index].sh_gate_inp;
    const auto& sh_gate = layer.sh_gate;
    const auto& sh_up = layer.sh_up;
#if defined(HERD_IMMA_REPACK_ENGINE)
    const bool imma_sh_on = imma_repack_active();
    const auto* g_u4 = imma_sh_on ? gm::imma_lookup_u4_dense(sh_gate.p) : nullptr;
    const auto* u_u4 = imma_sh_on ? gm::imma_lookup_u4_dense(sh_up.p) : nullptr;
    const auto* d_u4 = imma_sh_on ? gm::imma_lookup_u4_dense(down.p) : nullptr;
    const auto* g_u8 = imma_sh_on ? gm::imma_lookup_u8(sh_gate.p) : nullptr;
    const auto* u_u8 = imma_sh_on ? gm::imma_lookup_u8(sh_up.p) : nullptr;
    const auto* d_u8 = imma_sh_on ? gm::imma_lookup_u8(down.p) : nullptr;
    if (d_u8 || g_u8 || u_u8 || d_u4 || g_u4 || u_u4) {
        const float limit = e->clamp_shexp_[index];
        // Wave F4 / Wave K: When defer_sum is active and routed experts run U4 imma_u4_moe_decode immediately next,
        // append the Shared Expert as assignment(s) [rr .. rr + rows - 1] inside moe_card (eliminates 80 launches!).
        // If Wave K 33-CTA Router+Shared_GU already produced sh_h_buf in e->g_, mark gu_already_done so MoE_GU
        // runs 128 CTAs (4.0 full waves) and MoE_DOWN still computes Shared_DOWN.
        const bool sh_gu_already_done =
            (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e && g_moe_xn_cache.rows == rows &&
             g_moe_xn_cache.sh_gu_done_layer == index && g_moe_xn_cache.sh_h_buf == e->g_);
        if constexpr (std::is_same_v<E, Qwen4>) {
            const int sh_ff = e->n_ff_shexp_;
            const bool sh_ff_ok = (sh_ff == 512 || sh_ff == 256);
            const bool can_append_sh =
                defer_sum && g_u4 && u_u4 && d_u4 && rows >= 1 && rows <= 31 &&
                e->xn_ && e->g_ && e->fo_ && e->all_cached() && !e->bell_ && !e->card_far_ &&
                !e->opt_.dump &&
                rows * e->n_used_ <= e->card_rows() && sh_ff_ok &&
                gm::imma_lookup_u4_experts(e, index) != nullptr &&
                g_u4->n_in == e->n_embd_ && g_u4->n_out == sh_ff &&
                u_u4->n_in == e->n_embd_ && u_u4->n_out == sh_ff &&
                d_u4->n_in == sh_ff && d_u4->n_out == e->n_embd_ &&
                ((reinterpret_cast<uintptr_t>(e->g_) & 15u) == 0u);
            if (can_append_sh) {
                const bool sh_already_done =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.rows == rows && g_moe_xn_cache.sh_gate_done_layer == index);
                if (!sh_already_done && !e->fuse_sh_gate(layer, index, rows))
                    e->lin(gate, e->xn_, e->sg_, rows, nullptr);
                size_t ds_b_sh = 0;
                void* ds_sh = gm::imma_lookup_decode_scratch(e, &ds_b_sh);
                uint32_t* slot_bar = imma_moe_slot_bar_in_scratch(ds_sh, ds_b_sh);
                g_deferred_shared = {};
                g_deferred_shared.eng = e;
                g_deferred_shared.layer = index;
                g_deferred_shared.rows = rows;
                g_deferred_shared.app = {g_u4, u_u4, d_u4, e->g_, e->fo_, limit,
                                         sh_gate.scale, sh_up.scale, down.scale, sh_gu_already_done, slot_bar};
                g_deferred_shared.valid = true;
                return;
            }
        }
        bool fused_gu = false;
        const float* down_in_h = e->h_;
        if (sh_gu_already_done && e->g_) {
            fused_gu = true;
            down_in_h = e->g_;
        } else if (g_u4 && u_u4 && rows >= 1 && rows < 32 && e->xn_ && e->h_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            if (ds) {
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                const gm::ImmaCompactX* pq =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                        ? &g_moe_xn_cache.cx
                        : nullptr;
                fused_gu = gm::imma_u4_shared_gate_up_swiglu(
                    *g_u4, *u_u4, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_,
                    sh_gate.scale, sh_up.scale, pq);
            }
        } else if (g_u8 && u_u8 && rows >= 1 && rows <= 4 && e->xn_ && e->h_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = ds ? imma_work_scratch_bytes(ds_bytes) : 0;
            const gm::ImmaCompactX* pq =
                (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                 g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                    ? &g_moe_xn_cache.cx
                    : nullptr;
            if (pq || ds) {
                fused_gu = gm::imma_u8_shared_gate_up_swiglu(
                    *g_u8, *u_u8, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_,
                    sh_gate.scale, sh_up.scale, pq);
            }
        }
        if (!fused_gu) {
            e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, nullptr);
            swiglu_clamp(e->g_, e->u_, e->h_, rows * down.n_in, limit, e->st_);
        }
        bool fused_down = false;
        if (d_u8 && rows >= 1 && rows <= 4 && down.n_in == 512 && down_in_h && e->fo_) {
            fused_down = gm::imma_u8_shared_down_inline_q512(
                *d_u8, down_in_h, e->fo_, rows, e->st_, down.scale);
        }
        if (!fused_down) {
            e->lin(down, down_in_h, e->fo_, rows, nullptr);
        }
        if constexpr (std::is_same_v<E, Qwen4>) {
            const bool sh_already_done =
                (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                 g_moe_xn_cache.rows == rows && g_moe_xn_cache.sh_gate_done_layer == index);
            if (!sh_already_done && !e->fuse_sh_gate(layer, index, rows))
                e->lin(gate, e->xn_, e->sg_, rows, nullptr);
        } else {
            e->lin(gate, e->xn_, e->sg_, rows, nullptr);
        }
        if (!defer_sum) mul_sigmoid(e->fo_, e->sg_, down.n_out, rows, 1, true, e->st_);
        return;
    }
#endif
    const bool q5_down = down.type == ggml_q5_K;
    const bool q8_down = down.type == ggml_q8_0;
    const bool gate_f32 = gate.type == ggml_f32;
    const bool gate_bf16 = gate.type == ggml_bf16;
#if defined(__MUSA_BUILD__)
    constexpr int kSharedMaxRows = 8;
#else
    constexpr int kSharedMaxRows = gm::max_rows;
#endif
    if (rows < 1 || rows > kSharedMaxRows || (!q8_down && !q5_down) || (q8_down && defer_sum) ||
        down.n_in != 512 || down.scale != 1.0f || (!gate_f32 && !gate_bf16) || gate.n_in != gm::fp32_k ||
        gate.n_out != 1 || gate.scale != 1.0f || e->n_ff_shexp_ != down.n_in || !native_mmvq_multi_exact() ||
        (q8_down && native_q8_0_packed_lookup(down.p, nullptr, nullptr, nullptr, nullptr))) {
        orig(e, layer, index, rows);
        return;
    }
    const bool geom_ok = e->xq_ && sh_gate.p && sh_up.p &&
        sh_gate.n_in == gm::fp32_k && sh_up.n_in == gm::fp32_k &&
        sh_gate.n_out == down.n_in && sh_up.n_out == down.n_in &&
        sh_gate.scale == 1.0f && sh_up.scale == 1.0f;
    const bool pair_q5 = q5_down && geom_ok && sh_gate.type == ggml_q5_K && sh_up.type == ggml_q5_K;
    if (q5_down && !pair_q5) {
        orig(e, layer, index, rows);
        return;
    }
#if !defined(STRATA_USE_HIP)
    if (!pair_q5) {
        orig(e, layer, index, rows);
        return;
    }
#endif
    const float limit = e->clamp_shexp_[index];
    const void* gate_weight = gate.p;
    if (pair_q5) {
        gm::shared_gate_up_typed(ggml_q5_K, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, defer_sum, gate_bf16);
        gm::gated_down_typed(ggml_q5_K, down.p, e->q8_, e->fo_, down.n_in, down.n_out, rows,
                             defer_sum ? nullptr : e->sg_, e->st_);
#if defined(STRATA_USE_HIP)
        trace_launch_hip(family(e), 3, down.type, rows);
#endif
        return;
    }
#if defined(STRATA_USE_HIP)
    const bool pair_q8 = q8_down && geom_ok && sh_gate.type == ggml_q8_0 && sh_up.type == ggml_q8_0 &&
        !native_q8_0_packed_lookup(sh_gate.p, nullptr, nullptr, nullptr, nullptr) &&
        !native_q8_0_packed_lookup(sh_up.p, nullptr, nullptr, nullptr, nullptr);
    if (!pair_q8 && gate_bf16) {
        orig(e, layer, index, rows);
        return;
    }
    if (pair_q8) {
        gm::shared_gate_up_typed(ggml_q8_0, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, false, gate_bf16);
    } else {
        e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, e->xq_);
        gm::shared_swiglu_q8(e->g_, e->u_, e->q8_, down.n_in, rows, limit, e->st_,
                             static_cast<const float*>(gate_weight), e->xn_, e->sg_);
    }
    gm::gated_down_typed(ggml_q8_0, down.p, e->q8_, e->fo_, down.n_in, down.n_out, rows, e->sg_, e->st_);
    trace_launch_hip(family(e), 3, down.type, rows);
#endif
}

#if defined(STRATA_USE_HIP)
void shared(Qwen35* e, const Layer& layer, int index, int rows) {
    shared_impl(e, layer, index, rows, original_shared, false);
}
#endif

#if defined(HERD_IMMA_REPACK_ENGINE)
bool q4_moe_sum_later(const Qwen4* e, int n) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return original_q4_moe_sum_later(e, n);
#endif
    if (e && gm::sym_tp2_lookup_engine(e) != nullptr) {
        return e->all_cached() && !e->card_far_ && !e->bell_ && !e->opt_.dump && !e->block_pass_ &&
               n >= 1 && n <= 31 && (n * e->n_used_ <= e->card_rows()) &&
               (e->n_ff_shexp_ == 256 || e->n_ff_shexp_ == 512);
    }
    if (original_q4_moe_sum_later(e, n)) return true;
    // Wave X19-A1: Unlock deferred expert sum + SharedAppend for rows in [1..16] (upstream
    // Qwen4::moe_sum_later caps at n <= 8, which forced 40x standalone Shared + 40x moe_sum at
    // B=16 true-R16) under whole_rec_ (packed graph capture/replay) or --no-graphs sequential exec.
    return e && (e->whole_rec_ || (!e->opt_.graphs && !e->recording_)) &&
           e->all_cached() && !e->card_far_ && !e->bell_ && !e->rows_of_ &&
           !e->opt_.dump && !e->block_pass_ &&
           n >= 1 && n <= 16 && (n * e->n_used_ <= e->card_rows()) &&
           e->n_ff_shexp_ == 512;
}
#endif

void q4_shared(Qwen4* e, const Layer& layer, int index, int rows) {
#if !defined(STRATA_USE_HIP) && !defined(__MUSA_BUILD__)
    // On CUDA (sm_86+), the 17-CTA shared Q5_K kernel (13.2 us) is ~3x slower than
    // upstream native_mmvq_pair + native_mmvq (4.5 us) for rows=1..8.
    original_q4_shared(e, layer, index, rows);
#elif defined(HERD_IMMA_REPACK_ENGINE)
    shared_impl(e, layer, index, rows, original_q4_shared, q4_moe_sum_later(e, rows));
#else
    shared_impl(e, layer, index, rows, original_q4_shared, e->moe_sum_later(rows));
#endif
}

#include "seams_qwen4_gr_attn.inl"

#if defined(STRATA_USE_HIP)
bool routed_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                    const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                    void* stream, const int32_t* from, const int64_t* offsets) {
    const bool gate_up = k == 2048 && (n == 1024 || n == 512);
    const bool down = k == 512 && n == 2048;
    const bool iq3 = (type == 18 || type == 21) && (gate_up || down);
    const bool iq2 = (type == 17 || type == 22) && (gate_up || down);
    // RX 6800 (gfx1030) A/B verified bitwise-identical 1.09x-1.43x wins on dense K-quant backbone/shared/HC matrices.
    const bool kq_dense = (type == ggml_q4_K || type == ggml_q5_K || type == ggml_q6_K) &&
        matrices == 1 && k >= 256 && k % 256 == 0 &&
        ((n >= 2048 && max_rows >= 64) || (n >= 512 && max_rows >= 512));
    // These tiles keep the stock accumulation order without its LDS/VGPR pressure.
    if ((((iq3 || iq2) && bounds && max_rows > 16) || kq_dense) &&
        gemm_iq_i8_takes(type, k) &&
        gm::prefill_i8(type, w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) {
        trace_launch_hip(prompt_family(stream), 2, type, 0);
        return true;
    }
    return original_prefill(type, w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
}

#endif

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq,
