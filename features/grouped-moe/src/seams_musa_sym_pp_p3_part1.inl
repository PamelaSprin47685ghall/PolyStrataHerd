bool musa_sym_pp_read(Engine* e0, const int32_t* tokens, int n, const Engine::Mark* marks, int n_marks,
                      const std::function<bool(int, int)>* turn, const Engine::CoRead* co, int n_co) {
    if (!e0 || !sym_tp2_can_take_pair(e0, 1)) {
        return original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co);
    }
    if (n_co > 0 && e0 && e0->next_ && e0->next_->block_guess_ &&
        dynamic_cast<Qwen4*>(e0->next_.get()) && dynamic_cast<Qwen4*>(e0->next_.get())->df2_) {
        // DFlash-2 requires per-sequence read() so e1->on_read_done() populates each slot's causal KV ring.
        bool ok = true;
        for (int j = 0; j < n_co; ++j) {
            if (co[j].tokens && co[j].n > 0) {
                cudaSetDevice(0);
                e0->hold(co[j].seq);
                cudaSetDevice(1);
                e0->next_->hold(co[j].seq);
                ok = original_sym_read(e0, co[j].tokens, co[j].n, nullptr, 0, nullptr, nullptr, 0) && ok;
            }
        }
        return ok;
    }
    return sym_tp2_read_pair(e0, tokens, n, marks, n_marks, turn, co, n_co);
}

void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    sym_fast_picks_clear_window();
    if (e0 && tokens && n >= 1 && sym_tp2_can_take_pair(e0, 1)) {
        sym_tp2_eval_pair(e0, tokens, n, want_logits);
        return;
    }
    if (::herd::debug_trace_enabled()) {
        static std::atomic<int> seen{0};
        if (n == 1 && seen.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[herd-sym-pp] ENTER musa_sym_pp_eval(n=%d, want=%d, e0=%p)\n", n, int(want_logits), (void*)e0);
        }
    }
    if (n != 1 || !want_logits || !sym_pp_can_take_pair(e0, 1) ||
        e0->draft_ || (e0->next_->draft_ && !musa_sym_pp_draft_enabled()) || e0->image_at(e0->pos_)) {
        if (musa_single_gpu_eval(e0, tokens, n, want_logits)) return;
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    sym_pp_tel().eval_hits.fetch_add(1, std::memory_order_relaxed);
    Engine* e1 = e0->next_.get();
    const int seq = e0->bound_;
    const int64_t pos_before = e1->pos_;
    // Capture ahead_pos_/ahead_tok_ BEFORE sym_pp_launch_stage1 resets e1->ahead_pos_ = -1!
    const bool had_ahead = e1->draft_ && (e1->ahead_pos_ == pos_before) && (tokens[0] == e1->ahead_tok_);
    const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    e0->eval_picks_ = false;
    const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible &&
                                 e1->d_picks_ != nullptr && e1->h_picks_ != nullptr && e1->h_logits_ != nullptr &&
                                 !e1->opt_.dump &&
                                 (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

#if defined(__MUSA_BUILD__)
    const bool use_split_lmhead = eff_picks && e1->opt_.batch <= 1 && gm::sym_split_lmhead_enabled_by_env() &&
                                  !e1->opt_.dump &&
                                  (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3 &&
                                  gm::sym_lmhead_split_ensure(*out_u4);
#endif

    // Wave M10-R4 (P0): Restore cold->hot on BOTH cards BEFORE sym_pp_launch_stage0 can
    // capture/replay a MUSA Graph (recording_=true or replay skips host q4attn() restore!).
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, seq, -1);
        herd_q4_hot_tail_prepare_single(e1, seq, -1);
    }

    if (!sym_pp_launch_stage0(e0, &seq, tokens, 1, /*slot=*/0, /*prev_slot=*/-1, /*allow_graph=*/true)) {
        cudaSetDevice(prev_dev);
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
#if defined(__MUSA_BUILD__)
    const bool lm0_ok = use_split_lmhead &&
                        gm::sym_lmhead_launch_gpu0(1, e1->n_vocab_, e1->output_.scale, e0->st_);
#else
    const bool lm0_ok = false;
#endif
    if (!sym_pp_launch_stage1(e1, &seq, tokens, 1, /*slot=*/0, eff_picks, /*eval_dst=*/true, /*allow_graph=*/true,
                              lm0_ok)) {
#if defined(__MUSA_BUILD__)
        if (lm0_ok) {
            gm::sym_lmhead_abort_gpu0_wait(e1->st_);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        }
#endif
        cudaSetDevice(prev_dev);
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (::herd::env_flag_01("HERD_MUSA_WIN_TRACE", false)) {
        std::fprintf(stderr, "[herd-etrace] pos=%lld tok=%d picks=%d pk=%d\n",
                     (long long)pos_before, (int)tokens[0], eff_picks ? 1 : 0,
                     (e1->h_picks_ && eff_picks) ? (int)e1->h_picks_[0].token : -1);
        std::fflush(stderr);
    }
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e1->h_logits_;
        g_fast_picks.vocab = e1->n_vocab_;
        g_fast_picks.valid_rows = 1;
        g_fast_picks.picks_ptr = e1->h_picks_;
    }
    // Wave K (Slice 5 MTP): Commit token into GPU1 MTP draft block KV & update hn_[0..dh-1]
    // (temporarily rewind pos_ to pos_before to match upstream Engine::eval order before pos_ += n!).
    if (e1->draft_) {
        const int64_t pos_after = e1->pos_;
        e1->pos_ = pos_before;
        e1->draft_rows(tokens, had_ahead ? 1 : 0, 1);
        e1->pos_ = pos_after;
    }
    e1->on_eval_done(pos_before, 1);
    // Wave L5: In direct-DMA non-EP2 mode, sym_pp_launch_stage0 submits zero work after
    // sym_pp_send_r_async and GPU1 e1->st_ already waited on GPU0's completion flag before syncing above,
    // so an extra cross-device cudaStreamSynchronize(e0->st_) is purely redundant.
    cudaSetDevice(prev_dev);
}

// Wave J2/J3: DRY on-card MoE + tail helper for Engine::window(t) in 2..8.
// When t * n_used <= card_rows(), executes in a single pass with deferred MoE combine.
// When t * n_used > card_rows() (e.g., default --window 8 --no-draft where card_rows() == 32),
// chunks MoE+combine cleanly into <=4-row on-card slices via shift_rows() while slicing the
// pre-quantized g_moe_xn_cache (zero redundant xn_ quant, zero e->d_ overflow, 100% static graph!).
void sym_pp_window_moe_layer(Engine* e, Layer& L, int il, int t, bool allow_defer) {
    if (t * e->n_used_ <= e->card_rows()) {
        e->moe_shared(L, il, t);
        g_allow_defer_moe_combine = allow_defer;
        e->moe_card(L, il, t, false, -1, 0, false);
        e->layer_tail(L, il, t);
        g_allow_defer_moe_combine = false;
        return;
    }
    const int chunk = std::max(1, e->card_rows() / e->n_used_);
    const auto base_cache = g_moe_xn_cache;
    g_moe_xn_cache = {};
    int shifted = 0;
    struct ShiftRestoreGuard {
        Engine* eng;
        int& sh;
        ~ShiftRestoreGuard() {
            if (sh != 0) eng->shift_rows(-sh);
            g_moe_xn_cache = {};
            g_allow_defer_moe_combine = false;
        }
    } srg{e, shifted};

    for (int r0 = 0; r0 < t; r0 += chunk) {
        const int m = std::min(chunk, t - r0);
        if (r0 > 0) {
            e->shift_rows(chunk);
            shifted += chunk;
        }
        if (base_cache.valid && base_cache.eng == e && base_cache.rows == t &&
            base_cache.cx.x_u32 && base_cache.cx.x_scales && base_cache.cx.x_sums &&
            (base_cache.cx.n_in & 3) == 0) {
            gm::ImmaCompactX sub = base_cache.cx;
            sub.x_u32 = base_cache.cx.x_u32 + size_t(r0) * size_t(base_cache.cx.n_in >> 2);
            sub.x_scales = base_cache.cx.x_scales + r0;
            sub.x_sums = base_cache.cx.x_sums + r0;
            sub.rows = m;
            g_moe_xn_cache = {e, e->xn_, m, sub, true, base_cache.sh_gate_done_layer, -1, nullptr};
        } else {
            g_moe_xn_cache = {};
        }
        e->moe_shared(L, il, m);
        e->moe_card(L, il, m, false, -1, 0, false);
        g_allow_defer_moe_combine = false;
        e->layer_tail(L, il, m);
    }
}

// Wave J2 + Wave K (Black Magic 6): Multi-slot window stage0/stage1 for single-stream window() AND
// 2-stream Tik-Tok concurrent MTP (--batch-mtp) on 2x MTT S80!
//   - GPU0 Whole-Pass MUSA Graph with Deferred MoE Combine + 2-Engine Direct DMA D2D handoff (slot 0/1)
//   - GPU1 Whole-Pass MUSA Graph with Deferred MoE Combine + output_rows + U3 lm_head +
// Wave M6-B: Pure-CPU row-0 embedding + (pos, turn) preload into pinned host staging (h_r0[slot], h_at[0][slot])
// while GPU1 runs keep1+draft in N == 2, hiding CPU input lookup latency behind cudaEventSynchronize(ev_dr)!
// Strictly NO e0->cover(...), NO cudaMemcpyAsync H2D, and NO touch to e0->r_ / e0->st_.
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    if (!e0 || tok0 < 0 || tok0 >= e0->n_vocab_ || e0->image_at(e0->pos_)) return false;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != 0) cudaSetDevice(0);
    struct DevGuard {
        int dev;
        ~DevGuard() {
            if (dev != 0) cudaSetDevice(dev);
        }
    } dg{prev_dev};

    e0->end_read();
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(slot, 4u * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 8u);
    if (!h_r || !h_at) return false;

    gm::sym_pp_wait_h2d_done(0, slot);
    const float scale = e0->embed_scale();
    if (!e0->input(tok0, e0->pos_, h_r) && scale != 1.f) {
        for (size_t k = 0; k < e_row; ++k) h_r[k] *= scale;
    }
    for (int h = 1; h < e0->streams(); ++h) {
        std::memcpy(h_r + size_t(h) * e_row, h_r, e_row * sizeof(float));
    }
    h_at[0] = e0->pos_;
    h_at[1] = e0->turn(e0->pos_);
    return true;
}

//     fused argmax / likeliest_rows_musa + 8B*t D2H ALL inside the graph (with per-slot out_row_off!)
bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false, bool sibling_tree = false) {
    cudaSetDevice(0);
    e0->end_read();
    e0->cover(e0->pos_ + t);

    struct SiblingTreeStage0Guard {
        Engine* e = nullptr;
        bool qsa_armed = false;
        bool conv_armed = false;
        bool rec_armed = false;
        bool arm(Engine* eng, int rows, int64_t base_pos) noexcept {
            if ((rows != 3 && rows != 4) || !herd_q4_fp16_sibling_tree_arm ||
                !herd_imma_gdn_conv_sibling_tree_arm || !herd_q4_rec_sibling_tree_arm) {
                return false;
            }
            e = eng;
            if (!herd_q4_fp16_sibling_tree_arm(e, rows, base_pos)) { disarm(); return false; }
            qsa_armed = true;
            if (!herd_imma_gdn_conv_sibling_tree_arm(rows)) { disarm(); return false; }
            conv_armed = true;
            if (!herd_q4_rec_sibling_tree_arm(e, rows)) { disarm(); return false; }
            rec_armed = true;
            return true;
        }
        void disarm() noexcept {
            if (rec_armed && herd_q4_rec_sibling_tree_disarm) herd_q4_rec_sibling_tree_disarm(e);
            if (conv_armed && herd_imma_gdn_conv_sibling_tree_disarm) herd_imma_gdn_conv_sibling_tree_disarm();
            if (qsa_armed && herd_q4_fp16_sibling_tree_disarm) herd_q4_fp16_sibling_tree_disarm(e);
            rec_armed = false; conv_armed = false; qsa_armed = false; e = nullptr;
        }
        ~SiblingTreeStage0Guard() { disarm(); }
    } sib_guard{};
    if (sibling_tree && !sib_guard.arm(e0, t, e0->pos_)) {
        return false;
    }

    if (row0_preloaded && t > 4) row0_preloaded = false;
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    float* h_r = gm::sym_pp_host_r(slot, size_t(t) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, size_t(t) * 2u);
    if (!h_r || !h_at) return false;

    if (!row0_preloaded) gm::sym_pp_wait_h2d_done(0, slot);
    const float scale = e0->embed_scale();
    for (int i = row0_preloaded ? 1 : 0; i < t; ++i) {
        float* r = h_r + size_t(i) * r_row;
        if (!e0->input(tokens[i], e0->pos_ + i, r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e0->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = e0->pos_ + i;
        h_at[2 * i + 1] = e0->turn(e0->pos_ + (sibling_tree ? (i == 0 ? 0 : 1) : i));
    }

    const unsigned snap_bits = (t > 1) ? e0->snap_tokens(t) : 0u;
    e0->moe_left_ = false;
    e0->moe_left_scale_ = nullptr;
    e0->bell_ = false;
    e0->bell_defer_ = false;
    e0->rows_of_ = nullptr;
    e0->n_rows_of_ = 0;
    e0->windowed_ = (t > 1);
    e0->snap_bits_ = snap_bits;
    e0->snap_at_ = snap_dst ? snap_dst : e0->snap_;
    e0->tok_ = tokens;
    e0->reset_call();

    struct WinResetGuard {
        Engine* e;
        ~WinResetGuard() {
            e->windowed_ = false;
            e->snap_bits_ = 0;
            e->snap_at_ = e->snap_;
        }
    } wrg_win{e0};

    if (!gm::sym_pp_protect_r0(prev_slot >= 0 ? prev_slot : slot, e0->st_)) return false;
    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
        cudaMemcpyAsync(e0->at_, h_at, size_t(t) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    e0->begin_step(tokens, t);
    gm::sym_pp_mark_h2d_done(0, slot, e0->st_);

    bool whole_ok = e0->opt_.graphs && !e0->prompt_scratch_ && e0->can_record(t);
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L = e0->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e0->batched(L, t)));
    }

    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(5 + (e0->hi_ - e0->lo_)));
        wkey.push_back(sibling_tree ? 0x53595420 : 0x53594D20); // 'SYM '/'SYT ' window GPU0 namespace
        wkey.push_back(t);
        wkey.push_back(int(snap_bits));
        wkey.push_back(e0->bound_);
        wkey.push_back(snap_key);
        for (int il = e0->lo_; il < e0->hi_; ++il) wkey.push_back(e0->head_key(il, t));
    }

    static const bool prof_w0 = [] {
        const char* v = ::herd::env_str("HERD_MUSA_PROFILE_STAGE");
        return v && v[0] == '3';
    }();
    static std::atomic<int> prof_w0_cnt[5]{};
    const bool do_prof_w0 = prof_w0 && t >= 2 && t <= 4 &&
                            (prof_w0_cnt[t].fetch_add(1, std::memory_order_relaxed) + 1) == 5;
    if (do_prof_w0) {
        cudaEvent_t ev[6];
        for (int k = 0; k < 6; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0.0, t_qsa = 0.0, t_moe = 0.0, t_tail = 0.0;
        double t_hc_gr = 0.0, t_qkv_proj = 0.0, t_conv = 0.0, t_gdn_state = 0.0, t_wo = 0.0;
        auto prof_layer_head_5stage = [](Engine* eng, Layer& L, int il, int t_rows, cudaStream_t st,
                                         double& acc_hc_gr, double& acc_qkv_proj, double& acc_conv,
                                         double& acc_gdn_state, double& acc_wo) -> bool {
            auto* q4 = dynamic_cast<Qwen4*>(eng);
            if (!q4 || il >= int(q4->blocks_.size())) return false;
            auto& B = q4->blocks_[size_t(il)];
            if (!B.gdn || B.has_ple || q4->rows_of_ || !B.wqkv_gate.p || !B.beta_alpha.p ||
                q4->s_dim_ != 128 || t_rows >= 16) {
                return false;
            }
            cudaEvent_t pe[7];
            for (int k = 0; k < 7; ++k) cudaEventCreate(&pe[k]);
            if (il == q4->lo_) q4->gr_deferred_write_ = false;
            const bool deferred = q4->gr_deferred_write_;
            q4->gr_deferred_write_ = false;
            cudaEventRecord(pe[0], st);
            if (deferred) q4->gr_read_after_write(B.hc_attn, q4->r_, q4->fo_, q4->gr_inj_ffn_, q4->xn_, q4->xq_, q4->gr_inj_attn_, t_rows);
            else q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, t_rows);
            cudaEventRecord(pe[1], st);
            const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
            float* ys[2] = {q4->qkv_gate_, q4->beta_alpha_};
            if (!q4->lin_mixed(ws, ys, 2, t_rows)) {
                q4->lin(B.wqkv_gate, q4->xn_, q4->qkv_gate_, t_rows, q4->xq_);
                q4->lin(B.beta_alpha, q4->xn_, q4->beta_alpha_, t_rows, q4->xq_);
            }
            cudaEventRecord(pe[2], st);
            // q4_gdn_decode_fused fuses conv_l2_gates + state_reg + out_sigmoid_quant; attribute to gdn_state (conv=0.000).
            const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                              !(q4->mmq_ && t_rows >= strata::poly::kStageRows &&
                                Mmq::fits((int)B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                              (q4->d_inner_ % 32 == 0);
            q4_gdn_decode_fused(q4->qkv_gate_, q4->beta_alpha_, static_cast<const float*>(B.conv.p),
                                B.past, q4->qkv_, q4->alpha_, q4->beta_,
                                static_cast<const float*>(B.dt.p), static_cast<const float*>(B.a.p),
                                B.s, static_cast<const float*>(B.o_norm.p), q4->gated_,
                                q_wo ? q4->q8_ : nullptr,
                                q4->s_dim_, q4->v_heads_, q4->k_heads_, t_rows, q4->rms_eps_, st,
                                q4->snap_bits_ ? q4->snap_at_ + (B.past - q4->state_) : nullptr,
                                q4->snap_bits_ ? q4->snap_at_ + (B.s - q4->state_) : nullptr,
                                q4->rec_n_, q4->snap_bits_);
            cudaEventRecord(pe[3], st);
            q4->lin(B.wo, q4->gated_, q4->ao_, t_rows, q_wo ? q4->q8_ : nullptr);
            cudaEventRecord(pe[4], st);
            q4->gr_read_after_write(B.hc_ffn, q4->r_, q4->ao_, q4->gr_inj_attn_, q4->xn_, q4->xq_, q4->gr_inj_ffn_, t_rows);
            cudaEventRecord(pe[5], st);
            if (!q4->batched(L, t_rows)) q4->moe_router(L, t_rows);
            cudaEventRecord(pe[6], st);
            cudaEventSynchronize(pe[6]);
            float d_gr0 = 0.0f, d_qkv = 0.0f, d_st = 0.0f, d_wo = 0.0f, d_gr1 = 0.0f;
            cudaEventElapsedTime(&d_gr0, pe[0], pe[1]);
            cudaEventElapsedTime(&d_qkv, pe[1], pe[2]);
            cudaEventElapsedTime(&d_st, pe[2], pe[3]);
            cudaEventElapsedTime(&d_wo, pe[3], pe[4]);
            cudaEventElapsedTime(&d_gr1, pe[4], pe[5]);
            acc_hc_gr += (d_gr0 + d_gr1);
            acc_qkv_proj += d_qkv;
            acc_conv += 0.0;
            acc_gdn_state += d_st;
            acc_wo += d_wo;
            for (int k = 0; k < 7; ++k) cudaEventDestroy(pe[k]);
            return true;
        };
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e0->whole_rec_, e0->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        cudaEventRecord(ev[4], st0);
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            cudaEventRecord(ev[0], st0);
            if (!prof_layer_head_5stage(e0, L, il, t, st0, t_hc_gr, t_qkv_proj, t_conv, t_gdn_state, t_wo)) {
                e0->layer_head(L, il, t);
            }
            cudaEventRecord(ev[1], st0);
            herd_layer_dump_rows(e0, il, "ffn_in", e0->xn_, e0->n_embd_, nullptr, e0->pos_, t);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0.0f;
                cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) t_qsa += dt; else t_gdn += dt;
                continue;
            }
            const int nxt = e0->next_layer(il);
            const bool allow_defer =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !q4_0->opt_.dump);
            if (t * e0->n_used_ <= e0->card_rows()) {
                e0->moe_shared(L, il, t);
                g_allow_defer_moe_combine = allow_defer;
                e0->moe_card(L, il, t, false, -1, 0, false);
                cudaEventRecord(ev[2], st0);
                e0->layer_tail(L, il, t);
                g_allow_defer_moe_combine = false;
                cudaEventRecord(ev[3], st0);
                cudaEventSynchronize(ev[3]);
                float d_head = 0.0f, d_moe = 0.0f, d_tail = 0.0f;
                cudaEventElapsedTime(&d_head, ev[0], ev[1]);
                cudaEventElapsedTime(&d_moe, ev[1], ev[2]);
                cudaEventElapsedTime(&d_tail, ev[2], ev[3]);
                if ((il & 3) == 3) t_qsa += d_head; else t_gdn += d_head;
                t_moe += d_moe;
                t_tail += d_tail;
            } else {
                sym_pp_window_moe_layer(e0, L, il, t, allow_defer);
                cudaEventRecord(ev[3], st0);
                cudaEventSynchronize(ev[3]);
                float d_head = 0.0f, d_moe = 0.0f;
                cudaEventElapsedTime(&d_head, ev[0], ev[1]);
                cudaEventElapsedTime(&d_moe, ev[1], ev[3]);
                if ((il & 3) == 3) t_qsa += d_head; else t_gdn += d_head;
                t_moe += d_moe;
            }
            const int r_stride0 = q4_0 ? (e0->n_embd_ * q4_0->hc_) : e0->n_embd_;
            herd_layer_dump_rows(e0, il, "resid_post", e0->r_, r_stride0, nullptr, e0->pos_, t);
            herd_layer_dump_rows(e0, il, "moe_out", e0->fo_, e0->n_embd_, nullptr, e0->pos_, t);
        }
        flush_pending_moe_combine();
        cudaEventRecord(ev[5], st0);
        cudaEventSynchronize(ev[5]);
        float t_all = 0.0f;
        cudaEventElapsedTime(&t_all, ev[4], ev[5]);
        std::fprintf(stderr,
                     "[herd-prof-w0] t=%d lo=%d hi=%d total=%.3f gdn=%.3f qsa=%.3f moe=%.3f ltail=%.3f hc_gr=%.3f qkv_proj=%.3f conv=%.3f gdn_state=%.3f wo=%.3f\n",
                     t, e0->lo_, e0->hi_, t_all, t_gdn, t_qsa, t_moe, t_tail, t_hc_gr, t_qkv_proj, t_conv, t_gdn_state, t_wo);
        for (int k = 0; k < 6; ++k) cudaEventDestroy(ev[k]);
    } else
    if (const bool graph_ct0 = [] { const char* v = ::herd::env_str("HERD_MUSA_PROFILE_STAGE"); return v && v[0] == '4'; }(); graph_ct0 && t >= 2 && t <= 4) {
        static std::atomic<int> ct0_calls[5]{};
        const int call_n = ct0_calls[t].fetch_add(1, std::memory_order_relaxed) + 1;
        uint64_t* ts_buf = gm::sym_pp_graph_ts_buf(0, 128);
        const bool do_dump = (call_n == 12 && ts_buf != nullptr);
        cudaEvent_t ev_s = nullptr, ev_e = nullptr;
        if (do_dump) { cudaEventCreate(&ev_s); cudaEventCreate(&ev_e); cudaEventRecord(ev_s, st0); }
        sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
            struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e0->whole_rec_, e0->whole_rec_};
            DeferMoeCombineGuard dmcg{};
            auto* q4_0 = dynamic_cast<Qwen4*>(e0);
            e0->whole_rec_ = true;
            e0->moe_left_ = false;
            e0->moe_left_scale_ = nullptr;
            for (int k = 0; k <= 10; ++k) gm::sym_pp_graph_ts_mark(ts_buf, k, st0);
            int ti = 11;
            for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
                Layer& L = e0->layers_[size_t(il)];
                const bool probe_gdn = (il >= 4 && il <= 6 && q4_0 && il < int(q4_0->blocks_.size()) && q4_0->blocks_[size_t(il)].gdn && !q4_0->blocks_[size_t(il)].has_ple && !q4_0->rows_of_);
                const bool probe_qsa = (il == 7 && q4_0 && il < int(q4_0->blocks_.size()) && !q4_0->blocks_[size_t(il)].gdn && !q4_0->blocks_[size_t(il)].has_ple && !q4_0->rows_of_);
                if (probe_gdn || probe_qsa) {
                    auto& B = q4_0->blocks_[size_t(il)];
                    if (il == q4_0->lo_) q4_0->gr_deferred_write_ = false;
                    const bool deferred = q4_0->gr_deferred_write_;
                    q4_0->gr_deferred_write_ = false;
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st0);
                    if (deferred) q4_0->gr_read_after_write(B.hc_attn, q4_0->r_, q4_0->fo_, q4_0->gr_inj_ffn_, q4_0->xn_, q4_0->xq_, q4_0->gr_inj_attn_, t);
                    else q4_0->gr_read(B.hc_attn, q4_0->r_, q4_0->xn_, q4_0->xq_, q4_0->gr_inj_attn_, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st0);
                    if (B.gdn) q4_0->gdn(B, t);
                    else q4_0->attn(B, il, q4_0->pos_, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st0);
                    q4_0->gr_read_after_write(B.hc_ffn, q4_0->r_, q4_0->ao_, q4_0->gr_inj_attn_, q4_0->xn_, q4_0->xq_, q4_0->gr_inj_ffn_, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st0);
                    if (!q4_0->batched(L, t)) q4_0->moe_router(L, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st0);
                } else {
                    e0->layer_head(L, il, t);
                }
                herd_layer_dump_rows(e0, il, "ffn_in", e0->xn_, e0->n_embd_, nullptr, e0->pos_, t);
                if (!L.moe) continue;
                const int nxt = e0->next_layer(il);
                const bool allow_defer =
                    (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                     !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !q4_0->opt_.dump);
                sym_pp_window_moe_layer(e0, L, il, t, allow_defer);
                if (probe_gdn || probe_qsa) gm::sym_pp_graph_ts_mark(ts_buf, ti++, st0);
            }
            flush_pending_moe_combine();
            gm::sym_pp_graph_ts_mark(ts_buf, ti++, st0);
        });
        if (do_dump) {
            cudaEventRecord(ev_e, st0);
            uint64_t h[128] = {};
            if (gm::sym_pp_graph_ts_read(ts_buf, h, 40, st0)) {
                float total_ms = 0.0f;
                cudaEventElapsedTime(&total_ms, ev_s, ev_e);
                const int end_idx = 11 + 4 * 6;
                const double tot_ticks = double(h[end_idx] - h[0]);
                const double us_per_tick = (tot_ticks > 0.0) ? (double(total_ms) * 1000.0 / tot_ticks) : 0.0;
                const double empty_us = double(h[10] - h[0]) * us_per_tick / 10.0;
                auto seg = [&](int a, int b) { double d = double(h[b] - h[a]) * us_per_tick - empty_us; return d > 0.0 ? d : 0.0; };
                double s_gr0 = 0, s_gdn = 0, s_gr1 = 0, s_rt = 0, s_moe_g = 0;
                for (int g = 0; g < 3; ++g) {
                    int o = 11 + g * 6;
                    s_gr0 += seg(o, o + 1); s_gdn += seg(o + 1, o + 2); s_gr1 += seg(o + 2, o + 3);
                    s_rt += seg(o + 3, o + 4); s_moe_g += seg(o + 4, o + 5);
                }
                int oq = 11 + 18;
                double q_gr0 = seg(oq, oq + 1), q_attn = seg(oq + 1, oq + 2), q_gr1 = seg(oq + 2, oq + 3),
                       q_rt = seg(oq + 3, oq + 4), q_moe = seg(oq + 4, oq + 5);
                std::fprintf(stderr,
                    "[herd-graph-ct] dev=0 total_ms=%.3f empty_node_us=%.2f per_gdn_us(gr0=%.1f gdn=%.1f gr1=%.1f rt=%.1f moe=%.1f sum=%.1f) per_qsa_us(gr0=%.1f attn=%.1f gr1=%.1f rt=%.1f moe=%.1f sum=%.1f)\n",
                    total_ms, empty_us, s_gr0/3.0, s_gdn/3.0, s_gr1/3.0, s_rt/3.0, s_moe_g/3.0,
                    (s_gr0+s_gdn+s_gr1+s_rt+s_moe_g)/3.0,
                    q_gr0, q_attn, q_gr1, q_rt, q_moe, q_gr0+q_attn+q_gr1+q_rt+q_moe);
            }
            cudaEventDestroy(ev_s); cudaEventDestroy(ev_e);
        }
    } else sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e0->whole_rec_, e0->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->layer_head(L, il, t);
            herd_layer_dump_rows(e0, il, "ffn_in", e0->xn_, e0->n_embd_, nullptr, e0->pos_, t);
            if (!L.moe) continue;
            const int nxt = e0->next_layer(il);
            const bool allow_defer =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !q4_0->opt_.dump);
            sym_pp_window_moe_layer(e0, L, il, t, allow_defer);
            const int r_stride0 = q4_0 ? (e0->n_embd_ * q4_0->hc_) : e0->n_embd_;
            herd_layer_dump_rows(e0, il, "resid_post", e0->r_, r_stride0, nullptr, e0->pos_, t);
            herd_layer_dump_rows(e0, il, "moe_out", e0->fo_, e0->n_embd_, nullptr, e0->pos_, t);
        }
        flush_pending_moe_combine();
    });

    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_, host_pass_dst, nullptr, 0u)) {
        std::fprintf(stderr, "[herd-sym-pp] cannot send window after GPU0 verification\n");
        std::abort();
    }

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(t) * int64_t(e0->n_used_);
    }
    std::copy(tokens, tokens + t, e0->win_tok_);
    e0->win_ = t;
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, e0->bound());
    }
    return true;
}

bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t, bool picks,
                          int slot = 0, int out_row_off = 0, float* snap_dst = nullptr, int snap_key = 0,
                          bool split_lmhead = false,
                          int push_hn_slot = -1, int prev_hn_slot = -1,
                          bool sibling_tree = false) {
    cudaSetDevice(1);
    e1->end_read();
    e1->cover(e1->pos_ + t);

    struct SiblingTreeStage1Guard {
        Engine* e = nullptr;
        bool qsa_armed = false;
        bool conv_armed = false;
        bool rec_armed = false;
        bool arm(Engine* eng, int rows, int64_t base_pos) noexcept {
            if ((rows != 3 && rows != 4) || !herd_q4_fp16_sibling_tree_arm ||
                !herd_imma_gdn_conv_sibling_tree_arm || !herd_q4_rec_sibling_tree_arm) {
                return false;
            }
            e = eng;
            if (!herd_q4_fp16_sibling_tree_arm(e, rows, base_pos)) { disarm(); return false; }
            qsa_armed = true;
            if (!herd_imma_gdn_conv_sibling_tree_arm(rows)) { disarm(); return false; }
            conv_armed = true;
            if (!herd_q4_rec_sibling_tree_arm(e, rows)) { disarm(); return false; }
            rec_armed = true;
            return true;
        }
        void disarm() noexcept {
            if (rec_armed && herd_q4_rec_sibling_tree_disarm) herd_q4_rec_sibling_tree_disarm(e);
            if (conv_armed && herd_imma_gdn_conv_sibling_tree_disarm) herd_imma_gdn_conv_sibling_tree_disarm();
            if (qsa_armed && herd_q4_fp16_sibling_tree_disarm) herd_q4_fp16_sibling_tree_disarm(e);
            rec_armed = false; conv_armed = false; qsa_armed = false; e = nullptr;
        }
        ~SiblingTreeStage1Guard() { disarm(); }
    } sib_guard{};
    if (sibling_tree && !sib_guard.arm(e1, t, e1->pos_)) {
        return false;
    }

    const size_t e_row = size_t(e1->n_embd_);
    const size_t r_row = size_t(e1->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    long long* h_at = gm::sym_pp_host_at(1, slot, size_t(t) * 2u);
    if (!h_at) return false;

    gm::sym_pp_wait_h2d_done(1, slot);
    for (int i = 0; i < t; ++i) {
        h_at[2 * i] = e1->pos_ + i;
        h_at[2 * i + 1] = e1->turn(e1->pos_ + (sibling_tree ? (i == 0 ? 0 : 1) : i));
    }

    const unsigned snap_bits = (t > 1) ? e1->snap_tokens(t) : 0u;
    e1->picks_ = picks;
    e1->step_picks_ = false;
    e1->moe_left_ = false;
    e1->moe_left_scale_ = nullptr;
    e1->bell_ = false;
    e1->bell_defer_ = false;
    e1->rows_of_ = nullptr;
    e1->n_rows_of_ = 0;
    e1->windowed_ = (t > 1);
    e1->snap_bits_ = snap_bits;
    e1->snap_at_ = snap_dst ? snap_dst : e1->snap_;
    e1->tok_ = tokens;
    e1->reset_call();

    struct WinResetGuard {
        Engine* e;
        ~WinResetGuard() {
            e->windowed_ = false;
            e->snap_bits_ = 0;
            e->snap_at_ = e->snap_;
        }
    } wrg_win{e1};

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    if (cudaMemcpyAsync(e1->at_, h_at, size_t(t) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(1, slot, e1->st_);

    if (!gm::sym_pp_recv_r_async(slot, e1->r_, r_bytes, e1->st_)) return false;
    if (prev_hn_slot >= 0 && !gm::sym_pp_protect_hn1(prev_hn_slot, e1->st_)) return false;

    e1->begin_step(tokens, t);

    bool whole_ok = e1->opt_.graphs && !e1->prompt_scratch_ && e1->can_record(t) &&
                    musa_b2_top2_diag_graph_ok();
    for (int il = e1->lo_; il < e1->hi_ && whole_ok; ++il) {
        const Layer& L = e1->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e1->batched(L, t)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(6 + (e1->hi_ - e1->lo_)));
        wkey.push_back((sibling_tree ? 0x53595430 : 0x53594D30) | (picks ? 1 : 0) | (e1->draft_ ? 4 : 0) |
                       (split_lmhead ? 8 : 0) |
                       ((dynamic_cast<Qwen4*>(e1) && dynamic_cast<Qwen4*>(e1)->df2_) ? 16 : 0)); // 'SYM0'/'SYT0' window GPU1 namespace
        wkey.push_back(t);
        wkey.push_back(int(snap_bits));
        wkey.push_back(e1->bound_);
        wkey.push_back(out_row_off);
        wkey.push_back(snap_key); // 0x100 + sequence and 0x200 + slot select different snapshots.
        for (int il = e1->lo_; il < e1->hi_; ++il) wkey.push_back(e1->head_key(il, t));
    }

    static const bool prof_w1 = [] {
        const char* v = ::herd::env_str("HERD_MUSA_PROFILE_STAGE");
        return v && v[0] == '3';
    }();
    static std::atomic<int> prof_w1_cnt[5]{};
    const bool do_prof_w1 = prof_w1 && t >= 2 && t <= 4 &&
                            (prof_w1_cnt[t].fetch_add(1, std::memory_order_relaxed) + 1) == 5;
    if (do_prof_w1) {
        cudaEvent_t ev[7];
        for (int k = 0; k < 7; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0.0, t_qsa = 0.0, t_moe = 0.0, t_tail = 0.0;
        double t_hc_gr = 0.0, t_qkv_proj = 0.0, t_conv = 0.0, t_gdn_state = 0.0, t_wo = 0.0;
        auto prof_layer_head_5stage = [](Engine* eng, Layer& L, int il, int t_rows, cudaStream_t st,
                                         double& acc_hc_gr, double& acc_qkv_proj, double& acc_conv,
                                         double& acc_gdn_state, double& acc_wo) -> bool {
            auto* q4 = dynamic_cast<Qwen4*>(eng);
            if (!q4 || il >= int(q4->blocks_.size())) return false;
            auto& B = q4->blocks_[size_t(il)];
            if (!B.gdn || B.has_ple || q4->rows_of_ || !B.wqkv_gate.p || !B.beta_alpha.p ||
                q4->s_dim_ != 128 || t_rows >= 16) {
                return false;
            }
            cudaEvent_t pe[7];
            for (int k = 0; k < 7; ++k) cudaEventCreate(&pe[k]);
            if (il == q4->lo_) q4->gr_deferred_write_ = false;
            const bool deferred = q4->gr_deferred_write_;
            q4->gr_deferred_write_ = false;
            cudaEventRecord(pe[0], st);
            if (deferred) q4->gr_read_after_write(B.hc_attn, q4->r_, q4->fo_, q4->gr_inj_ffn_, q4->xn_, q4->xq_, q4->gr_inj_attn_, t_rows);
            else q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, t_rows);
            cudaEventRecord(pe[1], st);
            const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
            float* ys[2] = {q4->qkv_gate_, q4->beta_alpha_};
            if (!q4->lin_mixed(ws, ys, 2, t_rows)) {
                q4->lin(B.wqkv_gate, q4->xn_, q4->qkv_gate_, t_rows, q4->xq_);
                q4->lin(B.beta_alpha, q4->xn_, q4->beta_alpha_, t_rows, q4->xq_);
            }
            cudaEventRecord(pe[2], st);
            // q4_gdn_decode_fused fuses conv_l2_gates + state_reg + out_sigmoid_quant; attribute to gdn_state (conv=0.000).
            const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                              !(q4->mmq_ && t_rows >= strata::poly::kStageRows &&
                                Mmq::fits((int)B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                              (q4->d_inner_ % 32 == 0);
            q4_gdn_decode_fused(q4->qkv_gate_, q4->beta_alpha_, static_cast<const float*>(B.conv.p),
                                B.past, q4->qkv_, q4->alpha_, q4->beta_,
                                static_cast<const float*>(B.dt.p), static_cast<const float*>(B.a.p),
                                B.s, static_cast<const float*>(B.o_norm.p), q4->gated_,
                                q_wo ? q4->q8_ : nullptr,
                                q4->s_dim_, q4->v_heads_, q4->k_heads_, t_rows, q4->rms_eps_, st,
                                q4->snap_bits_ ? q4->snap_at_ + (B.past - q4->state_) : nullptr,
                                q4->snap_bits_ ? q4->snap_at_ + (B.s - q4->state_) : nullptr,
                                q4->rec_n_, q4->snap_bits_);
            cudaEventRecord(pe[3], st);
            q4->lin(B.wo, q4->gated_, q4->ao_, t_rows, q_wo ? q4->q8_ : nullptr);
            cudaEventRecord(pe[4], st);
            q4->gr_read_after_write(B.hc_ffn, q4->r_, q4->ao_, q4->gr_inj_attn_, q4->xn_, q4->xq_, q4->gr_inj_ffn_, t_rows);
            cudaEventRecord(pe[5], st);
            if (!q4->batched(L, t_rows)) q4->moe_router(L, t_rows);
            cudaEventRecord(pe[6], st);
            cudaEventSynchronize(pe[6]);
            float d_gr0 = 0.0f, d_qkv = 0.0f, d_st = 0.0f, d_wo = 0.0f, d_gr1 = 0.0f;
            cudaEventElapsedTime(&d_gr0, pe[0], pe[1]);
            cudaEventElapsedTime(&d_qkv, pe[1], pe[2]);
            cudaEventElapsedTime(&d_st, pe[2], pe[3]);
            cudaEventElapsedTime(&d_wo, pe[3], pe[4]);
            cudaEventElapsedTime(&d_gr1, pe[4], pe[5]);
            acc_hc_gr += (d_gr0 + d_gr1);
            acc_qkv_proj += d_qkv;
            acc_conv += 0.0;
            acc_gdn_state += d_st;
            acc_wo += d_wo;
            for (int k = 0; k < 7; ++k) cudaEventDestroy(pe[k]);
            return true;
        };
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e1->whole_rec_, e1->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        cudaEventRecord(ev[4], st1);
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            cudaEventRecord(ev[0], st1);
            if (!prof_layer_head_5stage(e1, L, il, t, st1, t_hc_gr, t_qkv_proj, t_conv, t_gdn_state, t_wo)) {
                e1->layer_head(L, il, t);
            }
            cudaEventRecord(ev[1], st1);
            herd_layer_dump_rows(e1, il, "ffn_in", e1->xn_, e1->n_embd_, nullptr, e1->pos_, t);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0.0f;
                cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) t_qsa += dt; else t_gdn += dt;
                continue;
            }
            const int nxt = e1->next_layer(il);
            const bool is_df2_tap =
                (q4_1 != nullptr && q4_1->df2_ != nullptr &&
                 il < int(q4_1->df2_tap_slot_.size()) && q4_1->df2_tap_slot_[size_t(il)] >= 0);
            const bool allow_defer =
                (q4_1 != nullptr && !is_df2_tap && !q4_1->opt_.dump &&
                 (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
            if (t * e1->n_used_ <= e1->card_rows()) {
                e1->moe_shared(L, il, t);
                g_allow_defer_moe_combine = allow_defer;
                e1->moe_card(L, il, t, false, -1, 0, false);
                cudaEventRecord(ev[2], st1);
                e1->layer_tail(L, il, t);
                g_allow_defer_moe_combine = false;
                cudaEventRecord(ev[3], st1);
                cudaEventSynchronize(ev[3]);
                float d_head = 0.0f, d_moe = 0.0f, d_tail = 0.0f;
                cudaEventElapsedTime(&d_head, ev[0], ev[1]);
                cudaEventElapsedTime(&d_moe, ev[1], ev[2]);
                cudaEventElapsedTime(&d_tail, ev[2], ev[3]);
                if ((il & 3) == 3) t_qsa += d_head; else t_gdn += d_head;
                t_moe += d_moe;
                t_tail += d_tail;
            } else {
                sym_pp_window_moe_layer(e1, L, il, t, allow_defer);
                cudaEventRecord(ev[3], st1);
                cudaEventSynchronize(ev[3]);
                float d_head = 0.0f, d_moe = 0.0f;
                cudaEventElapsedTime(&d_head, ev[0], ev[1]);
                cudaEventElapsedTime(&d_moe, ev[1], ev[3]);
                if ((il & 3) == 3) t_qsa += d_head; else t_gdn += d_head;
                t_moe += d_moe;
            }
            const int r_stride1 = q4_1 ? (e1->n_embd_ * q4_1->hc_) : e1->n_embd_;
            herd_layer_dump_rows(e1, il, "resid_post", e1->r_, r_stride1, nullptr, e1->pos_, t);
            herd_layer_dump_rows(e1, il, "moe_out", e1->fo_, e1->n_embd_, nullptr, e1->pos_, t);
        }
        cudaEventRecord(ev[5], st1);
        e1->output_rows(0, t, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
            const size_t dh = size_t(e1->draft_h_floats());
            (void)cudaMemcpyAsync(e1->hn_ + dh, e1->r_, size_t(t) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st1);
        }
        sym_pp_gpu1_tail_logits(e1, t, picks, /*eval_logits_dst=*/false, st1, out_row_off, split_lmhead,
                                nullptr, e1->pos_, nullptr);
        cudaEventRecord(ev[6], st1);
        cudaEventSynchronize(ev[6]);
        float t_lmhead = 0.0f, t_all = 0.0f;
        cudaEventElapsedTime(&t_lmhead, ev[5], ev[6]);
        cudaEventElapsedTime(&t_all, ev[4], ev[6]);
        std::fprintf(stderr,
                     "[herd-prof-w1] t=%d lo=%d hi=%d total=%.3f gdn=%.3f qsa=%.3f moe=%.3f ltail=%.3f lmhead=%.3f hc_gr=%.3f qkv_proj=%.3f conv=%.3f gdn_state=%.3f wo=%.3f\n",
                     t, e1->lo_, e1->hi_, t_all, t_gdn, t_qsa, t_moe, t_tail, t_lmhead, t_hc_gr, t_qkv_proj, t_conv, t_gdn_state, t_wo);
        for (int k = 0; k < 7; ++k) cudaEventDestroy(ev[k]);
    } else
    if (const bool graph_ct1 = [] { const char* v = ::herd::env_str("HERD_MUSA_PROFILE_STAGE"); return v && v[0] == '4'; }(); graph_ct1 && t >= 2 && t <= 4) {
        static std::atomic<int> ct1_calls[5]{};
        const int call_n = ct1_calls[t].fetch_add(1, std::memory_order_relaxed) + 1;
        uint64_t* ts_buf = gm::sym_pp_graph_ts_buf(1, 128);
        const bool do_dump = (call_n == 12 && ts_buf != nullptr);
        cudaEvent_t ev_s = nullptr, ev_e = nullptr;
        if (do_dump) { cudaEventCreate(&ev_s); cudaEventCreate(&ev_e); cudaEventRecord(ev_s, st1); }
        sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
            struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e1->whole_rec_, e1->whole_rec_};
            DeferMoeCombineGuard dmcg{};
            auto* q4_1 = dynamic_cast<Qwen4*>(e1);
            e1->whole_rec_ = true;
            e1->moe_left_ = false;
            e1->moe_left_scale_ = nullptr;
            for (int k = 0; k <= 10; ++k) gm::sym_pp_graph_ts_mark(ts_buf, k, st1);
            int ti = 11;
            for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
                Layer& L = e1->layers_[size_t(il)];
                const bool probe_gdn = (il >= 24 && il <= 26 && q4_1 && il < int(q4_1->blocks_.size()) && q4_1->blocks_[size_t(il)].gdn && !q4_1->blocks_[size_t(il)].has_ple && !q4_1->rows_of_);
                const bool probe_qsa = (il == 27 && q4_1 && il < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(il)].gdn && !q4_1->blocks_[size_t(il)].has_ple && !q4_1->rows_of_);
                if (probe_gdn || probe_qsa) {
                    auto& B = q4_1->blocks_[size_t(il)];
                    if (il == q4_1->lo_) q4_1->gr_deferred_write_ = false;
                    const bool deferred = q4_1->gr_deferred_write_;
                    q4_1->gr_deferred_write_ = false;
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
                    if (deferred) q4_1->gr_read_after_write(B.hc_attn, q4_1->r_, q4_1->fo_, q4_1->gr_inj_ffn_, q4_1->xn_, q4_1->xq_, q4_1->gr_inj_attn_, t);
                    else q4_1->gr_read(B.hc_attn, q4_1->r_, q4_1->xn_, q4_1->xq_, q4_1->gr_inj_attn_, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
                    if (B.gdn) q4_1->gdn(B, t);
                    else q4_1->attn(B, il, q4_1->pos_, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
                    q4_1->gr_read_after_write(B.hc_ffn, q4_1->r_, q4_1->ao_, q4_1->gr_inj_attn_, q4_1->xn_, q4_1->xq_, q4_1->gr_inj_ffn_, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
                    if (!q4_1->batched(L, t)) q4_1->moe_router(L, t);
                    gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
                } else {
                    e1->layer_head(L, il, t);
                }
                herd_layer_dump_rows(e1, il, "ffn_in", e1->xn_, e1->n_embd_, nullptr, e1->pos_, t);
                if (!L.moe) continue;
                const int nxt = e1->next_layer(il);
                const bool is_df2_tap = (q4_1 != nullptr && q4_1->df2_ != nullptr && il < int(q4_1->df2_tap_slot_.size()) && q4_1->df2_tap_slot_[size_t(il)] >= 0);
                const bool allow_defer = (q4_1 != nullptr && !is_df2_tap && !q4_1->opt_.dump && (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
                sym_pp_window_moe_layer(e1, L, il, t, allow_defer);
                if (probe_gdn || probe_qsa) gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
            }
            gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
            e1->output_rows(0, t, e1->xn_);
            flush_pending_moe_combine();
            if (e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
                const size_t dh = size_t(e1->draft_h_floats());
                (void)cudaMemcpyAsync(e1->hn_ + dh, e1->r_, size_t(t) * dh * sizeof(float), cudaMemcpyDeviceToDevice, st1);
            }
            sym_pp_gpu1_tail_logits(e1, t, picks, /*eval_logits_dst=*/false, st1, out_row_off, split_lmhead, nullptr, e1->pos_, nullptr);
            gm::sym_pp_graph_ts_mark(ts_buf, ti++, st1);
        });
        if (do_dump) {
            cudaEventRecord(ev_e, st1);
            uint64_t h[128] = {};
            if (gm::sym_pp_graph_ts_read(ts_buf, h, 42, st1)) {
                float total_ms = 0.0f;
                cudaEventElapsedTime(&total_ms, ev_s, ev_e);
                const int end_idx = 11 + 4 * 6 + 1;
                const double tot_ticks = double(h[end_idx] - h[0]);
                const double us_per_tick = (tot_ticks > 0.0) ? (double(total_ms) * 1000.0 / tot_ticks) : 0.0;
                const double empty_us = double(h[10] - h[0]) * us_per_tick / 10.0;
                auto seg = [&](int a, int b) { double d = double(h[b] - h[a]) * us_per_tick - empty_us; return d > 0.0 ? d : 0.0; };
                double s_gr0 = 0, s_gdn = 0, s_gr1 = 0, s_rt = 0, s_moe_g = 0;
                for (int g = 0; g < 3; ++g) {
                    int o = 11 + g * 6;
                    s_gr0 += seg(o, o + 1); s_gdn += seg(o + 1, o + 2); s_gr1 += seg(o + 2, o + 3);
                    s_rt += seg(o + 3, o + 4); s_moe_g += seg(o + 4, o + 5);
                }
                int oq = 11 + 18;
                double q_gr0 = seg(oq, oq + 1), q_attn = seg(oq + 1, oq + 2), q_gr1 = seg(oq + 2, oq + 3),
                       q_rt = seg(oq + 3, oq + 4), q_moe = seg(oq + 4, oq + 5), lmh = seg(oq + 6, oq + 7);
                std::fprintf(stderr,
                    "[herd-graph-ct] dev=1 total_ms=%.3f empty_node_us=%.2f per_gdn_us(gr0=%.1f gdn=%.1f gr1=%.1f rt=%.1f moe=%.1f sum=%.1f) per_qsa_us(gr0=%.1f attn=%.1f gr1=%.1f rt=%.1f moe=%.1f sum=%.1f) lmhead_us=%.1f\n",
                    total_ms, empty_us, s_gr0/3.0, s_gdn/3.0, s_gr1/3.0, s_rt/3.0, s_moe_g/3.0,
                    (s_gr0+s_gdn+s_gr1+s_rt+s_moe_g)/3.0,
                    q_gr0, q_attn, q_gr1, q_rt, q_moe, q_gr0+q_attn+q_gr1+q_rt+q_moe, lmh);
            }
            cudaEventDestroy(ev_s); cudaEventDestroy(ev_e);
        }
    } else sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e1->whole_rec_, e1->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->layer_head(L, il, t);
            herd_layer_dump_rows(e1, il, "ffn_in", e1->xn_, e1->n_embd_, nullptr, e1->pos_, t);
            if (!L.moe) continue;
            const int nxt = e1->next_layer(il);
            // Wave X16-A: Narrow df2_ defer exclusion to tap layers only (matches qwen4.cpp:2341),
            // preserving deferred moe_combine on all non-tap GPU1 layers while guaranteeing tap writes.
            const bool is_df2_tap =
                (q4_1 != nullptr && q4_1->df2_ != nullptr &&
                 il < int(q4_1->df2_tap_slot_.size()) && q4_1->df2_tap_slot_[size_t(il)] >= 0);
            const bool allow_defer =
                (q4_1 != nullptr && !is_df2_tap && !q4_1->opt_.dump &&
                 (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
            sym_pp_window_moe_layer(e1, L, il, t, allow_defer);
            const int r_stride1 = q4_1 ? (e1->n_embd_ * q4_1->hc_) : e1->n_embd_;
            herd_layer_dump_rows(e1, il, "resid_post", e1->r_, r_stride1, nullptr, e1->pos_, t);
            herd_layer_dump_rows(e1, il, "moe_out", e1->fo_, e1->n_embd_, nullptr, e1->pos_, t);
        }
        e1->output_rows(0, t, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
            const size_t dh = size_t(e1->draft_h_floats());
            (void)cudaMemcpyAsync(e1->hn_ + dh, e1->r_, size_t(t) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st1);
        }
        sym_pp_gpu1_tail_logits(e1, t, picks, /*eval_logits_dst=*/false, st1, out_row_off, split_lmhead,
                                nullptr, e1->pos_, nullptr);
    });


    if (push_hn_slot >= 0 && e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
        const size_t dh = size_t(e1->draft_h_floats());
        if (!gm::sym_pp_send_hn_to_gpu0_async(push_hn_slot, e1->hn_ + dh,
                                              size_t(t) * dh * sizeof(float), e1->st_)) {
            return false;
        }
    }

    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(t) * int64_t(e1->n_used_);
    }
    std::copy(tokens, tokens + t, e1->win_tok_);
    e1->win_ = t;
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e1, e1->bound());
    }
    return true;
}

// ============================================================================
// Wave K (Black Magic 6): 2-Stream (and multi-stream) Concurrent Native MTP
//   (BGEN --batch-mtp) on 2x MTT S80 with 100% GPU0/GPU1 Tik-Tok Window Overlap!
//   - draft_many: GPU1 runs accelerated U4 musa_q4_draft_step per live slot (8B D2H top-1)
//   - step(4-arg): overlaps slot 0 on GPU1 with slot 1 on GPU0 via dual Direct DMA mailboxes,
//                  storing per-seq GDN rollback snapshots in step_snap_[seq] (0 extra cudaMalloc!)
//   - keep_step: commits/rewinds GDN state & updates GPU1 blk.40 KV + hn_ per kept[i] in {1, 2}.
// ============================================================================
struct SymBatchMtpEntry {
    int seq = 0;
    int win_len = 1;
    int row_off = 0;
    int snap_key = 0;
    int32_t toks[2] = {0, 0};
    float* snap0 = nullptr;
    float* snap1 = nullptr;
};

struct SymBatchMtpPending {
    std::vector<SymBatchMtpEntry> entries;
};

std::mutex& sym_batch_mtp_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<Engine*, SymBatchMtpPending>& sym_batch_mtp_map() {
    static std::unordered_map<Engine*, SymBatchMtpPending> m;
    return m;
}

// Wave L3: Whole-Draft MUSA Graph for blk.40 MTP + Fused draft_rows U3 Argmax + 8B D2H!
// Shared by single-stream Engine::draft (musa_sym_pp_draft) AND 2-stream --batch-mtp (musa_sym_pp_draft_many).
// Keeps embed H2D + at_ (pos, turn) H2D strictly OUTSIDE the graph (per-slot staging prevents host overwrite races)
// and captures all ~15 blk.40 kernels + U3 truncated argmax + 8B D2H into 1 cached GPU1 cudaGraphLaunch!
bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot,
                                    int split_blocks = 0,
                                    bool need_own = true,
                                    int at_slot_base = 0) {
    static const bool mtp_draft_on = ::herd::env_flag_01("HERD_MUSA_MTP_DRAFT", true);
    if (!mtp_draft_on || !e || !e->all_cached() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe || !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst || !h_dst ||
        e->bell_ || e->card_far_ || e->opt_.dump || e->card_rows() < e->n_used_ ||
        e->basinkv_on() || e->kv_ring() > 0 || e->image_at(e->pos_ + i) ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) {
        return false;
    }

    const int il = e->n_layer_;
    const int64_t pos = e->pos_ + i;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    // Protect pinned host staging buffer e->h_r_ across multi-slot async launches.
    // Wave M5-A1: Use physically disjoint h_r_[2..3] + dedicated per-slot ev_hr_slot[2] for host_slot
    // in {0, 1} when hr_cap >= 4, so upstream ungraphed draft_input_q4 (h_r_[0..1] + e->ev_hr_),
    // graphed draft_step (h_r_[2..3] + ev_hr_slot), and graphed musa_q4_draft_rows (h_r_[4..11])
    // NEVER collide or stall each other!
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int hr_cap = std::max(1, e->rows_);
    static cudaEvent_t ev_hr_slot[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static bool ev_hr_slot_armed[2][2] = {{false, false}, {false, false}};
    const bool use_slot_ev = (host_slot >= 0 && host_slot < 2 && hr_cap >= 4);
    const int hr_slot = use_slot_ev ? (2 + host_slot) : ((host_slot >= 0) ? (host_slot % hr_cap) : 0);
    if (use_slot_ev) {
        if (!ev_hr_slot[dev_idx][host_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
                ev_hr_slot[dev_idx][host_slot] = ev;
            }
        } else if (ev_hr_slot_armed[dev_idx][host_slot]) {
            (void)cudaEventSynchronize(ev_hr_slot[dev_idx][host_slot]);
            ev_hr_slot_armed[dev_idx][host_slot] = false;
        }
    } else {
        if (!e->ev_hr_) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) e->ev_hr_ = ev;
        } else if (host_slot <= 0 || host_slot >= hr_cap) {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    e->input(token, pos, h_r_ptr);
    if (cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (use_slot_ev) {
        if (ev_hr_slot[dev_idx][host_slot] &&
            cudaEventRecord(ev_hr_slot[dev_idx][host_slot], st) == cudaSuccess) {
            ev_hr_slot_armed[dev_idx][host_slot] = true;
        }
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    // Update device-side (pos, turn) in e->at_ OUTSIDE the graph via 2-slot pinned staging.
    const int at_slot = at_slot_base + ((host_slot >= 0) ? (host_slot & 1) : 0);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 2u);
    if (h_at) {
        gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
        h_at[0] = pos;
        h_at[1] = e->turn(pos);
        if (cudaMemcpyAsync(e->at_, h_at, 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
    }

    // Poka-yoke boundary guard: recorded block_attend uses e->room(1), so for i > 0 we MUST verify
    // pos = pos_ + i < e->room(1) before capturing/replaying Whole-Draft Graph (zero KV OOB!).
    // Wave M10-I: Upstream defaults opt_.window to 8 (or 4), so gate `own` copy & blk.40 `defer_head`
    // on caller-declared `need_own && (window > 2)` instead of `window <= 2` alone!
    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    const bool allow_graph = e->opt_.graphs && !e->prompt_scratch_ &&
                             e->can_record(1) && (pos < e->room(1)) && (h_at != nullptr);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.reserve(9);
        wkey.push_back(0x44524654); // 'DRFT' Whole-Draft Graph namespace
        wkey.push_back(e->bound_);
        wkey.push_back((i == 0) ? 0 : 1);
        wkey.push_back(e->head_key(il, 1));
        wkey.push_back(dr);
        wkey.push_back(dst_slot);
        wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
        wkey.push_back(split_blocks); // Wave M3 (O-22b): isolate split vs single-GPU Whole-Draft Graph!
        wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0) |
                       (musa_mtp_topk_diag_enabled() ? 4 : 0));
    }

    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        float* own = e->hn_ + e->hc_dim_;

        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        q4_mtp_eh_concat(e->cur_, (i == 0) ? e->hn_ : own,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        const int total_s = e->hc_;
        if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        // Wave M3 (O-22b) + Wave M10-I: Only copy 32 KiB `own` when caller may chain i >= 1 AND window > 2.
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        bool lm_ok = false;
#if defined(__MUSA_BUILD__)
        if (split_blocks > 0 && !compact_draft_vocab_env_configured()) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst,
                                            lds, imma_work_scratch_bytes(lds_b), e->st_, split_blocks);
            if (!lm_ok && !e->recording_) {
                gm::sym_lmhead_abort_gpu0_wait(e->st_);
            }
        } else if (split_blocks > 0 && !e->recording_) {
            gm::sym_lmhead_abort_gpu0_wait(e->st_);
        }
#else
        (void)split_blocks;
#endif
        if (!lm_ok && !musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst, e->st_);
            }
        }
        if (cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st) != cudaSuccess)
            throw std::runtime_error("failed to copy draft pick");
    });
    return true;
}

// Wave CDM-9E (E3): Transparent per-sequence field accessors over Engine::Seq (single source of truth
// eliminating redundant Engine::hold() alloc_caches/heads swaps on plain-text !basinkv && !df2 hot paths).
