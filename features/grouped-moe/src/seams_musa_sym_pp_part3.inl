#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif
void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (sym_tp2_can_take_pair(e0, n)) {
        Engine* e1 = e0->next_.get();
        const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                           (e1->d_picks_ != nullptr);
        if (sym_tp2_run_rows_pair(e0, e1, seqs, tokens, n, nullptr,
                                  picks, /*want_logits=*/true, /*save_hn_eval=*/false,
                                  /*allow_graph=*/true)) {
            if (picks) {
                cudaSetDevice(1);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            }
            e1->picks_ = picks;
            cudaSetDevice(0);
            return;
        }
    }
    if (!sym_pp_can_take_pair(e0, n)) {
        if (musa_single_gpu_step3(e0, seqs, tokens, n)) return;
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step3(e0, seqs, tokens, n);
        return;
    }
    auto fallback_step3 = [&]() {
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step3(e0, seqs, tokens, n);
    };
    sym_pp_tel().step3_hits.fetch_add(1, std::memory_order_relaxed);
    Engine* e1 = e0->next_.get();
    // Propagate step_picks_ when set on e0 or e1 (note: upstream Engine::step_picks() sets step_picks_ = !next_).
    const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // Wave M10-M: Sync QSA hot-tail per actual execution group size instead of unconditionally
    // marking n==1 or Plan-A 1-row sub-groups ColdAhead (sym_pp_launch_stage0/1 runs single-row
    // q4attn when m==1 -> dual-card prepare_single; m>=2 runs q4rows -> prepare_batch).
    auto prepare_group = [&](const int* sub_seqs, int m) {
        if (!sub_seqs || m <= 0) return;
        if (m == 1) {
            if (herd_q4_hot_tail_prepare_single) {
                herd_q4_hot_tail_prepare_single(e0, sub_seqs[0], -1);
                herd_q4_hot_tail_prepare_single(e1, sub_seqs[0], -1);
            }
        } else if (herd_q4_hot_tail_prepare_batch) {
            herd_q4_hot_tail_prepare_batch(e0, sub_seqs, m);
            herd_q4_hot_tail_prepare_batch(e1, sub_seqs, m);
        }
    };

    // For n == 1, run single beat.
    if (n == 1) {
        prepare_group(seqs, n);
        if (!sym_pp_launch_stage0(e0, seqs, tokens, n, /*slot=*/0, /*prev_slot=*/-1, /*allow_graph=*/true)) {
            cudaSetDevice(prev_dev);
            fallback_step3();
            return;
        }
        if (!sym_pp_launch_stage1(e1, seqs, tokens, n, /*slot=*/0, picks, /*eval_dst=*/false, /*allow_graph=*/true)) {
            cudaSetDevice(prev_dev);
            fallback_step3();
            return;
        }
        cudaSetDevice(1);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        cudaSetDevice(prev_dev);
        return;
    }

    // Plan A single-step micro-batch Tik-Tok overlap (splits n >= 2 into G0 and G1):
    // GPU0 computes G1 L0..19 concurrently while GPU1 computes G0 L20..39!
    const int m0 = n / 2;
    const int m1 = n - m0;
    using PickT = std::remove_pointer_t<decltype(e1->h_picks_)>;
    std::vector<PickT> saved_picks0;
    std::vector<float> saved_logits0;

    prepare_group(seqs, m0);
    prepare_group(seqs + m0, m1);

    if (!sym_pp_launch_stage0(e0, seqs, tokens, m0, /*slot=*/0, /*prev_slot=*/-1, true) ||
        !sym_pp_launch_stage1(e1, seqs, tokens, m0, /*slot=*/0, picks, false, true) ||
        !sym_pp_launch_stage0(e0, seqs + m0, tokens + m0, m1, /*slot=*/1, /*prev_slot=*/0, true)) {
        cudaSetDevice(prev_dev);
        fallback_step3();
        return;
    }
    // Wait for G0 stage1 on GPU1 and snapshot G0 results before G1 overwrites h_picks_/h_wlogits_[0..m1)
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (picks) {
        saved_picks0.assign(e1->h_picks_, e1->h_picks_ + m0);
    } else {
        saved_logits0.assign(e1->h_wlogits_, e1->h_wlogits_ + size_t(m0) * size_t(e1->n_vocab_));
    }

    if (!sym_pp_launch_stage1(e1, seqs + m0, tokens + m0, m1, /*slot=*/1, picks, false, true)) {
        cudaSetDevice(prev_dev);
        fallback_step3();
        return;
    }
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    // Assemble contiguous [0..m0) + [m0..n) output in e1->h_picks_ / e1->h_wlogits_
    if (picks) {
        std::memmove(e1->h_picks_ + m0, e1->h_picks_, size_t(m1) * sizeof(PickT));
        std::memcpy(e1->h_picks_, saved_picks0.data(), size_t(m0) * sizeof(PickT));
    } else {
        const size_t v = size_t(e1->n_vocab_);
        std::memmove(e1->h_wlogits_ + size_t(m0) * v, e1->h_wlogits_, size_t(m1) * v * sizeof(float));
        std::memcpy(e1->h_wlogits_, saved_logits0.data(), size_t(m0) * v * sizeof(float));
    }
    cudaSetDevice(0);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    cudaSetDevice(prev_dev);
}

// Seam for Engine::eval(tokens, n, want_logits):
//   - Single-token decode (n == 1 && want_logits) uses 2-Engine Direct DMA D2D (zero host D2H+sync+H2D)!
// Wave CDM-10B: Symmetric TP+EP=2 Engine::read() hook.
// Upstream Engine::read() processes card 0 serially before forwarding to next_->read(), which would
// deadlock GPU0 on its Layer-0 BAR2 AllReduce before GPU1 ever starts. When sym_tp2 is active,
// detach e0->next_ and clear pass_ on both cards under RAII, then run each chunk (or co-read) in
// true GPU0/GPU1 lockstep via SymTp2PeerWorker. Default OFF: 0 overhead pass-through.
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
static inline int64_t& seq_pos_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->pos_ : e->seqs_[size_t(s)].pos;
}
static inline int64_t& seq_ahead_pos_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->ahead_pos_ : e->seqs_[size_t(s)].ahead_pos;
}
static inline int32_t& seq_ahead_tok_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->ahead_tok_ : e->seqs_[size_t(s)].ahead_tok;
}
static inline float* seq_state_ptr(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->state_ : e->seqs_[size_t(s)].state;
}
static inline bool seq_kv_empty(const Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_.empty() : e->seqs_[size_t(s)].kv.empty();
}
static inline int64_t seq_kv_rows_val(const Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_rows_ : e->seqs_[size_t(s)].kv_rows;
}
static inline int64_t& seq_kv_reach_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_reach_ : e->seqs_[size_t(s)].kv_reach;
}
static inline const std::vector<strata::poly::Image>& seq_images_ref(const Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->images_ : e->seqs_[size_t(s)].images;
}
static inline const strata::poly::Image* seq_image_at(const Engine* e, int s, int64_t row) noexcept {
    for (const auto& im : seq_images_ref(e, s)) {
        if (row >= im.at && row < im.at + im.n) return &im;
    }
    return nullptr;
}
static inline int seq_room_key_for(int64_t pos, int n) noexcept {
    int key = 0;
    for (int64_t r = 1024; r < pos + n; r *= 2) ++key;
    return key;
}
static inline int seq_room_for(const Engine* e, int64_t pos, int n) noexcept {
    return int(std::min<int64_t>(int64_t(1024) << seq_room_key_for(pos, n), e->opt_.max_context));
}

// Wave M4-E1 + Wave N4-A: Batched Multi-Row blk.40 Whole-Draft MUSA Graph (m in [2..4] non-contiguous seqs).
// Runs ONE pass over blk.40 (~66 MiB) + ONE pass over 105 MiB U3 draft lm_head for an entire packed group
// (m=2 for B=4, m=4 for B=8), slashing 2x/4x weight reads, 29/87 kernel launches, and mid-group ev_dr sync!
// Optional hn_offs[k] in {0, 1, 2} stages device-side 4-pointer table outside graph (0 copy2, 0 graph-key blowup!).
bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens, int m,
                                     Likeliest* d_dst, Likeliest* h_dst,
                                     int drbt_slot = 0,
                                     bool need_own = false,
                                     const int* hn_offs = nullptr) {
    static const bool mtp_draft_on = ::herd::env_flag_01("HERD_MUSA_MTP_DRAFT", true);
    if (!mtp_draft_on || !e || !seqs || !tokens || !d_dst || !h_dst ||
        m < 2 || m > 4 || !e->all_cached() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe || !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p ||
        e->bell_ || e->card_far_ || e->opt_.dump ||
        m > e->rows_ || m * e->hc_ > e->rows_ || m > std::max(1, e->buf_rows_ / 2) ||
        e->card_rows() < m * e->n_used_ ||
        e->basinkv_on() || e->kv_ring() > 0 ||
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
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng;
        int h;
        ~RestoreBound() {
            if (eng.bound_ != h) {
                try { eng.hold(h); } catch (...) {}
            }
        }
    } rb{*e, home};

    int64_t pos_arr[4] = {0, 0, 0, 0};
    int64_t turn_arr[4] = {0, 0, 0, 0};
    gm::SymMtpHPtrs4 h_ptrs{{nullptr, nullptr, nullptr, nullptr}};
    Engine::Row rows[4]{};
    bool row_plain[4] = {false, false, false, false};
    bool all_pos_in_room = true;
    const size_t dh = size_t(e->hc_dim_);
    const bool bound_images_empty = e->images_.empty();
    for (int k = 0; k < m; ++k) {
        const int sk = seqs[k];
        if (sk < 0 || sk >= e->sequences()) return false;
        const bool fast_no_hold = bound_images_empty && seq_images_ref(e, sk).empty();
        int64_t pk = 0;
        if (fast_no_hold) {
            pk = seq_pos_ref(e, sk);
            if (pk + 1 > e->opt_.max_context) return false;
            const int64_t kvr = seq_kv_rows_val(e, sk);
            const bool need_cover = !seq_kv_empty(e, sk) && (pk + 1 > kvr) &&
                                    !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
            if (need_cover) {
                e->hold(sk);
                e->cover(pk + 1);
            } else {
                int64_t& reach = seq_kv_reach_ref(e, sk);
                if (pk + 1 > reach) reach = pk + 1;
            }
            if (pk >= seq_room_for(e, pk, 1)) all_pos_in_room = false;
            turn_arr[k] = pk;
            row_plain[k] = true;
        } else {
            e->hold(sk);
            pk = e->pos_;
            if (pk + 1 > e->opt_.max_context || e->image_at(pk)) return false;
            e->cover(pk + 1);
            if (pk >= e->room(1)) all_pos_in_room = false;
            turn_arr[k] = e->turn(pk);
            row_plain[k] = false;
        }
        pos_arr[k] = pk;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        const int hoff = (hn_offs && hn_offs[k] >= 0 && hn_offs[k] <= 2) ? hn_offs[k] : 0;
        h_ptrs.p[k] = hn_k + size_t(hoff) * dh;
        rows[k] = {sk, pk, nullptr};
    }

    // Host staging strictly OUTSIDE the graph: 1x m*e_row H2D for embeddings + 1x 2*m H2D for at_.
    // Wave M10-C (P0-1): Isolate DRBT h_r_ into dedicated [12..19] (2 ping-pong x 4 rows) with
    // per-slot events and dedicate host_at slots [4..5], completely disjoint from draft_input_q4 [0..1],
    // DRFT [2..3], DRWR/DRW2 [4..11] (at [2..3]), and stage1 (at [0..1])!
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int slot_bit = drbt_slot & 1;
    constexpr int kDrbtHrBase = 12;
    constexpr int kDrbtHrStride = 4;
    const size_t hr_total_rows = size_t(std::max(1, e->buf_rows_)) * size_t(std::max(1, e->hc_));
    const bool use_drbt_hr = (hr_total_rows >= size_t(kDrbtHrBase + 2 * kDrbtHrStride));
    static cudaEvent_t ev_drbt_hr[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static bool ev_drbt_hr_armed[2][2] = {{false, false}, {false, false}};
    if (use_drbt_hr) {
        if (!ev_drbt_hr[dev_idx][slot_bit]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
                ev_drbt_hr[dev_idx][slot_bit] = ev;
            }
        } else if (ev_drbt_hr_armed[dev_idx][slot_bit]) {
            (void)cudaEventSynchronize(ev_drbt_hr[dev_idx][slot_bit]);
            ev_drbt_hr_armed[dev_idx][slot_bit] = false;
        }
    } else {
        if (!e->ev_hr_) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) e->ev_hr_ = ev;
        } else {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    const size_t hr_row_off = use_drbt_hr ? size_t(kDrbtHrBase + slot_bit * kDrbtHrStride) : 0u;
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    for (int k = 0; k < m; ++k) {
        if (row_plain[k]) {
            if (tokens[k] < 0 || tokens[k] >= e->n_vocab_) return false;
            e->embed(tokens[k], h_r_dst + size_t(k) * e_row);
        } else {
            e->hold(seqs[k]);
            e->input(tokens[k], pos_arr[k], h_r_dst + size_t(k) * e_row);
        }
    }
    if (cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (use_drbt_hr) {
        if (ev_drbt_hr[dev_idx][slot_bit] &&
            cudaEventRecord(ev_drbt_hr[dev_idx][slot_bit], st) == cudaSuccess) {
            ev_drbt_hr_armed[dev_idx][slot_bit] = true;
        }
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    const int at_slot = 4 + slot_bit;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    if (!h_at) return false;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int k = 0; k < m; ++k) {
        h_at[2 * k] = pos_arr[k];
        h_at[2 * k + 1] = turn_arr[k];
    }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    // Wave N4-A: When caller passes hn_offs (deferred zero-copy2), stage 4-pointer table to fixed
    // device address drbt_hptrs_d[slot_bit] OUTSIDE the graph so DRBT keeps 1 constant graph key per slot_bit
    // (ZERO 16x hn_off_mask graph-key blowup, ZERO eager copy2!).
    const float* const* d_h_ptrs = nullptr;
    if (hn_offs != nullptr) {
        if (!gm::sym_pp_stage_drbt_hptrs(slot_bit, h_ptrs, e->st_, &d_h_ptrs)) {
            return false;
        }
    }

    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    const bool allow_graph = e->opt_.graphs && !e->prompt_scratch_ &&
                             e->can_record(m) && all_pos_in_room;
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (allow_graph) {
        wkey.reserve(size_t(9 + 2 * m));
        wkey.push_back(0x44524254); // 'DRBT' Batched Multi-Row Whole-Draft Graph namespace
        wkey.push_back(m);
        wkey.push_back(dr);
        wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
        wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0) | (d_h_ptrs ? (4 | (slot_bit << 3)) : 0));
        const uintptr_t d_dst_u = reinterpret_cast<uintptr_t>(d_dst);
        const uintptr_t h_dst_u = reinterpret_cast<uintptr_t>(h_dst);
        wkey.push_back(static_cast<int>(d_dst_u & 0xFFFFFFFFu));
        wkey.push_back(static_cast<int>((d_dst_u >> 32) & 0xFFFFFFFFu));
        wkey.push_back(static_cast<int>(h_dst_u & 0xFFFFFFFFu));
        wkey.push_back(static_cast<int>((h_dst_u >> 32) & 0xFFFFFFFFu));
        const bool direct_head_key = !e->basinkv_on() && !e->blocks_[size_t(il)].gdn;
        const int64_t keep_pos = e->pos_;
        for (int k = 0; k < m; ++k) {
            wkey.push_back(seqs[k]);
            if (direct_head_key) {
                wkey.push_back(seq_room_key_for(pos_arr[k], 1));
            } else {
                e->pos_ = pos_arr[k];
                wkey.push_back(e->head_key(il, 1));
            }
        }
        if (!direct_head_key) e->pos_ = keep_pos;
    }

    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];

        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        const int total_s = m * e->hc_;
        bool dproj_fused_done = false;
        if (d_h_ptrs && e->n_embd_ == 2048 && total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            if (const auto* u8_dproj = gm::imma_lookup_u8(e->d_proj_.p)) {
                gm::ImmaCompactX dproj_cx{};
                if (lds &&
                    gm::imma_u8_eh_concat_compact_4096_dptrs(
                        e->cur_, d_h_ptrs,
                        static_cast<const float*>(e->d_enorm_.p),
                        static_cast<const float*>(e->d_hnorm_.p),
                        e->n_embd_, e->hc_, m, e->rms_eps_,
                        lds, imma_work_scratch_bytes(lds_b), e->st_, &dproj_cx) &&
                    gm::imma_u8_decode_prequant(*u8_dproj, dproj_cx, e->r_, e->st_, e->d_proj_.scale)) {
                    dproj_fused_done = true;
                }
            }
        }
        if (!dproj_fused_done) {
            const bool eh_ok = d_h_ptrs
                ? gm::sym_mtp_eh_concat_dptrs(e->cur_, d_h_ptrs,
                                              static_cast<const float*>(e->d_enorm_.p),
                                              static_cast<const float*>(e->d_hnorm_.p),
                                              e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_)
                : gm::sym_mtp_eh_concat_ptrs(e->cur_, h_ptrs,
                                             static_cast<const float*>(e->d_enorm_.p),
                                             static_cast<const float*>(e->d_hnorm_.p),
                                             e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
            if (!eh_ok) {
                throw std::runtime_error("sym_pp_draft_batch_fused_argmax: sym_mtp_eh_concat failed");
            }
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
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->rows_of_ = rows;
        e->n_rows_of_ = m;
        e->block_attend(0, m);
        // Immediately clear rows_of_ after block_attend so moe_shared/moe_card unlock SharedAppend + m=2/4 Dedup!
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, m);
        e->moe_router(L, m);
        e->moe_shared(L, il, m);
        e->tok_ = nullptr;
        // Wave M10-C (P1-1a) + Wave M10-I: Fuse blk.40 MoE combine into d_hc_head_ GR_READ when !save_own
        // (single-step batched MTP never chains i >= 1 and never reads own_k even with default window=8).
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, m, false, -1, 0, false)) {
            if (e->moe(L, il, m)) e->moe_add(m);
        }
        e->layer_tail(L, il, m);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            for (int k = 0; k < m; ++k) {
                float* own_k = e->seq_state(seqs[k], e->hn_) + e->hc_dim_;
                (void)cudaMemcpyAsync(own_k, e->r_ + size_t(k) * size_t(e->hc_dim_),
                                      size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);
        flush_pending_moe_combine();

        // Multi-stream batched draft runs strictly on GPU1 (never split_lmhead while GPU0 is busy!).
        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, m, d_dst, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, m, e->xq_);
            e->finish_logits(e->logits_, m);
            if (!gm::likeliest_rows_musa(e->logits_, dr, m, d_dst,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                for (int k = 0; k < m; ++k) {
                    likeliest(e->logits_ + size_t(k) * size_t(dr), dr, d_dst + k, e->st_);
                }
            }
        }
        (void)cudaMemcpyAsync(h_dst, d_dst, size_t(m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

// Wave L5 + Wave M10-N3: Whole-Draft-Rows MUSA Graph for Qwen4::draft_rows + 4-slot h_r_ ring!
// Captures keep(2) hit commit path (eh_concat + d_proj + gr_read + block_rows + hn copy) into 1 cached
// GPU1 MUSA Graph, while rotating 4 single-row slots (h_r_[4..7], at_slot {2,3,6,7}) for m==1 so B=8
// k_hit>=3 never stalls on ring.ev, and 2 wide 4-row slots (h_r_[4..7]/[8..11], at_slot {2,3}) for m>=2!
struct MusaDraftRowsHrRing {
    cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_wide[2] = {nullptr, nullptr};
    bool ev_armed[4] = {false, false, false, false};
    bool ev_wide_armed[2] = {false, false};
    int next_slot = 0;
    int next_wide = 0;
};

MusaDraftRowsHrRing& draft_rows_hr_ring(int dev) noexcept {
    static MusaDraftRowsHrRing ring[2];
    return ring[(dev != 0) ? 1 : 0];
}

// Draft graphs only carry a scalar turn. A pooled image block needs three RoPE axes.
bool musa_q4_draft_index_needs_axes(const Qwen4* e, int64_t pos) noexcept {
    const int block = e->blocks_[size_t(e->n_layer_)].idx_block;
    if (block <= 0 || pos % block != block - 1) return false;
    const int64_t first = pos - (block - 1);
    return std::any_of(e->images_.begin(), e->images_.end(), [first, pos](const auto& image) {
        return image.at <= pos && image.at + image.n > first;
    });
}

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    // Behind-thread device guard (pid 53341/3212 draft_input_q4 SEGV at 0x3f1338000):
    // every pass-through to original_q4_draft_rows must run on e->device_; the
    // caller's current device is not guaranteed on the Behind eval thread.
    struct DraftRowsDeviceGuard {
        int dev = 0;
        bool armed = false;
        ~DraftRowsDeviceGuard() {
            if (armed) (void)cudaSetDevice(dev);
        }
    } draft_rows_dev_guard;
    if (e) {
        (void)cudaGetDevice(&draft_rows_dev_guard.dev);
        (void)cudaSetDevice(e->device_);
        draft_rows_dev_guard.armed = true;
    }
    original_q4_draft_rows(e, tokens, first, n);
}

// Wave M10-N3 (Tier B) + Wave N4-A: Batched Multi-Row blk.40 Commit Graph ('DRWB', 0x44525742) for k_hit in [1..4]
// packed-MTP hit slots (kept==2, first==1). Optional skip_hn_copy=true omits trailing copy2(hn+2*dh -> hn)
// when immediately consumed via DRBT device-side hn_off pointer table (0 copy2, 0-ULP!).
bool sym_pp_draft_rows_batch(Qwen4* e, const int* seqs, const int32_t* toks_at_1, int m,
                             bool skip_hn_copy = false) {
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4;
    if (!e || !seqs || !toks_at_1 || m < 1 || m > kDraftRowsMaxM ||
        !e->block_layer_ || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        e->basinkv_on() || e->kv_ring() > 0 || !e->h_r_ || !e->cur_ || !e->at_ || !e->hn_ ||
        !e->gr_xn_ || !e->r_ || !e->d_enorm_.p || !e->d_hnorm_.p ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->blocks_.size()) ||
          m > e->rows_ || m * e->hc_ > e->rows_ || m > std::max(1, e->buf_rows_ / 2)) {
        return false;
    }
    if (m > 1 && (!herd_q4_saw4_draft_rows_ready ||
                  !herd_q4_saw4_draft_rows_ready(static_cast<const Engine*>(e), m))) {
        return false;
    }

    const int il = e->n_layer_;
    const size_t dh = size_t(e->hc_dim_);
    const size_t e_row = size_t(e->n_embd_);
    const int dev_idx = (e->device_ != 0) ? 1 : 0;

    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng;
        int h;
        ~RestoreBound() {
            if (eng.bound_ != h) {
                try { eng.hold(h); } catch (...) {}
            }
        }
    } rb{*e, home};

    int64_t pos1_arr[4] = {0, 0, 0, 0};
    int64_t turn1_arr[4] = {0, 0, 0, 0};
    gm::SymMtpHPtrs4 h_ptrs{{nullptr, nullptr, nullptr, nullptr}};
    float* hn_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    Engine::Row rows[4]{};
    bool row_plain[4] = {false, false, false, false};
    // Wave CDM-9E (E3): For m >= 2 plain-text hits within pre-mapped kv_rows_, bypass redundant
    // Engine::hold() alloc_caches/heads swaps; conservatively retain hold(seqs[0]) for m == 1 direct attn_store!
    const bool allow_no_hold = (m >= 2) && e->images_.empty();
    for (int k = 0; k < m; ++k) {
        const int sk = seqs[k];
        if (sk < 0 || sk >= e->sequences()) return false;
        const int32_t tok = toks_at_1[k];
        if (tok < 0 || tok >= e->n_vocab_) return false;
        const bool fast_no_hold = allow_no_hold && seq_images_ref(e, sk).empty();
        int64_t p1 = 0;
        if (fast_no_hold) {
            p1 = seq_pos_ref(e, sk) + 1;
            if (p1 >= e->opt_.max_context) return false;
            const int64_t kvr = seq_kv_rows_val(e, sk);
            const bool need_cover = !seq_kv_empty(e, sk) && (p1 + 1 > kvr) &&
                                    !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
            if (need_cover) {
                e->hold(sk);
                e->cover(p1 + 1);
            } else {
                int64_t& reach = seq_kv_reach_ref(e, sk);
                if (p1 + 1 > reach) reach = p1 + 1;
            }
            if (p1 >= seq_room_for(e, p1, 1)) return false;
            turn1_arr[k] = p1;
            row_plain[k] = true;
        } else {
            e->hold(sk);
            p1 = e->pos_ + 1;
            if (p1 >= e->opt_.max_context || e->image_at(p1) || musa_q4_draft_index_needs_axes(e, p1)) return false;
            e->cover(p1 + 1);
            if (p1 >= e->room(1)) return false;
            turn1_arr[k] = e->turn(p1);
            row_plain[k] = false;
        }
        float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        pos1_arr[k] = p1;
        hn_ptrs[k] = hn_k;
        h_ptrs.p[k] = hn_k + dh; // first == 1 -> read hn[1]!
        rows[k] = {sk, p1, nullptr};
    }

    auto& ring = draft_rows_hr_ring(dev_idx);
    const bool two_slot_wide = (e->rows_ >= kDraftRowsHrBase + 2 * kDraftRowsMaxM);
    const int wide_slot = two_slot_wide ? (ring.next_wide & 1) : 0;
    const int at_slot = 2 + wide_slot; // Dedicated draft_rows host_at slots [2..3], disjoint from stage1 [0..1] & DRBT [4..5]!
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        ~DevGuard() { cudaSetDevice(dev); }
    } dg{prev_dev};

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    if (two_slot_wide) {
        if (!ring.ev_wide[wide_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ring.ev_wide[wide_slot] = ev;
        } else if (ring.ev_wide_armed[wide_slot]) {
            (void)cudaEventSynchronize(ring.ev_wide[wide_slot]);
            ring.ev_wide_armed[wide_slot] = false;
        }
        if (wide_slot == 0) {
            for (int s = 0; s < 4; ++s) {
                if (ring.ev[s] && ring.ev_armed[s]) {
                    (void)cudaEventSynchronize(ring.ev[s]);
                    ring.ev_armed[s] = false;
                }
            }
        }
    } else if (e->ev_hr_) {
        (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
    }

    const size_t hr_row_off = two_slot_wide ? size_t(kDraftRowsHrBase + wide_slot * kDraftRowsMaxM) : 0u;
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    for (int k = 0; k < m; ++k) {
        if (row_plain[k]) {
            e->embed(toks_at_1[k], h_r_dst + size_t(k) * e_row);
        } else {
            e->hold(seqs[k]);
            e->input(toks_at_1[k], pos1_arr[k], h_r_dst + size_t(k) * e_row);
        }
    }
    if (cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (two_slot_wide) {
        if (ring.ev_wide[wide_slot] && cudaEventRecord(ring.ev_wide[wide_slot], st) == cudaSuccess) {
            ring.ev_wide_armed[wide_slot] = true;
        }
        ring.next_wide ^= 1;
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    // Stage device-side (pos+1, turn(pos+1)) OUTSIDE the graph via at_slot [2..3].
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int k = 0; k < m; ++k) {
        h_at[2 * k] = pos1_arr[k];
        h_at[2 * k + 1] = turn1_arr[k];
    }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e};
        e->whole_rec_ = e->recording_;

        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        auto& B = e->blocks_[size_t(il)];
        const int total_s = m * e->hc_;
        bool dproj_fused_done = false;
        if (e->n_embd_ == 2048 && total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_) && lds) {
            if (const auto* u8_dproj = gm::imma_lookup_u8(e->d_proj_.p)) {
                gm::ImmaEhHPtrs4 eh_ptrs{{h_ptrs.p[0], h_ptrs.p[1], h_ptrs.p[2], h_ptrs.p[3]}};
                gm::ImmaCompactX dproj_cx{};
                if (gm::imma_u8_eh_concat_compact_4096_ptrs(
                        e->cur_, eh_ptrs,
                        static_cast<const float*>(e->d_enorm_.p),
                        static_cast<const float*>(e->d_hnorm_.p),
                        e->n_embd_, e->hc_, m, e->rms_eps_,
                        lds, imma_work_scratch_bytes(lds_b), e->st_, &dproj_cx) &&
                    gm::imma_u8_decode_prequant(*u8_dproj, dproj_cx, e->r_, e->st_, e->d_proj_.scale)) {
                    dproj_fused_done = true;
                }
            }
        }
        if (!dproj_fused_done) {
            if (!gm::sym_mtp_eh_concat_ptrs(e->cur_, h_ptrs,
                                            static_cast<const float*>(e->d_enorm_.p),
                                            static_cast<const float*>(e->d_hnorm_.p),
                                            e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_)) {
                throw std::runtime_error("sym_pp_draft_rows_batch: sym_mtp_eh_concat_ptrs failed");
            }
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
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->rows_of_ = rows;
        e->n_rows_of_ = m;
        if (B.idx_block > 0 && B.idx_pool != nullptr && !e->basinkv_on()) {
            e->lin(B.idx_k_proj, e->xn_, e->idx_kraw_, m);
            strata::poly::Q4IdxSeqs iseq{};
            for (int k = 0; k < m; ++k) {
                iseq.raw_ring[k] = static_cast<float*>(e->seq_buf(seqs[k], B.idx_raw_ring));
                iseq.pool[k] = static_cast<float*>(e->seq_buf(seqs[k], B.idx_pool));
            }
            const int idx_fmt = herd_q4_idx_pool_fmt ? herd_q4_idx_pool_fmt(e) : 0;
            if (idx_fmt != 0 && herd_q4_idx_store_pool_seqs_quant) {
                void* pools[strata::poly::Q4IdxSeqs::kMax]{};
                for (int k = 0; k < m; ++k) pools[k] = iseq.pool[k];
                herd_q4_idx_store_pool_seqs_quant(e->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                                                  iseq.raw_ring, pools, e->at_, e->idx_dim_, B.idx_block, e->n_rot_,
                                                  e->theta_scale_, e->sections_, m, e->rms_eps_, idx_fmt, e->st_);
            } else {
                strata::poly::q4_idx_store_pool_seqs(e->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                                                     iseq, e->at_, e->idx_dim_, B.idx_block, e->n_rot_,
                                                     e->theta_scale_, e->sections_, m, e->rms_eps_, e->st_);
            }
        }
        // A direct single-row store uses its host position, not the staged at_.
        e->attn_store(B, pos1_arr[0], m);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        if (!skip_hn_copy) {
            for (int k = 0; k < m; ++k) {
                copy2(hn_ptrs[k] + 2u * dh, hn_ptrs[k], e->hc_dim_, nullptr, nullptr, 0, e->st_);
            }
        }
    }
    return true;
}

// Wave X9-B: Merged Packed Whole-Draft-Rows (DRWB, hit_n in [1..4]) + Batched Whole-Draft-Step
// (DRBT, sub_m in [2..4]) single GPU1 MUSA Graph ('DR2B', 0x44523242).
// Layout: rows [0..hit_n-1] commit accepted draft tokens into blk.40 KV+idx_k; rows [hit_n..hit_n+sub_m-1]
// run draft forward + 131K U3 LM-head argmax. Eliminates duplicate 8.4 MB d_proj + 2.6 MB hc_attn +
// 4 MB QSA KV/idx_k weight reads, inter-graph drain, and ~10 serial launches/beat (0-ULP, 0 extra VRAM).
// Wave X21-C: Extended to hit_n in [1..8], sub_m in [2..8], tot_m in [3..16] for single-pass B=16 DRW2B_R16.
bool sym_pp_drw2b_kv_ready(Qwen4* e) noexcept {
    static const bool fp16_kv_env_on = ::herd::env_flag_01("HERD_MUSA_QSA_FP16_KV", false);
    return fp16_kv_env_on ||
           (e && herd_q4_drw2b_saw4_ring_ready && herd_q4_drw2b_saw4_ring_ready(e, e->n_layer_));
}

bool sym_pp_draft_rows_and_batch_fused_argmax(Qwen4* e,
                                              const int* hit_seqs, const int32_t* hit_toks,
                                              const int64_t* hit_pos, int hit_n,
                                              const int* sub_seqs, const int32_t* sub_toks,
                                              const int* sub_hn_offs, int sub_m,
                                              Likeliest* d_dst, Likeliest* h_dst,
                                              int drbt_slot = 0,
                                              bool allow_graph = true) {
    static const bool mtp_draft_on = ::herd::env_flag_01("HERD_MUSA_MTP_DRAFT", true);
    if (!mtp_draft_on || !sym_pp_drw2b_kv_ready(e) ||
        !herd_q4_drw2b_prep_all || !herd_q4_drw2b_attend_sub ||
        !e || !hit_seqs || !hit_toks || !hit_pos || !sub_seqs || !sub_toks || !d_dst || !h_dst ||
        hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) {
        return false;
    }
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 ||
        !e->all_cached() || !e->block_layer_ || !e->opt_.graphs ||
        e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        e->prompt_lent_ || e->work_lent_ ||
        e->bell_ || e->card_far_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->images_.empty() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        e->blocks_[size_t(e->n_layer_)].gdn ||
        e->n_embd_ != 2048 || e->head_dim_ != 256 || e->hc_ <= 0 ||
        e->blocks_[size_t(e->n_layer_)].idx_block > 31 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p ||
        tot_m > e->buf_rows_ || tot_m * e->hc_ > e->rows_ ||
        sub_m * e->n_used_ > e->card_rows() ||
        !e->can_record(tot_m) ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    const auto* u8_dproj = gm::imma_lookup_u8(e->d_proj_.p);
    const int total_s = tot_m * e->hc_;
    if (!out_u4 || !out_u4->is_u3 || !lds || !u8_dproj ||
        total_s > 64) {
        return false;
    }
    const size_t work_b = imma_work_scratch_bytes(lds_b);
    const bool gr_xn_fits = (tot_m <= std::max(1, e->buf_rows_ / 2));
    if (!gr_xn_fits && gm::imma_compact_x_bytes(4096, total_s) > work_b) {
        return false;
    }

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int slot_bit = drbt_slot & 1;

    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng;
        int h;
        ~RestoreBound() {
            if (eng.bound_ != h) {
                try { eng.hold(h); } catch (...) {}
            }
        }
    } rb{*e, home};

    int64_t all_pos[16] = {};
    int64_t all_turn[16] = {};
    gm::SymMtpHPtrs16 h_ptrs16{};
    Engine::Row all_rows[16]{};

    for (int k = 0; k < hit_n; ++k) {
        const int sk = hit_seqs[k];
        const int64_t pk = hit_pos[k];
        if (sk < 0 || sk >= e->sequences() || hit_toks[k] < 0 || hit_toks[k] >= e->n_vocab_) return false;
        if (!seq_images_ref(e, sk).empty() || pk < 0 || pk + 1 > e->opt_.max_context) return false;
        if (musa_q4_draft_index_needs_axes(e, pk)) return false;
        const int64_t kvr = seq_kv_rows_val(e, sk);
        const bool need_cover = !seq_kv_empty(e, sk) && (pk + 1 > kvr) &&
                                !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
        if (need_cover) {
            e->hold(sk);
            e->cover(pk + 1);
        } else {
            int64_t& reach = seq_kv_reach_ref(e, sk);
            if (pk + 1 > reach) reach = pk + 1;
        }
        if (pk >= seq_room_for(e, pk, 1)) return false;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        all_pos[k] = pk;
        all_turn[k] = pk;
        h_ptrs16.p[k] = hn_k + dh; // hit row at pos_old+1 always reads hn[1]
        all_rows[k] = {sk, pk, nullptr};
    }

    for (int k = 0; k < sub_m; ++k) {
        const int sk = sub_seqs[k];
        if (sk < 0 || sk >= e->sequences() || sub_toks[k] < 0 || sub_toks[k] >= e->n_vocab_) return false;
        if (!seq_images_ref(e, sk).empty()) return false;
        const int64_t pk = seq_pos_ref(e, sk);
        if (pk < 0 || pk + 1 > e->opt_.max_context) return false;
        if (musa_q4_draft_index_needs_axes(e, pk)) return false;
        const int64_t kvr = seq_kv_rows_val(e, sk);
        const bool need_cover = !seq_kv_empty(e, sk) && (pk + 1 > kvr) &&
                                !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
        if (need_cover) {
            e->hold(sk);
            e->cover(pk + 1);
        } else {
            int64_t& reach = seq_kv_reach_ref(e, sk);
            if (pk + 1 > reach) reach = pk + 1;
        }
        if (pk >= seq_room_for(e, pk, 1)) return false;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        const int hoff = (sub_hn_offs && sub_hn_offs[k] >= 0 && sub_hn_offs[k] <= 2) ? sub_hn_offs[k] : 0;
        const int r = hit_n + k;
        all_pos[r] = pk;
        all_turn[r] = pk;
        h_ptrs16.p[r] = hn_k + size_t(hoff) * dh;
        all_rows[r] = {sk, pk, nullptr};
    }

    // Dedicated 2-slot pinned 16-row host embedding staging (0 B GPU VRAM, disjoint from e->h_r_!).
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    static float* h_drw2b_emb[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static size_t h_drw2b_emb_elems[2][2] = {{0, 0}, {0, 0}};
    static cudaEvent_t ev_drw2b_emb[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static bool ev_drw2b_emb_armed[2][2] = {{false, false}, {false, false}};
    static bool ev_drw2b_emb_unusable[2][2] = {{false, false}, {false, false}};
    if (ev_drw2b_emb_unusable[dev_idx][slot_bit]) return false;
    const size_t need_emb_elems = 16u * e_row;
    if (!h_drw2b_emb[dev_idx][slot_bit] || h_drw2b_emb_elems[dev_idx][slot_bit] < need_emb_elems) {
        if (ev_drw2b_emb_armed[dev_idx][slot_bit] && ev_drw2b_emb[dev_idx][slot_bit]) {
            (void)cudaEventSynchronize(ev_drw2b_emb[dev_idx][slot_bit]);
            ev_drw2b_emb_armed[dev_idx][slot_bit] = false;
        }
        if (h_drw2b_emb[dev_idx][slot_bit]) {
            (void)cudaFreeHost(h_drw2b_emb[dev_idx][slot_bit]);
            h_drw2b_emb[dev_idx][slot_bit] = nullptr;
            h_drw2b_emb_elems[dev_idx][slot_bit] = 0;
        }
        float* hp = nullptr;
        if (cudaHostAlloc(&hp, need_emb_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess || !hp) {
            (void)cudaGetLastError();
            return false;
        }
        h_drw2b_emb[dev_idx][slot_bit] = hp;
        h_drw2b_emb_elems[dev_idx][slot_bit] = need_emb_elems;
    }
    if (!ev_drw2b_emb[dev_idx][slot_bit]) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            return false;
        }
        ev_drw2b_emb[dev_idx][slot_bit] = ev;
    } else if (ev_drw2b_emb_armed[dev_idx][slot_bit]) {
        (void)cudaEventSynchronize(ev_drw2b_emb[dev_idx][slot_bit]);
        ev_drw2b_emb_armed[dev_idx][slot_bit] = false;
    }

    // Wave X33-A: Uncaptured RAII 12-stage GPU + 3-stage host breakdown profiler for DRW2B.
    // Default OFF (zero syscalls, zero events, zero VRAM); strictly gated on HERD_MUSA_PROFILE_DRW2B="1"
    // and uncaptured eager stream (never active when allow_graph is true or stream is capturing).
    struct Drw2bProf {
        enum : int { kEvents = 13 };
        cudaEvent_t ev[13]{};
        cudaStream_t st = nullptr;
        int prev_dev = -1;
        int dev = -1;
        bool created = false;
        bool active = false;
        bool reported = false;
        ~Drw2bProf() {
            if (created) {
                if (dev >= 0 && dev != prev_dev) (void)cudaSetDevice(dev);
                for (int i = 0; i < kEvents; ++i) {
                    if (ev[i]) {
                        (void)cudaEventDestroy(ev[i]);
                        ev[i] = nullptr;
                    }
                }
                created = false;
                active = false;
                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
            }
        }
        void init(cudaStream_t s, bool graph_allowed, int device) {
            if (!::herd::env_flag_01("HERD_MUSA_PROFILE_DRW2B", false)) return;
            if (graph_allowed) return;
            static int prof_drw2b_cnt = 0;
            if (prof_drw2b_cnt >= 80) return;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return;
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) return;
            if (device != cur_dev) {
                if (cudaSetDevice(device) != cudaSuccess) return;
            }
            prev_dev = cur_dev;
            dev = device;
            bool ok = true;
            for (int i = 0; i < kEvents; ++i) {
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                for (int i = 0; i < kEvents; ++i) {
                    if (ev[i]) {
                        (void)cudaEventDestroy(ev[i]);
                        ev[i] = nullptr;
                    }
                }
                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
                prev_dev = -1;
                dev = -1;
                created = false;
                active = false;
                return;
            }
            ++prof_drw2b_cnt;
            st = s;
            created = true;
            active = true;
        }
        void mark(int idx) {
            if (!active || reported) return;
            if (idx >= 0 && idx < kEvents) (void)cudaEventRecord(ev[idx], st);
        }
        void finish(int hit_n_v, int sub_m_v, int tot_m_v, bool sparse_v,
                    double embed_us, double stage_us, double work_host_us) {
            if (!active || reported) return;
            reported = true;
            (void)cudaEventSynchronize(ev[12]);
            float seg_ms[12]{};
            for (int i = 0; i < 12; ++i) {
                (void)cudaEventElapsedTime(&seg_ms[i], ev[i], ev[i + 1]);
            }
            float tot_ms = 0.0f;
            (void)cudaEventElapsedTime(&tot_ms, ev[0], ev[12]);
            std::fprintf(stderr,
                         "[herd-prof-drw2b] hit_n=%d sub_m=%d tot=%d sp=%d: tot=%.3fms "
                         "(h2d=%.3f eh=%.3f dproj=%.3f grA=%.3f prepAll=%.3f attend=%.3f "
                         "grF=%.3f router=%.3f moe=%.3f grH=%.3f lm=%.3f d2h=%.3f) "
                         "host_us(embed=%.1f stage=%.1f work=%.1f)\n",
                         hit_n_v, sub_m_v, tot_m_v, sparse_v ? 1 : 0, tot_ms,
                         seg_ms[0], seg_ms[1], seg_ms[2], seg_ms[3], seg_ms[4], seg_ms[5],
                         seg_ms[6], seg_ms[7], seg_ms[8], seg_ms[9], seg_ms[10], seg_ms[11],
                         embed_us, stage_us, work_host_us);
        }
    };
    Drw2bProf drw2b_prof;
    drw2b_prof.init(st, allow_graph, e->device_);
    using ProfClock = std::chrono::steady_clock;
    ProfClock::time_point t_prof_0{}, t_prof_1{}, t_prof_2{};
    double prof_embed_us = 0.0;
    double prof_stage_us = 0.0;
    double prof_work_host_us = 0.0;
    if (drw2b_prof.active) t_prof_0 = ProfClock::now();

    const float* const* d_h_ptrs = nullptr;
    float* h_emb_dst = h_drw2b_emb[dev_idx][slot_bit];
    for (int k = 0; k < hit_n; ++k) {
        e->embed(hit_toks[k], h_emb_dst + size_t(k) * e_row);
    }
    for (int k = 0; k < sub_m; ++k) {
        e->embed(sub_toks[k], h_emb_dst + size_t(hit_n + k) * e_row);
    }
    if (drw2b_prof.active) {
        t_prof_1 = ProfClock::now();
        prof_embed_us = std::chrono::duration<double, std::micro>(t_prof_1 - t_prof_0).count();
    }
    drw2b_prof.mark(0);
    if (cudaMemcpyAsync(e->cur_, h_emb_dst, size_t(tot_m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(ev_drw2b_emb[dev_idx][slot_bit], st) != cudaSuccess) {
        (void)cudaGetLastError();
        ev_drw2b_emb_unusable[dev_idx][slot_bit] = true;
        return false;
    }
    ev_drw2b_emb_armed[dev_idx][slot_bit] = true;

    const int at_slot = 4 + slot_bit;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(tot_m) * 2u);
    if (!h_at) return false;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int i = 0; i < tot_m; ++i) {
        h_at[2 * i] = all_pos[i];
        h_at[2 * i + 1] = all_turn[i];
    }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(tot_m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    if (tot_m <= 8) {
        gm::SymMtpHPtrs8 h_ptrs8{};
        for (int k = 0; k < tot_m; ++k) h_ptrs8.p[k] = h_ptrs16.p[k];
        if (!gm::sym_pp_stage_drw2b_hptrs(slot_bit, h_ptrs8, tot_m, e->st_, &d_h_ptrs)) {
            return false;
        }
    } else {
        if (!gm::sym_pp_stage_drw2b_hptrs16(slot_bit, h_ptrs16, tot_m, e->st_, &d_h_ptrs)) {
            return false;
        }
    }
    drw2b_prof.mark(1);
    if (drw2b_prof.active) {
        t_prof_2 = ProfClock::now();
        prof_stage_us = std::chrono::duration<double, std::micro>(t_prof_2 - t_prof_1).count();
    }

    const bool defer_head = (!e->df2_ && !e->opt_.dump);
    thread_local std::vector<int> wkey;
    wkey.clear();
    wkey.reserve(size_t(9 + 2 * tot_m));
    wkey.push_back(0x44523242); // 'DR2B' Merged Packed DRWB+DRBT Graph namespace
    wkey.push_back(hit_n);
    wkey.push_back(sub_m);
    wkey.push_back(dr);
    wkey.push_back((defer_head ? 2 : 0) | 4 | (slot_bit << 3));
    const uintptr_t d_dst_u = reinterpret_cast<uintptr_t>(d_dst);
    const uintptr_t h_dst_u = reinterpret_cast<uintptr_t>(h_dst);
    wkey.push_back(static_cast<int>(d_dst_u & 0xFFFFFFFFu));
    wkey.push_back(static_cast<int>((d_dst_u >> 32) & 0xFFFFFFFFu));
    wkey.push_back(static_cast<int>(h_dst_u & 0xFFFFFFFFu));
    wkey.push_back(static_cast<int>((h_dst_u >> 32) & 0xFFFFFFFFu));
    for (int i = 0; i < tot_m; ++i) {
        wkey.push_back(all_rows[i].seq);
        wkey.push_back(seq_room_key_for(all_pos[i], 1));
    }

    bool prof_any_sparse = false;

    if (drw2b_prof.active) t_prof_0 = ProfClock::now();
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        struct Drw2bShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            float* saved_q;
            float* saved_qg;
            float* saved_idx_q;
            const Engine::Row* saved_rows_of;
            int saved_n_rows_of;
            ~Drw2bShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
                q4->q_ = saved_q;
                q4->qg_ = saved_qg;
                q4->idx_q_ = saved_idx_q;
                q4->rows_of_ = saved_rows_of;
                q4->n_rows_of_ = saved_n_rows_of;
            }
        } sg{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_, e->q_, e->qg_, e->idx_q_, e->rows_of_, e->n_rows_of_};
        e->whole_rec_ = true;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;

        // 1. Merged (hit_n + sub_m) eh_concat + d_proj + GR(hc_attn): single read of 8.4 MB d_proj + 2.6 MB hc_attn!
        bool dproj_fused_done = false;
        {
            gm::ImmaCompactX dproj_cx{};
            if (gm::imma_u8_eh_concat_compact_4096_dptrs(
                    e->cur_, d_h_ptrs,
                    static_cast<const float*>(e->d_enorm_.p),
                    static_cast<const float*>(e->d_hnorm_.p),
                    e->n_embd_, e->hc_, tot_m, e->rms_eps_,
                    lds, work_b, e->st_, &dproj_cx)) {
                drw2b_prof.mark(2);
                if (gm::imma_u8_decode_prequant(*u8_dproj, dproj_cx, e->r_, e->st_, e->d_proj_.scale)) {
                    dproj_fused_done = true;
                }
            }
        }
        if (!dproj_fused_done) {
            if (!gr_xn_fits) {
                throw std::runtime_error("sym_pp_draft_rows_and_batch_fused_argmax: gr_xn_ overflow for tot_m > buf_rows_/2");
            }
            if (!gm::sym_mtp_eh_concat_dptrs(e->cur_, d_h_ptrs,
                                             static_cast<const float*>(e->d_enorm_.p),
                                             static_cast<const float*>(e->d_hnorm_.p),
                                             e->gr_xn_, e->n_embd_, e->hc_, tot_m, e->rms_eps_, e->st_)) {
                throw std::runtime_error("sym_pp_draft_rows_and_batch_fused_argmax: sym_mtp_eh_concat_dptrs failed");
            }
            drw2b_prof.mark(2);
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        }
        drw2b_prof.mark(3);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, tot_m);
        drw2b_prof.mark(4);

        // 2. Merged (hit_n + sub_m) QSA projection (lin_mixed) + FP16 KV & idx_k store + sub Q/idx_q prep!
        e->rows_of_ = all_rows;
        e->n_rows_of_ = tot_m;
        bool any_sparse = false;
        if (!herd_q4_drw2b_prep_all(e, il, hit_n, sub_m, &any_sparse)) {
            throw std::runtime_error("sym_pp_draft_rows_and_batch_fused_argmax: herd_q4_drw2b_prep_all failed");
        }
        prof_any_sparse = any_sparse;
        drw2b_prof.mark(5);

        // 3. Shift all per-row pointers to [hit_n .. hit_n+sub_m-1] and run sub_m attend + wo + MoE + LM-head!
        const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        e->at_ = sg.saved_at + 2 * hit_n;
        e->r_ = sg.saved_r + size_t(hit_n) * dh;
        e->xn_ = sg.saved_xn + size_t(hit_n) * e_row;
        e->gr_inj_attn_ = sg.saved_inj_attn + size_t(hit_n) * size_t(e->hc_);
        e->q_ = sg.saved_q + size_t(hit_n) * hq;
        e->qg_ = sg.saved_qg + size_t(hit_n) * 2u * hq;
        if (sg.saved_idx_q) e->idx_q_ = sg.saved_idx_q + size_t(hit_n) * iq;
        e->rows_of_ = all_rows + hit_n;
        e->n_rows_of_ = sub_m;

        herd_q4_drw2b_attend_sub(e, il, sub_m, any_sparse);
        drw2b_prof.mark(6);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;

        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, sub_m);
        drw2b_prof.mark(7);
        e->moe_router(L, sub_m);
        drw2b_prof.mark(8);
        e->moe_shared(L, il, sub_m);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, sub_m, false, -1, 0, false)) {
            if (e->moe(L, il, sub_m)) e->moe_add(sub_m);
        }
        e->layer_tail(L, il, sub_m);
        drw2b_prof.mark(9);
        g_allow_defer_moe_combine = false;
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, sub_m);
        flush_pending_moe_combine();
        drw2b_prof.mark(10);

        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, sub_m, d_dst, lds, work_b, e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, sub_m, e->xq_);
            e->finish_logits(e->logits_, sub_m);
            if (!gm::likeliest_rows_musa(e->logits_, dr, sub_m, d_dst,
                                         lds, work_b, e->st_)) {
                for (int k = 0; k < sub_m; ++k) {
                    likeliest(e->logits_ + size_t(k) * size_t(dr), dr, d_dst + k, e->st_);
                }
            }
        }
        drw2b_prof.mark(11);
        (void)cudaMemcpyAsync(h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
        drw2b_prof.mark(12);
    });
    if (drw2b_prof.active) {
        prof_work_host_us = std::chrono::duration<double, std::micro>(ProfClock::now() - t_prof_0).count();
    }
    drw2b_prof.finish(hit_n, sub_m, tot_m, prof_any_sparse, prof_embed_us, prof_stage_us, prof_work_host_us);
    return true;
}

// Wave M6-B: Merged Whole-Draft-Rows(first=1, m=1) + Whole-Draft-Step(i=0) single GPU1 MUSA Graph ('DRW2').
// Eliminates the inter-graph CDM drain between DRWR and DRFT, merges 2x cur_ H2D -> 1x 16 KB H2D,
// merges 2x at_ H2D -> 1x 32 B H2D, and removes the redundant 32 KB copy2(hn_+2*dh -> hn_)!
bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0,
                                           bool need_own = false) {
    static const bool mtp_draft_on = ::herd::env_flag_01("HERD_MUSA_MTP_DRAFT", true);
    if (!mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst || !h_dst ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4; // Physically disjoint from draft_input_q4 [0..1] & draft_step [2..3]!
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 2) {
        return false;
    }

    const int64_t pos_keep = e->pos_ + 1;
    const int64_t pos_next = e->pos_ + 2;
    if (pos_next + 1 > e->opt_.max_context) return false;
    if (tok_keep < 0 || tok_keep >= e->n_vocab_ || tok_next < 0 || tok_next >= e->n_vocab_) {
        return false;
    }
    if (e->image_at(pos_keep) || e->image_at(pos_next)) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1); // Disjoint from stage1(nxt) / draft_step at_slot [0..1]!
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 1);
    if (!e->can_record(1) || pos_next >= e->room(1) || e->rows_ < 4 || e->prompt_lent_ || e->work_lent_) {
        return false;
    }

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    // Only the two-stream loop calls DRW2, once after draining st1. Until
    // the next drain, validation uses at slots 0/1 and does not stage draft
    // embeddings. Keep DRW2 out of the independently scheduled DRWR ring.
    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep, pos_keep, h_r_dst);
    e->input(tok_next, pos_next, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    // The following H2D and the draft are ordered on the same stream.
    h_at[0] = pos_keep;
    h_at[1] = e->turn(pos_keep);
    h_at[2] = pos_next;
    h_at[3] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 4u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess)
        throw std::runtime_error("DRW2 failed to stage positions");

    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525732); // 'DRW2' Merged Whole-Draft-Rows(1) + Whole-Draft-Step(0) Graph namespace
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(dr);
    wkey.push_back(dst_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(split_blocks);
    wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0) |
                   (musa_mtp_topk_diag_enabled() ? 4 : 0));

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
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
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        // RAII guard for Phase B pointer shifts (explicitly shifts gr_inj_attn_ too,
        // avoiding Qwen4::shift_rows which does not advance gr_inj_attn_!).
        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        // Wave M10-A (M10-BLK40-1): Merge Phase A (pos_keep) + Phase B (pos_next) prefixes into
        // ONE m=2 pass (eh_concat m=2 -> d_proj 2*hc -> gr_read hc_attn m=2): halves d_proj + hc_attn
        // weight reads (-11.7 MB) & eliminates 5-6 launches with 0-ULP parity!
        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj(2 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        // Wave CDM-15C: Merge Phase A (block_rows m=1) + Phase B (q/k/v/idx prep m=1) into 1x full-wave
        // 146/154-CTA lin_mixed(n=2) + 1x q4_prep_5in1_window_musa(rows=2, hot=nullptr), falling back cleanly.
        const bool drw2_fused_prep =
            herd_q4_drw2_prep_pair && herd_q4_drw2_attend_row1 &&
            herd_q4_drw2_prep_pair(e, il, pos_keep);
        if (!drw2_fused_prep) {
            // Phase A (DRWR m=1): commit accepted draft token into blk.40 KV at pos_keep (row 0, at_[0..1]).
            e->block_rows(pos_keep, 1);
        }

        // Phase B (DRFT i=0): advance at_, r_, xn_, gr_inj_attn_ to row 1 (pos_next, at_[2..3]).
        e->at_ = pb_guard.saved_at + 2;
        e->r_ = pb_guard.saved_r + dh;
        e->xn_ = pb_guard.saved_xn + e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        g_deferred_shared = {};

        if (drw2_fused_prep) {
            herd_q4_drw2_attend_row1(e, il, pos_next);
        } else {
            e->block_attend(pos_next, 1);
        }
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        // Wave M10-A (M10-BLK40-2) + Wave M10-I: Fuse blk.40 MoE combine into d_hc_head_ GR norm_down
        // whenever !save_own (DRW2 is single-step wlen=2 -> active even with default opt_.window == 8!).
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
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
            throw std::runtime_error("DRW2 failed to copy draft pick");
    });
    return true;
}

static void bgen_check_cuda(cudaError_t rc, const char* operation) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(rc));
}

int32_t musa_sym_pp_draft(Engine* e, int32_t token, int i, float* prob) {
    if (!e) return original_sym_draft(e, token, i, prob);
    if (sym_tp2_can_take_pair(e, 1)) {
        if (i != 0 || token < 0 || token >= e->n_vocab_) {
            if (prob) *prob = 0.0f;
            return -1;
        }
        Engine* e1 = e->next_.get();
        int32_t g = -1;
        if (!sym_tp2_draft_batch_pair(e, e1, &e->bound_, &token, 1, &g, true)) {
            if (prob) *prob = 0.0f;
            return -1;
        }
        if (prob && e1->h_picks_) *prob = e1->h_picks_[0].prob;
        return g;
    }
    if (e->next_) {
        // Wave M3 (O-22b): Single-stream blk.40 draft_step executes while GPU0 is 100% idle!
#if defined(__MUSA_BUILD__)
        // Split 131072-vocab lm_head (2048 blocks = 105 MiB) 1024+1024 across GPU0 (reusing already-resident
        // [0..1940) rt.lm_w0_buf with 0 extra VRAM / 0 copies!) and GPU1 [1024..2048), cutting ~100-130 us/tok!
        Engine* e1 = e->next_.get();
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        if (q4_1 && !e1->next_ && e1->draft_ && !e1->block_guess_ &&
            token >= 0 && token < e1->n_vocab_ && i >= 0 && e1->pos_ + i < e1->opt_.max_context &&
            prob && e1->d_picks_ && e1->h_picks_ && e1->opt_.batch <= 1 &&
            gm::sym_split_lmhead_enabled_by_env() && gm::sym_pp_is_ready() &&
            !compact_draft_vocab_env_configured()) {
            const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
            const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
            const int total_dr_blocks = (dr + 63) / 64;
            const int split_b = total_dr_blocks / 2;
            if (out_u4 && out_u4->is_u3 && split_b >= 1 && total_dr_blocks > split_b &&
                gm::sym_lmhead_split_ensure(*out_u4)) {
                int prev_dev = 0;
                cudaGetDevice(&prev_dev);
                struct DevGuard {
                    int dev;
                    ~DevGuard() { cudaSetDevice(dev); }
                } dg{prev_dev};

                cudaSetDevice(e1->device_);
                e1->end_read();
                e1->cover(e1->pos_ + i + 1);
                struct LmHeadWaitGuard {
                    bool armed = false;
                    void* st1 = nullptr;
                    ~LmHeadWaitGuard() {
                        if (armed) gm::sym_lmhead_abort_gpu0_wait(st1);
                    }
                } wait_guard{gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, e->st_, split_b), e1->st_};
                cudaSetDevice(e1->device_);
                if (sym_pp_draft_step_fused_argmax(q4_1, token, i, e1->d_picks_, e1->h_picks_,
                                                   /*dst_slot=*/0, /*host_slot=*/0,
                                                   wait_guard.armed ? split_b : 0,
                                                   /*need_own=*/(e1->opt_.window > i + 2))) {
                    wait_guard.armed = false;
                    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
                    if (i == 0) {
                        e1->ahead_pos_ = e1->pos_;
                        e1->ahead_tok_ = token;
                    }
                    *prob = e1->h_picks_[0].prob;
                    return e1->h_picks_[0].token;
                }
            }
        }
        if (e1 && e1->block_guess_) {
            const int32_t tok0 = e1->draft(token, i, prob);
            e->block_n_ = e1->block_n_;
            if (e->h_block_ && e1->h_block_ && e->h_block_ != e1->h_block_) {
                for (int k = 0; k < e1->block_n_; ++k) e->h_block_[k] = e1->h_block_[k];
            }
            return tok0;
        }
#endif
        return e->next_->draft(token, i, prob);
    }
    if (!e->draft_ || e->block_guess_ || token < 0 || token >= e->n_vocab_ ||
        i < 0 || e->pos_ + i >= e->opt_.max_context || !prob ||
        !e->d_picks_ || !e->h_picks_) {
        return original_sym_draft(e, token, i, prob);
    }
    auto* q4 = dynamic_cast<Qwen4*>(e);
    if (!q4) return original_sym_draft(e, token, i, prob);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        ~DevGuard() { cudaSetDevice(dev); }
    } dg{prev_dev};

    e->end_read();
    e->cover(e->pos_ + i + 1);
    if (!sym_pp_draft_step_fused_argmax(q4, token, i, e->d_picks_, e->h_picks_,
                                        /*dst_slot=*/0, /*host_slot=*/0, /*split_blocks=*/0,
                                        /*need_own=*/(e->opt_.window > i + 2))) {
        cudaSetDevice(prev_dev);
        return original_sym_draft(e, token, i, prob);
    }
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
    if (i == 0) {
        e->ahead_pos_ = e->pos_;
        e->ahead_tok_ = token;
    }
    *prob = e->h_picks_[0].prob;
    return e->h_picks_[0].token;
}

void musa_sym_pp_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (sym_tp2_draft_many_pair(e0, seqs, tokens, n, guesses)) return;
    if (e0 && e0->next_ && e0->next_->block_guess_) {
        auto* q4_1_d = dynamic_cast<Qwen4*>(e0->next_.get());
        if (q4_1_d && q4_1_d->df2_) {
            int prev_dev = 0;
            (void)cudaGetDevice(&prev_dev);
            (void)cudaSetDevice(1);
            struct DevRestore { int dev; ~DevRestore() { (void)cudaSetDevice(dev); } } dr{prev_dev};
            for (int i = 0; i < n; ++i) {
                guesses[i] = -1;
                if (seqs[i] < 0 || seqs[i] >= q4_1_d->sequences()) continue;
                q4_1_d->hold(seqs[i]);
                if (q4_1_d->pos_ + 2 > q4_1_d->opt_.max_context) continue;
                guesses[i] = q4_1_d->draft(tokens[i], 0, nullptr);
            }
            return;
        }
    }
    if (!e0 || !seqs || !tokens || !guesses || n < 1 || !sym_pp_can_take_pair(e0, 1)) {
        original_sym_draft_many(e0, seqs, tokens, n, guesses);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->draft_ || !e1->draft_ || !e1->hn_ || !e1->d_picks_ || !e1->h_picks_) {
        original_sym_draft_many(e0, seqs, tokens, n, guesses);
        return;
    }
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    e1->end_read();
    const int home = e1->bound_;
    struct RestoreGuard {
        Engine* e;
        int h;
        int dev;
        ~RestoreGuard() {
            if (e && e->bound_ != h) {
                try { e->hold(h); } catch (...) {}
            }
            cudaSetDevice(dev);
        }
    } rg{e1, home, prev_dev};

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const int batch_cap = std::max(1, e1->wlogits_rows_);

    struct PendingDraft {
        int out_idx;
        int slot_off;
    };
    std::vector<PendingDraft> pending;
    pending.reserve(size_t(std::min(n, batch_cap)));

    auto flush_pending = [&]() {
        if (pending.empty()) return;
        (void)cudaStreamSynchronize(st1);
        for (const auto& p : pending) {
            guesses[p.out_idx] = e1->h_picks_[p.slot_off].token;
        }
        pending.clear();
    };

    for (int i = 0; i < n; ++i) {
        guesses[i] = -1;
        if (seqs[i] < 0 || seqs[i] >= e1->sequences()) continue;
        if (int(pending.size()) >= batch_cap) flush_pending();
        e1->hold(seqs[i]);
        if (e1->pos_ + 2 > e1->opt_.max_context) continue;
        e1->cover(e1->pos_ + 1);
        const int slot_off = int(pending.size());
        if (!(q4_1 && sym_pp_draft_step_fused_argmax(q4_1, tokens[i], 0,
                                                     e1->d_picks_ + slot_off, e1->h_picks_ + slot_off,
                                                     slot_off, slot_off, /*split_blocks=*/0, /*need_own=*/false))) {
            e1->draft_step(tokens[i], 0);
            if (!(lds && gm::likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + slot_off,
                                                 lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                likeliest(e1->logits_, dr, e1->d_picks_ + slot_off, e1->st_);
            }
            (void)cudaMemcpyAsync(e1->h_picks_ + slot_off, e1->d_picks_ + slot_off,
                                  sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
        }
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = tokens[i];
        pending.push_back(PendingDraft{i, slot_off});
    }
    flush_pending();
}

void musa_sym_pp_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (!guesses) {
        musa_sym_pp_step3(e0, seqs, tokens, n);
        return;
    }
    if (!e0 || !seqs || !tokens || n < 1 || !sym_pp_can_take_pair(e0, 2)) {
        if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    auto fallback_step4 = [&]() {
        if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
    };
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->draft_ || !e1->draft_ || e0->opt_.window < 2 || e1->opt_.window < 2 ||
        e0->card_rows() < 2 * e0->n_used_ || e1->card_rows() < 2 * e1->n_used_) {
        fallback_step4();
        return;
    }

    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        if (sym_batch_mtp_map().count(e0) != 0) {
            throw std::logic_error("step: the rows of the step before are not kept yet (keep_step())");
        }
    }

    SymBatchMtpPending pend{};
    pend.entries.reserve(size_t(n));
    int total_rows = 0;
    int snap_used = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= e0->sequences() || s >= e1->sequences() || std::count(seqs, seqs + i, s)) {
            fallback_step4();
            return;
        }
        const int64_t p0 = (s == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        const int wlen = (guesses[i] >= 0) ? 2 : 1;
        if (p0 != p1 || p0 + wlen > e0->opt_.max_context || p1 + wlen > e1->opt_.max_context) {
            fallback_step4();
            return;
        }
        for (int j = 0; j < wlen; ++j) {
            if (e0->image_at(p0 + j)) {
                fallback_step4();
                return;
            }
        }
        SymBatchMtpEntry ent{};
        ent.seq = s;
        ent.win_len = wlen;
        ent.row_off = total_rows;
        ent.toks[0] = tokens[i];
        ent.toks[1] = (wlen == 2) ? guesses[i] : 0;
        if (wlen == 2) {
            if (e0->rec_n_ > 0) {
                if (e0->step_snap_) {
                    ent.snap0 = e0->step_snap_ + size_t(s) * size_t(e0->rec_n_);
                    ent.snap_key = 0x100 + s;
                } else if (e0->snap_ && snap_used < e0->snap_places_) {
                    ent.snap0 = e0->snap_ + size_t(snap_used) * size_t(e0->rec_n_);
                    ent.snap_key = 0x200 + snap_used;
                } else {
                    fallback_step4();
                    return;
                }
            }
            if (e1->rec_n_ > 0) {
                if (e1->step_snap_) {
                    ent.snap1 = e1->step_snap_ + size_t(s) * size_t(e1->rec_n_);
                    if (ent.snap_key == 0) ent.snap_key = 0x100 + s;
                } else if (e1->snap_ && snap_used < e1->snap_places_) {
                    ent.snap1 = e1->snap_ + size_t(snap_used) * size_t(e1->rec_n_);
                    if (ent.snap_key == 0) ent.snap_key = 0x200 + snap_used;
                } else {
                    fallback_step4();
                    return;
                }
            }
            ++snap_used;
        }
        total_rows += wlen;
        pend.entries.push_back(ent);
    }
    if (total_rows > e1->wlogits_rows_) {
        fallback_step4();
        return;
    }

    sym_pp_tel().bgen_beats.fetch_add(1, std::memory_order_relaxed);
    const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    const bool prev_rec0 = std::exchange(e0->recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0->bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // Wave M10-M: Fast path executes per-sequence sym_pp_window_stage0/1 (single-seq q4attn hot-tail),
    // so prepare BOTH cards via prepare_single for each entry instead of marking ColdAhead!
    if (herd_q4_hot_tail_prepare_single) {
        for (const auto& ent : pend.entries) {
            herd_q4_hot_tail_prepare_single(e0, ent.seq, -1);
            herd_q4_hot_tail_prepare_single(e1, ent.seq, -1);
        }
    }

    // Wave M1B (O-13): Use 2-slot GPU1 completion events so i >= 2 only waits for inbox1[slot] from two beats ago,
    // preserving overlap between GPU1 stage1(i-1) and GPU0 stage0(i) instead of draining all of e1->st_!
    struct Step4SlotEvents {
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool armed[2] = {false, false};
        ~Step4SlotEvents() {
            int cur_d = 0;
            (void)cudaGetDevice(&cur_d);
            (void)cudaSetDevice(1);
            for (int k = 0; k < 2; ++k) {
                if (ev[k]) (void)cudaEventDestroy(ev[k]);
            }
            (void)cudaSetDevice(cur_d);
        }
    } slot_evs;
    if (n >= 3) {
        cudaSetDevice(1);
        for (int k = 0; k < 2; ++k) {
            if (cudaEventCreateWithFlags(&slot_evs.ev[k], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                slot_evs.ev[k] = nullptr;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        const auto& ent = pend.entries[size_t(i)];
        const int slot = i & 1;
        const int prev_slot = (i > 0) ? ((i - 1) & 1) : -1;
        // For n >= 3, wait ONLY until GPU1 finished consuming inbox1[slot] from two beats ago before overwriting it.
        if (i >= 2) {
            cudaSetDevice(1);
            if (slot_evs.ev[slot] && slot_evs.armed[slot]) {
                (void)cudaEventSynchronize(slot_evs.ev[slot]);
            } else {
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            }
        }
        cudaSetDevice(0);
        e0->hold(ent.seq);
        if (!sym_pp_window_stage0(e0, ent.toks, ent.win_len, nullptr, slot, prev_slot, ent.snap0, ent.snap_key)) {
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            e1->hold(home1);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
            e0->hold(home0);
            e0->recorded_ = e0->recorded_ || prev_rec0;
            e1->recorded_ = e1->recorded_ || prev_rec1;
            cudaSetDevice(prev_dev);
            if (i == 0) {
                fallback_step4();
                return;
            }
            throw std::runtime_error("musa_sym_pp_step4: GPU0 stage failed mid-batch");
        }
        cudaSetDevice(1);
        e1->hold(ent.seq);
        if (!sym_pp_window_stage1(e1, ent.toks, ent.win_len, picks, slot, ent.row_off, ent.snap1, ent.snap_key)) {
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            e1->hold(home1);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
            e0->hold(home0);
            e0->recorded_ = e0->recorded_ || prev_rec0;
            e1->recorded_ = e1->recorded_ || prev_rec1;
            cudaSetDevice(prev_dev);
            throw std::runtime_error("musa_sym_pp_step4: GPU1 stage failed");
        }
        if (slot_evs.ev[slot]) {
            (void)cudaEventRecord(slot_evs.ev[slot], static_cast<cudaStream_t>(e1->st_));
            slot_evs.armed[slot] = true;
        }
    }

    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    e1->hold(home1);
    cudaSetDevice(0);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    e0->hold(home0);
    e0->recorded_ = e0->recorded_ || prev_rec0;
    e1->recorded_ = e1->recorded_ || prev_rec1;
    cudaSetDevice(prev_dev);

    std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
    sym_batch_mtp_map()[e0] = std::move(pend);
}

void musa_sym_pp_keep_step(Engine* e0, const int* kept) {
    SymBatchMtpPending pend{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        auto it = sym_batch_mtp_map().find(e0);
        if (it != sym_batch_mtp_map().end()) {
            pend = std::move(it->second);
            sym_batch_mtp_map().erase(it);
            found = true;
        }
    }
    if (!found) {
        original_sym_keep_step(e0, kept);
        return;
    }
    Engine* e1 = e0->next_.get();
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const int home0 = e0->bound_;
    const int home1 = e1->bound_;
    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);

    for (size_t i = 0; i < pend.entries.size(); ++i) {
        const auto& ent = pend.entries[i];
        const int k = kept[i];
        if (k < 1 || k > ent.win_len) {
            cudaSetDevice(0); e0->hold(home0);
            cudaSetDevice(1); e1->hold(home1);
            cudaSetDevice(prev_dev);
            throw std::logic_error("keep_step keeps 1 to the sequence's rows");
        }
        cudaSetDevice(0);
        e0->hold(ent.seq);
        if (k < ent.win_len) {
            if (e0->rec_n_ > 0 && ent.snap0) {
                (void)cudaMemcpyAsync(e0->state_, ent.snap0, size_t(e0->rec_n_) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st0);
            }
            e0->on_keep_truncate(e0->pos_ + 1, k, ent.win_len);
        }
        e0->on_keep(e0->pos_, k);
        e0->on_after_keep(e0->pos_ + k);
        e0->pos_ += k;
        e0->ahead_pos_ = -1;
        e0->stats_.tokens += k;
        e0->win_ = 0;

        cudaSetDevice(1);
        e1->hold(ent.seq);
        if (k < ent.win_len) {
            if (e1->rec_n_ > 0 && ent.snap1) {
                (void)cudaMemcpyAsync(e1->state_, ent.snap1, size_t(e1->rec_n_) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st1);
            }
            e1->on_keep_truncate(e1->pos_ + 1, k, ent.win_len);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && ent.toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(ent.toks, first, k);
        }
        e1->on_keep(e1->pos_, k);
        e1->on_after_keep(e1->pos_ + k);
        e1->pos_ += k;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += k;
        e1->win_ = 0;
    }

    cudaSetDevice(1);
    (void)cudaStreamSynchronize(st1);
    e1->hold(home1);
    cudaSetDevice(0);
    (void)cudaStreamSynchronize(st0);
    e0->hold(home0);
    cudaSetDevice(prev_dev);
}

// Wave X42-B: Single-GPU Whole-Pass Window Seam (t in [2..8], deferred MoE combine + U3 argmax + LRU graph).
bool musa_single_gpu_window(Engine* e, const int32_t* tokens, int t) {
    if (!e || !tokens || t < 2 || t > 8 || t > e->opt_.window || !musa_single_gpu_can_take(e, t)) {
        return false;
    }
    if (auto* q4_df = dynamic_cast<Qwen4*>(e); q4_df && q4_df->df2_) {
        e->fuse_draft_ = false;
        e->fused_draft_ready_ = false;
    }
    if ((e->draft_ && !musa_sym_pp_draft_enabled()) || e->fuse_draft_ ||
        e->pos_ + t > e->opt_.max_context || t > e->wlogits_rows_ ||
        e->card_rows() < e->n_used_ ||
        (e->rec_n_ > 0 && (!e->snap_ || e->snap_places_ <= 0))) {
        return false;
    }
    for (int i = 0; i < t; ++i) {
        if (e->image_at(e->pos_ + i)) return false;
    }

    const bool orig_eval_picks = e->eval_picks_;
    const bool picks = std::exchange(e->eval_picks_, false) && (e->d_picks_ != nullptr);
    e->fused_draft_ready_ = false;
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible && t >= 1 && t <= 4 &&
                                 e->d_picks_ != nullptr && e->h_picks_ != nullptr && e->h_wlogits_ != nullptr &&
                                 !e->opt_.dump &&
                                 (dynamic_cast<Qwen4*>(e) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    const bool prev_rec = std::exchange(e->recorded_, false);

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) (void)cudaSetDevice(e->device_);
    struct DevRestore {
        int prev;
        int cur;
        ~DevRestore() {
            if (prev != cur) (void)cudaSetDevice(prev);
        }
    } dev_restore{prev_dev, e->device_};

    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e, e->bound_, -1);
    }

    e->end_read();
    e->cover(e->pos_ + t);

    const size_t e_row = size_t(e->n_embd_);
    const size_t r_row = size_t(e->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    std::vector<float> h_r(size_t(t) * r_row);
    std::vector<long long> h_at(size_t(t) * 2u);

    const float scale = e->embed_scale();
    for (int i = 0; i < t; ++i) {
        float* r = h_r.data() + size_t(i) * r_row;
        if (!e->input(tokens[i], e->pos_ + i, r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = e->pos_ + i;
        h_at[2 * i + 1] = e->turn(e->pos_ + i);
    }

    const unsigned snap_bits = (t > 1) ? e->snap_tokens(t) : 0u;
    e->picks_ = eff_picks;
    e->step_picks_ = false;
    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    e->bell_ = false;
    e->bell_defer_ = false;
    e->rows_of_ = nullptr;
    e->n_rows_of_ = 0;
    e->windowed_ = (t > 1);
    e->snap_bits_ = snap_bits;
    e->snap_at_ = e->snap_;
    e->tok_ = tokens;
    e->reset_call();

    struct WinResetGuard {
        Engine* eng;
        ~WinResetGuard() {
            eng->windowed_ = false;
            eng->snap_bits_ = 0;
            eng->snap_at_ = eng->snap_;
        }
    } wrg_win{e};

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    bool h2d_in_flight = false;
    struct H2dDrainGuard {
        cudaStream_t stream;
        bool& active;
        ~H2dDrainGuard() {
            if (active) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
            }
        }
    } h2d_guard{st, h2d_in_flight};

    if (cudaMemcpyAsync(e->r_, h_r.data(), r_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->at_, h_at.data(), size_t(t) * 2u * sizeof(long long),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        e->recorded_ = e->recorded_ || prev_rec;
        e->eval_picks_ = orig_eval_picks;
        return false;
    }
    h2d_in_flight = true;

    e->begin_step(tokens, t);

    bool whole_ok = e->opt_.graphs && !e->prompt_scratch_ && e->can_record(t) &&
                    musa_b2_top2_diag_graph_ok();
    for (int il = e->lo_; il < e->hi_ && whole_ok; ++il) {
        const Layer& L = e->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e->batched(L, t)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(5 + (e->hi_ - e->lo_)));
        wkey.push_back(0x53475000 | 0x20 | (eff_picks ? 1 : 0) | (e->draft_ ? 4 : 0) |
                       ((dynamic_cast<Qwen4*>(e) && dynamic_cast<Qwen4*>(e)->df2_) ? 16 : 0)); // 'SGP ' single-GPU window namespace
        wkey.push_back(t);
        wkey.push_back(int(snap_bits));
        wkey.push_back(e->bound_);
        for (int il = e->lo_; il < e->hi_; ++il) wkey.push_back(e->head_key(il, t));
    }

    sym_pp_exec_graph(e, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4 = dynamic_cast<Qwen4*>(e);
        e->whole_rec_ = true;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
            Layer& L = e->layers_[size_t(il)];
            e->layer_head(L, il, t);
            if (!L.moe) continue;
            const int nxt = e->next_layer(il);
            const bool is_df2_tap =
                (q4 != nullptr && q4->df2_ != nullptr &&
                 il < int(q4->df2_tap_slot_.size()) && q4->df2_tap_slot_[size_t(il)] >= 0);
            const bool allow_defer =
                (q4 != nullptr && !is_df2_tap && !q4->opt_.dump &&
                 (nxt < e->hi_ ? (nxt < int(q4->blocks_.size()) && !q4->blocks_[size_t(nxt)].has_ple) : true));
            sym_pp_window_moe_layer(e, L, il, t, allow_defer);
        }
        e->output_rows(0, t, e->xn_);
        flush_pending_moe_combine();
        if (e->draft_ && e->draft_h_from_residual() && e->hn_) {
            const size_t dh = size_t(e->draft_h_floats());
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(t) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st);
        }
        sym_pp_gpu1_tail_logits(e, t, eff_picks, /*eval_logits_dst=*/false, st, /*out_row_off=*/0, /*split_lmhead=*/false,
                                nullptr, e->pos_, nullptr);
    });

    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
        if (e->layers_[size_t(il)].moe) e->stats_.gpu_experts += int64_t(t) * int64_t(e->n_used_);
    }
    std::copy(tokens, tokens + t, e->win_tok_);
    e->win_ = t;
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e, e->bound());
    }
    (void)cudaStreamSynchronize(st);
    h2d_in_flight = false;
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e->h_wlogits_;
        g_fast_picks.vocab = e->n_vocab_;
        g_fast_picks.valid_rows = t;
        g_fast_picks.picks_ptr = e->h_picks_;
    }
    e->recorded_ = e->recorded_ || prev_rec;
    return true;
}
void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {
    sym_fast_picks_clear_window();
    if (sym_tp2_window_pair(e0, tokens, t)) return;
    if (!e0 || !tokens || t < 2 || t > e0->opt_.window || !sym_pp_can_take_pair(e0, t)) {
        if (musa_single_gpu_window(e0, tokens, t)) return;
        original_sym_window(e0, tokens, t);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (auto* q4_1_df = dynamic_cast<Qwen4*>(e1); q4_1_df && q4_1_df->df2_) {
        e0->fuse_draft_ = false;
        e1->fuse_draft_ = false;
        e0->fused_draft_ready_ = false;
        e1->fused_draft_ready_ = false;
    }
    if (!e1 || e0->draft_ || (e1->draft_ && !musa_sym_pp_draft_enabled()) || e0->fuse_draft_ || e1->fuse_draft_ ||
        e0->carry_rows() != 0 || e1->carry_rows() != 0 ||
        e0->bound_ != e1->bound_ || e0->pos_ != e1->pos_ ||
        e0->pos_ + t > e0->opt_.max_context || e1->pos_ + t > e0->opt_.max_context ||
        t > 8 || t > e0->wlogits_rows_ || t > e1->wlogits_rows_ ||
        e0->card_rows() < e0->n_used_ || e1->card_rows() < e1->n_used_ ||
        (e0->rec_n_ > 0 && (!e0->snap_ || e0->snap_places_ <= 0)) ||
        (e1->rec_n_ > 0 && (!e1->snap_ || e1->snap_places_ <= 0))) {
        original_sym_window(e0, tokens, t);
        return;
    }
    for (int i = 0; i < t; ++i) {
        if (e0->image_at(e0->pos_ + i)) {
            original_sym_window(e0, tokens, t);
            return;
        }
    }

    sym_pp_tel().window_hits.fetch_add(1, std::memory_order_relaxed);
    const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    e0->eval_picks_ = false;
    e1->eval_picks_ = false;
    e0->fused_draft_ready_ = false;
    e1->fused_draft_ready_ = false;
    const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible && t >= 1 && t <= 4 &&
                                 e1->d_picks_ != nullptr && e1->h_picks_ != nullptr && e1->h_wlogits_ != nullptr &&
                                 !e1->opt_.dump &&
                                 (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    const bool prev_rec0 = std::exchange(e0->recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // For t >= 5 (when snap_tokens(t) cannot snapshot every prefix position 0..t-2),
    // Engine::keep(n) replays unsnapshotted tokens through e1->run(), which reads GPU0's
    // mid-layer residual from e1->pass_ + (pos_ - e1->pass_at_) * r_row.
    // Queue the small async D2H on dma_st[0] AFTER waking GPU1 so it hides 100% behind GPU1 compute!
    const bool need_pass = (__builtin_popcount(e0->snap_tokens(t)) < t - 1);
    float* pass_dst = nullptr;
    if (need_pass) {
        cudaSetDevice(0);
        pass_dst = e0->pass_rows(t);
    }

#if defined(__MUSA_BUILD__)
    const bool use_split_lmhead = eff_picks && e1->opt_.batch <= 1 && t >= 1 && t <= 4 &&
                                  gm::sym_split_lmhead_enabled_by_env() && !e1->opt_.dump &&
                                                                    (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3 &&
                                  gm::sym_lmhead_split_ensure(*out_u4);
#endif

    // Wave M10-R4 (P0): Restore cold->hot on BOTH cards BEFORE sym_pp_window_stage0 can
    // capture/replay a MUSA Graph (recording_=true or replay skips host q4attn() restore!).
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);
        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);
    }

    if (!sym_pp_window_stage0(e0, tokens, t, pass_dst)) {
        e0->recorded_ = e0->recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        if (picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }
        cudaSetDevice(prev_dev);
        original_sym_window(e0, tokens, t);
        return;
    }
#if defined(__MUSA_BUILD__)
    const bool lm0_ok = use_split_lmhead &&
                        gm::sym_lmhead_launch_gpu0(t, e1->n_vocab_, e1->output_.scale, e0->st_);
#else
    const bool lm0_ok = false;
#endif
    if (pass_dst) {
        e1->pass_ = pass_dst;
        e1->pass_at_ = e0->pos_;
        e1->pass_n_ = t;
    }
    if (!sym_pp_window_stage1(e1, tokens, t, eff_picks, 0, 0, nullptr, 0, lm0_ok)) {
#if defined(__MUSA_BUILD__)
        if (lm0_ok) {
            gm::sym_lmhead_abort_gpu0_wait(e1->st_);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        }
#endif
        if (pass_dst) gm::sym_pp_wait_dma_done(0);
        e0->recorded_ = e0->recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        if (picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }
        cudaSetDevice(prev_dev);
        original_sym_window(e0, tokens, t);
        return;
    }

    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (pass_dst) gm::sym_pp_wait_dma_done(0);
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e1->h_wlogits_;
        g_fast_picks.vocab = e1->n_vocab_;
        g_fast_picks.valid_rows = t;
        g_fast_picks.picks_ptr = e1->h_picks_;
    }
    if (::herd::env_flag_01("HERD_MUSA_WIN_TRACE", false)) {
        static std::atomic<unsigned long long> win_seq{0};
        const unsigned long long sq = win_seq.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[herd-wtrace] #%llu pos0=%lld pos1=%lld t=%d picks=%d toks=",
                     sq, (long long)e0->pos_, (long long)e1->pos_, t, eff_picks ? 1 : 0);
        for (int i = 0; i < t; ++i)
            std::fprintf(stderr, "%s%d", i ? "," : "", (int)tokens[i]);
        std::fprintf(stderr, " pk=");
        for (int i = 0; i < t; ++i)
            std::fprintf(stderr, "%s%d", i ? "," : "",
                         (e1->h_picks_ && eff_picks) ? (int)e1->h_picks_[i].token : -1);
        std::fprintf(stderr, " win1=%d\n", e1->win_);
        std::fflush(stderr);
    }
    e0->recorded_ = e0->recorded_ || prev_rec0;
    e1->recorded_ = e1->recorded_ || prev_rec1;
    cudaSetDevice(prev_dev);
}
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif
#endif
