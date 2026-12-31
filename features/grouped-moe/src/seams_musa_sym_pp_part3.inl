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
#include "seams_musa_sym_pp_p3_part1.inl"
#include "seams_musa_sym_pp_p3_part2.inl"
#include "seams_musa_sym_pp_p3_part3.inl"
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
