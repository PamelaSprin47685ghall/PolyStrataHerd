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
