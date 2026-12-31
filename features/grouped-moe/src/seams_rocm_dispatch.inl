#if defined(__MUSA_BUILD__)
// Wave M2 Hardening: Unconditionally hook Engine::~Engine() inside grouped-moe so
// herd_musa_pre_engine_destroy always runs even when HERD_TQ_KV is unset (native Q8_0 mode),
// preventing mtgpu 5.2.0 BO leak / SIGABRT teardown crashes. Chains cleanly with turboquant-kv.
void musa_engine_h2d(Engine* e, void* dst, const void* src, size_t bytes) {
    if (gm::MusaWeightUpload::active_for(e)) {
        if (const auto err = gm::MusaWeightUpload::copy(e, static_cast<cudaStream_t>(e->st_), dst, src, bytes);
            err != cudaSuccess) {
            throw std::runtime_error(std::string("a copy into VRAM: ") + cudaGetErrorString(err));
        }
        return;
    }
    original_engine_h2d(e, dst, src, bytes);
}

void musa_engine_destroy(Engine* e) {
    herd_musa_pre_engine_destroy(e);
    original_musa_engine_destroy(e);
}
#elif defined(STRATA_USE_HIP)

// Wave R3-A + Wave R20-PP2: ROCm dual-GPU forwarding hooks (default OFF -> zero-overhead pass-through).
std::unique_ptr<Engine> rocm_sym_tp2_engine_open(const Options& o) {
    if (gm::sym_tp3_enabled_by_env()) {
        if (o.dump || std::min<int64_t>(o.prompt_batch, o.max_context) < kStageRows) {
            std::fprintf(stderr,
                         "[herd-sym-tp3] FATAL: HERD_ROCM_SYM_TP3=1 requires !--dump-layers and "
                         "min(--prompt-batch, --max-context) >= %d (got dump=%d, prompt_batch=%lld, max_context=%lld)\n",
                         kStageRows, o.dump ? 1 : 0, static_cast<long long>(o.prompt_batch),
                         static_cast<long long>(o.max_context));
            std::abort();
        }
        struct DraftReqGuard {
            int prev;
            ~DraftReqGuard() { g_sym_tp3_open_draft_req = prev; }
        } drg{g_sym_tp3_open_draft_req};
        g_sym_tp3_open_draft_req = o.draft ? 1 : 0;
        return original_engine_open(o);
    }
    if (!gm::sym_tp2_enabled_by_env()) return original_engine_open(o);
    if (o.dump || std::min<int64_t>(o.prompt_batch, o.max_context) < kStageRows) {
        std::fprintf(stderr,
                     "[herd-sym-tp2] FATAL: HERD_ROCM_SYM_TP2=1 requires !--dump-layers and "
                     "min(--prompt-batch, --max-context) >= %d (got dump=%d, prompt_batch=%lld, max_context=%lld)\n",
                     kStageRows, o.dump ? 1 : 0, static_cast<long long>(o.prompt_batch),
                     static_cast<long long>(o.max_context));
        std::abort();
    }
    struct DraftReqGuard {
        int prev;
        ~DraftReqGuard() { g_sym_tp2_open_draft_req = prev; }
    } drg{g_sym_tp2_open_draft_req};
    g_sym_tp2_open_draft_req = o.draft ? 1 : 0;
    return original_engine_open(o);
}

void rocm_sym_tp2_engine_load(Engine* e, const Options& o) {
    if (gm::sym_tp3_enabled_by_env()) {
        if (e && e->split_ && dynamic_cast<Qwen4*>(e) != nullptr) {
            int dev = 0;
            (void)cudaGetDevice(&dev);
            if (dev >= 0 && dev < gm::kSymTp3World && gm::sym_tp3_init_runtime()) {
                e->lo_ = 0;
                e->end_ = -1;
                Options so = o;
                if (g_sym_tp3_open_draft_req >= 0) {
                    so.draft = (g_sym_tp3_open_draft_req != 0);
                }
                gm::SymTp3EngineInfo pre{};
                pre.engine = e;
                pre.stream = nullptr;
                pre.rank = dev;
                pre.geom = gm::sym_tp3_geometry_for_rank(dev);
                gm::sym_tp3_register_engine(pre);
                try {
                    original_engine_load(e, so);
                } catch (...) {
                    gm::sym_tp3_unregister_engine(e);
                    throw;
                }
                if (const auto* cur = gm::sym_tp3_lookup_engine(e)) {
                    gm::SymTp3EngineInfo upd = *cur;
                    upd.stream = e->st_;
                    gm::sym_tp3_register_engine(upd);
                }
                return;
            }
        }
        original_engine_load(e, o);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) {
        original_engine_load(e, o);
        return;
    }
    if (e && e->split_ && dynamic_cast<Qwen4*>(e) != nullptr) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if ((dev == 0 || dev == 1) && gm::sym_tp2_init_runtime()) {
            e->lo_ = 0;
            e->end_ = -1;
            Options so = o;
            if (g_sym_tp2_open_draft_req >= 0) {
                so.draft = (g_sym_tp2_open_draft_req != 0);
            }
            gm::SymTp2EngineInfo pre{};
            pre.engine = e;
            pre.stream = nullptr;
            pre.rank = dev;
            (void)gm::sym_tp2_register_engine(pre);
            try {
                original_engine_load(e, so);
            } catch (...) {
                gm::sym_tp2_unregister_engine(e);
                gm::sym_tp3_unregister_engine(e);
                throw;
            }
            gm::sym_tp2_update_engine_stream(e, e->st_);
            return;
        }
    }
    original_engine_load(e, o);
}

void rocm_sym_tp2_q4_load_geometry(Qwen4* e) {
    original_q4_load_geometry(e);
    if (gm::sym_tp3_enabled_by_env()) {
        herd_musa_sym_tp3_on_q4_geometry(e);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) return;
    herd_musa_sym_tp2_on_q4_geometry(e);
}

void rocm_sym_tp2_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    if (gm::sym_pp_enabled_by_env()) {
        musa_sym_pp_eval(e0, tokens, n, want_logits);
        return;
    }
    if (gm::sym_tp3_enabled_by_env()) {
        sym_fast_picks_clear_window();
        if (e0 && tokens && n >= 1 && sym_tp3_can_take_trio(e0, 1)) {
            sym_tp3_eval_trio(e0, tokens, n, want_logits);
            return;
        }
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) {
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    sym_fast_picks_clear_window();
    if (e0 && tokens && n >= 1 && sym_tp2_can_take_pair(e0, 1)) {
        sym_tp2_eval_pair(e0, tokens, n, want_logits);
        return;
    }
    original_sym_eval(e0, tokens, n, want_logits);
}

bool rocm_sym_tp2_read(Engine* e0, const int32_t* tokens, int n, const Engine::Mark* marks, int n_marks,
                       const std::function<bool(int, int)>* turn, const Engine::CoRead* co, int n_co) {
    if (gm::sym_pp_enabled_by_env()) {
        return musa_sym_pp_read(e0, tokens, n, marks, n_marks, turn, co, n_co);
    }
    if (gm::sym_tp3_enabled_by_env()) {
        if (e0 && sym_tp3_can_take_trio(e0, 1)) {
            return sym_tp3_read_trio(e0, tokens, n, marks, n_marks, turn, co, n_co);
        }
        return original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co);
    }
    if (!gm::sym_tp2_enabled_by_env() || !e0 || !sym_tp2_can_take_pair(e0, 1)) {
        return original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co);
    }
    return sym_tp2_read_pair(e0, tokens, n, marks, n_marks, turn, co, n_co);
}

void rocm_sym_tp2_window(Engine* e0, const int32_t* tokens, int t) {
    if (gm::sym_pp_enabled_by_env()) {
        musa_sym_pp_window(e0, tokens, t);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) {
        original_sym_window(e0, tokens, t);
        return;
    }
    sym_fast_picks_clear_window();
    if (sym_tp2_window_pair(e0, tokens, t)) return;
    original_sym_window(e0, tokens, t);
}

// Wave R9-A: Dual-GPU parallel Engine::keep(int) for ROCm Sym-TP2.
// Eliminates serial GPU0->GPU1 ev_hr_ host stalls and eager blk.40 KV-append, and replaces
// sparse-snapshot single-GPU run() replay with BAR2-safe dual-GPU sym_tp2_run_rows_pair.
void rocm_sym_tp2_keep(Engine* e0, int n) {
    if (!gm::sym_tp2_enabled_by_env() || !e0 || !sym_tp2_can_take_pair(e0, 1)) {
        original_sym_keep(e0, n);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (!e1 || n < 1 || n > e0->win_ || e0->win_ > 31 || e1->win_ != e0->win_ ||
        e0->bound_ != e1->bound_ || e0->pos_ != e1->pos_) {
        original_sym_keep(e0, n);
        return;
    }
    const int win = e0->win_;
    const int seq = e0->bound_;
    const int64_t pos0 = e0->pos_;
    int32_t win_tok[32]{};
    std::copy(e0->win_tok_, e0->win_tok_ + win, win_tok);

    unsigned left = 0u;
    int from = n;
    int snap_idx = -1;
    if (n < win) {
        left = e0->snap_tokens(win) & ((1u << n) - 1u);
        from = sym_tp2_bit_width(left);
        snap_idx = sym_tp2_popcount(left) - 1;
        if (e0->rec_n_ > 0 && e0->snap_) {
            if (!e1->snap_ || snap_idx < 0 ||
                snap_idx >= e0->snap_places_ || snap_idx >= e1->snap_places_) {
                original_sym_keep(e0, n);
                return;
            }
        }
        if (from < n && !sym_tp2_can_take_pair(e0, n - from)) {
            original_sym_keep(e0, n);
            return;
        }
    }

    // Step 1: Dual-GPU parallel snap_ D2D restore + on_keep_truncate, and BAR2-safe dual-GPU
    // sparse replay when from < n (never calls single-GPU run()).
    if (n < win) {
        auto restore_one = [&](Engine* eng) {
            (void)cudaSetDevice(eng->device_);
            cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
            if (eng->rec_n_ > 0 && eng->snap_ && snap_idx >= 0) {
                (void)cudaMemcpyAsync(eng->state_, eng->snap_ + size_t(snap_idx) * eng->rec_n_,
                                      eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
            eng->on_keep_truncate(pos0 + from, n, win);
        };
        gm::sym_tp2_run_parallel_with_gpu1([&]() { restore_one(e0); },
                                           [&]() { restore_one(e1); });

        if (from < n) {
            const int replay_n = n - from;
            const int64_t saved_tok0 = e0->stats_.tokens;
            const int64_t saved_tok1 = e1->stats_.tokens;
            const int64_t saved_ahead0 = e0->ahead_pos_;
            const int64_t saved_ahead1 = e1->ahead_pos_;
            int rep_seqs[32];
            for (int i = 0; i < replay_n; ++i) rep_seqs[i] = seq;

            struct ReplayGuard {
                Engine* a; Engine* b;
                int64_t p0, t0, t1, ah0, ah1;
                ~ReplayGuard() {
                    gm::sym_tp2_run_parallel_with_gpu1(
                        [&]() { (void)cudaSetDevice(0); a->on_keep_replay(false); },
                        [&]() { (void)cudaSetDevice(1); b->on_keep_replay(false); });
                    a->pos_ = p0; b->pos_ = p0;
                    a->stats_.tokens = t0; b->stats_.tokens = t1;
                    a->ahead_pos_ = ah0; b->ahead_pos_ = ah1;
                }
            } rg{e0, e1, pos0, saved_tok0, saved_tok1, saved_ahead0, saved_ahead1};

            e0->pos_ = pos0 + from;
            e1->pos_ = pos0 + from;
            gm::sym_tp2_run_parallel_with_gpu1(
                [&]() { (void)cudaSetDevice(0); e0->on_keep_replay(true); },
                [&]() { (void)cudaSetDevice(1); e1->on_keep_replay(true); });
            if (!sym_tp2_run_rows_pair(e0, e1, rep_seqs, win_tok + from, replay_n, nullptr,
                                       /*want_picks=*/false, /*want_logits=*/false,
                                       /*save_hn_eval=*/false, /*allow_graph=*/false)) {
                throw std::runtime_error("rocm_sym_tp2_keep: sparse replay sym_tp2_run_rows_pair failed");
            }
        }
    }

    // Step 2: Dual-GPU parallel blk.40 draft_rows KV-append + hn_ shift + on_keep/on_after_keep.
    const int first0 = (e0->ahead_pos_ == pos0 && win_tok[0] == e0->ahead_tok_) ? 1 : 0;
    const int first1 = (e1->ahead_pos_ == pos0 && win_tok[0] == e1->ahead_tok_) ? 1 : 0;
    const bool both_draft = e0->draft_ && e1->draft_;
    const bool same_first = (first0 == first1);
    const int m_add = (both_draft && same_first && first0 < n) ? (n - first0) : 0;

    using AttnStoreRowsFn = bool (*)(strata::poly::Qwen4*, strata::poly::Qwen4::Block*, int, bool);
    static const AttnStoreRowsFn attn_store_rows_fn =
        herd_q4_attn_store_rows
            ? &herd_q4_attn_store_rows
            : reinterpret_cast<AttnStoreRowsFn>(dlsym(RTLD_DEFAULT, "herd_q4_attn_store_rows"));

    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const size_t e_row = size_t(e0->n_embd_);
    const int at_cap0 = std::max(e0->opt_.window, e0->opt_.batch + 1);
    const int at_cap1 = std::max(e1->opt_.window, e1->opt_.batch + 1);
    const bool use_batch_blk40 = both_draft &&
                                 m_add > 0 && m_add <= 8 &&
                                 m_add <= at_cap0 && m_add <= at_cap1 &&
                                 attn_store_rows_fn != nullptr &&
                                 q4_0 != nullptr && q4_1 != nullptr &&
                                 m_add <= q4_0->rows_ && m_add <= q4_1->rows_ &&
                                 m_add <= std::max(1, q4_0->buf_rows_ / 2) &&
                                 m_add <= std::max(1, q4_1->buf_rows_ / 2) &&
                                 q4_0->block_layer_ && q4_1->block_layer_ &&
                                 q4_0->n_layer_ >= 0 && q4_0->n_layer_ < int(q4_0->blocks_.size()) &&
                                 q4_1->n_layer_ >= 0 && q4_1->n_layer_ < int(q4_1->blocks_.size()) &&
                                 q4_0->hn_ != nullptr && q4_1->hn_ != nullptr &&
                                 q4_0->h_r_ != nullptr && q4_1->h_r_ != nullptr &&
                                 q4_0->h_at_ != nullptr && q4_1->h_at_ != nullptr &&
                                 q4_0->cur_ != nullptr && q4_1->cur_ != nullptr &&
                                 q4_0->at_ != nullptr && q4_1->at_ != nullptr &&
                                 q4_0->gr_xn_ != nullptr && q4_1->gr_xn_ != nullptr &&
                                 e0->images_.empty() && e1->images_.empty() &&
                                 (pos0 + n <= e0->opt_.max_context);

    // Stage embeddings & (pos, turn) once on CPU directly into per-engine pinned h_r_/h_at_.
    if (use_batch_blk40) {
        sym_tp2_wait_hr_event(e0);
        sym_tp2_wait_hr_event(e1);
        const float scale = e0->embed_scale();
        (void)cudaSetDevice(0);
        for (int k = 0; k < m_add; ++k) {
            const int64_t pk = pos0 + first0 + k;
            float* dst = e0->h_r_ + size_t(k) * e_row;
            if (!e0->input(win_tok[first0 + k], pk, dst) && scale != 1.f) {
                for (size_t j = 0; j < e_row; ++j) dst[j] *= scale;
            }
            e0->h_at_[2 * k] = pk;
            e0->h_at_[2 * k + 1] = e0->turn(pk);
        }
        std::memcpy(e1->h_r_, e0->h_r_, size_t(m_add) * e_row * sizeof(float));
        std::memcpy(e1->h_at_, e0->h_at_, size_t(m_add) * 2u * sizeof(long long));
    }

    auto finish_one = [&](Engine* eng, int first_eng) {
        (void)cudaSetDevice(eng->device_);
        cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
        if (eng->draft_) {
            auto* q4 = dynamic_cast<Qwen4*>(eng);
            const size_t dh = size_t(eng->draft_h_floats());
            bool blk40_done = (same_first && first_eng >= n && eng->hn_ != nullptr);
            if (!blk40_done && use_batch_blk40 && q4 != nullptr) {
                const cudaError_t err_cur = cudaMemcpyAsync(
                    eng->cur_, eng->h_r_, size_t(m_add) * e_row * sizeof(float),
                    cudaMemcpyHostToDevice, st);
                const cudaError_t err_at = cudaMemcpyAsync(
                    eng->at_, eng->h_at_, size_t(m_add) * 2u * sizeof(long long),
                    cudaMemcpyHostToDevice, st);
                sym_tp2_record_hr_event(eng);
                gm::SymMtpHPtrs h_ptrs{};
                for (int k = 0; k < m_add; ++k) {
                    h_ptrs.p[k] = eng->hn_ + size_t(first0 + k) * dh;
                }
                if (err_cur == cudaSuccess && err_at == cudaSuccess &&
                    gm::sym_tp2_mtp_eh_concat_ptrs(
                        q4->cur_, h_ptrs,
                        static_cast<const float*>(q4->d_enorm_.p),
                        static_cast<const float*>(q4->d_hnorm_.p),
                        q4->gr_xn_, q4->n_embd_, q4->hc_, m_add, q4->rms_eps_, st)) {
                    g_allow_defer_moe_combine = false;
                    g_moe_xn_cache = {};
                    g_deferred_shared = {};
                    q4->moe_left_ = false;
                    q4->moe_left_scale_ = nullptr;

                    auto& B = q4->blocks_[size_t(q4->n_layer_)];
                    const int total_s = m_add * q4->hc_;
                    if (total_s <= q4->rows_ && !(q4->prompt_lent_ || q4->work_lent_)) {
                        q4->lin(q4->d_proj_, q4->gr_xn_, q4->r_, total_s);
                    } else {
                        const int chunk = std::max(1, std::min({8, 31, q4->rows_}));
                        for (int s = 0; s < total_s; s += chunk) {
                            const int ms = std::min(chunk, total_s - s);
                            q4->lin(q4->d_proj_, q4->gr_xn_ + size_t(s) * size_t(2 * q4->n_embd_),
                                    q4->r_ + size_t(s) * e_row, ms);
                        }
                    }
                    q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, m_add);

                    Engine::Row krows[8]{};
                    for (int k = 0; k < m_add; ++k) {
                        krows[k] = {seq, pos0 + first0 + k, nullptr};
                    }
                    if (B.idx_block > 0 && B.idx_pool != nullptr && !q4->basinkv_on()) {
                        q4->lin(B.idx_k_proj, q4->xn_, q4->idx_kraw_, m_add);
                        auto* seq_raw_ring = static_cast<float*>(q4->seq_buf(seq, B.idx_raw_ring));
                        auto* seq_pool = q4->seq_buf(seq, B.idx_pool);
                        const int idx_fmt = herd_q4_idx_pool_fmt ? herd_q4_idx_pool_fmt(q4) : 0;
                        if (m_add <= 2) {
                            strata::poly::Q4IdxSeqs iseq{};
                            void* pools[strata::poly::Q4IdxSeqs::kMax]{};
                            for (int k = 0; k < m_add; ++k) {
                                iseq.raw_ring[k] = seq_raw_ring;
                                iseq.pool[k] = static_cast<float*>(seq_pool);
                                pools[k] = seq_pool;
                            }
                            if (idx_fmt != 0 && herd_q4_idx_store_pool_seqs_quant) {
                                herd_q4_idx_store_pool_seqs_quant(
                                    q4->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                                    iseq.raw_ring, pools, q4->at_, q4->idx_dim_, B.idx_block,
                                    q4->n_rot_, q4->theta_scale_, q4->sections_, m_add, q4->rms_eps_, idx_fmt, st);
                            } else {
                                strata::poly::q4_idx_store_pool_seqs(
                                    q4->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                                    iseq, q4->at_, q4->idx_dim_, B.idx_block,
                                    q4->n_rot_, q4->theta_scale_, q4->sections_, m_add, q4->rms_eps_, st);
                            }
                        } else if (idx_fmt != 0 && herd_q4_idx_store_pool_quant) {
                            int64_t first_turn = pos0 + first0;
                            const auto* axes = q4->turns(pos0 + first0, m_add, &first_turn);
                            herd_q4_idx_store_pool_quant(
                                q4->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                                seq_raw_ring, seq_pool,
                                q4->idx_dim_, B.idx_block, q4->n_rot_, q4->theta_scale_, q4->sections_,
                                pos0 + first0, first_turn, m_add, q4->rms_eps_, idx_fmt, st, nullptr,
                                axes ? q4->blk_axes_ : nullptr);
                        } else {
                            q4->idx_store_pool(B, pos0 + first0, m_add);
                        }
                    }

                    struct RowsGuard {
                        Qwen4* q;
                        ~RowsGuard() { q->rows_of_ = nullptr; q->n_rows_of_ = 0; }
                    } rg{q4};
                    q4->rows_of_ = krows;
                    q4->n_rows_of_ = m_add;
                    const bool store_ok = attn_store_rows_fn(q4, &B, m_add, /*is_draft=*/true);
                    q4->rows_of_ = nullptr;
                    q4->n_rows_of_ = 0;
                    if (!store_ok) {
                        const int64_t saved_pos = q4->pos_;
                        q4->pos_ = pos0 + first0;
                        q4->attn_store(B, pos0 + first0, m_add, /*kv_proj_done=*/false);
                        q4->pos_ = saved_pos;
                    }
                    blk40_done = true;
                }
            }
            if (blk40_done) {
                // Always advance hn_[n] -> hn_[0] and clear ahead_pos_, even when first_eng == n.
                copy2(eng->hn_ + size_t(n) * dh, eng->hn_, int(dh), nullptr, nullptr, 0, eng->st_);
                eng->ahead_pos_ = -1;
            } else {
                eng->draft_rows(win_tok, first_eng, n);
            }
        }
        eng->on_keep(pos0, n);
        eng->on_after_keep(pos0 + n);
        eng->pos_ = pos0 + n;
        eng->stats_.tokens += n;
        eng->win_ = 0;
    };

    gm::sym_tp2_run_parallel_with_gpu1([&]() { finish_one(e0, first0); },
                                       [&]() { finish_one(e1, first1); });
    (void)cudaSetDevice(0);
}

int32_t rocm_sym_tp2_draft(Engine* e, int32_t token, int i, float* prob) {
    if (gm::sym_pp_enabled_by_env()) {
        return musa_sym_pp_draft(e, token, i, prob);
    }
    if (!gm::sym_tp2_enabled_by_env() || !e || !sym_tp2_can_take_pair(e, 1)) {
        return original_sym_draft(e, token, i, prob);
    }
    if (i < 0 || token < 0 || token >= e->n_vocab_ || e->pos_ + i >= e->opt_.max_context) {
        if (prob) *prob = 0.0f;
        return -1;
    }
    Engine* e1 = e->next_.get();
    int32_t g = -1;
    const bool save_own = (e->opt_.window > i + 2);
    if (!sym_tp2_draft_batch_pair(e, e1, &e->bound_, &token, 1, &g, true, i, save_own)) {
        if (prob) *prob = 0.0f;
        return -1;
    }
    if (prob && e1->h_picks_) *prob = e1->h_picks_[0].prob;
    return g;
}

void rocm_sym_tp2_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (gm::sym_pp_enabled_by_env()) {
        musa_sym_pp_draft_many(e0, seqs, tokens, n, guesses);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) {
        original_sym_draft_many(e0, seqs, tokens, n, guesses);
        return;
    }
    if (sym_tp2_draft_many_pair(e0, seqs, tokens, n, guesses)) return;
    original_sym_draft_many(e0, seqs, tokens, n, guesses);
}

void rocm_sym_tp2_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (gm::sym_pp_enabled_by_env()) {
        musa_sym_pp_step3(e0, seqs, tokens, n);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) {
        original_sym_step3(e0, seqs, tokens, n);
        return;
    }
    if (sym_tp2_can_take_pair(e0, n)) {
        Engine* e1 = e0->next_.get();
        const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                           (e1->d_picks_ != nullptr);
        if (sym_tp2_run_rows_pair(e0, e1, seqs, tokens, n, nullptr,
                                  picks, /*want_logits=*/true, /*save_hn_eval=*/false,
                                  /*allow_graph=*/true)) {
            if (picks) {
                (void)cudaSetDevice(1);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            }
            e1->picks_ = picks;
            (void)cudaSetDevice(0);
            return;
        }
    }
    original_sym_step3(e0, seqs, tokens, n);
}

void rocm_sym_tp2_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (gm::sym_pp_enabled_by_env()) {
        musa_sym_pp_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) {
        original_sym_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    original_sym_step4(e0, seqs, tokens, n, guesses);
}

void rocm_sym_tp2_keep_step(Engine* e0, const int* kept) {
    if (gm::sym_pp_enabled_by_env()) {
        musa_sym_pp_keep_step(e0, kept);
        return;
    }
    if (!gm::sym_tp2_enabled_by_env()) {
        original_sym_keep_step(e0, kept);
        return;
    }
    original_sym_keep_step(e0, kept);
}

// Wave R2-B + Wave R3-A + Wave R20-PP2: Cleanly tear down dual-GPU Sym-TP2/Sym-PP2 runtime, captured HIP GraphExecs,
// per-Engine ROCm IMMA registries, blk.40 draft slot table, and persistent scratch arenas before
// ~Engine() releases device memory and HIP streams. Never nulls e->st_ on ROCm.
void rocm_engine_destroy(Engine* e) {
    if (e && (imma_repack_active() || gm::sym_tp2_is_ready() || gm::sym_pp_is_ready() || gm::sym_tp3_is_ready())) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        if (e->next_ && gm::sym_tp3_is_ready()) {
            for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
                (void)cudaSetDevice(cur->device_);
                if (cur->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(cur->st_));
            }
            gm::sym_tp3_cleanup_all();
        }
        if (e->next_ && gm::sym_tp2_is_ready()) {
            (void)cudaSetDevice(e->device_);
            if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
            (void)cudaSetDevice(e->next_->device_);
            if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
            gm::sym_tp2_cleanup_all();
        }
        if (e->next_ && gm::sym_pp_is_ready()) {
            (void)cudaSetDevice(e->device_);
            if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
            (void)cudaSetDevice(e->next_->device_);
            if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
            gm::sym_pp_cleanup_all();
        }
        gm::sym_tp2_unregister_engine(e);

        (void)cudaSetDevice(e->device_);
        if (e->swap_st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->swap_st_));
        if (e->up_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->up_));
        if (e->rs_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->rs_));
        if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));

        try {
            ++e->rec_call_;
            e->drop_recordings();
            e->trim_step_graphs(0, true);
        } catch (...) {
        }
        for (void* g : e->graphs_) {
            if (g) (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
        }
        e->graphs_.clear();
        e->step_passes_.clear();
        e->rec_made_.clear();
        (void)cudaGetLastError();

        while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
        for (int i = 0; i < 8; ++i) {
            if (g_draft_slots[i].eng == e) {
                if (g_draft_slots[i].dev_slots) {
                    (void)cudaFree(g_draft_slots[i].dev_slots);
                    g_draft_slots[i].dev_slots = nullptr;
                }
                g_draft_slots[i].eng = nullptr;
                g_draft_slots[i].n_expert = 0;
                break;
            }
        }
        g_draft_slots_lock.store(false, std::memory_order_release);

        if (e->dense_ && e->dense_bytes_ > 0) {
            gm::imma_clear_u8_range(e->dense_, e->dense_bytes_);
            gm::imma_clear_u4_dense_range(e->dense_, e->dense_bytes_);
            gm::imma_clear_decode_scratch_range(e->dense_, e->dense_bytes_);
        }
        if (e->exp_ && e->full_bytes_ > 0) {
            gm::imma_clear_decode_scratch_range(e->exp_, e->full_bytes_ + gm::kImmaDecodeXScratchBytes + 256u);
        }
        gm::imma_clear_u4_experts(e);
        gm::imma_release_u4_scratch(e->device_);
        gm::imma_release_repack_scratch(e->device_);
        sym_tp2_release_run_rows_pinned(e->device_);
        sym_tp2_release_draft_pinned(e->device_);

        imma_scratch_reserve().erase(e);
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_pending_moe_combine = {};
        g_allow_defer_tp2_moe_ar = false;
        g_moe_combine_already_done = {};
        g_pending_mulsig = {};
        g_pending_eh_concat = {};
        clear_pending_ph128();

        (void)cudaSetDevice(prev_dev);
    }
    original_musa_engine_destroy(e);
}
#endif

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct HerdPolyKvq8 {
    const int8_t* codes;
    const uint16_t* scales;
    size_t rs;
    size_t ss;
};
constexpr const char* kRocmAttendSymbol = "_ZN6strata4poly6attendEPKfPKtS4_liPfiS5_iiifPviibPKximNS0_4Kvq8ES9_S2_mS5_";
using AttendFn = void (*)(const float*, const uint16_t*, const uint16_t*, int64_t, int, float*, int, float*,
                          int, int, int, float, void*, int, int, bool, const long long*, int, size_t,
                          HerdPolyKvq8, HerdPolyKvq8, const float*, size_t, float*);
AttendFn original_rocm_attend = nullptr;
void rocm_attend_hook(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                      float* score, int chunk, float* out, int dim, int n_head, int kv_heads, float scale,
                      void* stream, int window, int ring, bool whole, const long long* at, int room,
                      size_t score_floats, HerdPolyKvq8 kq8, HerdPolyKvq8 vq8, const float* sinks,
                      size_t part_floats, float* ml_out) {
    if (!kq8.codes && !vq8.codes) {
        if (::herd::grouped_moe::herd_rocm_try_attn_value_split(
                q, kcache, vcache, pos, rows, score, chunk, out, dim, n_head, kv_heads, scale, stream,
                window, ring, whole, at, room, score_floats, sinks, ml_out)) {
            return;
        }
    }
    original_rocm_attend(q, kcache, vcache, pos, rows, score, chunk, out, dim, n_head, kv_heads, scale, stream,
                         window, ring, whole, at, room, score_floats, kq8, vq8, sinks, part_floats, ml_out);
}
#endif

#if defined(STRATA_USE_HIP)
constexpr char rocm_gdn_symbol[] = "_ZN6strata4poly5Qwen43gdnERNS1_5BlockEi";
extern "C" __attribute__((weak)) bool herd_leapquant_qwen4_uses_custom_gdn_state() noexcept;

bool try_q4_gdn_r4(Qwen4* e, Qwen4::Block& b, int n) {
    if (n != 4 || !e->rows_of_ || e->n_rows_of_ != n || e->opt_.dump || !imma_repack_active() ||
        !e->state_ || !b.past || !b.s || !b.wqkv_gate.p || !b.beta_alpha.p || !b.wo.p ||
        e->n_embd_ != 2048 || e->s_dim_ != 128 || e->k_heads_ * 2 != e->v_heads_ ||
        e->d_inner_ != e->v_heads_ * 128 || e->conv_dim_ != 2 * e->d_inner_) return false;
    // The recurrent allocator and GDN must agree. LeapQuant also hooks Qwen4::gdn
    // for HIP prefill-only paths (native FP32 state), so query whether a custom
    // recurrent state layout is actually active; fail closed to true if unknown.
    static const bool other_state = []() noexcept -> bool {
        if (!herd::find(rocm_gdn_symbol)) return false;
        using CustomStateFn = bool (*)() noexcept;
        const CustomStateFn fn =
            (herd_leapquant_qwen4_uses_custom_gdn_state != nullptr)
                ? &herd_leapquant_qwen4_uses_custom_gdn_state
                : reinterpret_cast<CustomStateFn>(
                      dlsym(RTLD_DEFAULT, "herd_leapquant_qwen4_uses_custom_gdn_state"));
        return fn ? fn() : true;
    }();
    const auto* tp = gm::sym_tp3_lookup_engine(e);
    const bool tp_ok = tp && tp->geom.valid && tp->geom.gdn_v_heads == e->v_heads_;
    const bool single_ok = !tp && e->v_heads_ == 32;
    if (other_state || (!tp_ok && !single_ok)) return false;
    const auto* rows = e->rows_of_;
    if (rows[0].seq == rows[2].seq) return false;
    gm::RocmGdnR4 p{};
    for (int i = 0; i < 2; ++i) {
        const auto& first = rows[2 * i];
        const auto& second = rows[2 * i + 1];
        if (first.seq != second.seq || second.pos != first.pos + 1 || second.snap ||
            (first.seq != e->bound_ && (size_t(first.seq) >= e->seqs_.size() || !e->seqs_[first.seq].state))) return false;
        p.past[i] = e->seq_state(first.seq, b.past);
        p.state[i] = e->seq_state(first.seq, b.s);
        if (first.snap) {
            p.past_snap[i] = first.snap + (b.past - e->state_);
            p.state_snap[i] = first.snap + (b.s - e->state_);
        }
    }
    p.wqkv = gm::imma_lookup_u4_dense(b.wqkv_gate.p);
    p.ba = gm::imma_lookup_u8(b.beta_alpha.p);
    p.wo = gm::imma_lookup_u4_dense(b.wo.p);
    p.qkv_scale = b.wqkv_gate.scale;
    p.ba_scale = b.beta_alpha.scale;
    p.wo_scale = b.wo.scale;
    p.v_heads = e->v_heads_;
    p.eps = e->rms_eps_;
    p.xn = e->xn_;
    p.conv = static_cast<const float*>(b.conv.p);
    p.dt = static_cast<const float*>(b.dt.p);
    p.a = static_cast<const float*>(b.a.p);
    p.o_norm = static_cast<const float*>(b.o_norm.p);
    p.qkv = e->qkv_;
    p.qkv_gate = e->qkv_gate_;
    p.alpha = e->alpha_;
    p.beta = e->beta_;
    p.gated = e->gated_;
    p.ao = e->ao_;
    size_t bytes = 0;
    p.scratch = gm::imma_lookup_decode_scratch(e, &bytes);
    p.scratch_bytes = imma_work_scratch_bytes(bytes);
    p.stream = e->st_;
    if (!gm::try_rocm_gdn_r4(p)) return false;
    return true;
}

void rocm_gdn_hook(Qwen4* e, Qwen4::Block& b, int n) {
    if (!try_q4_gdn_r4(e, b, n)) q4_gdn_prof_seam(e, b, n);
}

decltype(&q4_qsa_topk) original_rocm_qsa_topk = nullptr;
decltype(&q4_qsa_attend) original_rocm_qsa_attend = nullptr;

void rocm_qsa_topk_hook(const float* score, int stride, int32_t* ids, int cap, int32_t* count,
                        int top_blocks, int block, int64_t pos, int rows, void* stream, const long long* at) {
    if (!gm::try_rocm_qsa_topk(score, stride, ids, cap, count, top_blocks, block, pos, rows, stream, at)) {
        original_rocm_qsa_topk(score, stride, ids, cap, count, top_blocks, block, pos, rows, stream, at);
    }
}

void rocm_qsa_attend_hook(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                          const int32_t* ids, int cap, const int32_t* count, float* out, float* parts,
                          size_t part_floats, int dim, int heads, int kv_heads, int rows, float scale,
                          int ring, void* stream) {
    if (!gm::try_rocm_qsa_attend(q, keys, vals, kq8, vq8, ids, cap, count, out, parts, part_floats,
                                dim, heads, kv_heads, rows, scale, ring, stream)) {
        original_rocm_qsa_attend(q, keys, vals, kq8, vq8, ids, cap, count, out, parts, part_floats,
                                 dim, heads, kv_heads, rows, scale, ring, stream);
    }
}

// Explicit weak bridges for turboquant-kv's Qwen4::attn hook.  Hook registration
// order must not decide whether the ROCm QSA fast paths run or whether the TP3
// QSA pair dispatch is reachable.  Each bridge checks that its own seam was
// selected so a process that did not load grouped-moe stays a no-op.
extern "C" __attribute__((visibility("default"))) bool herd_rocm_qsa_topk_try(
    const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
    int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    return gm::try_rocm_qsa_topk(score, score_stride, sel_ids, sel_cap, sel_count,
                                 top_blocks, idx_block, pos, rows, stream, at);
}

extern "C" __attribute__((visibility("default"))) bool herd_rocm_qsa_attend_fp16_try(
    const float* q, const uint16_t* keys, const uint16_t* vals,
    const int32_t* ids, int cap, const int32_t* count, float* out, float* parts,
    size_t part_floats, int dim, int heads, int kv_heads, int rows, float scale, void* stream) {
    return gm::try_rocm_qsa_attend(q, keys, vals, Kvq8{}, Kvq8{}, ids, cap, count,
                                   out, parts, part_floats, dim, heads, kv_heads,
                                   rows, scale, 0, stream);
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_attn_pair_try(
    Qwen4* e, Qwen4::Block* b, int il, int64_t pos, int n) {
    if (!e || !b) return false;
    if (n == 4 && e == tp3_pair_engine && e->rows_of_ && e->n_rows_of_ == n &&
        il >= e->lo_ && il < e->hi_ && b == &e->blocks_[size_t(il)] && !b->gdn) {
        (void)pos;
        q4_attn_pair(*e, *b);
        return true;
    }
    if (n == 2 && e == tp3_draft_pair_engine && e->rows_of_ && e->n_rows_of_ == n &&
        il == e->n_layer_ && b == &e->blocks_[size_t(il)] && !b->gdn) {
        (void)pos;
        q4_attn_draft_2row(*e, *b);
        return true;
    }
    return false;
}
#endif
