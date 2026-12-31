#if defined(__MUSA_BUILD__)
// Admit only stores to the Qwen4 draft block. Main blocks can have a hot tail.
extern "C" __attribute__((visibility("default"))) bool herd_q4_saw4_draft_rows_ready(
    const void* engine_ptr, int n) noexcept {
    const auto* q4 = dynamic_cast<const strata::poly::Qwen4*>(
        static_cast<const strata::poly::Engine*>(engine_ptr));
    return original_q4store && q4 && q4compressed(q4) && q4_saw4_store_rows_ready(q4, n);
}

extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_prepare_single(
    void* engine_ptr, int seq, int64_t pos) noexcept {
    if (!engine_ptr) return;
    try {
        q4_hot_tail_prepare_single_seq(static_cast<strata::poly::Engine*>(engine_ptr), seq, pos);
    } catch (...) {
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_prepare_batch(
    void* engine_ptr, const int* seqs, int n) noexcept {
    if (!engine_ptr || !seqs || n <= 0) return;
    try {
        auto* e = static_cast<strata::poly::Engine*>(engine_ptr);
        for (int i = 0; i < n; ++i) {
            q4_hot_tail_prepare_batch_seq(e, seqs[i], -1);
        }
    } catch (...) {
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_mark_hot_ahead(
    void* engine_ptr, int seq) noexcept {
    if (!engine_ptr || seq < 0) return;
    try {
        auto* root = static_cast<strata::poly::Engine*>(engine_ptr);
        for (Engine* cur = root; cur != nullptr; cur = cur->next_.get()) {
            if (auto* q4 = dynamic_cast<Qwen4*>(cur)) {
                q4_hot_tail_mark_hot_ahead_one(q4, seq, cur != root);
            }
        }
    } catch (...) {
    }
}

// Wave CDM-15C: Full-wave 146-CTA (dense) / 154-CTA (sparse) DRW2 blk.40 pair prep
// (lin_mixed(n=2) + q4_prep_5in1_window_musa(rows=2, hot=nullptr) + optional sparse row1 idx_q RoPE)
// + row-1 attention/wo companion. Strictly avoids 18-CTA CF-04 herd_imma_qsa_mixed_prep_rN!
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2_prep_pair(
    void* engine_ptr, int il, int64_t pos_keep) noexcept {
    if (!engine_ptr || !original_q4attn || !original_q4store) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4compressed(e) || !saw() || e->rows_of_) return false;
        if (il < 0 || il >= int(e->blocks_.size()) || il != e->n_layer_) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (e->buf_rows_ < 2 || !e->xn_ || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        if (!b.wq.p || !b.wk.p || !b.wv.p || !b.q_norm.p || !b.k_norm.p) return false;

        int64_t first0 = 0;
        const auto* axes = e->turns(pos_keep, 2, &first0);
        if (axes) return false;

        // Draft block must never have a hot-tail arena; fail closed if one exists.
        uint16_t *hk = nullptr, *hv = nullptr;
        if (q4_hot_tail_ptrs(e, il, e->bound(), hk, hv)) return false;

        const auto* at = e->recording_ ? e->at_ : nullptr;
        const int room = at ? e->room(1) : 0;
        const int64_t pos_next = pos_keep + 1;
        const int blk40_ring = q4_blk40_ring_rows(e, il);
        const int64_t ring_mask = blk40_ring > 0 ? int64_t(blk40_ring - 1) : 0;
        const bool has_idx = q4_block_has_idx(e, b, il);
        const int idx_fmt = int(q4_idx_pool_fmt(e));
        const bool sparse = has_idx && (at ? room : pos_next + 1) > e->qsa_dense_limit(b.idx_block);

        constexpr bool qsa_5in1_single_on = true;
        constexpr bool qsa_sparse_fused_prep_on = true;
        if (!qsa_5in1_single_on) return false;
        if (sparse && !qsa_sparse_fused_prep_on) return false;

        if (has_idx) {
            if (e->idx_dim_ != 128 || b.idx_block > 31 || !b.idx_k_proj.p || !b.idx_k_norm.p ||
                !b.idx_raw_ring || !b.idx_pool || !e->idx_kraw_) {
                return false;
            }
            if (sparse && (!b.idx_q_proj.p || !b.idx_q_norm.p || !e->idx_qraw_ || !e->idx_q_)) {
                return false;
            }
        }

        // Preserve HachiWare / sealed-bank bypass parity with q4attn().
        if (blk40_ring == 0 && providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos_next >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) return false;
                if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        return false;
                    }
                }
            }
        }

        const Cache c = q4cache(e, b, e->bound());
        const bool fp16_kv = q4_fp16_kv_active(e);
        if (fp16_kv) {
            if (!c.k || !c.v) return false;
        } else {
            if (!c.k || !c.ks || !c.v || !c.vs) return false;
        }

        // Full-wave lin_mixed(n=2): 4 matrices (146 CTA) in dense mode, 5 matrices (154 CTA) in sparse mode.
        bool projected = false;
        if (has_idx) {
            if (sparse) {
                const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
                float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
                projected = e->lin_mixed(w5, y5, 5, 2);
            } else {
                const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
                float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
                projected = e->lin_mixed(w4, y4, 4, 2);
            }
        } else {
            const Dev* w3[]{&b.wq, &b.wk, &b.wv};
            float* y3[]{e->qg_, e->kraw_, e->v_};
            projected = e->lin_mixed(w3, y3, 3, 2);
        }
        if (!projected) return false;

        const bool fuse_idx_q = (fp16_kv && b.idx_block > 0 && sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
        if (fp16_kv) {
            herd::qsa_fp16::q4_prep_fp16_window_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                b.idx_block > 0 ? b.idx_pool : nullptr,
                b.idx_block, e->n_rot_, e->theta_scale_, pos_keep, first0, 2, e->rms_eps_, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0, fuse_idx_q);
        } else {
            herd::saw4::q4_prep_5in1_window_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                c.k, c.ks, c.v, c.vs,
                has_idx ? e->idx_kraw_ : nullptr,
                has_idx ? fp(b.idx_k_norm) : nullptr,
                has_idx ? b.idx_raw_ring : nullptr,
                has_idx ? b.idx_pool : nullptr,
                has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, pos_keep, first0, 2, e->rms_eps_, at, e->st_,
                nullptr, nullptr, e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        }

        if (sparse && !fuse_idx_q) {
            const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
            head_norm_rope(e->idx_qraw_ + iq, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                           e->idx_heads_, e->n_rot_, e->theta_scale_, first0 + 1, 1, e->rms_eps_,
                           e->st_, nullptr, nullptr, e->sections_, at ? at + 3 : nullptr);
        }
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_drw2_attend_row1(
    void* engine_ptr, int il, int64_t pos_next) {
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    if (!e || il < 0 || il >= int(e->blocks_.size())) {
        fail("herd_q4_drw2_attend_row1: invalid engine or layer");
    }
    auto& b = e->blocks_[size_t(il)];
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(1) : 0;
    const bool has_idx = q4_block_has_idx(e, b, il);
    const bool sparse = has_idx && (at ? room : pos_next + 1) > e->qsa_dense_limit(b.idx_block);
    const Cache c = q4cache(e, b, e->bound());
    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);

    // Exception-safe RAII guard: shift ONLY q_ and qg_ to row 1; NEVER shift att_ (q4apply writes att_[0]
    // and q4project_out reads att_[0] + shifted qg_ gate to write ao_[0]!).
    struct Drw2QShiftGuard {
        Qwen4* q4;
        float* saved_q;
        float* saved_qg;
        ~Drw2QShiftGuard() {
            q4->q_ = saved_q;
            q4->qg_ = saved_qg;
        }
    } q_guard{e, e->q_, e->qg_};
    e->q_ = q_guard.saved_q + hq;
    e->qg_ = q_guard.saved_qg + 2u * hq;

    const bool fp16_kv = q4_fp16_kv_active(e);
    bool ph128_done = false;
    q4apply(e, b, c, e->bound(), il, 0, pos_next, 1, at, room, b.idx_pool, sparse, false,
            /*q_rotated=*/!fp16_kv, nullptr, nullptr, &ph128_done);
    if (ph128_done) e->lin(b.wo, e->att_, e->ao_, 1);
    else q4project_out(e, b, 1);
}

// RC-6: SAW4K4V + blk40_ring > 0 readiness & DRW2B prep/attend helpers (MUSA).
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2b_saw4_ring_ready(
    void* engine_ptr, int il) noexcept {
    if (!engine_ptr) return false;
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    return e && q4compressed(e) && saw() && q4_blk40_ring_rows(e, il) > 0;
}

bool herd_q4_drw2b_saw4_ring_prep_all_impl(
    void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept {
    if (out_any_sparse) *out_any_sparse = false;
    if (!engine_ptr || !out_any_sparse || !original_q4attn || !original_q4store) return false;
    if (hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) return false;
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 || tot_m > herd::saw4::RowCaches::kMax) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4compressed(e) || !saw() || q4_fp16_kv_active(e)) return false;
        const int blk40_ring = q4_blk40_ring_rows(e, il);
        if (blk40_ring <= 0) return false;
        if (!e->rows_of_ || e->n_rows_of_ != tot_m) return false;
        if (il < 0 || il >= int(e->blocks_.size()) || il != e->n_layer_) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (tot_m > e->buf_rows_ || !e->at_ || !e->xn_ || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        if (!b.wq.p || !b.wk.p || !b.wv.p || !b.q_norm.p || !b.k_norm.p) return false;
        for (int r = 0; r < tot_m; ++r) {
            int64_t f0 = 0;
            if (e->turns(e->rows_of_[r].pos, 1, &f0) != nullptr) return false;
        }
        herd::saw4::RowCaches skc{}, svc{};
        for (int r = 0; r < tot_m; ++r) {
            const auto c = q4cache(e, b, e->rows_of_[r].seq);
            if (!c.k || !c.ks || !c.v || !c.vs) return false;
            skc.codes[r] = c.k;
            skc.scales[r] = c.ks;
            svc.codes[r] = c.v;
            svc.scales[r] = c.vs;
        }
        const Dev* w3[]{&b.wq, &b.wk, &b.wv};
        float* y3[]{e->qg_, e->kraw_, e->v_};
        if (!e->lin_mixed(w3, y3, 3, tot_m)) {
            e->lin(b.wq, e->xn_, e->qg_, tot_m, e->xq_);
            e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, tot_m, e->xq_);
        }
        const int64_t ring_mask = int64_t(blk40_ring - 1);
        const size_t qg_stride = size_t(e->n_head_) * 512u;
        const size_t kv_stride = size_t(e->n_kv_) * 256u;
        const size_t qout_stride = size_t(e->n_head_) * 256u;
        herd::saw4::Q4IdxRowPtrs empty_idx{};
        for (int off = 0; off < tot_m; off += 8) {
            const int chunk = std::min(8, tot_m - off);
            herd::saw4::RowCaches c_skc{}, c_svc{};
            for (int r = 0; r < chunk; ++r) {
                c_skc.codes[r] = skc.codes[off + r];
                c_skc.scales[r] = skc.scales[off + r];
                c_svc.codes[r] = svc.codes[off + r];
                c_svc.scales[r] = svc.scales[off + r];
            }
            herd::saw4::q4_prep_5in1_rows_host_musa(
                e->qg_ + size_t(off) * qg_stride,
                e->kraw_ + size_t(off) * kv_stride,
                e->v_ + size_t(off) * kv_stride,
                fp(b.q_norm), fp(b.k_norm),
                e->q_ + size_t(off) * qout_stride,
                c_skc, c_svc, nullptr, nullptr, empty_idx, 0,
                e->n_rot_, e->theta_scale_, e->rms_eps_, chunk, e->at_ + 2 * off, e->st_,
                e->n_head_, e->n_kv_, 0, ring_mask);
        }
        *out_any_sparse = false;
        return true;
    } catch (...) {
        return false;
    }
}

void herd_q4_drw2b_saw4_ring_attend_sub_impl(
    void* engine_ptr, int il, int sub_m, bool /*any_sparse*/) {
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    if (!e || il < 0 || il >= int(e->blocks_.size()) || !e->rows_of_ || sub_m < 1 ||
        sub_m > herd::turbo3::Turbo3Seqs::kMax || e->n_rows_of_ != sub_m) {
        fail("herd_q4_drw2b_saw4_ring_attend_sub: invalid engine, layer, or sub_m");
    }
    const int blk40_ring = q4_blk40_ring_rows(e, il);
    const int blk40_win = q4_blk40_window_rows(e, il);
    if (blk40_ring <= 0) fail("herd_q4_drw2b_saw4_ring_attend_sub: blk40_ring inactive");
    auto& b = e->blocks_[size_t(il)];
    const auto* at = e->at_;
    const int dim = e->head_dim_;
    const size_t hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };
    herd::turbo3::Turbo3Seqs seqs{};
    float* score_at = e->score_;
    size_t score_used = 0;
    for (int i = 0; i < sub_m; ++i) {
        const auto& r = e->rows_of_[i];
        const auto c = q4cache(e, b, r.seq);
        const int sized = row_room(r.pos, 1);
        const int eff_sized = blk40_win > 0 ? std::min(sized, blk40_win) : sized;
        const size_t floats = q4_row_floats(e, 1, eff_sized);
        if (score_used + floats > e->score_floats_) {
            fail("herd_q4_drw2b_saw4_ring_attend_sub: score scratch overflow");
        }
        auto& row = seqs.row[seqs.n++];
        row = {};
        row.q = e->q_ + size_t(i) * hq;
        row.out = e->att_ + size_t(i) * hq;
        row.k_codes = c.k;
        row.k_scales = c.ks;
        row.v_blocks = reinterpret_cast<const uint8_t*>(c.v);
        row.v_scales = c.vs;
        row.codec = KvCodec::kSaw4K4V;
        row.at = at + 2 * i;
        row.keys = eff_sized;
        row.tokens = 1;
        row.window = blk40_win;
        row.ring = blk40_ring;
        row.score_stride = int(floats / size_t(e->n_head_));
        row.score = score_at;
        score_at += floats;
        score_used += floats;
    }
    if (seqs.n) herd::turbo3::attend_seqs_turbo3(seqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
    q4project_out(e, b, sub_m);
}

// Wave X9-B1: Merged DRW2B (DRWB hit rows + DRBT sub rows) FP16 QSA prep + attend split.
// Layout: e->rows_of_[0 .. hit_n - 1] = hit rows (KV + idx_k commit only),
//         e->rows_of_[hit_n .. hit_n + sub_m - 1] = sub rows (KV + idx_k + Q + optional idx_q + attend).
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2b_prep_all(
    void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept {
    if (out_any_sparse) *out_any_sparse = false;
    if (!engine_ptr || !out_any_sparse || !original_q4attn || !original_q4store) return false;
    if (hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) return false;
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 || tot_m > herd::qsa_fp16::Fp16RowCaches::kMax) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4compressed(e) || !saw()) return false;
        if (!q4_fp16_kv_active(e)) {
            extern __attribute__((weak)) bool herd_q4_drw2b_saw4_ring_prep_all_impl(
                void*, int, int, int, bool*) noexcept;
            if (herd_q4_drw2b_saw4_ring_prep_all_impl) {
                return herd_q4_drw2b_saw4_ring_prep_all_impl(engine_ptr, il, hit_n, sub_m, out_any_sparse);
            }
            return false;
        }
        if (!e->rows_of_ || e->n_rows_of_ != tot_m) return false;
        if (il < 0 || il >= int(e->blocks_.size()) || il != e->n_layer_) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (tot_m > e->buf_rows_ || !e->at_ || !e->xn_ || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        if (!b.wq.p || !b.wk.p || !b.wv.p || !b.q_norm.p || !b.k_norm.p) return false;

        constexpr bool qsa_5in1_on = true;
        constexpr bool qsa_sparse_fused_prep_on = true;
        if (!qsa_5in1_on) return false;

        // Draft block must never have a hot-tail arena or multimodal 3D M-RoPE axes on any row.
        // NOTE: NEVER check `e->axes_` (permanent dmalloc buffer allocated in alloc_caches, always non-null on GPU!).
        for (int r = 0; r < tot_m; ++r) {
            uint16_t *hk = nullptr, *hv = nullptr;
            if (q4_hot_tail_ptrs(e, il, e->rows_of_[r].seq, hk, hv)) return false;
            int64_t f0 = 0;
            if (e->turns(e->rows_of_[r].pos, 1, &f0) != nullptr) return false;
        }

        const auto row_room = [&](int64_t pos, int m) {
            const auto bound = std::exchange(e->pos_, pos);
            const int room = e->room(m);
            e->pos_ = bound;
            return room;
        };

        // Determine sparse mode strictly from sub rows [hit_n .. tot_m - 1] (hit rows only commit KV + idx_k).
        bool any_sparse = false;
        if (b.idx_block > 0) {
            for (int r = hit_n; r < tot_m; ++r) {
                if (row_room(e->rows_of_[r].pos, 1) > e->qsa_dense_limit(b.idx_block)) {
                    any_sparse = true;
                    break;
                }
            }
        }
        if (any_sparse && !qsa_sparse_fused_prep_on) return false;

        if (b.idx_block > 0) {
            if (e->idx_dim_ != 128 || b.idx_block > 31 || !b.idx_k_proj.p || !b.idx_k_norm.p ||
                !b.idx_raw_ring || !b.idx_pool || !e->idx_kraw_) {
                return false;
            }
            if (any_sparse && (!b.idx_q_proj.p || !b.idx_q_norm.p || !e->idx_qraw_ || !e->idx_q_)) {
                return false;
            }
        }

        // Preserve HachiWare / sealed-bank bypass parity with q4attn() and herd_q4_drw2_prep_pair().
        if (providers[1]) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled) {
                const auto it = bh::states().find(e);
                const auto* st_ptr = (it != bh::states().end()) ? &it->second : nullptr;
                for (int r = hit_n; r < tot_m; ++r) {
                    const int seq = e->rows_of_[r].seq;
                    if (bh::images(*e, seq).empty() && e->rows_of_[r].pos >= hcfg.min_seal_keys) {
                        if (!e->recording_ || e->direct_) return false;
                        if (st_ptr) {
                            const auto info = visit(e, Model::qwen4, seq, il, 0, il);
                            if (auto sit = st_ptr->slots.find(bh::slot_key(info));
                                sit != st_ptr->slots.end() && sit->second.qwen_bank.sealed) {
                                return false;
                            }
                        }
                    }
                }
            }
        }

        herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
        herd::qsa_fp16::Fp16IdxRowPtrs idx_rows{};
        for (int r = 0; r < tot_m; ++r) {
            const int seq = e->rows_of_[r].seq;
            const Cache c = q4cache(e, b, seq);
            if (!c.k || !c.v) return false;
            fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
            fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
            if (b.idx_block > 0) {
                idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                if (!idx_rows.raw_ring[r] || !idx_rows.pool[r]) return false;
            }
        }

        bool rows_idx_done = false;
        bool rows_qkv_done = false;
        if (b.idx_block > 0) {
            if (any_sparse) {
                const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
                float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
                if (e->lin_mixed(w5, y5, 5, tot_m)) rows_idx_done = rows_qkv_done = true;
            } else {
                const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
                float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
                if (e->lin_mixed(w4, y4, 4, tot_m)) rows_idx_done = rows_qkv_done = true;
            }
        }
        if (!rows_qkv_done) {
            const Dev* w3[]{&b.wq, &b.wk, &b.wv};
            float* y3[]{e->qg_, e->kraw_, e->v_};
            rows_qkv_done = e->lin_mixed(w3, y3, 3, tot_m);
        }
        if (!rows_qkv_done) {
            e->lin(b.wq, e->xn_, e->qg_, tot_m, e->xq_);
            e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, tot_m, e->xq_);
        }
        if (b.idx_block > 0 && !rows_idx_done) {
            if (any_sparse) {
                e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, tot_m, nullptr);
            } else {
                e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, tot_m, nullptr);
            }
        }

        const auto* at = e->at_;
        const bool fuse_idx_q = (b.idx_block > 0 && any_sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
        herd::qsa_fp16::q4_prep_fp16_rows_host_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            fkc, fvc,
            b.idx_block > 0 ? e->idx_kraw_ : nullptr,
            b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
            idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, tot_m, at, e->st_,
            e->n_head_, e->n_kv_,
            fuse_idx_q ? e->idx_qraw_ : nullptr,
            fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
            fuse_idx_q ? e->idx_q_ : nullptr,
            fuse_idx_q ? e->idx_heads_ : 0);

        if (b.idx_block > 0 && any_sparse && !fuse_idx_q && e->idx_heads_ > 0) {
            const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
            head_norm_rope_rows(e->idx_qraw_ + size_t(hit_n) * iq, e->idx_dim_, fp(b.idx_q_norm),
                                e->idx_q_ + size_t(hit_n) * iq, e->idx_dim_,
                                e->idx_heads_, e->n_rot_, e->theta_scale_, sub_m, e->rms_eps_,
                                e->st_, e->sections_, at + 2 * hit_n + 1);
        }
        *out_any_sparse = any_sparse;
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_drw2b_attend_sub(
    void* engine_ptr, int il, int sub_m, bool any_sparse) {
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    if (!e || il < 0 || il >= int(e->blocks_.size()) || !e->rows_of_ || sub_m < 1 ||
        sub_m > herd::qsa_fp16::Fp16RowCaches::kMax || e->n_rows_of_ != sub_m) {
        fail("herd_q4_drw2b_attend_sub: invalid engine, layer, or sub_m");
    }
    if (!q4_fp16_kv_active(e)) {
        extern __attribute__((weak)) void herd_q4_drw2b_saw4_ring_attend_sub_impl(
            void*, int, int, bool);
        if (herd_q4_drw2b_saw4_ring_attend_sub_impl) {
            herd_q4_drw2b_saw4_ring_attend_sub_impl(engine_ptr, il, sub_m, any_sparse);
            return;
        }
        fail("herd_q4_drw2b_attend_sub: FP16 KV inactive");
    }
    auto& b = e->blocks_[size_t(il)];
    const auto* at = e->at_;
    const int dim = e->head_dim_;
    const size_t hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };

    bool row_sparse[herd::qsa_fp16::Fp16RowCaches::kMax]{};
    herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
    int dense_rows = 0;
    size_t score_need = 0;
    for (int i = 0; i < sub_m; ++i) {
        const auto& r = e->rows_of_[i];
        const auto c = q4cache(e, b, r.seq);
        fkc.ptr[i] = reinterpret_cast<uint16_t*>(c.k);
        fvc.ptr[i] = reinterpret_cast<uint16_t*>(c.v);
        const int room = row_room(r.pos, 1);
        const bool is_sp = (any_sparse && b.idx_block > 0 && room > e->qsa_dense_limit(b.idx_block));
        row_sparse[i] = is_sp;
        if (!is_sp) {
            ++dense_rows;
            const int sp = herd::qsa_fp16::calc_fp16_splits(std::max(1, room), herd::qsa_fp16::kFp16MaxSplits);
            score_need += size_t(e->n_head_) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
        }
    }

    bool ph128_done = false;
    if (dense_rows > 0 && at && sub_m <= herd::qsa_fp16::Fp16Seqs::kMax && score_need <= e->score_floats_) {
        herd::qsa_fp16::Fp16Seqs fseqs{};
        float* score_at = e->score_;
        for (int i = 0; i < sub_m; ++i) {
            if (row_sparse[i]) continue;
            const auto& r = e->rows_of_[i];
            const int keys1 = row_room(r.pos, 1);
            auto& row = fseqs.row[fseqs.n++];
            row = {};
            row.q = e->q_ + size_t(i) * hq;
            row.out = e->att_ + size_t(i) * hq;
            row.k_fp16 = fkc.ptr[i];
            row.v_fp16 = fvc.ptr[i];
            row.at = at + 2 * i;
            row.keys = keys1;
            row.tokens = 1;
            row.row_base = i;
            const int sp = herd::qsa_fp16::calc_fp16_splits(
                std::max(1, row.max_room()), herd::qsa_fp16::kFp16MaxSplits);
            const size_t stride = size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
            row.score = score_at;
            row.score_stride = int(stride);
            score_at += size_t(e->n_head_) * stride;
        }
        if (fseqs.n) {
            const bool use_ph128 = (!any_sparse && dense_rows == sub_m && q4_can_perhead128_wo(e, b, sub_m));
            herd::qsa_fp16::attend_fp16_seqs_musa(
                fseqs, e->n_head_, e->n_kv_, scale, e->st_,
                use_ph128 ? e->qg_ : nullptr,
                use_ph128 ? e->q8_ : nullptr,
                use_ph128 ? sub_m : 0,
                use_ph128 ? &ph128_done : nullptr);
            if (ph128_done) {
                herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), sub_m, e->st_);
            }
        }
        if (any_sparse) {
            for (int i = 0; i < sub_m; ++i) {
                if (!row_sparse[i]) continue;
                const auto& r = e->rows_of_[i];
                auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                const auto c = q4cache(e, b, r.seq);
                const int room = row_room(r.pos, 1);
                q4apply(e, b, c, r.seq, il, i, r.pos, 1, at + 2 * i, room, pool,
                        pool && room > e->qsa_dense_limit(b.idx_block), true, false);
            }
        }
    } else {
        for (int i = 0; i < sub_m; ++i) {
            const auto& r = e->rows_of_[i];
            auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
            const auto c = q4cache(e, b, r.seq);
            const int room = row_room(r.pos, 1);
            q4apply(e, b, c, r.seq, il, i, r.pos, 1, at ? (at + 2 * i) : nullptr, room, pool,
                    row_sparse[i] && pool != nullptr, true, false);
        }
    }
    if (ph128_done) e->lin(b.wo, e->att_, e->ao_, sub_m);
    else q4project_out(e, b, sub_m);
}

// Retired sibling-tree C ABI exports (preserved as no-op/false stubs for ABI linkage).
extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_enabled() noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_supported(
    const void*, int) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_arm(
    void*, int, int64_t) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) void herd_q4_fp16_sibling_tree_disarm(
    void*) noexcept {
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_prep(
    void*, int, int64_t, int) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_store(
    const float*, const float*,
    uint16_t*, uint16_t*,
    int, int64_t, int,
    const long long*, const long long*, void*) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_attend_dense(
    const float*, const uint16_t*, const uint16_t*,
    float*, int, int,
    int64_t, int, float, void*,
    float*, int, const long long*, int,
    const float*, void*, bool* out_ph128_done) noexcept {
    if (out_ph128_done) *out_ph128_done = false;
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_compact_kv(
    void*, int64_t, int) noexcept {
    return false;
}
#endif
