#if defined(__MUSA_BUILD__)
    constexpr bool qsa_5in1_on = true;
    if (q4_fp16_kv_active(e)) {
        const size_t score_floats = e->score_floats_;
        size_t score_need = 0;
        int dense_rows = 0;
        if (at && n <= herd::qsa_fp16::Fp16RowCaches::kMax) {
            for (int i = 0, m; i < n; i += m) {
                const auto& r = e->rows_of_[i];
                m = causal_rows(e->rows_of_, i, n);
                if (row_sparse[i]) continue;
                dense_rows += m;
                const int sized = row_room(r.pos, m);
                const int sp = herd::qsa_fp16::calc_fp16_splits(std::max(1, sized), herd::qsa_fp16::kFp16MaxSplits);
                score_need += size_t(m) * size_t(e->n_head_) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
            }
        }
        const bool use_fp16_prep_rows = qsa_5in1_on && pair_only && at &&
            n >= 1 && n <= herd::qsa_fp16::Fp16RowCaches::kMax &&
            dim == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
            (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
        herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
        for (int r = 0; r < n && r < herd::qsa_fp16::Fp16RowCaches::kMax; ++r) {
            const auto c = q4cache(e, b, e->rows_of_[r].seq);
            fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
            fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
        }
        if (use_fp16_prep_rows) {
            herd::qsa_fp16::Fp16IdxRowPtrs idx_rows{};
            if (b.idx_block > 0) {
                for (int r = 0; r < n; ++r) {
                    const int seq = e->rows_of_[r].seq;
                    idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                    idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                }
            }
            const bool fuse_idx_q = (b.idx_block > 0 && any_sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
            herd::qsa_fp16::q4_prep_fp16_rows_host_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                fkc, fvc,
                b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0);
            if (!fuse_idx_q) emit_idx_q_rows();
        } else {
            emit_idx_q_rows();
            if (b.idx_block > 0) {
                if (pair_only) {
                    Q4IdxSeqs seqs{};
                    for (int i = 0; i < n; ++i) {
                        const int seq = e->rows_of_[i].seq;
                        seqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                        seqs.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                    }
                    q4_idx_store_pool_seqs(e->idx_kraw_, fp(b.idx_k_norm), seqs, at, e->idx_dim_, b.idx_block,
                                           e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, e->st_);
                } else {
                    for (int i = 0; i < n;) {
                        const auto& r = e->rows_of_[i];
                        int m_slot = 1;
                        while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                        if (auto* pool = static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)))
                            q4_idx_store_pool(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                                static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                                e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                                r.pos, 0, m_slot, e->rms_eps_, e->st_, at + 2 * i);
                        i += m_slot;
                    }
                }
            }
            head_norm_rope_rows(e->qg_, 2 * dim, fp(b.q_norm), e->q_, dim, e->n_head_,
                                e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            head_norm_rope_rows(e->kraw_, dim, fp(b.k_norm), e->k_, dim, e->n_kv_,
                                e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            if (at && n <= herd::qsa_fp16::Fp16RowCaches::kMax) {
                herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, fkc, fvc, int(kv), n, at, e->st_);
            } else {
                for (int i = 0; i < n;) {
                    const auto& r = e->rows_of_[i];
                    int m_slot = 1;
                    while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                    const auto c = q4cache(e, b, r.seq);
                    herd::qsa_fp16::store_fp16_musa(
                        e->k_ + size_t(i) * width, e->v_ + size_t(i) * width,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        width, r.pos, m_slot, at ? (at + 2 * i) : nullptr, e->st_);
                    i += m_slot;
                }
            }
        }
        qprof.mark(2);
        bool ph128_done = false;
        if (dense_rows > 0 && at && n <= herd::qsa_fp16::Fp16Seqs::kMax && score_need <= score_floats) {
            herd::qsa_fp16::Fp16Seqs fseqs{};
            float* score_at = e->score_;
            for (int i = 0, m; i < n; i += m) {
                const auto& r = e->rows_of_[i];
                m = causal_rows(e->rows_of_, i, n);
                if (row_sparse[i]) continue;
                const int64_t keep = e->pos_;
                e->pos_ = r.pos;
                const int keys1 = e->room(1);
                const int last_room = (m > 1) ? e->room(m) : keys1;
                e->pos_ = keep;
                auto& row = fseqs.row[fseqs.n++];
                row = {};
                row.q = e->q_ + size_t(i) * hq;
                row.out = e->att_ + size_t(i) * hq;
                row.k_fp16 = fkc.ptr[i];
                row.v_fp16 = fvc.ptr[i];
                row.at = at + 2 * i;
                row.keys = keys1;
                if (m > 1 && last_room != keys1) {
                    row.second_room = last_room;
                    row.room_change = int(keys1 - r.pos);
                }
                row.tokens = m;
                row.row_base = i;
                const int sp = herd::qsa_fp16::calc_fp16_splits(
                    std::max(1, row.max_room()), herd::qsa_fp16::kFp16MaxSplits);
                const size_t stride = size_t(m) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
                row.score = score_at;
                row.score_stride = int(stride);
                score_at += size_t(e->n_head_) * stride;
            }
            if (fseqs.n) {
                const bool use_ph128 = (!any_sparse && dense_rows == n && q4_can_perhead128_wo(e, b, n));
                herd::qsa_fp16::attend_fp16_seqs_musa(
                    fseqs, e->n_head_, e->n_kv_, scale, e->st_,
                    use_ph128 ? e->qg_ : nullptr,
                    use_ph128 ? e->q8_ : nullptr,
                    use_ph128 ? n : 0,
                    use_ph128 ? &ph128_done : nullptr);
                if (ph128_done) {
                    herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                }
            }
            if (any_sparse) {
                for (int i = 0; i < n;) {
                    const auto& r = e->rows_of_[i];
                    int m_slot = 1;
                    while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                    if (row_sparse[i]) {
                        auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                        const auto c = q4cache(e, b, r.seq);
                        for (int j = 0; j < m_slot; j += 3) {
                            const int row_i = i + j;
                            const int m = std::min(3, m_slot - j);
                            const auto* ai = at + 2 * row_i;
                            const int room = row_room(r.pos + j, m);
                            q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                                    pool && room > e->qsa_dense_limit(b.idx_block), true, false);
                        }
                    }
                    i += m_slot;
                }
            }
        } else {
            for (int i = 0; i < n;) {
                const auto& r = e->rows_of_[i];
                int m_slot = 1;
                while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                const auto c = q4cache(e, b, r.seq);
                for (int j = 0; j < m_slot; j += 3) {
                    const int row_i = i + j;
                    const int m = std::min(3, m_slot - j);
                    const auto* ai = at ? (at + 2 * row_i) : nullptr;
                    const int room = row_room(r.pos + j, m);
                    q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                            pool && room > e->qsa_dense_limit(b.idx_block), true, false);
                }
                i += m_slot;
            }
        }
        qprof.mark(3);
        if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
        else q4project_out(e, b, n);
        qprof.mark(4);
        qprof.finish(il, n, any_sparse, ph128_done);
        if (n > 1) q4trace("fp16-rows-decode", il, n, b.idx_block > 0, true);
        return;
    }
    emit_idx_q_rows();
    auto batched_sparse_saw4_ready = [&]() -> bool {
        if (!all_sparse || blk40_ring != 0 || !saw() || !pair_only || !at || n < 1 || n > 8 ||
            dim != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) ||
            !has_idx || b.idx_block <= 0 || b.idx_block > 31 || e->idx_dim_ != 128 ||
            !e->qsa_sel_ids_ || !e->qsa_sel_count_ || e->qsa_sel_cap_ <= 0) {
            return false;
        }
        const int sel_splits = herd::turbo3::saw_split_count(e->qsa_sel_cap_);
        const size_t att_score_need = size_t(n) * size_t(e->n_head_) * size_t(sel_splits * 258);
        if (att_score_need > e->score_floats_) return false;
        size_t qsa_score_need = 0;
        int n_slots = 0;
        for (int i = 0; i < n;) {
            if (n_slots >= herd::saw4::Q4QsaScoreSeqs::kMax) return false;
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (!e->seq_buf(r.seq, b.idx_pool)) return false;
            const int room = row_room(r.pos, m_slot);
            const int max_blocks = std::max(1, room / b.idx_block);
            qsa_score_need += size_t(m_slot) * size_t(max_blocks);
            if (qsa_score_need > e->score_floats_) return false;
            ++n_slots;
            i += m_slot;
        }
        return n_slots > 0;
    };
    const bool sparse_batched_ok = batched_sparse_saw4_ready();

    auto dispatch_batched_sparse_saw4_attend = [&]() -> bool {
        if (!sparse_batched_ok) return false;
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        const int sel_cap = e->qsa_sel_cap_;
        const int sel_splits = herd::turbo3::saw_split_count(sel_cap);
        const int sel_stride = sel_splits * 258;

        herd::saw4::Q4QsaScoreSeqs score_seqs{};
        herd::saw4::Q4QsaTopkSeqs topk_seqs{};
        herd::turbo3::Saw4SelectedSeqs att_seqs{};
        size_t qsa_score_off = 0;
        size_t att_score_off = 0;
        const bool try_ph128 = q4_can_perhead128_wo(e, b, n);

        for (int i = 0; i < n;) {
            if (score_seqs.n >= herd::saw4::Q4QsaScoreSeqs::kMax) return false;
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            auto* pool = e->seq_buf(r.seq, b.idx_pool);
            if (!pool) return false;
            const auto c = q4cache(e, b, r.seq);
            const int room = row_room(r.pos, m_slot);
            const int max_blocks = std::max(1, room / b.idx_block);
            const size_t slot_score_floats = size_t(m_slot) * size_t(max_blocks);
            if (qsa_score_off + slot_score_floats > e->score_floats_) return false;

            const int s_idx = score_seqs.n++;
            auto& sc_r = score_seqs.row[s_idx];
            sc_r.idx_q = e->idx_q_ + size_t(i) * iq;
            sc_r.idx_pool = pool;
            sc_r.score = e->score_ + qsa_score_off;
            sc_r.at = at + 2 * i;
            sc_r.pos = r.pos;
            sc_r.rows = m_slot;
            sc_r.score_stride = max_blocks;
            sc_r.max_blocks = max_blocks;

            auto& tk_r = topk_seqs.row[s_idx];
            tk_r.score = e->score_ + qsa_score_off;
            tk_r.sel_ids = e->qsa_sel_ids_ + size_t(i) * size_t(sel_cap);
            tk_r.sel_count = e->qsa_sel_count_ + i;
            tk_r.at = at + 2 * i;
            tk_r.pos = r.pos;
            tk_r.rows = m_slot;
            tk_r.score_stride = max_blocks;
            tk_r.sel_cap = sel_cap;

            auto& at_r = att_seqs.row[s_idx];
            at_r.q = e->q_ + size_t(i) * hq;
            at_r.out = e->att_ + size_t(i) * hq;
            at_r.k_codes = c.k;
            at_r.k_scales = c.ks;
            at_r.v_blocks = reinterpret_cast<const uint8_t*>(c.v);
            at_r.v_scales = c.vs;
            at_r.ids = e->qsa_sel_ids_ + size_t(i) * size_t(sel_cap);
            at_r.counts = e->qsa_sel_count_ + i;
            at_r.score = e->score_ + att_score_off;
            at_r.qg_gate = try_ph128 ? (e->qg_ + size_t(i) * size_t(e->n_head_) * 512u) : nullptr;
            at_r.capacity = sel_cap;
            at_r.tokens = m_slot;
            at_r.score_stride = sel_stride;
            at_r.row_base = i;

            qsa_score_off += slot_score_floats;
            att_score_off += size_t(m_slot) * size_t(e->n_head_) * size_t(sel_stride);
            i += m_slot;
        }
        topk_seqs.n = score_seqs.n;
        att_seqs.n = score_seqs.n;

        herd::saw4::q4_qsa_score_seqs_musa(
            score_seqs, e->idx_heads_, e->idx_dim_, b.idx_block, idx_fmt, e->st_);
        herd::saw4::q4_qsa_topk_seqs_musa(
            topk_seqs, e->qsa_top_blocks(b.idx_block), b.idx_block, e->st_);
        bool ph128_done = false;
        herd::turbo3::attend_saw4_selected_seqs_musa(
            att_seqs, e->n_head_, e->n_kv_, scale, e->st_,
            try_ph128 ? e->q8_ : nullptr, try_ph128 ? n : 0,
            try_ph128 ? &ph128_done : nullptr);
        if (ph128_done) {
            herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
            e->lin(b.wo, e->att_, e->ao_, n);
        } else {
            q4project_out(e, b, n);
        }
        if (n > 1) q4trace("rows-sparse-decode", il, n, true, true);
        return true;
    };

    if (bh::q4_batch_attn_graph && qsa_5in1_on && sparse_batched_ok &&
        bh::q4_batch_attn_graph->launch[size_t(il)].all_sparse) {
        const auto& graph = *bh::q4_batch_attn_graph;
        const auto& shape = graph.launch[size_t(il)];
        const auto* plan = graph.device + shape.plan_index;
        herd::saw4::Q4IdxRowPtrs idx_rows{};
        for (int i = 0; i < n; ++i) {
            const int seq = e->rows_of_[i].seq;
            idx_rows.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
            idx_rows.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
        }
        herd::saw4::q4_prep_5in1_rows_device_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            &plan->k, &plan->v,
            e->idx_kraw_, fp(b.idx_k_norm),
            idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        if (dispatch_batched_sparse_saw4_attend()) return;
    }

    const bool use_qsa_5in1_rows = qsa_5in1_on && !any_sparse && bh::q4_batch_attn_graph &&
        pair_only && saw() && at && n >= 1 && n <= 8 &&
        dim == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
    if (use_qsa_5in1_rows) {
        const auto& graph = *bh::q4_batch_attn_graph;
        const auto& shape = graph.launch[size_t(il)];
        const auto* plan = graph.device + shape.plan_index;
        herd::saw4::Q4IdxRowPtrs idx_rows{};
        if (has_idx) {
            for (int i = 0; i < n; ++i) {
                const int seq = e->rows_of_[i].seq;
                idx_rows.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                idx_rows.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
            }
        }
        herd::saw4::q4_prep_5in1_rows_device_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            &plan->k, &plan->v,
            has_idx ? e->idx_kraw_ : nullptr,
            has_idx ? fp(b.idx_k_norm) : nullptr,
            idx_rows, has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        if (shape.dense_splits)
            herd::turbo3::attend_saw4_device(plan->dense, graph.slots, std::min(4, n - graph.slots + 1),
                                             shape.dense_splits, e->n_kv_, scale, e->st_);
        if (shape.compact.splits[0] || shape.compact.splits[1] || shape.compact.splits[2]) {
            herd::hachi::decode_slots_device(&plan->compact, shape.compact_queries, shape.compact, scale, e->st_);
            if (herd::seam_trace_enabled())
                bh::trace("HachiWare", visit(e, Model::qwen4, e->rows_of_[0].seq, il, 0, il));
        }
        q4project_out(e, b, n);
        if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
        return;
    }
#endif
