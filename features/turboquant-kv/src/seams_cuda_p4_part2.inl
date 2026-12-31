void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
#if defined(__MUSA_BUILD__)
    if (n > 0 && q4_hot_tail_has(e)) {
        for (int i = 0; i < n; ) {
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (!(e->recording_ && !e->direct_)) {
                q4_hot_tail_prepare_batch_seq_one(e, r.seq, r.pos);
            } else {
                q4_hot_tail_set_state(e, r.seq, kHotTailColdAhead);
            }
            i += m_slot;
        }
    }
#endif
    if (providers[1] && !bh::q4_batch_attn_graph && !(e->recording_ && !e->direct_) && n > 0 &&
        il < e->n_layer_ && q4_blk40_ring_rows(e, il) == 0) {
        const int64_t min_keys = bh::q4_hachi_cfg().min_seal_keys;
        auto& state = bh::states()[e];
        std::vector<int> seal_seqs;
        std::vector<int64_t> seal_ends;
        for (int i = 0; i < n; ++i) {
            const auto& r = e->rows_of_[i];
            if (r.pos < min_keys) continue;
            if (b.idx_block > 0 && r.pos > e->qsa_dense_limit(b.idx_block)) continue;
            if (std::find(seal_seqs.begin(), seal_seqs.end(), r.seq) != seal_seqs.end()) continue;
            const auto info = visit(e, Model::qwen4, r.seq, il, 0, il);
            if (auto sit = state.slots.find(bh::slot_key(info)); sit != state.slots.end() &&
                sit->second.qwen_bank.sealed && r.pos >= sit->second.qwen_bank.seal_end)
                continue;
            seal_seqs.push_back(r.seq);
            seal_ends.push_back(r.pos);
        }
        if (!seal_seqs.empty()) seal_qwen4_slots_cuda(e, seal_seqs.data(), seal_ends.data(), int(seal_seqs.size()));
    }
    const auto* at = e->at_;
    const int dim = e->head_dim_, width = dim * e->n_kv_;
    const size_t kv = size_t(width), hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;
    // Wave M9-C1: Compute pure-CPU any_sparse / row_sparse / pair_only BEFORE lin_mixed
    // so dense batches skip 10 layers of idx_q_proj (-10.5 MB/beat, 0 ULP change).
    bool any_sparse = false;
    bool all_sparse = false;
    bool row_sparse[RowCaches::kMax]{};
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };
    const int blk40_ring = q4_blk40_ring_rows(e, il);
    const int blk40_win = q4_blk40_window_rows(e, il);
    const int64_t ring_mask = blk40_ring > 0 ? int64_t(blk40_ring - 1) : 0;
    const bool has_idx = q4_block_has_idx(e, b, il);
    const int idx_fmt = int(q4_idx_pool_fmt(e));
    bool pair_only = n <= Q4IdxSeqs::kMax;
    if (has_idx) {
        for (int i = 0; i < n;) {
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (m_slot > 2) pair_only = false;
            bool slot_sparse = false;
            for (int j = 0; j < m_slot && !slot_sparse; j += 2) {
                const int m = std::min(2, m_slot - j);
                slot_sparse = row_room(r.pos + j, m) > e->qsa_dense_limit(b.idx_block);
            }
            if (slot_sparse) {
                any_sparse = true;
                if (i + m_slot <= RowCaches::kMax) {
                    for (int r_idx = i; r_idx < i + m_slot; ++r_idx) row_sparse[r_idx] = true;
                }
            }
            i += m_slot;
        }
        if (any_sparse && n > 0 && n <= RowCaches::kMax) {
            all_sparse = true;
            for (int r_idx = 0; r_idx < n; ++r_idx) {
                if (!row_sparse[r_idx]) { all_sparse = false; break; }
            }
        }
    }
    // Wave X31-B: Lightweight uncaptured HERD_MUSA_PROFILE_QSA=1 breakdown (lin / prep / attend / wo).
    // RAII destroys every created event on any return path; graph capture creates zero events.
    struct QsaProf {
        cudaEvent_t ev[5]{};
        cudaStream_t st = nullptr;
        bool created = false;
        bool active = false;
        bool reported = false;
        ~QsaProf() {
            if (created) {
                for (int i = 0; i < 5; ++i) {
                    if (ev[i]) cudaEventDestroy(ev[i]);
                }
            }
        }
        void init(cudaStream_t stream, int rows) {
            const char* env = herd::env_str("HERD_MUSA_PROFILE_QSA");
            if (!env || !(env[0] == '1' && env[1] == '\0') || rows < 2) return;
            static int prof_qsa_cnt = 0;
            if (prof_qsa_cnt >= 25) return;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||
                cap != cudaStreamCaptureStatusNone) {
                return;
            }
            for (int i = 0; i < 5; ++i) {
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    for (int j = 0; j < i; ++j) {
                        if (ev[j]) cudaEventDestroy(ev[j]);
                    }
                    return;
                }
            }
            st = stream;
            ++prof_qsa_cnt;
            created = true;
            active = true;
        }
        void mark(int idx) {
            if (active) cudaEventRecord(ev[idx], st);
        }
        void finish(int il_v, int n_v, bool sparse_v, bool ph128_v) {
            if (!active || reported) return;
            reported = true;
            cudaEventSynchronize(ev[4]);
            float lin_ms = 0.0f, prep_ms = 0.0f, attend_ms = 0.0f, wo_ms = 0.0f, tot_ms = 0.0f;
            cudaEventElapsedTime(&lin_ms, ev[0], ev[1]);
            cudaEventElapsedTime(&prep_ms, ev[1], ev[2]);
            cudaEventElapsedTime(&attend_ms, ev[2], ev[3]);
            cudaEventElapsedTime(&wo_ms, ev[3], ev[4]);
            cudaEventElapsedTime(&tot_ms, ev[0], ev[4]);
            std::fprintf(stderr,
                         "[herd-prof-qsa] il=%d n=%d sparse=%d ph128=%d: tot=%.3fms (lin=%.3f prep=%.3f attend=%.3f wo=%.3f)\n",
                         il_v, n_v, sparse_v ? 1 : 0, ph128_v ? 1 : 0,
                         tot_ms, lin_ms, prep_ms, attend_ms, wo_ms);
        }
    };
    QsaProf qprof;
    qprof.init(static_cast<cudaStream_t>(e->st_), n);
    qprof.mark(0);
    bool rows_idx_done = false;
    bool rows_qkv_done = false;
    if (has_idx) {
        if (any_sparse) {
            const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
            float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
            if (e->lin_mixed(w5, y5, 5, n)) rows_idx_done = rows_qkv_done = true;
        } else {
            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
            if (e->lin_mixed(w4, y4, 4, n)) rows_idx_done = rows_qkv_done = true;
        }
    }
    if (!rows_qkv_done) {
        const Dev* w3[]{&b.wq, &b.wk, &b.wv};
        float* y3[]{e->qg_, e->kraw_, e->v_};
        rows_qkv_done = e->lin_mixed(w3, y3, 3, n);
    }
    if (!rows_qkv_done) {
        e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
        e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    }
    if (has_idx && !rows_idx_done) {
        if (any_sparse) {
            e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);
        } else {
            e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, nullptr);
        }
    }
    qprof.mark(1);
    auto emit_idx_q_rows = [&]() {
        if (has_idx && any_sparse) {
            head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_,
                                e->sections_, at + 1);
        }
    };
#if !defined(__MUSA_BUILD__)
    emit_idx_q_rows();
#endif
#include "seams_cuda_musa_part2.inl"
    const size_t score_floats = e->score_floats_;
    size_t score_need = 0, max_slice = 0;
    int dense_rows = 0, overflow_row = -1;
    const bh::qh::LayerState* seals[RowCaches::kMax]{};
    bool any_images = false;
    auto* state_ptr = providers[1] ? &bh::states()[e] : nullptr;
    if (at && n <= RowCaches::kMax) {
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = causal_rows(e->rows_of_, i, n);
            if (row_sparse[i]) continue;
            dense_rows += m;
            const int sized = row_room(r.pos, m);
            const int eff_sized = blk40_win > 0 ? std::min(sized, blk40_win) : sized;
            const bool has_img = !bh::images(*e, unsigned(r.seq)).empty();
            if (has_img) any_images = true;
            const bh::qh::LayerState* bank = nullptr;
            if (blk40_ring == 0 && state_ptr && !has_img) {
                const auto info = visit(e, Model::qwen4, r.seq, il, 0, il);
                if (auto sit = state_ptr->slots.find(bh::slot_key(info)); sit != state_ptr->slots.end() &&
                    sit->second.qwen_bank.sealed)
                    bank = &sit->second.qwen_bank;
            }
            if (bank) {
                seals[i] = bank;
            } else {
                const size_t cells = q4_row_floats(e, m, eff_sized);
                score_need += cells;
                if (cells > max_slice) { max_slice = cells; overflow_row = i; }
            }
        }
    }
    const size_t row_stride = max_slice / size_t(e->n_head_);
    const size_t tail_heads = (saw() && state_ptr && row_stride && score_need > score_floats)
        ? (score_need - score_floats + row_stride - 1) / row_stride : 0;
    const bool overflow = saw() && state_ptr && state_ptr->q4_overflow_score &&
                          tail_heads <= size_t(e->n_head_) && tail_heads * row_stride <= state_ptr->q4_overflow_floats;

#if defined(__MUSA_BUILD__)
    herd::saw4::RowCaches host_skc{}, host_svc{};
    // Wave M9-C2: Non-graph q4rows (B=2/4/8 packed MTP / BGEN) 0-LMEM 5-in-1 prep fusion.
    // Strictly gated to guaranteed dense batched SAW4 path (dense_rows == n && !any_images &&
    // (score_need <= score_floats || overflow)) so we NEVER fall into per-row fallback.
    const bool dense_5in1_ready = (!any_sparse && dense_rows == n && (score_need <= score_floats || overflow));
    const bool sparse_5in1_ready = sparse_batched_ok;
    const bool use_qsa_5in1_rows_host = !bh::q4_batch_attn_graph && qsa_5in1_on &&
        (dense_5in1_ready || sparse_5in1_ready) && pair_only && saw() && at && n >= 2 && n <= 8 &&
        dim == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31)) &&
        !any_images;
    if (use_qsa_5in1_rows_host) {
        herd::saw4::Q4IdxRowPtrs idx_rows{};
        for (int r = 0; r < n; ++r) {
            const int seq = e->rows_of_[r].seq;
            const auto c = q4cache(e, b, seq);
            host_skc.codes[r] = c.k;
            host_skc.scales[r] = c.ks;
            host_svc.codes[r] = c.v;
            host_svc.scales[r] = c.vs;
            if (has_idx) {
                idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
            }
        }
        herd::saw4::q4_prep_5in1_rows_host_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            host_skc, host_svc,
            has_idx ? e->idx_kraw_ : nullptr,
            has_idx ? fp(b.idx_k_norm) : nullptr,
            idx_rows, has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        if (sparse_5in1_ready && dispatch_batched_sparse_saw4_attend()) return;
    }
#else
    constexpr bool use_qsa_5in1_rows_host = false;
#endif
    if (!use_qsa_5in1_rows_host && has_idx) {
        if (pair_only) {
            if (idx_fmt != 0) {
                herd::saw4::Q4IdxSeqsPtrs qseqs{};
                for (int i = 0; i < n; ++i) {
                    const int seq = e->rows_of_[i].seq;
                    qseqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                    qseqs.pool[i] = e->seq_buf(seq, b.idx_pool);
                }
                herd::saw4::q4_idx_store_pool_seqs_quant(e->idx_kraw_, fp(b.idx_k_norm), qseqs, at, e->idx_dim_, b.idx_block,
                                                         e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, idx_fmt, e->st_);
            } else {
                Q4IdxSeqs seqs{};
                for (int i = 0; i < n; ++i) {
                    const int seq = e->rows_of_[i].seq;
                    seqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                    seqs.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                }
                q4_idx_store_pool_seqs(e->idx_kraw_, fp(b.idx_k_norm), seqs, at, e->idx_dim_, b.idx_block,
                                       e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, e->st_);
            }
        } else {
            for (int i = 0; i < n;) {
                const auto& r = e->rows_of_[i];
                int m_slot = 1;
                while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                if (auto* pool = static_cast<float*>(e->seq_buf(r.seq, b.idx_pool))) {
                    if (idx_fmt != 0) {
                        herd::saw4::q4_idx_store_pool_quant(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                            static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                            e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                            r.pos, 0, m_slot, e->rms_eps_, idx_fmt, e->st_, at + 2 * i);
                    } else {
                        q4_idx_store_pool(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                            static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                            e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                            r.pos, 0, m_slot, e->rms_eps_, e->st_, at + 2 * i);
                    }
                }
                i += m_slot;
            }
        }
    }
    if (!use_qsa_5in1_rows_host) {
        const auto norm = [&](const float* in, int stride, const Dev& nw, float* out, int d, int h) {
            head_norm_rope_rows(in, stride, fp(nw), out, d, h, e->n_rot_, e->theta_scale_, n, e->rms_eps_,
                                e->st_, e->sections_, at + 1);
        };
        norm(e->qg_, 2 * dim, b.q_norm, e->q_, dim, e->n_head_);
        norm(e->kraw_, dim, b.k_norm, e->k_, dim, e->n_kv_);
    }

    if (bh::q4_batch_attn_graph && (!any_sparse || bh::q4_batch_attn_graph->launch[size_t(il)].all_sparse)) {
        const auto& graph = *bh::q4_batch_attn_graph;
        const auto& shape = graph.launch[size_t(il)];
        const auto* plan = graph.device + shape.plan_index;
#if defined(__MUSA_BUILD__)
        herd::saw4::store_kv_rows_device(e->k_, e->v_, &plan->k, &plan->v, int(kv), n, at, e->st_, ring_mask);
#else
        herd::saw4::store_rows_device(e->k_, &plan->k, int(kv), n, at, e->st_, ring_mask);
        herd::saw4::store_rows_device(e->v_, &plan->v, int(kv), n, at, e->st_, ring_mask);
#endif
        herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
#if defined(__MUSA_BUILD__)
        if (shape.all_sparse && dispatch_batched_sparse_saw4_attend()) return;
#endif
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

    if (dense_rows > 0 && !any_images && at && n <= RowCaches::kMax && (score_need <= score_floats || overflow)) {
        RowCaches keys{};
        herd::turbo3::Turbo3RowCaches vals{};
        herd::turbo4::Turbo4RowCaches keys4{};
        herd::saw4::RowCaches skc{}, svc{};
#if defined(__MUSA_BUILD__)
        if (use_qsa_5in1_rows_host) {
            skc = host_skc;
            svc = host_svc;
        } else
#endif
        {
            for (int r = 0; r < n; ++r) {
                const int seq = e->rows_of_[r].seq;
                const auto c = q4cache(e, b, seq);
                keys4.blocks[r] = c.k;
                if (saw()) {
                    skc.codes[r] = c.k;
                    skc.scales[r] = c.ks;
                    svc.codes[r] = c.v;
                    svc.scales[r] = c.vs;
                } else {
                    if (!turbo4()) {
                        keys.codes[r] = c.k;
                        keys.scales[r] = c.ks;
                    }
                    vals.blocks[r] = c.v;
                }
            }
        }
        if (!use_qsa_5in1_rows_host) {
            if (turbo4()) {
                herd::turbo4::store_key_rows(e->k_, keys4, int(kv), n, at, e->st_);
                herd::turbo4::rotate_query(e->q_, int(hq), n, e->st_);
                herd::turbo3::store_rows(e->v_, vals, int(kv), n, at, e->st_);
            } else if (saw()) {
#if defined(__MUSA_BUILD__)
                herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, int(kv), n, at, e->st_, ring_mask);
#else
                herd::saw4::store_key_rows(e->k_, skc, int(kv), n, at, e->st_, ring_mask);
                herd::saw4::store_value_rows(e->v_, svc, int(kv), n, at, e->st_, ring_mask);
#endif
                herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
            } else {
                store_q8_rows(e->k_, keys, int(kv), at, n, e->st_);
                herd::turbo3::store_rows(e->v_, vals, int(kv), n, at, e->st_);
            }
        }
        herd::turbo3::Turbo3Seqs seqs{};
        bh::qh::DecodeSlot compact[RowCaches::kMax]{};
        int compact_count = 0;
        float* score_at = e->score_;
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = causal_rows(e->rows_of_, i, n);
            if (row_sparse[i]) continue;
            const int64_t keep = e->pos_;
            e->pos_ = r.pos;
            const int sized = e->room(m);
            e->pos_ = keep;
            auto& row = seals[i] ? compact[compact_count].rows : seqs.row[seqs.n++];
            row = {};
            row.q = e->q_ + size_t(i) * hq;
            row.out = e->att_ + size_t(i) * hq;
            if (turbo4()) {
                row.k_codes = static_cast<const int8_t*>(keys4.blocks[i]);
                row.k_scales = nullptr;
                row.k_turbo4 = true;
                row.codec = KvCodec::kTurbo4K3V;
            } else if (saw()) {
                row.k_codes = static_cast<const int8_t*>(skc.codes[i]);
                row.k_scales = skc.scales[i];
                row.v_scales = svc.scales[i];
                row.codec = KvCodec::kSaw4K4V;
            } else {
                row.k_codes = keys.codes[i];
                row.k_scales = keys.scales[i];
            }
            row.v_blocks = static_cast<const uint8_t*>(saw() ? svc.codes[i] : vals.blocks[i]);
            const int eff_sized = blk40_win > 0 ? std::min(sized, blk40_win) : sized;
            row.at = at + 2 * i;
            row.keys = eff_sized;
            row.window = blk40_win;
            row.ring = blk40_ring;
            if (saw() && m > 1 && blk40_ring == 0) {
                e->pos_ = r.pos;
                saw_rooms(*e, row, m);
                e->pos_ = keep;
            }
            row.tokens = m;
            if (seals[i]) {
                compact[compact_count++].seal = seals[i];
            } else {
                const size_t floats = q4_row_floats(e, m, eff_sized);
                row.score_stride = int(floats / size_t(e->n_head_));
                row.score = score_at;
                if (overflow && i == overflow_row) {
                    row.score_tail = state_ptr->q4_overflow_score;
                    row.tail_heads = int(tail_heads);
                }
                score_at += floats - size_t(row.tail_heads) * size_t(row.score_stride);
            }
        }
        if (seqs.n) herd::turbo3::attend_seqs_turbo3(seqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
        if (compact_count) {
            if (!q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) ||
                !bh::qh::decode_slots(compact, compact_count, e->score_, score_floats, scale, e->st_)) {
                for (int k = 0; k < compact_count; ++k) {
                    const auto& row = compact[k].rows;
                    for (int t = 0; t < row.tokens; ++t) {
                        const int room = row.room(t);
                        if (!bh::qh::decode_layer(*compact[k].seal, row.q + size_t(t) * hq, row.k_codes, row.k_scales,
                                row.v_blocks, row.v_scales, row.out + size_t(t) * hq, dim, e->n_head_, e->n_kv_,
                                0, 1, false, scale, row.at + 2 * t, room, row.codec, e->st_))
                            fail("Hachi failed to decode published batch seal");
                    }
                }
            }
            if (herd::seam_trace_enabled())
                bh::trace("HachiWare", visit(e, Model::qwen4, e->rows_of_[0].seq, il, 0, il));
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
                        store(c, e->k_ + size_t(row_i) * width, e->v_ + size_t(row_i) * width,
                              width, r.pos + j, m, ai, e->st_);
                        q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                                pool && room > e->qsa_dense_limit(b.idx_block), true, /*q_rotated=*/true);
                    }
                }
                i += m_slot;
            }
        }
        q4project_out(e, b, n);
        if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
        return;
    }

    for (int i = 0; i < n;) {
        const auto& r = e->rows_of_[i];
        int m_slot = 1;
        while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
        auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
        for (int j = 0; j < m_slot; j += 3) {
            const int row_i = i + j;
            const int m = std::min(3, m_slot - j);
            const auto* ai = at + 2 * row_i;
            const int room = row_room(r.pos + j, m);
            const auto c = q4cache(e, b, r.seq);
            store(c, e->k_ + size_t(row_i) * width, e->v_ + size_t(row_i) * width, width, r.pos + j, m, ai, e->st_, ring_mask);
            q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, has_idx ? pool : nullptr,
                    has_idx && pool && room > e->qsa_dense_limit(b.idx_block), true);
        }
        i += m_slot;
    }
    q4project_out(e, b, n);
    if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
}

void (*original_q4attn)(Qwen4*, Qwen4::Block&, int, int64_t, int);
void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (!q4compressed(e)) return original_q4attn(e, b, il, pos, n);
    if (e->rows_of_) return q4rows(e, b, il, n);
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(n) : 0;
    const int blk40_ring = q4_blk40_ring_rows(e, il);
    [[maybe_unused]] const int64_t ring_mask = blk40_ring > 0 ? int64_t(blk40_ring - 1) : 0;
    const bool has_idx = q4_block_has_idx(e, b, il);
    const int idx_fmt = int(q4_idx_pool_fmt(e));
    const bool sparse = has_idx && (at ? room : pos + n) > e->qsa_dense_limit(b.idx_block);
#if defined(__MUSA_BUILD__)
    constexpr bool qsa_5in1_single_on = true;
    constexpr bool qsa_sparse_fused_prep_on = true;
    const bool allow_sparse_fused =
        !sparse || (qsa_sparse_fused_prep_on && b.idx_block > 0 && b.idx_q_proj.p != nullptr &&
                    b.idx_q_norm.p != nullptr);
    bool hot_tail_prepared = false;
    // Wave M6-C + Wave CDM-13C: 1-launch zero-barrier QSA mixed3/4 projection + q4_prep_5in1 fusion via zero-coupled dlsym C ABI!
    // Eliminates 10+1 q4_prep_5in1 launches, 10+1 CDM CsFences, and all qg_[Q]/kraw_/v_/idx_kraw_ DRAM round-trips.
    // Skipped under HERD_MUSA_QSA_FP16_KV=1 (herd_imma_qsa_mixed_prep_rN is SAW4-only).
    if (!q4_fp16_kv_active(e) && blk40_ring == 0)
    if (qsa_5in1_single_on && saw() && !axes && allow_sparse_fused && (n >= 1 && n <= 3) &&
        e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) && e->xn_ &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        bool hachi_may_run = false;
        if (blk40_ring == 0 && providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) {
                    hachi_may_run = true;
                } else if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        hachi_may_run = true;
                    }
                }
            }
        }
        using QsaFusedPrepFn = bool (*)(
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const float*, float*, float*,
            const float*, const float*,
            void*, uint16_t*, void*, uint16_t*,
            const float*, float*, float*,
            int, int, float,
            long long, long long, int, float,
            const long long*, uint16_t*, uint16_t*,
            void*) noexcept;
        using QsaFusedPrepFmtFn = bool (*)(
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const float*, float*, float*,
            const float*, const float*,
            void*, uint16_t*, void*, uint16_t*,
            const float*, float*, float*,
            int, int, float,
            long long, long long, int, float,
            const long long*, uint16_t*, uint16_t*,
            void*, int) noexcept;
        static const QsaFusedPrepFn fused_qsa_prep_fn = []() noexcept -> QsaFusedPrepFn {
            const QsaFusedPrepFn weak_fn = &herd_imma_qsa_mixed_prep_rN;
            if (weak_fn) return weak_fn;
            return reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));
        }();
        static const QsaFusedPrepFmtFn fused_qsa_prep_fmt_fn = []() noexcept -> QsaFusedPrepFmtFn {
            const QsaFusedPrepFmtFn weak_fn = &herd_imma_qsa_mixed_prep_rN_fmt;
            if (weak_fn) return weak_fn;
            return reinterpret_cast<QsaFusedPrepFmtFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN_fmt"));
        }();
        const bool have_fused_fn = (idx_fmt == 0) ? (fused_qsa_prep_fn != nullptr) : (fused_qsa_prep_fmt_fn != nullptr);
        if (!hachi_may_run && have_fused_fn && b.wq.p && b.wk.p && b.wv.p &&
            (b.idx_block <= 0 || b.idx_k_proj.p)) {
            const Cache c = q4cache(e, b, e->bound());
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !e->recording_) {
                q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                hot_tail_prepared = true;
            }
            const bool fused_ok = (idx_fmt == 0)
                ? fused_qsa_prep_fn(
                    b.wq.p, b.wq.scale, b.wq.n_in, b.wq.n_out,
                    b.wk.p, b.wk.scale, b.wk.n_in, b.wk.n_out,
                    b.wv.p, b.wv.scale, b.wv.n_in, b.wv.n_out,
                    b.idx_block > 0 ? b.idx_k_proj.p : nullptr,
                    b.idx_block > 0 ? b.idx_k_proj.scale : 1.0f,
                    b.idx_block > 0 ? b.idx_k_proj.n_in : 0,
                    b.idx_block > 0 ? b.idx_k_proj.n_out : 0,
                    e->xn_, e->qg_, e->q_,
                    fp(b.q_norm), fp(b.k_norm),
                    c.k, c.ks, c.v, c.vs,
                    b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                    b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                    b.idx_block > 0 ? b.idx_pool : nullptr,
                    b.idx_block, e->n_rot_, e->theta_scale_,
                    pos, first, n, e->rms_eps_, at, hot_k, hot_v, e->st_)
                : fused_qsa_prep_fmt_fn(
                    b.wq.p, b.wq.scale, b.wq.n_in, b.wq.n_out,
                    b.wk.p, b.wk.scale, b.wk.n_in, b.wk.n_out,
                    b.wv.p, b.wv.scale, b.wv.n_in, b.wv.n_out,
                    b.idx_block > 0 ? b.idx_k_proj.p : nullptr,
                    b.idx_block > 0 ? b.idx_k_proj.scale : 1.0f,
                    b.idx_block > 0 ? b.idx_k_proj.n_in : 0,
                    b.idx_block > 0 ? b.idx_k_proj.n_out : 0,
                    e->xn_, e->qg_, e->q_,
                    fp(b.q_norm), fp(b.k_norm),
                    c.k, c.ks, c.v, c.vs,
                    b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                    b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                    b.idx_block > 0 ? b.idx_pool : nullptr,
                    b.idx_block, e->n_rot_, e->theta_scale_,
                    pos, first, n, e->rms_eps_, at, hot_k, hot_v, e->st_, idx_fmt);
            if (fused_ok) {
                if (hot_k && hot_v && e->recording_) {
                    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                }
                if (sparse) {
                    e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);
                    head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                   e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_,
                                   e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
                }
                bool ph128_done = false;
                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,
                        hot_k, hot_v, &ph128_done);
                if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
                else q4project_out(e, b, n);
                return;
            }
        }
    }
#endif
    bool projected = false;
    if (has_idx) {
        if (sparse) {
            const Dev* w[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
            float* y[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
            projected = e->lin_mixed(w, y, 5, n);
        } else {
            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
            projected = e->lin_mixed(w4, y4, 4, n);
        }
        if (!projected) {
            if (sparse) e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, e->xq_);
            else e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, e->xq_);
        }
    }
    if (!projected) {
        const Dev* w[]{&b.wq, &b.wk, &b.wv};
        float* y[]{e->qg_, e->kraw_, e->v_};
        projected = e->lin_mixed(w, y, 3, n);
        if (!projected) {
            e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
            const Dev* wkv[]{&b.wk, &b.wv};
            float* ykv[]{e->kraw_, e->v_};
            if (!e->lin_mixed(wkv, ykv, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
            projected = true;
        }
    }
#if defined(__MUSA_BUILD__)
    if (qsa_5in1_single_on && saw() && !axes && allow_sparse_fused && n >= 1 && n <= 8 &&
        e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        bool hachi_may_run = false;
        if (blk40_ring == 0 && providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) {
                    hachi_may_run = true;
                } else if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        hachi_may_run = true;
                    }
                }
            }
        }
        if (!hachi_may_run) {
            const Cache c = q4cache(e, b, e->bound());
            if (q4_fp16_kv_active(e)) {
                const bool fuse_idx_q = (b.idx_block > 0 && sparse && !axes && e->idx_dim_ == 128 && e->idx_heads_ > 0);
                int64_t st_base = pos;
                if (!axes && q4_sibling_tree_armed_match(e, n, &st_base)) {
                    herd::qsa_fp16::q4_prep_fp16_sibling_tree_musa(
                        e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                        b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                        b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                        b.idx_block > 0 ? b.idx_pool : nullptr,
                        b.idx_block, e->n_rot_, e->theta_scale_, st_base >= 0 ? st_base : pos, first,
                        n, e->rms_eps_, at, e->st_, e->n_head_, e->n_kv_,
                        fuse_idx_q ? e->idx_qraw_ : nullptr,
                        fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                        fuse_idx_q ? e->idx_q_ : nullptr,
                        fuse_idx_q ? e->idx_heads_ : 0);
                } else if (n == 1) {
                    herd::qsa_fp16::q4_prep_fp16_musa(
                        e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                        b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                        b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                        b.idx_block > 0 ? b.idx_pool : nullptr,
                        b.idx_block, e->n_rot_, e->theta_scale_, pos, first, e->rms_eps_, at, e->st_,
                        e->n_head_, e->n_kv_,
                        fuse_idx_q ? e->idx_qraw_ : nullptr,
                        fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                        fuse_idx_q ? e->idx_q_ : nullptr,
                        fuse_idx_q ? e->idx_heads_ : 0);
                } else {
                    herd::qsa_fp16::q4_prep_fp16_window_musa(
                        e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                        b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                        b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                        b.idx_block > 0 ? b.idx_pool : nullptr,
                        b.idx_block, e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, e->st_,
                        e->n_head_, e->n_kv_,
                        fuse_idx_q ? e->idx_qraw_ : nullptr,
                        fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                        fuse_idx_q ? e->idx_q_ : nullptr,
                        fuse_idx_q ? e->idx_heads_ : 0, false);
                }
                if (sparse && !fuse_idx_q) {
                    if (at && q4_sibling_tree_armed_match(e, n, &st_base)) {
                        head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                            e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_,
                                            e->st_, e->sections_, at + 1);
                    } else {
                        head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                       e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_,
                                       e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
                    }
                }
                bool ph128_done = false;
                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, false,
                        nullptr, nullptr, &ph128_done);
                if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
                else q4project_out(e, b, n);
                return;
            }
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !hot_tail_prepared) {
                if (!e->recording_) {
                    q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                } else {
                    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                }
            }
            if (n == 1) {
                herd::saw4::q4_prep_5in1_musa(
                    e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                    c.k, c.ks, c.v, c.vs,
                    has_idx ? e->idx_kraw_ : nullptr,
                    has_idx ? fp(b.idx_k_norm) : nullptr,
                    has_idx ? b.idx_raw_ring : nullptr,
                    has_idx ? b.idx_pool : nullptr,
                    has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, pos, first, e->rms_eps_, at, e->st_,
                    blk40_ring > 0 ? nullptr : hot_k, blk40_ring > 0 ? nullptr : hot_v, e->n_head_, e->n_kv_,
                    idx_fmt, ring_mask);
            } else {
                herd::saw4::q4_prep_5in1_window_musa(
                    e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                    c.k, c.ks, c.v, c.vs,
                    has_idx ? e->idx_kraw_ : nullptr,
                    has_idx ? fp(b.idx_k_norm) : nullptr,
                    has_idx ? b.idx_raw_ring : nullptr,
                    has_idx ? b.idx_pool : nullptr,
                    has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, e->st_,
                    blk40_ring > 0 ? nullptr : hot_k, blk40_ring > 0 ? nullptr : hot_v, e->n_head_, e->n_kv_,
                    idx_fmt, ring_mask);
            }
            if (sparse) {
                head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                               e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_,
                               e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
            }
            bool ph128_done = false;
            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,
                    hot_k, hot_v, &ph128_done);
            if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
            else q4project_out(e, b, n);
            return;
        }
    }
#endif
#if defined(__MUSA_BUILD__)
    int64_t st_fb_base = pos;
    const bool sibling_tree_fb = !axes && at && q4_fp16_kv_active(e) && q4_sibling_tree_armed_match(e, n, &st_fb_base);
#endif
    if (has_idx) {
        if (idx_fmt != 0) {
            const int64_t idx_pos = pos;
            herd::saw4::q4_idx_store_pool_quant(
                e->idx_kraw_, fp(b.idx_k_norm), b.idx_raw_ring, b.idx_pool,
                e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                idx_pos, first, n, e->rms_eps_, idx_fmt, e->st_, at, axes ? e->blk_axes_ : nullptr);
        } else {
#if defined(__MUSA_BUILD__)
            if (sibling_tree_fb)
                e->idx_store_pool(b, st_fb_base >= 0 ? st_fb_base : pos, 1);
            else
#endif
                e->idx_store_pool(b, pos, n);
        }
        if (sparse) {
#if defined(__MUSA_BUILD__)
            if (sibling_tree_fb)
                head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_, e->idx_heads_,
                                    e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            else
#endif
            head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_, e->idx_heads_,
                           e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes,
                           e->sections_, at ? at + 1 : nullptr);
        }
    }
#if defined(__MUSA_BUILD__)
    if (sibling_tree_fb)
        head_norm_rope_rows(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                            e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
    else
#endif
    head_norm_rope(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    q4store(e, b, pos, n, projected);
    bool ph128_done = false;
    q4apply(e, b, q4cache(e, b, e->bound()), e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false,
            false, nullptr, nullptr, &ph128_done);
    if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
    else q4project_out(e, b, n);
}

int (*original_q4_head_key)(const Qwen4*, int, int) = nullptr;
int q4_head_key(const Qwen4* ce, int il, int n) {
    const int orig = original_q4_head_key(ce, il, n);
    auto* e = const_cast<Qwen4*>(ce);
    const auto& b = e->blocks_[size_t(il)];
    if (!providers[1] || !q4compressed(e) || b.gdn) return orig;
    auto& table = bh::states();
    if (e->opt_.batch != 0 && e->in_step_) {
        auto it = table.find(e);
        return orig + 32 * int(it != table.end() ? it->second.graph_epoch : 0);
    }
    if (e->recording_ && !e->direct_) fail("Qwen4 head_key called during graph capture");
    const int64_t pos = e->pos();
    bool sealed = false;
    if (auto it = table.find(e); it != table.end()) {
        const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
        if (auto sit = it->second.slots.find(bh::slot_key(info)); sit != it->second.slots.end()) {
            auto& bank = sit->second.qwen_bank;
            if (bank.sealed && pos < bank.seal_end) {
                bank.reset();
                ++it->second.graph_epoch;
                if (e->opt_.graphs) {
                    e->drop_recordings();
                    e->trim_step_graphs(0, true);
                }
            }
            sealed = bank.sealed;
        }
    }
    const bool has_images = !bh::images(*e, e->bound()).empty();
    const bool blk40_ring_on = q4_blk40_ring_rows(e, il) > 0;
    const bool sparse = !blk40_ring_on && b.idx_block > 0 && pos + n > e->qsa_dense_limit(b.idx_block);
    const bool pending = !blk40_ring_on && !sealed && !sparse && !has_images &&
        n < kStageRows && e->kv_ring() == 0 && (e->n_kv_ == 1 || e->n_kv_ == 2) && pos + n >= bh::q4_hachi_cfg().min_seal_keys;
    if (orig < 0 || orig > (INT_MAX - 2) / 3) fail("Qwen4 head_key graph key overflow");
    if (pending && e->opt_.graphs) e->rec_off_ = std::max(e->rec_off_, 1);
    return orig * 3 + (sealed ? 1 : pending ? 2 : 0);
}

// Each card's archive is tagged and plane-major, as are the other CUDA
// owners. Preserve native QSA's one index record at each completed-block row;
// the incomplete raw tail is still saved/restored by Qwen4::save_layer/load_extra.
constexpr uint32_t q4_archive_version = 0x51340100u;
uint32_t q4_archive_tag(const Qwen4* e) noexcept {
    const uint32_t base = q4_fp16_kv_active(e) ? (q4_archive_version | 0x80u) : (q4_archive_version | uint32_t(layout));
    return base | (uint32_t(q4_idx_pool_fmt(e)) << 16);
}
size_t (*original_q4row_bytes)(const Qwen4*);
void (*original_q4save)(Qwen4*, int64_t, int64_t, uint8_t*);
void (*original_q4load)(Qwen4*, const uint8_t*, int64_t, int64_t, int64_t, int64_t);
template<class Fn> void engine_visits(Engine* e, int seq, Fn&& fn);

template<class Fn> void q4planes(const Qwen4* e, Fn&& fn) {
    const auto p = q4_planes(e);
    const size_t idx_pool_bytes = q4_idx_pool_block_bytes(e);
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        const auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        const int ring = q4_blk40_ring_rows(e, il);
        fn(b.k_codes, p.key_codes, 1, ring);
        if (p.key_scales) fn(b.k_scales, p.key_scales, 1, ring);
        fn(b.v_codes, p.value_codes, 1, ring);
        if (p.value_scales) fn(b.v_scales, p.value_scales, 1, ring);
        if (b.idx_block > 0 && b.idx_pool != nullptr && ring == 0)
            fn(b.idx_pool, idx_pool_bytes, b.idx_block, 0);
    }
}
size_t q4row_bytes(const Qwen4* e) {
    if (!q4compressed(e)) return original_q4row_bytes(e);
    size_t size = sizeof(uint32_t);
    q4planes(e, [&](const void*, size_t bytes, int, int) { size += bytes; });
    return size;
}
void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
    if (!q4compressed(e)) return original_q4save(e, first, n, dst);
    herd::turbo_kv::Rows range;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context, first, n, first, n, sizeof(uint32_t), range))
        fail("Qwen4 save rows outside context");
    if (!n) return;
    const int src_seq = herd::turbo_kv::b1_vmm::save_source_seq(e, first, n);
    const auto state=bh::states().find(e);
    const uint32_t tag = q4_archive_tag(e);
    for (int64_t i = 0; i < n; ++i) std::memcpy(dst + i * sizeof(tag), &tag, sizeof(tag));
    dst += range.copy_bytes;
#if defined(__MUSA_BUILD__)
    if (src_seq == e->bound_ && q4_hot_tail_has(e) && q4_hot_tail_get_state(e, e->bound()) != kHotTailColdAhead) {
        const int64_t end = first + n;
        const int64_t tail_start = std::max(first, end & ~int64_t(herd::saw4::kHotTailBlock - 1));
        if (tail_start < end) {
            for (int il = 0; il < int(e->blocks_.size()); ++il) {
                const auto& b = e->blocks_[size_t(il)];
                if (!e->runs(il) || b.gdn) continue;
                uint16_t *hk = nullptr, *hv = nullptr;
                if (!q4_hot_tail_ptrs(e, il, e->bound(), hk, hv)) continue;
                const Cache c = q4cache(e, b, e->bound());
                if (c.k && c.ks && c.v && c.vs) {
                    herd::saw4::saw4_flush_hot_range_musa(
                        hk, hv, c.k, c.ks, c.v, c.vs, e->n_kv_,
                        tail_start, int(end - tail_start), e->st_);
                }
            }
        }
    }
#endif
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed save rows");
    q4planes(e, [&](const void* ptr, size_t width, int per, int ring) {
        const void* live_ptr = (src_seq == e->bound_) ? ptr : e->seq_buf(src_seq, const_cast<void*>(ptr));
        const auto* src = static_cast<const uint8_t*>(live_ptr);
        if (per == 1 && ring > 0) {
            const int64_t keep = std::min<int64_t>(n, int64_t(ring));
            const int64_t drop = n - keep;
            if (drop > 0) std::memset(dst, 0, size_t(drop) * width);
            const int64_t tail_first = first + drop;
            const int64_t phys0 = tail_first % int64_t(ring);
            const int64_t part1 = std::min<int64_t>(keep, int64_t(ring) - phys0);
            if (part1 > 0)
                ck(cudaMemcpy(dst + size_t(drop) * width, src + size_t(phys0) * width, size_t(part1) * width, cudaMemcpyDeviceToHost), "Qwen4 save ring KV part1");
            const int64_t part2 = keep - part1;
            if (part2 > 0)
                ck(cudaMemcpy(dst + size_t(drop + part1) * width, src, size_t(part2) * width, cudaMemcpyDeviceToHost), "Qwen4 save ring KV part2");
        } else if (per == 1) {
            const bh::ColdPlane* cold=nullptr;
            if (state!=bh::states().end())
                if (auto i=state->second.planes.find(live_ptr);i!=state->second.planes.end()) cold=&i->second;
            if (cold) cold->download(first,n,dst);
            else ck(cudaMemcpy(dst,src+first*width,n*width,cudaMemcpyDeviceToHost),"Qwen4 save KV plane");
        } else {
            const int64_t lo = first / per, hi = (first + n) / per;
            std::memset(dst, 0, n * width);
            if (hi > lo)
                ck(cudaMemcpy2D(dst + (lo * per + per - 1 - first) * width, per * width,
                    src + lo * width, width, width, hi - lo, cudaMemcpyDeviceToHost), "Qwen4 save QSA pool");
        }
        dst += n * width;
    });
}
void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (!q4compressed(e)) return original_q4load(e, src, from, count, first, n);
    herd::turbo_kv::Rows range;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context, from, count, first, n, sizeof(uint32_t), range))
        fail("Qwen4 load rows outside saved context");
    if (!n) return;
    const uint32_t expect_tag = q4_archive_tag(e);
    for (int64_t i = 0; i < n; ++i) {
        uint32_t tag;
        std::memcpy(&tag, src + range.archive_offset + i * sizeof(tag), sizeof(tag));
        if (tag != expect_tag) fail("Qwen4 archive layout/version mismatch");
    }
    if (auto i = bh::states().find(e); i != bh::states().end()) i->second.restore(e->st_);
    if (extensions_active()) engine_visits(e, e->bound(), [&](const VisitV2& info) {
        ArchiveIdentity id{};
        id.schema = expect_tag;
        id.prefix_tokens = from + count;
        const ArchiveV2 a{info, id, {uint64_t(first), uint64_t(n)}, const_cast<uint8_t*>(src),
                          size_t(count) * q4row_bytes(e)};
        dispatch<&ExtensionV2::on_load>(a);
    });
    src += range.archive_plane_bytes;
    e->cover(first + n);
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed load rows");
    q4planes(e, [&](void* ptr, size_t width, int per, int ring) {
        auto* dst = static_cast<uint8_t*>(ptr);
        if (per == 1 && ring > 0) {
            const int64_t keep = std::min<int64_t>(n, int64_t(ring));
            const int64_t drop = n - keep;
            const int64_t tail_first = first + drop;
            const int64_t phys0 = tail_first % int64_t(ring);
            const int64_t part1 = std::min<int64_t>(keep, int64_t(ring) - phys0);
            if (part1 > 0)
                ck(cudaMemcpyAsync(dst + size_t(phys0) * width, src + size_t(tail_first - from) * width,
                                   size_t(part1) * width, cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load ring KV part1");
            const int64_t part2 = keep - part1;
            if (part2 > 0)
                ck(cudaMemcpyAsync(dst, src + size_t(tail_first + part1 - from) * width,
                                   size_t(part2) * width, cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load ring KV part2");
        } else if (per == 1) {
            ck(cudaMemcpyAsync(dst + first * width, src + (first - from) * width, n * width,
                               cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load KV plane");
        } else {
            const int64_t lo = (first + per) / per - 1, hi = (first + n) / per;
            if (hi > lo)
                ck(cudaMemcpy2DAsync(dst + lo * width, width, src + (lo * per + per - 1 - from) * width,
                    per * width, width, hi - lo, cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load QSA pool");
        }
        src += count * width;
    });
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed load completion");
#if defined(__MUSA_BUILD__)
    if (q4_hot_tail_has(e)) {
        const int64_t end = first + n;
        const int64_t r_start = std::max(first, end - int64_t(herd::saw4::kHotTailSlots));
        const int r_rows = int(end - r_start);
        if (r_rows > 0) {
            bool launched = false;
            for (int il = 0; il < int(e->blocks_.size()); ++il) {
                const auto& b = e->blocks_[size_t(il)];
                if (!e->runs(il) || b.gdn) continue;
                uint16_t *hk = nullptr, *hv = nullptr;
                if (!q4_hot_tail_ptrs(e, il, e->bound(), hk, hv)) continue;
                const Cache c = q4cache(e, b, e->bound());
                if (c.k && c.ks && c.v && c.vs) {
                    herd::saw4::saw4_restore_hot_from_saw_musa(
                        c.k, c.ks, c.v, c.vs, hk, hv, e->n_kv_, r_start, r_rows, e->st_);
                    launched = true;
                }
            }
            if (launched) ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 hot-tail restore");
        }
        q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
    }
#endif
    if (auto sit = bh::states().find(e); sit != bh::states().end()) {
        bool had_sealed = false;
        for (int il = 0; il < int(e->blocks_.size()); ++il) {
            const auto& b = e->blocks_[size_t(il)];
            if (!e->runs(il) || b.gdn) continue;
            const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
            auto it = sit->second.slots.find(bh::slot_key(info));
            if (it == sit->second.slots.end()) continue;
            if (it->second.qwen_bank.sealed) had_sealed = true;
            it->second.qwen_keys = q4cache(e, b, e->bound()).k;
            it->second.qwen_index.reset();
            it->second.qwen_bank.reset();
            it->second.obs_count = 0;
            it->second.obs_start = it->second.obs_end = -1;
        }
        if (had_sealed && e->opt_.batch != 0 && providers[1]) {
            sit->second.q4_sealed_recordings_stale = true;
            ++sit->second.graph_epoch;
        }
    }
    if (providers[1] && e->opt_.graphs) {
        e->drop_recordings();
        e->trim_step_graphs(0, true);
    }
}

void (*original_lfgeometry)(Lfm2Moe*);
void lfgeometry(Lfm2Moe* e) {
    if (layout==KvLayout::turbo4v || layout==KvLayout::q4kv) fail("turbo4v/q4kv is Inkling2-only");
    original_lfgeometry(e);
    if (e->head_dim_ != 256)
        fail("LFM2 MoE (lfm2moe) compressed attention requires 256-wide heads; set HERD_TQ_KV=none");
    if (!e->q8() || e->n_head_ / e->n_kv_ > 8)
        fail("LFM2 MoE (lfm2moe) requires --kv q8_0 and at most eight query heads per KV head");
}

void lfalloc(Lfm2Moe* e) {
    const auto p = planes(e->n_kv_ * e->head_dim_);
    float* state = e->state_;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        if (!e->runs(il)) continue;
        auto& b = e->blocks_[il];
        if (b.attn) {
            b.k_codes = static_cast<int8_t*>(e->kv_alloc(p.key_codes, 1));
            b.k_scales = p.key_scales ? static_cast<uint16_t*>(e->kv_alloc(p.key_scales, 1)) : nullptr;
            b.v_codes = static_cast<int8_t*>(e->kv_alloc(p.value_codes, 1));
            b.v_scales = p.value_scales ? static_cast<uint16_t*>(e->kv_alloc(p.value_scales, 1)) : nullptr;
        } else {
            b.past = state;
            state += size_t(2) * e->n_embd_;
        }
    }
    e->chunk_ = int(std::clamp<size_t>((size_t(16) << 20) / (size_t(e->n_head_) * e->opt_.max_context), 1, e->rows_));
}

enum class LfmPath { prefill, decode, rows_decode };
void lftrace(LfmPath path, int rows) {
    static const bool trace = herd::seam_trace_enabled();
    if (!trace) return;
    static thread_local unsigned hits[3][2]{};
    constexpr const char* names[]{"prefill", "decode", "rows-decode"};
    const auto kind = static_cast<unsigned>(path);
    if (hits[kind][rows > 1]++ < 4)
        std::fprintf(stderr, "[herd] LFM2 MoE %s compressed write+%s rows=%d\n", layout_name, names[kind], rows);
}

void lfdecode(Lfm2Moe* e, Cache c, float* q, float* out, int64_t pos, int n, const long long* at, int room, float scale) {
    // The score arena includes at least one (max, sum, V) record per head.
    const int stride = std::max(e->head_dim_ + 2, e->opt_.max_context);
    decode(q, c, pos, n, false, at, room, out, e->head_dim_, e->n_head_, e->n_kv_, scale, e->st_, e->score_, stride);
}

void lmrows(Lfm2Moe* e, Lfm2Moe::Block& b, int n) {
    const int width = e->n_kv_ * e->head_dim_, hq = e->n_head_ * e->head_dim_;
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    e->lin(b.wq, e->xn_, e->qraw_, n, e->xq_);
    e->lin(b.wk, e->xn_, e->kraw_, n, e->xq_);
    e->lin(b.wv, e->xn_, e->v_, n, e->xq_);
    head_norm_rope_rows(e->qraw_, e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, 1, e->at_ + 1);
    head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, 1, e->at_ + 1);
    for (int i = 0; i < n; ++i) {
        const auto& r = e->rows_of_[i];
        auto buf = [&](auto* p) { return p ? static_cast<decltype(p)>(e->seq_buf(r.seq, p)) : nullptr; };
        Cache c{buf(b.k_codes), buf(b.k_scales), buf(b.v_codes), buf(b.v_scales)};
        const auto* at = e->at_ + 2 * i;
        store(c, e->k_ + size_t(i) * width, e->v_ + size_t(i) * width, width, r.pos, 1, at, e->st_);
        const auto old = std::exchange(e->pos_, r.pos);
        const int room = e->room(1);
        e->pos_ = old;
        lfdecode(e, c, e->q_ + size_t(i) * hq, e->att_ + size_t(i) * hq, r.pos, 1, at, room, scale);
    }
    lftrace(LfmPath::rows_decode, n);
    e->lin(b.wo, e->att_, e->ao_, n);
}

void lfattn(Lfm2Moe* e, Lfm2Moe::Block& b, int64_t pos, int n) {
    if (e->rows_of_) return lmrows(e, b, n);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    e->lin(b.wq, e->xn_, e->qraw_, n, e->xq_);
    head_norm_rope(e->qraw_, e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, pos, n, e->rms_eps_, e->st_, nullptr, nullptr, 1, at ? at + 1 : nullptr);
    e->lin(b.wk, e->xn_, e->kraw_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, pos, n, e->rms_eps_, e->st_, nullptr, nullptr, 1, at ? at + 1 : nullptr);
    e->lin(b.wv, e->xn_, e->v_, n, e->xq_);
    Cache c{b.k_codes, b.k_scales, b.v_codes, b.v_scales};
    store(c, e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
    const bool prefill = !at && n >= kStageRows && e->score_n_ >=
        herd::turbo3::prefill_reserve_floats(e->n_head_, e->head_dim_) + size_t(4) * e->n_head_;
    if (prefill) {
        herd::turbo3::attend_prefill_turbo3(e->q_, c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), e->att_,
            e->head_dim_, e->n_head_, e->n_kv_, pos, n, false, scale, 0, 0, false, e->blas_, e->score_, e->score_n_,
            nullptr, 0, e->st_, turbo4(), c.vs, saw() ? KvCodec::kSaw4K4V : KvCodec::kTurbo3V,
            nullptr, 0, nullptr, bh::prefill_half_gemm);
    } else {
        lfdecode(e, c, e->q_, e->att_, pos, n, at, at ? e->room(n) : 0, scale);
    }
    lftrace(prefill ? LfmPath::prefill : LfmPath::decode, n);
    e->lin(b.wo, e->att_, e->ao_, n);
}

// Inkling holds one pointer per K/V plane. Each allocation is still owned and
// rebound by Engine, with row-interleaved Q8/SAW scales where required.
