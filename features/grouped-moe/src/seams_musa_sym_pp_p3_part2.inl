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
