#if defined(HERD_IMMA_REPACK_ENGINE)
namespace herd::grouped_moe {
namespace {
// Audited main.cpp Slot layout (identical static_assert to batch-copy-draft/src/seams.cpp).
struct SymSamplingLayout {
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
};
struct SymSlotLayout {
    bool active, stop;
    int32_t next;
    long long produced, max_new;
    SymSamplingLayout sampling;
    std::mt19937_64 rng;
    std::vector<int32_t> held;
    std::vector<float> first;
    std::chrono::steady_clock::time_point t0;
};
static_assert(sizeof(SymSlotLayout) == 0xa40 && offsetof(SymSlotLayout, sampling) == 0x18);

bool sym_slot_greedy(const SymSlotLayout& sl) noexcept {
    const auto& s = sl.sampling;
    return s.temperature <= 0.f &&
           (s.penalty_last_n == 0 ||
            (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif
// Wave L3B + Wave M1B (O-13): N-Slot Ring Cross-Step Continuous Tik-Tok + MTP Pipeline for BGEN --batch-mtp (N >= 2)!
//   - N == 2: overlaps GPU1 [stage1(cur) -> keep1(cur) + draft(cur)] with GPU0 [stage0(other) -> keep0(cur) + stage0(cur)],
//     waiting only on lightweight ev_dr (~0.8 ms) -> ~95% dual-S80 utilization.
//   - N >= 3 (e.g. B=4/8): ZERO ev_dr wait bubble! Because draft(prev) was queued onto st1 BEFORE stage1(cur),
//     syncing st1 at the start of beat b guarantees h_picks_[2] already holds draft(prev) ready for nxt2=(b+2)%N,
//     so GPU0 launches stage0(nxt2) immediately behind keep0(cur) -> ~99% dual-S80 utilization!
// Wave M3 (O-13b): 2-Group Packed Batch-MTP Tik-Tok stages (GPU0 & GPU1).
// Packs m <= 4 slots (each wlen_i in {1, 2}, tot_rows <= 8) into a single rows_of_ Whole-Pass Graph,
// amortizing weights + 199 MiB lm_head across the group while keeping GPU0/GPU1 2-Group pipelined!
// Wave M10-U1-b: Pure-CPU preloaded scaled row-0 embeddings for Packed B=4/8 Tik-Tok.
// Immune to variable wlen_k in {1, 2}: stores one e_row embedding per slot k in [0..m-1],
// verified by exact (tok, pos) match inside sym_pp_packed_mtp_stage0 before memcpy.
// Wave X18-B: A group has at most eight sequences (16 rows at B=16 true-R16), each with a 1- or 2-row window.
// Host row descriptors and token IDs must never outlive their staging storage.
struct PackedStageRows {
    static constexpr int max_slots = 8;
    static constexpr int max_rows = 2 * max_slots;
    Engine& engine;
    int home;
    std::array<Engine::Row, max_rows> rows;
    std::array<int32_t, max_rows> tokens;

    explicit PackedStageRows(Engine& e) : engine(e), home(e.bound_) {}
    ~PackedStageRows() {
        engine.tok_ = nullptr;
        engine.rows_of_ = nullptr;
        engine.n_rows_of_ = 0;
        if (engine.bound_ != home) engine.hold(home);
    }
};

void packed_graph_key(std::vector<int>& wkey, int tag, Engine& e, const Engine::Row* rows,
                      int tot_rows, const int* wlens, int m) {
    // Each two-row window adds one more room. Only its first row can have a snapshot.
    wkey.reserve(size_t(3 + m * (3 + e.hi_ - e.lo_) + (tot_rows - m)));
    wkey.push_back(tag);
    wkey.push_back(tot_rows);
    wkey.push_back(m);
    struct RestorePosition {
        Engine& engine;
        int64_t pos;
        ~RestorePosition() { engine.pos_ = pos; }
    } restore{e, e.pos_};
    for (int k = 0; k < m; ++k) {
        const int wl = wlens[k];
        e.pos_ = rows->pos;
        wkey.push_back(rows->seq);
        wkey.push_back(wl);
        wkey.push_back(rows->snap ? 1 : 0);
        // SAW4 captures both rooms. At positions 1023 and 1024 the final room
        // is 2048 in both cases, but replaying the first cap would drop key 1024.
        if (wl == 2) wkey.push_back(e.room(1));
        for (int il = e.lo_; il < e.hi_; ++il) wkey.push_back(e.head_key(il, wl));
        rows += wl;
    }
}

struct PackedRow0Preload {
    int m = 0;
    int32_t toks[8]{};
    long long pos[8]{};
    float* buf = nullptr;
    size_t e_row = 0;
    bool valid = false;
};

bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m,
                              int mb_slot, int prev_mb_slot,
                              const PackedRow0Preload* preload = nullptr,
                              const uint8_t* slot_parity = nullptr) {
    cudaSetDevice(0);
    e0->end_read();
    int tot_rows = 0;
    for (int k = 0; k < m; ++k) {
        if (seqs[k] < 0 || seqs[k] >= e0->sequences() || wlens[k] < 1 || wlens[k] > 2) return false;
        const int64_t sp = (seqs[k] == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(seqs[k])].pos;
        if (sp + wlens[k] > e0->opt_.max_context) return false;
        tot_rows += wlens[k];
    }
    if (tot_rows < 1 || tot_rows > PackedStageRows::max_rows || tot_rows > e0->rows_) return false;

    static const bool prof_st0_host = ::herd::env_flag_01("HERD_MUSA_PACKED_HOST_PROF", false);
    using St0Clock = std::chrono::steady_clock;
    St0Clock::time_point st0_t0{}, st0_t1{}, st0_t2{}, st0_t3{}, st0_t4{}, st0_t5{}, st0_t6{}, st0_t7{};
    if (prof_st0_host) st0_t0 = St0Clock::now();

    PackedStageRows stage(*e0);
    auto& rows = stage.rows;
    auto& flat_toks = stage.tokens;
    std::array<int, PackedStageRows::max_rows> row_slot_k, row_slot_j;
    int index = 0;
    for (int k = 0; k < m; ++k) {
        e0->hold(seqs[k]);
        e0->cover(e0->pos_ + wlens[k]);
        const int64_t p = e0->pos_;
        for (int j = 0; j < wlens[k]; ++j) {
            rows[index] = {seqs[k], p + j, ((slot_parity != nullptr || wlens[k] == 2) && j == 0) ? snaps0[k] : nullptr};
            flat_toks[index] = slot_toks[k][j];
            row_slot_k[index] = k;
            row_slot_j[index] = j;
            ++index;
        }
    }

    if (prof_st0_host) st0_t1 = St0Clock::now();
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    const bool use_gpu_bcast = (e0->streams() > 1 && e0->cur_ != nullptr &&
                                (e_row & 3u) == 0u && tot_rows <= e0->buf_rows_);
    const size_t h_stride = use_gpu_bcast ? e_row : r_row;
    float* h_r = gm::sym_pp_host_r(mb_slot, size_t(tot_rows) * h_stride);
    long long* h_at = gm::sym_pp_host_at(0, mb_slot, size_t(tot_rows) * 2u);
    if (!h_r || !h_at) return false;

    gm::sym_pp_wait_h2d_done(0, mb_slot);
    const float scale = e0->embed_scale();
    for (int r = 0; r < tot_rows; ++r) {
        float* dst = h_r + size_t(r) * h_stride;
        const int rk = row_slot_k[size_t(r)];
        const int rj = row_slot_j[size_t(r)];
        const bool preload_hit =
            preload && preload->valid && rj == 0 && rk < preload->m &&
            preload->buf && preload->e_row == e_row &&
            flat_toks[size_t(r)] == preload->toks[rk] &&
            rows[size_t(r)].pos == preload->pos[rk];
        if (preload_hit) {
            std::memcpy(dst, preload->buf + size_t(rk) * e_row, e_row * sizeof(float));
        } else {
            if (!e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst) && scale != 1.f) {
                for (size_t c = 0; c < e_row; ++c) dst[c] *= scale;
            }
        }
        if (!use_gpu_bcast) {
            for (int h = 1; h < e0->streams(); ++h) {
                std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));
            }
        }
        h_at[2 * r] = rows[size_t(r)].pos;
        h_at[2 * r + 1] = e0->turn(rows[size_t(r)].pos);
    }

    if (prof_st0_host) st0_t2 = St0Clock::now();
    if (prev_mb_slot >= 0) {
        if (!gm::sym_pp_protect_r0(prev_mb_slot, e0->st_))
            throw std::runtime_error("packed GPU0 cannot fence previous transfer");
    }

    e0->picks_ = false;
    e0->step_picks_ = false;
    e0->moe_left_ = false;
    e0->moe_left_scale_ = nullptr;
    e0->bell_ = false;
    e0->bell_defer_ = false;
    e0->windowed_ = false;
    e0->snap_bits_ = 0;
    e0->tok_ = flat_toks.data();
    e0->reset_call();

    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    const size_t r_bytes = size_t(tot_rows) * r_row * sizeof(float);
    if (use_gpu_bcast) {
        const size_t cur_bytes = size_t(tot_rows) * e_row * sizeof(float);
        if (cudaMemcpyAsync(e0->cur_, h_r, cur_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
            cudaMemcpyAsync(e0->at_, h_at, size_t(tot_rows) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess ||
            !gm::sym_pp_broadcast_hc_rows(e0->cur_, e0->r_, tot_rows, e0->streams(), int(e_row), e0->st_)) {
            throw std::runtime_error("packed GPU0 failed to stage inputs");
        }
    } else if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
               cudaMemcpyAsync(e0->at_, h_at, size_t(tot_rows) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        throw std::runtime_error("packed GPU0 failed to stage inputs");
    }

    const uint8_t* d_parity = nullptr;
    if (slot_parity != nullptr &&
        !gm::sym_pp_stage_gdn_parity(0, mb_slot, slot_parity, m, e0->st_, &d_parity)) {
        throw std::runtime_error("packed GPU0 failed to stage GDN parity");
    }

    if (prof_st0_host) st0_t3 = St0Clock::now();
    e0->rows_of_ = rows.data();
    e0->n_rows_of_ = tot_rows;
    e0->begin_step(flat_toks.data(), tot_rows);
    e0->rows_of_ = nullptr;
    e0->n_rows_of_ = 0;
    gm::sym_pp_mark_h2d_done(0, mb_slot, e0->st_);
    if (prof_st0_host) st0_t4 = St0Clock::now();

    bool whole_ok = e0->opt_.graphs && !e0->prompt_scratch_;
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L = e0->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e0->batched(L, tot_rows)));
    }
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (whole_ok) packed_graph_key(wkey, 0x53594D60, *e0, rows.data(), tot_rows, wlens, m);
    if (prof_st0_host) st0_t5 = St0Clock::now();

    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    static const bool prof_packed0 = [] {
        const char* v = ::herd::env_str("HERD_MUSA_PROFILE_STAGE");
        return v && v[0] == '3';
    }();
    static std::atomic<int> prof_p0_cnt[17]{};
    const bool do_prof_p0 = prof_packed0 && (tot_rows == 2 || tot_rows == 4 || tot_rows == 8 || tot_rows == 16) &&
                            prof_p0_cnt[tot_rows].fetch_add(1, std::memory_order_relaxed) == 4;
    if (do_prof_p0) {
        cudaEvent_t ev[8];
        for (int k = 0; k < 8; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0, t_qsa = 0, t_sh = 0, t_moe = 0, t_tail = 0;
        int n_gdn = 0, n_qsa = 0, n_moe = 0;
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e0->whole_rec_, e0->whole_rec_};
        struct RowsOfResetGuard { Engine* ep; ~RowsOfResetGuard() { ep->rows_of_ = nullptr; ep->n_rows_of_ = 0; } } rorg{e0};
        DeferMoeCombineGuard dmcg{};
#if defined(__MUSA_BUILD__)
        PackedDParityGuard dpg{e0, d_parity};
#endif
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        const bool defer_ok = (!q4_0 || (!q4_0->df2_ && !e0->opt_.dump));
        cudaEventRecord(ev[6], st0);
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = rows.data();
            e0->n_rows_of_ = tot_rows;
            cudaEventRecord(ev[0], st0);
            e0->layer_head(L, il, tot_rows);
            if (!q4_0 || !q4_0->df2_) { e0->rows_of_ = nullptr; e0->n_rows_of_ = 0; }
            cudaEventRecord(ev[1], st0);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0; cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) { t_qsa += dt; ++n_qsa; } else { t_gdn += dt; ++n_gdn; }
                e0->rows_of_ = nullptr; e0->n_rows_of_ = 0;
                continue;
            }
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine = defer_ok && (nxt < e0->hi_) && (!q4_0 || !q4_0->blocks_[size_t(nxt)].has_ple);
            e0->moe_shared(L, il, tot_rows);
            cudaEventRecord(ev[2], st0);
            e0->moe_card(L, il, tot_rows, false, -1, 0, false);
            cudaEventRecord(ev[3], st0);
            e0->layer_tail(L, il, tot_rows);
            cudaEventRecord(ev[4], st0);
            g_allow_defer_moe_combine = false;
            e0->rows_of_ = nullptr; e0->n_rows_of_ = 0;
            cudaEventSynchronize(ev[4]);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            cudaEventElapsedTime(&d0, ev[0], ev[1]);
            cudaEventElapsedTime(&d1, ev[1], ev[2]);
            cudaEventElapsedTime(&d2, ev[2], ev[3]);
            cudaEventElapsedTime(&d3, ev[3], ev[4]);
            if ((il & 3) == 3) { t_qsa += d0; ++n_qsa; } else { t_gdn += d0; ++n_gdn; }
            t_sh += d1; t_moe += d2; t_tail += d3; ++n_moe;
        }
        flush_pending_moe_combine();
        cudaEventRecord(ev[7], st0);
        cudaEventSynchronize(ev[7]);
        float t_all = 0; cudaEventElapsedTime(&t_all, ev[6], ev[7]);
        std::fprintf(stderr,
                     "[herd-prof-packed] GPU0 (L%d..%d, n=%d): total=%.2f ms | %dxGDN=%.2f (%.2f/L) | %dxQSA=%.2f (%.2f/L) | "
                     "%dxShared=%.2f (%.2f/L) | %dxRouted=%.2f (%.2f/L) | %dxTail=%.2f (%.2f/L)\n",
                     e0->lo_, e0->hi_ - 1, tot_rows, t_all,
                     n_gdn, t_gdn, n_gdn ? t_gdn / n_gdn : 0.0,
                     n_qsa, t_qsa, n_qsa ? t_qsa / n_qsa : 0.0,
                     n_moe, t_sh, n_moe ? t_sh / n_moe : 0.0,
                     n_moe, t_moe, n_moe ? t_moe / n_moe : 0.0,
                     n_moe, t_tail, n_moe ? t_tail / n_moe : 0.0);
        for (int k = 0; k < 8; ++k) cudaEventDestroy(ev[k]);
    } else
    sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e0->whole_rec_, e0->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e0};
        DeferMoeCombineGuard dmcg{};
#if defined(__MUSA_BUILD__)
        PackedDParityGuard dpg{e0, d_parity};
#endif
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        const bool defer_ok = (!q4_0 || (!q4_0->df2_ && !e0->opt_.dump));
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = rows.data();
            e0->n_rows_of_ = tot_rows;
            e0->layer_head(L, il, tot_rows);
            if (!q4_0 || !q4_0->df2_) {
                e0->rows_of_ = nullptr;
                e0->n_rows_of_ = 0;
            }
            if (!L.moe) {
                e0->rows_of_ = nullptr;
                e0->n_rows_of_ = 0;
                continue;
            }
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine =
                defer_ok && (nxt < e0->hi_) &&
                (!q4_0 || !q4_0->blocks_[size_t(nxt)].has_ple);
            e0->moe_shared(L, il, tot_rows);
            e0->moe_card(L, il, tot_rows, false, -1, 0, false);
            e0->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
        }
        flush_pending_moe_combine();
    });

    if (prof_st0_host) st0_t6 = St0Clock::now();
    if (!gm::sym_pp_send_r_async(mb_slot, e0->r_, r_bytes, e0->st_, nullptr))
        throw std::runtime_error("packed GPU0 failed to send hidden rows");
    if (prof_st0_host) {
        st0_t7 = St0Clock::now();
        auto us = [](St0Clock::time_point a, St0Clock::time_point b) -> double {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        static int st0_prof_n = 0;
        static double st0_acc[8]{};
        if (tot_rows == 16 && st0_prof_n < 64) {
            st0_acc[0] += us(st0_t0, st0_t1);
            st0_acc[1] += us(st0_t1, st0_t2);
            st0_acc[2] += us(st0_t2, st0_t3);
            st0_acc[3] += us(st0_t3, st0_t4);
            st0_acc[4] += us(st0_t4, st0_t5);
            st0_acc[5] += us(st0_t5, st0_t6);
            st0_acc[6] += us(st0_t6, st0_t7);
            st0_acc[7] += us(st0_t0, st0_t7);
            ++st0_prof_n;
            if ((st0_prof_n & 15) == 0) {
                std::fprintf(stderr,
                             "[herd-prof-st0-host] n=%d (avg16 us): holds=%.1f emb=%.1f stage=%.1f "
                             "ple=%.1f key=%.1f graph=%.1f send=%.1f tot=%.1f\n",
                             st0_prof_n, st0_acc[0] / 16.0, st0_acc[1] / 16.0, st0_acc[2] / 16.0,
                             st0_acc[3] / 16.0, st0_acc[4] / 16.0, st0_acc[5] / 16.0,
                             st0_acc[6] / 16.0, st0_acc[7] / 16.0);
                for (double& x : st0_acc) x = 0.0;
            }
        }
    }

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(tot_rows) * int64_t(e0->n_used_);
    }
    return true;
}

bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps1, int m, int mb_slot,
                              const uint8_t* slot_parity = nullptr) {
    cudaSetDevice(1);
    e1->end_read();
    int tot_rows = 0;
    for (int k = 0; k < m; ++k) {
        if (seqs[k] < 0 || seqs[k] >= e1->sequences() || wlens[k] < 1 || wlens[k] > 2) return false;
        const int64_t sp = (seqs[k] == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(seqs[k])].pos;
        if (sp + wlens[k] > e1->opt_.max_context) return false;
        tot_rows += wlens[k];
    }
    if (tot_rows < 1 || tot_rows > PackedStageRows::max_rows || tot_rows > e1->rows_ || tot_rows > e1->wlogits_rows_) return false;

    PackedStageRows stage(*e1);
    auto& rows = stage.rows;
    auto& flat_toks = stage.tokens;
    int index = 0;
    for (int k = 0; k < m; ++k) {
        e1->hold(seqs[k]);
        e1->cover(e1->pos_ + wlens[k]);
        const int64_t p = e1->pos_;
        for (int j = 0; j < wlens[k]; ++j) {
            rows[index] = {seqs[k], p + j, ((slot_parity != nullptr || wlens[k] == 2) && j == 0) ? snaps1[k] : nullptr};
            flat_toks[index++] = slot_toks[k][j];
        }
    }

    const size_t e_row = size_t(e1->n_embd_);
    const size_t r_row = size_t(e1->streams()) * e_row;
    const size_t r_bytes = size_t(tot_rows) * r_row * sizeof(float);
    long long* h_at = gm::sym_pp_host_at(1, mb_slot, size_t(tot_rows) * 2u);
    if (!h_at) return false;

    gm::sym_pp_wait_h2d_done(1, mb_slot);
    for (int r = 0; r < tot_rows; ++r) {
        h_at[2 * r] = rows[size_t(r)].pos;
        h_at[2 * r + 1] = e1->turn(rows[size_t(r)].pos);
    }

    e1->picks_ = true;
    e1->step_picks_ = false;
    e1->moe_left_ = false;
    e1->moe_left_scale_ = nullptr;
    e1->bell_ = false;
    e1->bell_defer_ = false;
    e1->windowed_ = false;
    e1->snap_bits_ = 0;
    e1->tok_ = flat_toks.data();
    e1->reset_call();

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    if (cudaMemcpyAsync(e1->at_, h_at, size_t(tot_rows) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const uint8_t* d_parity = nullptr;
    if (slot_parity != nullptr &&
        !gm::sym_pp_stage_gdn_parity(1, mb_slot, slot_parity, m, e1->st_, &d_parity)) {
        return false;
    }
    gm::sym_pp_mark_h2d_done(1, mb_slot, e1->st_);

    if (!gm::sym_pp_recv_r_async(mb_slot, e1->r_, r_bytes, e1->st_)) return false;

    e1->rows_of_ = rows.data();
    e1->n_rows_of_ = tot_rows;
    e1->begin_step(flat_toks.data(), tot_rows);
    e1->rows_of_ = nullptr;
    e1->n_rows_of_ = 0;

    bool whole_ok = e1->opt_.graphs && !e1->prompt_scratch_ && musa_b2_top2_diag_graph_ok();
    for (int il = e1->lo_; il < e1->hi_ && whole_ok; ++il) {
        const Layer& L = e1->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e1->batched(L, tot_rows)));
    }
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (whole_ok) packed_graph_key(wkey, 0x53594D70, *e1, rows.data(), tot_rows, wlens, m);

    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const size_t dh = q4_1 ? size_t(q4_1->hc_dim_) : size_t(e1->n_embd_);

    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e1->whole_rec_, e1->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e1};
        DeferMoeCombineGuard dmcg{};
#if defined(__MUSA_BUILD__)
        PackedDParityGuard dpg{e1, d_parity};
#endif
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        const bool defer_ok = (!q4_1 || (!q4_1->df2_ && !e1->opt_.dump));
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->rows_of_ = rows.data();
            e1->n_rows_of_ = tot_rows;
            e1->layer_head(L, il, tot_rows);
            if (!q4_1 || !q4_1->df2_) {
                e1->rows_of_ = nullptr;
                e1->n_rows_of_ = 0;
            }
            if (!L.moe) {
                e1->rows_of_ = nullptr;
                e1->n_rows_of_ = 0;
                continue;
            }
            const int nxt = e1->next_layer(il);
            g_allow_defer_moe_combine =
                defer_ok && (nxt >= e1->hi_ || !q4_1 || !q4_1->blocks_[size_t(nxt)].has_ple);
            e1->moe_shared(L, il, tot_rows);
            e1->moe_card(L, il, tot_rows, false, -1, 0, false);
            e1->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
        }
        e1->output_rows(0, tot_rows, e1->xn_);
        flush_pending_moe_combine();
        // Copy each slot's wlen_k hidden-state rows into its sequence-local hn_ + dh (Qwen4 raw_h = r_ [hc_dim_])
        // so subsequent draft_rows(toks, first, kept) is 100% bit-identical to single-slot window_stage1!
        if (e1->draft_ && e1->hn_) {
            int row_off = 0;
            for (int k = 0; k < m; ++k) {
                const int wlen = wlens[k];
                const float* src = q4_1 ? e1->r_ : e1->xn_;
                if (cudaMemcpyAsync(e1->seq_state(seqs[k], e1->hn_) + dh,
                                    src + size_t(row_off) * dh, size_t(wlen) * dh * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st1) != cudaSuccess)
                    throw std::runtime_error("packed GPU1 failed to save hidden rows");
                row_off += wlen;
            }
        }
        sym_pp_gpu1_tail_logits(e1, tot_rows, /*picks=*/true, /*eval_logits_dst=*/false, st1, 0, false,
                                nullptr, -2, nullptr);
    });

    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(tot_rows) * int64_t(e1->n_used_);
    }
    return true;
}

// Wave X18-B: Fail-closed toggle for true 16-row (2 groups x 8 slots) packed Tik-Tok at N=9..16.
// unset/""/"1" -> true, "0" -> false, any other value aborts (refuse to guess).
inline bool musa_b16_true_r16_enabled() noexcept {
    static const bool on = ::herd::parse_strict_01_getenv("herd-sym-pp", "HERD_MUSA_B16_TRUE_R16", true);
    return on;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(strata::poly::Engine& e0, void* session,
                                        SymSlotLayout* slots, const std::vector<int>& active_b,
                                        bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    const int N = int(active_b.size());
    const int burst = sym_tiktok_burst();
    const bool true_r16 = (N > 8) && musa_b16_true_r16_enabled();
    const int n_groups = (N <= 8 || true_r16) ? 2 : ((N + 3) / 4); // N=4..8 -> 2, N=9..16 true_r16 -> 2 (<=8 slots/16 rows), else 3..4 (<=4 slots/8 rows)
    const int max_g = (N + n_groups - 1) / n_groups;
    const int max_g_cap = true_r16 ? 8 : 4;
    const int max_rows = 2 * max_g;
    if (N < 4 || N > 16 || n_groups < 2 || n_groups > 4 ||
        burst <= 0 || !sym_pp_can_take_pair(&e0, max_rows)) {
        return false;
    }
    strata::poly::Engine* e1 = e0.next_.get();
    if (max_g > max_g_cap || !e1 || e0.draft_ || !e1->draft_ || !e1->hn_ || !e1->d_picks_ || !e1->h_picks_ ||
        !e0.batch_heads() || !e1->batch_heads() || !e0.rows_snaps() || !e1->rows_snaps() ||
        e0.opt_.window < 2 || e1->opt_.window < 2 ||
        e0.rows_ < max_rows || e1->rows_ < max_rows ||
        e0.buf_rows_ < max_rows || e1->buf_rows_ < max_rows ||
        e1->wlogits_rows_ < max_rows ||
        e0.card_rows() < max_rows * std::max(1, e0.n_used_) ||
        e1->card_rows() < max_rows * std::max(1, e1->n_used_)) {
        return false;
    }
    if ((e0.rec_n_ > 0 && !e0.step_snap_) || (e1->rec_n_ > 0 && !e1->step_snap_)) return false;
    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    if (!q4_1) return false;
    const auto* q4_0 = dynamic_cast<const strata::poly::Qwen4*>(&e0);
    const bool fast_keep0 = (q4_0 != nullptr) && !q4_0->basinkv_on() && !q4_0->df2_;
    const bool fast_keep1 = !q4_1->basinkv_on() && !q4_1->df2_;
    // Wave X20-A/B: GDN seqs8_dparity + conv_seqs8_dparity + PLE seqs8_dparity extend 2-bank d_parity
    // up to 8 sequences per group (true 16-row B=16), eliminating ~440 MiB/beat snap writes + D2D restores.
    const bool use_dparity_pp =
        (max_g <= 8) && e0.rec_n_ > 0 && e1->rec_n_ > 0 &&
        q4_0 != nullptr && q4_1 != nullptr && fast_keep0 && fast_keep1 &&
        musa_leapquant_dparity_ready();
    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        if (sym_batch_mtp_map().count(&e0) != 0) return false;
    }

    struct PackedSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[2] = {0, 0};
        int wlen = 1;
        int hn_off = 0; // Wave N4-A: 0=hn_[0], 1=hn_[dh] (miss deferred), 2=hn_[2*dh] (DRWB deferred)
        uint8_t parity0 = 0; // Wave X11-A: GPU0 GDN/PLE 2-bank parity (0=state_, 1=snap0)
        uint8_t parity1 = 0; // Wave X11-A: GPU1 GDN 2-bank parity (0=state_, 1=snap1)
        float* snap0 = nullptr;
        float* snap1 = nullptr;
    };
    auto seq_has_image = [&](int s, int64_t row) noexcept -> bool {
        if (s == e0.bound_) return e0.image_at(row) != nullptr;
        for (const auto& im : e0.seqs_[size_t(s)].images) {
            if (row >= im.at && row < im.at + im.n) return true;
        }
        return false;
    };

    std::vector<PackedSlot> S(static_cast<size_t>(N));
    std::vector<int> all_seqs(static_cast<size_t>(N));
    for (int idx = 0; idx < N; ++idx) {
        const int b = active_b[size_t(idx)];
        const int s = b + 1;
        if (s < 0 || s >= e0.sequences() || s >= e1->sequences()) return false;
        const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        if (p0 != p1 || p0 + 2 > e0.opt_.max_context || p1 + 2 > e1->opt_.max_context ||
            seq_has_image(s, p0) || seq_has_image(s, p0 + 1)) {
            return false;
        }
        S[size_t(idx)].b = b;
        S[size_t(idx)].seq = s;
        S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? (e0.step_snap_ + size_t(s) * size_t(e0.rec_n_)) : nullptr;
        S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? (e1->step_snap_ + size_t(s) * size_t(e1->rec_n_)) : nullptr;
        all_seqs[size_t(idx)] = s;
    }

    auto packed_check_cuda = [](cudaError_t rc, const char* op) noexcept {
        if (rc == cudaSuccess) return;
        // Both cards may already have changed state. Do not retry with the non-packed path.
        std::fprintf(stderr, "[herd-sym-pp] packed BGEN cannot continue (%s): %s (rc=%d)\n",
                     op, cudaGetErrorString(rc), int(rc));
        std::abort();
    };

    // SAW4 hot_tail coherence: Packed Tik-Tok uses q4rows across BOTH GPUs -> flush HOT_AHEAD -> COLD_AHEAD!
    // The root hook walks the complete PP chain.
    if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(&e0, all_seqs.data(), N);

    std::vector<int> grp[4];
    {
        const int base_sz = N / n_groups;
        const int rem_sz = N % n_groups;
        int off = 0;
        for (int g = 0; g < n_groups; ++g) {
            const int sz = base_sz + (g < rem_sz ? 1 : 0);
            for (int k = 0; k < sz; ++k) grp[g].push_back(off++);
        }
    }

    const bool prev_rec0 = std::exchange(e0.recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0.bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    cudaEvent_t ev_dr = nullptr;
    cudaSetDevice(1);
    if (cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        e0.recorded_ = e0.recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        cudaSetDevice(prev_dev);
        return false;
    }

    struct PackedCleanupGuard {
        strata::poly::Engine* e0p;
        strata::poly::Engine* e1p;
        int h0, h1, pdev;
        bool pr0, pr1;
        cudaEvent_t ev;
        std::vector<PackedSlot>* slots_p;
        bool dparity_on;
        ~PackedCleanupGuard() {
            cudaSetDevice(1);
            if (ev) (void)cudaEventDestroy(ev);
            if (dparity_on && slots_p && e1p->rec_n_ > 0) {
                cudaStream_t s1 = static_cast<cudaStream_t>(e1p->st_);
                bool copied1 = false;
                for (auto& ps : *slots_p) {
                    if (ps.parity1 != 0 && ps.snap1) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e1p, ps.seq), ps.snap1,
                                              size_t(e1p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, s1);
                        ps.parity1 = 0;
                        copied1 = true;
                    }
                }
                if (copied1) (void)cudaStreamSynchronize(s1);
            }
            try { e1p->hold(h1); } catch (...) {}
            cudaSetDevice(0);
            if (dparity_on && slots_p && e0p->rec_n_ > 0) {
                cudaStream_t s0 = static_cast<cudaStream_t>(e0p->st_);
                bool copied0 = false;
                for (auto& ps : *slots_p) {
                    if (ps.parity0 != 0 && ps.snap0) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e0p, ps.seq), ps.snap0,
                                              size_t(e0p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, s0);
                        ps.parity0 = 0;
                        copied0 = true;
                    }
                }
                if (copied0) (void)cudaStreamSynchronize(s0);
            }
            try { e0p->hold(h0); } catch (...) {}
            e0p->recorded_ = e0p->recorded_ || pr0;
            e1p->recorded_ = e1p->recorded_ || pr1;
            cudaSetDevice(pdev);
        }
    } cg{&e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1, ev_dr, &S, use_dparity_pp};

    namespace bp = gm::bgen_prof;
    bp::BgenBurstProfile prof("packed", N, bp::level(), bp::trace_enabled());
    prof.init_gpu(st0, st1, 1);
    auto verify_group = [&](int group, const char* operation) {
        const auto rc = prof.host(bp::Host::wait_st1, [&] { return cudaStreamSynchronize(st1); });
        packed_check_cuda(rc, operation);
        prof.verification_complete(true, group);
    };
    auto wait_draft = [&](const char* operation) {
        const auto rc = prof.host(bp::Host::wait_dr, [&] { return cudaEventSynchronize(ev_dr); });
        packed_check_cuda(rc, operation);
    };
    auto finish_profile = [&] {
        prof.trace_event("final_drain_completed");
        prof.emit_summary();
    };

    size_t lds_b = 0;
    void* lds = imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    const bool disjoint_dr_picks = (e1->wlogits_rows_ >= max_rows + 2);

    auto can_guess_next = [&](const SymSlotLayout& sl, int seq, int64_t pos) noexcept -> bool {
        return sl.active && !sl.stop &&
               (sl.produced + 1 < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + 3 <= e0.max_context()) &&
               (pos + 2 <= e0.opt_.max_context) &&
               !seq_image_at(e1, seq, pos) && !seq_image_at(e1, seq, pos + 1);
    };

    auto launch_draft_one = [&](int idx, int dst_off, int host_slot) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(1);
        const int seq = S[size_t(idx)].seq;
        e1->hold(seq);
        if (!can_guess_next(sl, seq, e1->pos_)) return false;
        e1->cover(e1->pos_ + 1);
        // Never enable split_blocks in multi-stream draft (GPU0 is busy with stage0!).
        if (!sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,
                                            e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                                            dst_off, host_slot, /*split_blocks=*/0,
                                            /*need_own=*/false)) {
            e1->draft_step(sl.next, 0);
            if (!(lds && likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + dst_off,
                                             lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                strata::poly::likeliest(e1->logits_, dr, e1->d_picks_ + dst_off, e1->st_);
            }
            packed_check_cuda(cudaMemcpyAsync(e1->h_picks_ + dst_off, e1->d_picks_ + dst_off,
                                              sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1), "copy draft pick");
        }
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = sl.next;
        return true;
    };

    // Wave M10-C (P0 Bugfix): Take explicit prev_wlen snapshot instead of mutable S[idx].wlen!
    // Previously draft_group_and_maybe_launch_nxt overwrote S[idx].wlen for the NEXT beat BEFORE
    // keep_slot_gpu0 ran, causing missed rollbacks (2->1) or stale-snap0 corruption (1->2)!
    auto keep_slot_gpu0 = [&](int idx, int kept, int prev_wlen) {
        const auto timing = prof.time(bp::Host::emit_keep);
        const int s = S[size_t(idx)].seq;
        if (fast_keep0) {
            if (kept < prev_wlen && e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                if (use_dparity_pp) {
                    S[size_t(idx)].parity0 ^= 1;
                } else {
                    packed_check_cuda(cudaMemcpyAsync(seq_state_ptr(&e0, s), S[size_t(idx)].snap0,
                                                      size_t(e0.rec_n_) * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, st0), "restore GPU0 commit");
                }
            }
            seq_pos_ref(&e0, s) += kept;
            seq_ahead_pos_ref(&e0, s) = -1;
            e0.stats_.tokens += kept;
            e0.win_ = 0;
            return;
        }
        e0.hold(s);
        if (kept < prev_wlen) {
            if (e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                packed_check_cuda(cudaMemcpyAsync(e0.state_, S[size_t(idx)].snap0, size_t(e0.rec_n_) * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, st0), "restore GPU0 commit");
            }
            e0.on_keep_truncate(e0.pos_ + 1, kept, prev_wlen);
        }
        e0.on_keep(e0.pos_, kept);
        e0.on_after_keep(e0.pos_ + kept);
        e0.pos_ += kept;
        e0.ahead_pos_ = -1;
        e0.stats_.tokens += kept;
        e0.win_ = 0;
    };

    auto keep_slot_gpu1 = [&](int idx, int kept) {
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                packed_check_cuda(cudaMemcpyAsync(e1->state_, S[size_t(idx)].snap1, size_t(e1->rec_n_) * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, st1), "restore GPU1 commit");
            }
            e1->on_keep_truncate(e1->pos_ + 1, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[size_t(idx)].toks, first, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    // Wave M10-U1-a: Mirror B=2 R3a deferred GPU1 13-layer GDN state_ D2D restore for Packed B=4/8.
    // Defers miss-slot e1->state_ rollback strictly AFTER ev_dr (DRBT blk.40 never reads main GDN state_)
    // and strictly BEFORE stage1(g_nxt), eliminating ~80-250 us/beat GPU0 ev_dr stall (0-ULP, 0 race).
    struct DeferredGroupStateRestore {
        struct Entry {
            float* dst = nullptr;
            const float* src = nullptr;
            size_t bytes = 0;
        };
        Entry items[8]{};
        int n = 0;
    };

    // Wave N4-A: Restore external hn_[0] invariant whenever a deferred slot leaves DRBT or exits packed burst.
    const size_t dh_packed = size_t(e1->draft_h_floats());
    auto flush_slot_hn_off = [&](int idx) {
        if (S[size_t(idx)].hn_off == 0) return;
        cudaSetDevice(1);
        float* hn_k = e1->seq_state(S[size_t(idx)].seq, e1->hn_);
        if (hn_k && dh_packed > 0) {
            packed_check_cuda(cudaMemcpyAsync(hn_k, hn_k + size_t(S[size_t(idx)].hn_off) * dh_packed,
                                              dh_packed * sizeof(float), cudaMemcpyDeviceToDevice, st1), "commit hidden state");
        }
        S[size_t(idx)].hn_off = 0;
    };
    auto flush_all_hn_offs = [&]() {
        for (int idx = 0; idx < N; ++idx) flush_slot_hn_off(idx);
    };

    // Wave X9-B: Deferred DRWB hit descriptor for merging DRWB + DRBT into 1 DRW2B GPU1 graph!
    struct PendingDrwbMerge {
        int hit_n = 0;
        int hit_seqs[8]{};
        int32_t hit_tok1[8]{};
        int64_t hit_pos[8]{};
        int hit_k[8]{};
        bool deferred = false;
    };

    // Wave M10-N3 (DRWB) + Wave N4-A + Wave X9-B + Wave X18-B: Batch-commit k_hit >= 1 (kept==2, first==1) hit slots
    // in <=4-slot GPU1 graphs (or hand off to DRW2B when m<=4 && hit_n<=4!) and eliminate eager copy2 for miss slots.
    auto keep_group_gpu1 = [&](int g, const std::vector<int>& kept_vec,
                               DeferredGroupStateRestore* defer_st1 = nullptr,
                               bool defer_hn_copy = false,
                               PendingDrwbMerge* pending_drwb = nullptr) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(1);
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        int first_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int hit_k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int hit_seqs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t hit_tok1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int64_t hit_pos[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        bool batched_hit[8] = {false, false, false, false, false, false, false, false};
        int hit_n = 0;
        for (int k = 0; k < m; ++k) {
            const int idx = idxs[size_t(k)];
            const int s = S[size_t(idx)].seq;
            const int kept = kept_vec[size_t(k)];
            if (!fast_keep1) e1->hold(s);
            if (kept < S[size_t(idx)].wlen) {
                if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                    if (use_dparity_pp) {
                        S[size_t(idx)].parity1 ^= 1;
                    } else {
                        const size_t st_bytes = size_t(e1->rec_n_) * sizeof(float);
                        float* st_dst = fast_keep1 ? seq_state_ptr(e1, s) : e1->state_;
                        if (defer_st1 && defer_st1->n < 8) {
                            defer_st1->items[defer_st1->n++] = {st_dst, S[size_t(idx)].snap1, st_bytes};
                        } else {
                            packed_check_cuda(cudaMemcpyAsync(st_dst, S[size_t(idx)].snap1, st_bytes,
                                                              cudaMemcpyDeviceToDevice, st1), "commit GPU1 state");
                        }
                    }
                }
                if (!fast_keep1) e1->on_keep_truncate(e1->pos_ + 1, kept, S[size_t(idx)].wlen);
            }
            if (e1->draft_) {
                const int64_t pos_k = fast_keep1 ? seq_pos_ref(e1, s) : e1->pos_;
                const int64_t apos_k = fast_keep1 ? seq_ahead_pos_ref(e1, s) : e1->ahead_pos_;
                const int32_t atok_k = fast_keep1 ? seq_ahead_tok_ref(e1, s) : e1->ahead_tok_;
                first_arr[k] = (apos_k == pos_k && S[size_t(idx)].toks[0] == atok_k) ? 1 : 0;
                if (kept == 2 && first_arr[k] == 1 && hit_n < 8) {
                    hit_k[hit_n] = k;
                    hit_seqs[hit_n] = s;
                    hit_tok1[hit_n] = S[size_t(idx)].toks[1];
                    hit_pos[hit_n] = pos_k + 1;
                    ++hit_n;
                }
            }
        }
        const bool defer_drwb =
            pending_drwb && defer_hn_copy && sym_pp_drw2b_kv_ready(q4_1) &&
            herd_q4_drw2b_prep_all && herd_q4_drw2b_attend_sub &&
            hit_n >= 1 && hit_n <= 8 && m >= 2 && m <= 8 &&
            (m <= 4 ? (hit_n <= 4 && (hit_n + m <= 8)) : true);
        if (hit_n >= 1 && !defer_drwb) {
            for (int c = 0; c < hit_n; c += 4) {
                const int cn = std::min(4, hit_n - c);
                const bool drwb_ok = prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_rows_batch(q4_1, hit_seqs + c, hit_tok1 + c, cn, defer_hn_copy);
                });
                if (drwb_ok) {
                    prof.record_draft(bp::Draft::drwb);
                    for (int j = 0; j < cn; ++j) {
                        batched_hit[hit_k[c + j]] = true;
                        S[size_t(idxs[size_t(hit_k[c + j])])].hn_off = defer_hn_copy ? 2 : 0;
                    }
                }
            }
        } else if (defer_drwb) {
            pending_drwb->hit_n = hit_n;
            pending_drwb->deferred = true;
            for (int j = 0; j < hit_n; ++j) {
                pending_drwb->hit_seqs[j] = hit_seqs[j];
                pending_drwb->hit_tok1[j] = hit_tok1[j];
                pending_drwb->hit_pos[j] = hit_pos[j];
                pending_drwb->hit_k[j] = hit_k[j];
                batched_hit[hit_k[j]] = true;
                S[size_t(idxs[size_t(hit_k[j])])].hn_off = 2;
            }
        }
        for (int k = 0; k < m; ++k) {
            const int idx = idxs[size_t(k)];
            const int s = S[size_t(idx)].seq;
            const int kept = kept_vec[size_t(k)];
            const bool need_draft_rows_call = e1->draft_ && !batched_hit[k] &&
                                              !(defer_hn_copy && first_arr[k] >= kept && kept >= 1 && kept <= 2);
            if (!fast_keep1 || need_draft_rows_call) e1->hold(s);
            if (e1->draft_ && !batched_hit[k]) {
                if (defer_hn_copy && first_arr[k] >= kept && kept >= 1 && kept <= 2) {
                    // Wave N4-A: Miss slot (kept==1, first==1) skips eager copy2 entirely; DRBT reads hn_ + kept*dh!
                    S[size_t(idx)].hn_off = kept;
                } else {
                    if (first_arr[k] == 0) flush_slot_hn_off(idx);
                    e1->draft_rows(S[size_t(idx)].toks, first_arr[k], kept);
                    S[size_t(idx)].hn_off = 0;
                }
            }
            if (fast_keep1) {
                seq_pos_ref(e1, s) += kept;
                seq_ahead_pos_ref(e1, s) = -1;
            } else {
                e1->on_keep(e1->pos_, kept);
                e1->on_after_keep(e1->pos_ + kept);
                e1->pos_ += kept;
                e1->ahead_pos_ = -1;
            }
            e1->stats_.tokens += kept;
            e1->win_ = 0;
        }
    };
    (void)keep_slot_gpu1;

    // Wave M10-C (P0-2): Buffer per-group BT/BDONE lines in exact emission order so stdout
    // printf+fflush runs hidden behind GPU1 keep1+DRBT+stage1(nxt) instead of stalling GPU1!
    struct PendingGroupEmit {
        struct Entry {
            bool is_done = false;
            int b = 0;
            int32_t tok = 0;
            long long produced = 0;
            const char* fin = nullptr;
            double ms = 0.0;
        };
        Entry entries[24]{}; // up to 8 slots x (2 BT + 1 BDONE)
        int count = 0;
        bool flushed = true;
    };

    auto flush_emitted_group = [&](PendingGroupEmit& pge) {
        if (pge.flushed) return;
        for (int i = 0; i < pge.count; ++i) {
            const auto& e = pge.entries[i];
            if (!e.is_done) {
                std::printf("BT %d %d\n", e.b, int(e.tok));
            } else {
                std::printf("BDONE %d %lld %s %.1f\n", e.b, e.produced, e.fin, e.ms);
            }
        }
        std::fflush(stdout);
        pge.flushed = true;
        prof.trace_event("stdout_flushed");
    };

    auto emit_group = [&](int g, std::vector<int>& out_kept, PendingGroupEmit* deferred = nullptr) -> bool {
        const auto timing = prof.time(bp::Host::emit_keep);
        PendingGroupEmit local_pge{};
        PendingGroupEmit& pge = deferred ? *deferred : local_pge;
        pge = PendingGroupEmit{};
        pge.flushed = false;
        const auto& idxs = grp[g];
        out_kept.assign(idxs.size(), 1);
        bool all_alive = true;
        int row_off = 0;
        for (size_t k = 0; k < idxs.size(); ++k) {
            const int idx = idxs[k];
            SymSlotLayout& sl = slots[S[size_t(idx)].b];
            auto emit_one = [&](int32_t tok) -> bool {
                ++sl.produced;
                if (pge.count < 24) {
                    pge.entries[pge.count++] = {false, S[size_t(idx)].b, tok, 0, nullptr, 0.0};
                }
                const char* fin = is_eos_fn(session, tok) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : static_cast<long long>(sl.held.size()) + 2 > e0.max_context() ? "length"
                                  : nullptr;
                if (fin) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - sl.t0)
                                          .count();
                    if (pge.count < 24) {
                        pge.entries[pge.count++] = {true, S[size_t(idx)].b, 0, sl.produced, fin, ms};
                    }
                    sl.active = false;
                    return false;
                }
                return true;
            };
            sl.held.push_back(S[size_t(idx)].toks[0]);
            int kept = 1;
            int32_t t = e1->h_picks_[row_off].token;
            const bool alive0 = emit_one(t);
            if (alive0 && S[size_t(idx)].wlen == 2 && t == S[size_t(idx)].toks[1]) {
                sl.held.push_back(t);
                kept = 2;
                t = e1->h_picks_[row_off + 1].token;
                if (!emit_one(t)) all_alive = false;
            } else if (!alive0) {
                all_alive = false;
            }
            sl.next = t;
            out_kept[k] = kept;
            const int wlen = S[size_t(idx)].wlen;
            row_off += wlen;
            prof.record_window(wlen, kept);
        }
        prof.record_beat();
        if (!deferred) flush_emitted_group(pge);
        return all_alive;
    };

    std::vector<float> preload_emb_buf(8u * size_t(e0.n_embd_));
    auto preload_group_row0 = [&](int g, PackedRow0Preload& out) {
        out.valid = false;
        out.m = 0;
        if (!out.buf || out.e_row != size_t(e0.n_embd_)) return;
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        if (m <= 0 || m > 8) return;
        const int home = e0.bound_;
        struct RestoreBound {
            Engine& e;
            int h;
            ~RestoreBound() {
                if (e.bound_ != h) {
                    try { e.hold(h); } catch (...) {}
                }
            }
        } rb{e0, home};
        e0.end_read();
        const float scale = e0.embed_scale();
        const bool fast_no_hold = e0.images_.empty();
        for (int k = 0; k < m; ++k) {
            const int idx = idxs[size_t(k)];
            const int s = S[size_t(idx)].seq;
            const int32_t tok = slots[S[size_t(idx)].b].next;
            float* dst = out.buf + size_t(k) * out.e_row;
            int64_t pos_k = 0;
            if (fast_no_hold && seq_images_ref(&e0, s).empty()) {
                pos_k = seq_pos_ref(&e0, s);
                if (tok < 0 || tok >= e0.n_vocab_) return;
                e0.embed(tok, dst);
                if (scale != 1.f) {
                    for (size_t c = 0; c < out.e_row; ++c) dst[c] *= scale;
                }
            } else {
                e0.hold(s);
                pos_k = e0.pos_;
                if (tok < 0 || tok >= e0.n_vocab_ || e0.image_at(pos_k)) {
                    return;
                }
                if (!e0.input(tok, pos_k, dst) && scale != 1.f) {
                    for (size_t c = 0; c < out.e_row; ++c) dst[c] *= scale;
                }
            }
            out.toks[k] = tok;
            out.pos[k] = pos_k;
        }
        out.m = m;
        out.valid = true;
    };

    auto launch_grp_stage0 = [&](int g, int mb_slot, int prev_mb,
                                 const PackedRow0Preload* preload = nullptr) -> bool {
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        int seqs[8];
        const int32_t* toks[8];
        int wlens[8];
        float* snaps[8];
        uint8_t slot_parity[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < m; ++k) {
            const auto& ps = S[size_t(idxs[size_t(k)])];
            seqs[k] = ps.seq;
            toks[k] = ps.toks;
            wlens[k] = ps.wlen;
            snaps[k] = ps.snap0;
            slot_parity[k] = ps.parity0;
        }
        const auto timing = prof.time(bp::Host::st0_enq);
        return prof.gpu(bp::Gpu::st0, [&] {
            return sym_pp_packed_mtp_stage0(&e0, seqs, toks, wlens, snaps, m, mb_slot, prev_mb, preload,
                                            use_dparity_pp ? slot_parity : nullptr);
        });
    };

    auto launch_grp_stage1 = [&](int g, int mb_slot) {
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        int seqs[8];
        const int32_t* toks[8];
        int wlens[8];
        float* snaps[8];
        uint8_t slot_parity[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < m; ++k) {
            const auto& ps = S[size_t(idxs[size_t(k)])];
            seqs[k] = ps.seq;
            toks[k] = ps.toks;
            wlens[k] = ps.wlen;
            snaps[k] = ps.snap1;
            slot_parity[k] = ps.parity1;
        }
        const auto* hits = prof.tracing() ? &sym_pp_tel().graph_hit[1] : nullptr;
        const auto before = hits ? hits->load(std::memory_order_relaxed) : 0;
        const bool ok = prof.gpu(bp::Gpu::st1, [&] {
            return sym_pp_packed_mtp_stage1(e1, seqs, toks, wlens, snaps, m, mb_slot,
                                            use_dparity_pp ? slot_parity : nullptr);
        });
        // Stage 0 already advanced the recurrent state and sent a DMA frame.
        // The snapshot is after row 0, not before this window. Never retry it.
        if (!ok) {
            std::fprintf(stderr, "[herd-sym-pp] packed verify failed after GPU0 submission (group %d)\n", g);
            std::abort();
        }
        if (hits) prof.trace_stage1(g, mb_slot, wlens, m, hits->load(std::memory_order_relaxed) - before);
    };

    // Helper: batch-draft a group.
    // Wave M4-E1 + M10-C: Execute ONE Batched Multi-Row blk.40 Whole-Draft Graph ('DRBT') with
    // isolated at_slot [4..5] & h_r_ [12..19], enqueue stage1(g_nxt) immediately behind ev_dr (0 stall!),
    // run on_gpu1_queued (GPU0 keep0 + deferred stdout flush) overlapped with GPU1 compute BEFORE
    // cudaEventSynchronize(ev_dr), and collect all guesses in ONE lightweight sync.
    void* dr_picks_d_raw = nullptr;
    void* dr_picks_h_raw = nullptr;
    int dr_picks_cap = 0;
    const bool have_ded_dr_picks = gm::sym_pp_draft_picks_buf(&dr_picks_d_raw, &dr_picks_h_raw, &dr_picks_cap);
    auto* ded_d_picks = static_cast<strata::poly::Likeliest*>(dr_picks_d_raw);
    auto* ded_h_picks = static_cast<strata::poly::Likeliest*>(dr_picks_h_raw);

    auto flush_pending_drwb = [&](int g, PendingDrwbMerge* p, bool defer_hn_copy) {
        if (!p || !p->deferred || p->hit_n <= 0) return;
        cudaSetDevice(1);
        const auto& idxs = grp[g];
        // Rewind seq_pos_ref to pos_old (= hit_pos - 1) so sym_pp_draft_rows_batch / draft_rows commits
        // at exact pos_old + 1 == p->hit_pos[j], then restore to pos_old + 2!
        int64_t saved_pos[8]{};
        for (int j = 0; j < p->hit_n; ++j) {
            const int s = p->hit_seqs[j];
            saved_pos[j] = seq_pos_ref(e1, s);
            seq_pos_ref(e1, s) = p->hit_pos[j] - 1;
        }
        for (int c = 0; c < p->hit_n; c += 4) {
            const int cn = std::min(4, p->hit_n - c);
            const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                return sym_pp_draft_rows_batch(q4_1, p->hit_seqs + c, p->hit_tok1 + c, cn, defer_hn_copy);
            });
            if (ok) {
                prof.record_draft(bp::Draft::drwb);
                for (int j = 0; j < cn; ++j) {
                    S[size_t(idxs[size_t(p->hit_k[c + j])])].hn_off = defer_hn_copy ? 2 : 0;
                }
            } else {
                for (int j = 0; j < cn; ++j) {
                    const int idx = idxs[size_t(p->hit_k[c + j])];
                    const int s = p->hit_seqs[c + j];
                    e1->hold(s);
                    e1->draft_rows(S[size_t(idx)].toks, 1, 2);
                    S[size_t(idx)].hn_off = 0;
                }
            }
        }
        for (int j = 0; j < p->hit_n; ++j) {
            seq_pos_ref(e1, p->hit_seqs[j]) = saved_pos[j];
        }
        p->deferred = false;
        p->hit_n = 0;
    };

    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, int drbt_slot,
                                                bool do_draft, bool do_nxt,
                                                DeferredGroupStateRestore* defer_st1,
                                                PendingDrwbMerge* pending_drwb,
                                                auto&& on_gpu1_queued) {
        bool ran_hook = false;
        auto run_hook_once = [&]() {
            if (!ran_hook) {
                ran_hook = true;
                on_gpu1_queued();
            }
        };
        auto flush_defer_st1 = [&]() {
            if (!defer_st1 || defer_st1->n <= 0) return;
            cudaSetDevice(1);
            for (int di = 0; di < defer_st1->n; ++di) {
                const auto& it = defer_st1->items[di];
                if (it.bytes > 0 && it.dst && it.src) {
                    packed_check_cuda(cudaMemcpyAsync(it.dst, it.src, it.bytes, cudaMemcpyDeviceToDevice, st1),
                                      "commit deferred GPU1 state");
                }
            }
            defer_st1->n = 0;
        };
        const auto& idxs = grp[g_dr];
        const int m = int(idxs.size());
        const int dr_base = disjoint_dr_picks ? max_rows : 0;
        const int draft_chunk = std::min(2, m); // strictly <= 2 so host_slot & 1 never collides!
        if (!do_draft) {
            flush_pending_drwb(g_dr, pending_drwb, /*defer_hn_copy=*/false);
            for (int k = 0; k < m; ++k) flush_slot_hn_off(idxs[size_t(k)]);
            flush_defer_st1();
            if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
            run_hook_once();
            return;
        }

        // Fast path (Wave M4-E1 + M10-C + Wave N4-A + Wave X9-B + Wave X18-B): collect all guessable slots in group
        // and run ONE merged DRW2B (DRWB+DRBT, sub_m<=4), ONE batched DRBT (sub_m<=4), or 2-bank ping-pong DRBT (sub_m=5..8)!
        if (m >= 2 && have_ded_dr_picks && dr_picks_cap >= m) {
            int sub_idxs[8];
            int sub_seqs[8];
            int32_t sub_toks[8];
            int sub_hn_offs[8];
            int non_sub_idxs[8];
            int sub_m = 0;
            int non_sub_m = 0;
            bool any_deferred_hn = false;
            cudaSetDevice(1);
            for (int k = 0; k < m; ++k) {
                const int idx = idxs[size_t(k)];
                const int s = S[size_t(idx)].seq;
                const SymSlotLayout& sl = slots[S[size_t(idx)].b];
                const int64_t pos_k = seq_pos_ref(e1, s);
                if (can_guess_next(sl, s, pos_k)) {
                    sub_idxs[sub_m] = idx;
                    sub_seqs[sub_m] = s;
                    sub_toks[sub_m] = sl.next;
                    sub_hn_offs[sub_m] = S[size_t(idx)].hn_off;
                    if (sub_hn_offs[sub_m] != 0) any_deferred_hn = true;
                    ++sub_m;
                } else {
                    non_sub_idxs[non_sub_m++] = idx;
                }
            }
            // Wave X9-B: Try merged DRW2B (DRWB + DRBT in ONE graph) first when hit_n in [1..4] && sub_m in [2..4]!
            if (sub_m >= 2 && sub_m <= 4 && pending_drwb && pending_drwb->deferred && pending_drwb->hit_n <= 4 &&
                prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_rows_and_batch_fused_argmax(
                        q4_1, pending_drwb->hit_seqs, pending_drwb->hit_tok1, pending_drwb->hit_pos,
                        pending_drwb->hit_n, sub_seqs, sub_toks, sub_hn_offs, sub_m,
                        ded_d_picks, ded_h_picks, drbt_slot);
                })) {
                pending_drwb->deferred = false;
                pending_drwb->hit_n = 0;
                prof.record_draft(bp::Draft::drw2);
                for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                for (int j = 0; j < sub_m; ++j) {
                    const int s = sub_seqs[j];
                    seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                    seq_ahead_tok_ref(e1, s) = sub_toks[j];
                }
                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2B completion");
                flush_defer_st1();
                if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                run_hook_once();
                cudaSetDevice(1);
                wait_draft("wait DRW2B completion");
                for (int k = 0; k < m; ++k) {
                    const int idx = idxs[size_t(k)];
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = 0;
                    S[size_t(idx)].wlen = 1;
                }
                for (int j = 0; j < sub_m; ++j) {
                    const int idx = sub_idxs[j];
                    const int32_t gtok = ded_h_picks[j].token;
                    if (gtok >= 0) {
                        S[size_t(idx)].toks[1] = gtok;
                        S[size_t(idx)].wlen = 2;
                    }
                }
                return;
            }
            // Wave X21-C + Wave X20-A: For sub_m in [5..8] at B=16, FIRST try true single-pass DRW2B_R16
            // (all hit[0..hit_n-1] KV stored in Step 2 BEFORE any sub[0..sub_m-1] attend in Step 3 ->
            // single read of 198.7 MB lm_head + ~220 MB blk.40 MoE!). Seamlessly falls back to X20-A 2-bank
            // Poka-Yoke 2xDRW2B when disabled or rejected.
            if (sub_m > 4 && sub_m <= 8 && pending_drwb && pending_drwb->deferred &&
                pending_drwb->hit_n >= 1 && pending_drwb->hit_n <= 8) {
                // Wave X20-A S80 empirical fix: B=16 DRW2B creates up to 128+ distinct random hit-subset
                // graph keys; launch single-layer blk.40 eagerly to avoid LRU evictions of the 40-layer graph.
                if (prof.gpu(bp::Gpu::dr, [&] {
                        return sym_pp_draft_rows_and_batch_fused_argmax(
                            q4_1, pending_drwb->hit_seqs, pending_drwb->hit_tok1, pending_drwb->hit_pos,
                            pending_drwb->hit_n, sub_seqs, sub_toks, sub_hn_offs, sub_m,
                            ded_d_picks, ded_h_picks, drbt_slot, /*allow_graph=*/false);
                    })) {
                    pending_drwb->deferred = false;
                    pending_drwb->hit_n = 0;
                    prof.record_draft(bp::Draft::drw2);
                    for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                    for (int j = 0; j < sub_m; ++j) {
                        const int s = sub_seqs[j];
                        seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                        seq_ahead_tok_ref(e1, s) = sub_toks[j];
                    }
                    packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2B_R16 completion");
                    flush_defer_st1();
                    if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                    run_hook_once();
                    cudaSetDevice(1);
                    wait_draft("wait DRW2B_R16 completion");
                    for (int k = 0; k < m; ++k) {
                        const int idx = idxs[size_t(k)];
                        S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                        S[size_t(idx)].toks[1] = 0;
                        S[size_t(idx)].wlen = 1;
                    }
                    for (int j = 0; j < sub_m; ++j) {
                        const int idx = sub_idxs[j];
                        const int32_t gtok = ded_h_picks[j].token;
                        if (gtok >= 0) {
                            S[size_t(idx)].toks[1] = gtok;
                            S[size_t(idx)].wlen = 2;
                        }
                    }
                    return;
                }
                struct HitChunk {
                    int n = 0;
                    int seqs[4]{};
                    int32_t tok1[4]{};
                    int64_t pos[4]{};
                    int k[4]{};
                };
                HitChunk hc0{}, hc1{};
                int orphan_idx[8]{};
                int orphan_n = 0;
                for (int j = 0; j < pending_drwb->hit_n; ++j) {
                    const int hs = pending_drwb->hit_seqs[j];
                    int bucket = -1;
                    for (int u = 0; u < 4; ++u) {
                        if (sub_seqs[u] == hs) { bucket = 0; break; }
                    }
                    if (bucket < 0) {
                        for (int u = 4; u < sub_m; ++u) {
                            if (sub_seqs[u] == hs) { bucket = 1; break; }
                        }
                    }
                    if (bucket == 0 && hc0.n < 4) {
                        hc0.seqs[hc0.n] = hs;
                        hc0.tok1[hc0.n] = pending_drwb->hit_tok1[j];
                        hc0.pos[hc0.n]  = pending_drwb->hit_pos[j];
                        hc0.k[hc0.n]    = pending_drwb->hit_k[j];
                        ++hc0.n;
                    } else if (bucket == 1 && hc1.n < 4) {
                        hc1.seqs[hc1.n] = hs;
                        hc1.tok1[hc1.n] = pending_drwb->hit_tok1[j];
                        hc1.pos[hc1.n]  = pending_drwb->hit_pos[j];
                        hc1.k[hc1.n]    = pending_drwb->hit_k[j];
                        ++hc1.n;
                    } else {
                        orphan_idx[orphan_n++] = j;
                    }
                }
                for (int oi = 0; oi < orphan_n; ++oi) {
                    const int j = orphan_idx[oi];
                    HitChunk& dst = (hc0.n < 4) ? hc0 : hc1;
                    if (dst.n < 4) {
                        dst.seqs[dst.n] = pending_drwb->hit_seqs[j];
                        dst.tok1[dst.n] = pending_drwb->hit_tok1[j];
                        dst.pos[dst.n]  = pending_drwb->hit_pos[j];
                        dst.k[dst.n]    = pending_drwb->hit_k[j];
                        ++dst.n;
                    }
                }
                if (hc0.n + hc1.n == pending_drwb->hit_n) {
                    bool any_def0 = false;
                    for (int j = 0; j < 4; ++j) {
                        if (sub_hn_offs[j] != 0) any_def0 = true;
                    }
                    const bool c0_ok = prof.gpu(bp::Gpu::dr, [&] {
                        if (hc0.n >= 1) {
                            return sym_pp_draft_rows_and_batch_fused_argmax(
                                q4_1, hc0.seqs, hc0.tok1, hc0.pos, hc0.n,
                                sub_seqs, sub_toks, sub_hn_offs, 4,
                                ded_d_picks, ded_h_picks, drbt_slot, /*allow_graph=*/false);
                        }
                        return sym_pp_draft_batch_fused_argmax(
                            q4_1, sub_seqs, sub_toks, 4,
                            ded_d_picks, ded_h_picks, drbt_slot,
                            /*need_own=*/false, any_def0 ? sub_hn_offs : nullptr);
                    });
                    if (c0_ok) {
                        prof.record_draft(hc0.n >= 1 ? bp::Draft::drw2 : bp::Draft::drbt);
                        for (int j = 0; j < 4; ++j) {
                            const int s = sub_seqs[j];
                            seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                            seq_ahead_tok_ref(e1, s) = sub_toks[j];
                        }
                        const int c1 = sub_m - 4;
                        bool c1_ok = false;
                        if (c1 >= 2) {
                            bool any_def1 = false;
                            for (int j = 4; j < sub_m; ++j) {
                                if (sub_hn_offs[j] != 0) any_def1 = true;
                            }
                            c1_ok = prof.gpu(bp::Gpu::dr, [&] {
                                if (hc1.n >= 1) {
                                    return sym_pp_draft_rows_and_batch_fused_argmax(
                                        q4_1, hc1.seqs, hc1.tok1, hc1.pos, hc1.n,
                                        sub_seqs + 4, sub_toks + 4, sub_hn_offs + 4, c1,
                                        ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1, /*allow_graph=*/false);
                                }
                                return sym_pp_draft_batch_fused_argmax(
                                    q4_1, sub_seqs + 4, sub_toks + 4, c1,
                                    ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1,
                                    /*need_own=*/false, any_def1 ? (sub_hn_offs + 4) : nullptr);
                            });
                            if (c1_ok) {
                                prof.record_draft(hc1.n >= 1 ? bp::Draft::drw2 : bp::Draft::drbt);
                                pending_drwb->deferred = false;
                                pending_drwb->hit_n = 0;
                                for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                                for (int j = 4; j < sub_m; ++j) {
                                    const int s = sub_seqs[j];
                                    seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                                    seq_ahead_tok_ref(e1, s) = sub_toks[j];
                                }
                                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2Bx2 completion");
                                flush_defer_st1();
                                if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                                run_hook_once();
                                cudaSetDevice(1);
                                wait_draft("wait DRW2Bx2 completion");
                                for (int k = 0; k < m; ++k) {
                                    const int idx = idxs[size_t(k)];
                                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                                    S[size_t(idx)].toks[1] = 0;
                                    S[size_t(idx)].wlen = 1;
                                }
                                for (int j = 0; j < sub_m; ++j) {
                                    const int idx = sub_idxs[j];
                                    const int32_t gtok = ded_h_picks[j].token;
                                    if (gtok >= 0) {
                                        S[size_t(idx)].toks[1] = gtok;
                                        S[size_t(idx)].wlen = 2;
                                    }
                                }
                                return;
                            }
                        }
                        // Partial fallback / c1 == 1 (sub_m == 5): Chunk 0 already queued on st1.
                        // Commit any remaining hc1 hits losslessly, then finish sub[4..sub_m-1] single-slot!
                        if (hc1.n >= 1) {
                            int64_t saved_pos1[4]{};
                            for (int j = 0; j < hc1.n; ++j) {
                                const int s = hc1.seqs[j];
                                saved_pos1[j] = seq_pos_ref(e1, s);
                                seq_pos_ref(e1, s) = hc1.pos[j] - 1;
                            }
                            const bool ok_h1 = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows_batch(q4_1, hc1.seqs, hc1.tok1, hc1.n,
                                                               /*defer_hn_copy=*/false);
                            });
                            if (ok_h1) {
                                prof.record_draft(bp::Draft::drwb);
                                for (int j = 0; j < hc1.n; ++j) {
                                    S[size_t(idxs[size_t(hc1.k[j])])].hn_off = 0;
                                }
                            } else {
                                for (int j = 0; j < hc1.n; ++j) {
                                    const int idx = idxs[size_t(hc1.k[j])];
                                    e1->hold(hc1.seqs[j]);
                                    e1->draft_rows(S[size_t(idx)].toks, 1, 2);
                                    S[size_t(idx)].hn_off = 0;
                                }
                            }
                            for (int j = 0; j < hc1.n; ++j) {
                                seq_pos_ref(e1, hc1.seqs[j]) = saved_pos1[j];
                            }
                        }
                        pending_drwb->deferred = false;
                        pending_drwb->hit_n = 0;
                        for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                        for (int j = 4; j < sub_m; ++j) flush_slot_hn_off(sub_idxs[j]);
                        int32_t tail_toks[4] = {-1, -1, -1, -1};
                        for (int base = 4; base < sub_m; base += draft_chunk) {
                            const int end = std::min(sub_m, base + draft_chunk);
                            const bool is_last = (end >= sub_m);
                            uint8_t ok_flags[2] = {0, 0};
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return launch_draft_one(sub_idxs[j], dr_base + off, off & 1);
                                });
                                ok_flags[off] = ok ? 1u : 0u;
                                if (ok) prof.record_draft(bp::Draft::fallback);
                            }
                            cudaSetDevice(1);
                            packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2B+tail completion");
                            if (is_last) {
                                flush_defer_st1();
                                if (do_nxt && disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                            }
                            run_hook_once();
                            cudaSetDevice(1);
                            wait_draft("wait DRW2B+tail completion");
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                tail_toks[j - 4] = ok_flags[off] ? e1->h_picks_[dr_base + off].token : -1;
                            }
                            if (is_last && do_nxt && !disjoint_dr_picks) {
                                launch_grp_stage1(g_nxt, mb_nxt);
                            }
                        }
                        for (int k = 0; k < m; ++k) {
                            const int idx = idxs[size_t(k)];
                            S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                            S[size_t(idx)].toks[1] = 0;
                            S[size_t(idx)].wlen = 1;
                        }
                        for (int j = 0; j < 4; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = ded_h_picks[j].token;
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        for (int j = 4; j < sub_m; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = tail_toks[j - 4];
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        return;
                    }
                }
            }
            // Lossless fallback: commit any deferred DRWB hits BEFORE DRBT / single-slot draft!
            if (pending_drwb && pending_drwb->deferred) {
                flush_pending_drwb(g_dr, pending_drwb, /*defer_hn_copy=*/(sub_m >= 2));
                any_deferred_hn = false;
                for (int j = 0; j < sub_m; ++j) {
                    sub_hn_offs[j] = S[size_t(sub_idxs[j])].hn_off;
                    if (sub_hn_offs[j] != 0) any_deferred_hn = true;
                }
            }
            // Poka-yoke: slots NOT entering DRBT must restore hn_[0] before next stage1/draft_rows(0,1)!
            for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
            if (sub_m >= 2 && sub_m <= 4 && prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m,
                                                          ded_d_picks, ded_h_picks, drbt_slot,
                                                          /*need_own=*/false,
                                                          any_deferred_hn ? sub_hn_offs : nullptr);
                })) {
                prof.record_draft(bp::Draft::drbt);
                // Record ahead_pos_/ahead_tok_ per drafted seq so keep_slot_gpu1 hits first=1 (0 duplicate draft_rows!).
                for (int j = 0; j < sub_m; ++j) {
                    const int s = sub_seqs[j];
                    seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                    seq_ahead_tok_ref(e1, s) = sub_toks[j];
                }
                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBT completion");
                flush_defer_st1();
                // ded_d_picks / ded_h_picks are 100% disjoint from e1->d_picks_/h_picks_ -> launch stage1(g_nxt) immediately!
                if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                // Hide GPU0 keep_slot_gpu0 + deferred stdout flush + row0 preload inside GPU1 DRBT+stage1 compute window!
                run_hook_once();
                cudaSetDevice(1);
                wait_draft("wait DRBT completion");
                for (int k = 0; k < m; ++k) {
                    const int idx = idxs[size_t(k)];
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = 0;
                    S[size_t(idx)].wlen = 1;
                }
                for (int j = 0; j < sub_m; ++j) {
                    const int idx = sub_idxs[j];
                    const int32_t gtok = ded_h_picks[j].token;
                    if (gtok >= 0) {
                        S[size_t(idx)].toks[1] = gtok;
                        S[size_t(idx)].wlen = 2;
                    }
                }
                return;
            }
            // Wave X18-B: 2-bank ping-pong DRBT for sub_m in [5..8] (drbt_slot for [0..3], drbt_slot^1 for [4..sub_m-1])!
            // Both banks use disjoint h_r_[12..15]/[16..19], host_at[4]/[5], d_drbt_hptrs[0]/[1], and ded_d_picks[0..3]/[4..7].
            if (sub_m > 4) {
                bool any_def0 = false;
                for (int j = 0; j < 4; ++j) {
                    if (sub_hn_offs[j] != 0) any_def0 = true;
                }
                const bool drbt0_ok = prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, 4,
                                                          ded_d_picks, ded_h_picks, drbt_slot,
                                                          /*need_own=*/false,
                                                          any_def0 ? sub_hn_offs : nullptr);
                });
                if (drbt0_ok) {
                    prof.record_draft(bp::Draft::drbt);
                    for (int j = 0; j < 4; ++j) {
                        const int s = sub_seqs[j];
                        seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                        seq_ahead_tok_ref(e1, s) = sub_toks[j];
                    }
                    const int c1 = sub_m - 4;
                    if (c1 >= 2) {
                        bool any_def1 = false;
                        for (int j = 4; j < sub_m; ++j) {
                            if (sub_hn_offs[j] != 0) any_def1 = true;
                        }
                        const bool drbt1_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs + 4, sub_toks + 4, c1,
                                                                  ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1,
                                                                  /*need_own=*/false,
                                                                  any_def1 ? (sub_hn_offs + 4) : nullptr);
                        });
                        if (drbt1_ok) {
                            prof.record_draft(bp::Draft::drbt);
                            for (int j = 4; j < sub_m; ++j) {
                                const int s = sub_seqs[j];
                                seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                                seq_ahead_tok_ref(e1, s) = sub_toks[j];
                            }
                            packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBTx2 completion");
                            flush_defer_st1();
                            if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                            run_hook_once();
                            cudaSetDevice(1);
                            wait_draft("wait DRBTx2 completion");
                            for (int k = 0; k < m; ++k) {
                                const int idx = idxs[size_t(k)];
                                S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                                S[size_t(idx)].toks[1] = 0;
                                S[size_t(idx)].wlen = 1;
                            }
                            for (int j = 0; j < sub_m; ++j) {
                                const int idx = sub_idxs[j];
                                const int32_t gtok = ded_h_picks[j].token;
                                if (gtok >= 0) {
                                    S[size_t(idx)].toks[1] = gtok;
                                    S[size_t(idx)].wlen = 2;
                                }
                            }
                            return;
                        }
                        // Partial fallback: chunk 0 already queued on st1; run remaining sub[4..sub_m-1] single-slot!
                        for (int j = 4; j < sub_m; ++j) flush_slot_hn_off(sub_idxs[j]);
                        int32_t tail_toks[4] = {-1, -1, -1, -1};
                        for (int base = 4; base < sub_m; base += draft_chunk) {
                            const int end = std::min(sub_m, base + draft_chunk);
                            const bool is_last = (end >= sub_m);
                            uint8_t ok_flags[2] = {0, 0};
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return launch_draft_one(sub_idxs[j], dr_base + off, off & 1);
                                });
                                ok_flags[off] = ok ? 1u : 0u;
                                if (ok) prof.record_draft(bp::Draft::fallback);
                            }
                            cudaSetDevice(1);
                            packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBT+tail completion");
                            if (is_last) {
                                flush_defer_st1();
                                if (do_nxt && disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                            }
                            run_hook_once();
                            cudaSetDevice(1);
                            wait_draft("wait DRBT+tail completion");
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                tail_toks[j - 4] = ok_flags[off] ? e1->h_picks_[dr_base + off].token : -1;
                            }
                            if (is_last && do_nxt && !disjoint_dr_picks) {
                                launch_grp_stage1(g_nxt, mb_nxt);
                            }
                        }
                        for (int k = 0; k < m; ++k) {
                            const int idx = idxs[size_t(k)];
                            S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                            S[size_t(idx)].toks[1] = 0;
                            S[size_t(idx)].wlen = 1;
                        }
                        for (int j = 0; j < 4; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = ded_h_picks[j].token;
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        for (int j = 4; j < sub_m; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = tail_toks[j - 4];
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        return;
                    } else {
                        // c1 == 1 (sub_m == 5): 4-slot DRBT + 1 single-slot tail in one ev_dr sync!
                        flush_slot_hn_off(sub_idxs[4]);
                        const bool tail_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return launch_draft_one(sub_idxs[4], dr_base, 0);
                        });
                        if (tail_ok) prof.record_draft(bp::Draft::fallback);
                        cudaSetDevice(1);
                        packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBT+1 completion");
                        flush_defer_st1();
                        if (do_nxt && disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                        run_hook_once();
                        cudaSetDevice(1);
                        wait_draft("wait DRBT+1 completion");
                        for (int k = 0; k < m; ++k) {
                            const int idx = idxs[size_t(k)];
                            S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                            S[size_t(idx)].toks[1] = 0;
                            S[size_t(idx)].wlen = 1;
                        }
                        for (int j = 0; j < 4; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = ded_h_picks[j].token;
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        if (tail_ok) {
                            const int32_t gtok = e1->h_picks_[dr_base].token;
                            if (gtok >= 0) {
                                S[size_t(sub_idxs[4])].toks[1] = gtok;
                                S[size_t(sub_idxs[4])].wlen = 2;
                            }
                        }
                        if (do_nxt && !disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                        return;
                    }
                }
            }
        }

        flush_pending_drwb(g_dr, pending_drwb, /*defer_hn_copy=*/false);
        // Non-DRBT fallback: restore hn_[0] on every slot in group before single-slot launch_draft_one!
        for (int k = 0; k < m; ++k) flush_slot_hn_off(idxs[size_t(k)]);
        for (int base = 0; base < m; base += draft_chunk) {
            const int end = std::min(m, base + draft_chunk);
            const bool is_last = (end >= m);
            uint8_t ok_flags[2] = {0, 0};
            bool any_ok = false;
            for (int k = base; k < end; ++k) {
                const int off = k - base;
                const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                    return launch_draft_one(idxs[size_t(k)], dr_base + off, off & 1);
                });
                ok_flags[off] = ok ? 1u : 0u;
                if (ok) prof.record_draft(bp::Draft::fallback);
                any_ok = any_ok || ok;
            }
            if (any_ok) {
                cudaSetDevice(1);
                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record draft chunk completion");
            }
            if (is_last) {
                flush_defer_st1();
            }
            // On the final chunk, if draft uses disjoint pick slots [max_rows..max_rows+1],
            // immediately enqueue stage1(g_nxt) behind ev_dr so GPU1 NEVER waits for host sync!
            if (is_last && do_nxt && disjoint_dr_picks) {
                launch_grp_stage1(g_nxt, mb_nxt);
            }
            // Run GPU0 keep0 + stdout flush + row0 preload BEFORE ev_dr sync and BEFORE S[idx].wlen is overwritten!
            run_hook_once();
            if (any_ok) {
                cudaSetDevice(1);
                wait_draft("wait draft chunk completion");
            }
            for (int k = base; k < end; ++k) {
                const int off = k - base;
                const int idx = idxs[size_t(k)];
                const int32_t gtok = ok_flags[off] ? e1->h_picks_[dr_base + off].token : -1;
                S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                S[size_t(idx)].toks[1] = (gtok >= 0) ? gtok : 0;
                S[size_t(idx)].wlen = (gtok >= 0) ? 2 : 1;
            }
            if (is_last && do_nxt && !disjoint_dr_picks) {
                launch_grp_stage1(g_nxt, mb_nxt);
            }
        }
        flush_defer_st1();
        run_hook_once();
    };

    try {
        // Prime: draft initial guesses for all n_groups (2..4) groups covering all N slots!
        cudaSetDevice(1);
        e1->end_read();
        auto noop_hook = []() {};
        for (int g = 0; g < n_groups; ++g) {
            const int g_dummy_nxt = (g + 1) % n_groups;
            draft_group_and_maybe_launch_nxt(g, g_dummy_nxt, g_dummy_nxt & 1, /*drbt_slot=*/g & 1,
                                             /*do_draft=*/true, /*do_nxt=*/false, nullptr, nullptr, noop_hook);
        }

        // Prime Beat 0: GPU0 runs Grp[0](mb=0) -> GPU1 runs Grp[0](mb=0) CONCURRENTLY with GPU0 running Grp[1](mb=1)!
        if (!launch_grp_stage0(0, 0, -1)) return false;
        launch_grp_stage1(0, 0);
        prof.trace_event("prime_submitted", 0);
        if (!launch_grp_stage0(1, 1, 0)) {
            cudaSetDevice(1);
            verify_group(0, "wait prime group 0 verification");
            std::vector<int> k0;
            (void)emit_group(0, k0);
            keep_group_gpu1(0, k0);
            flush_all_hn_offs();
            cudaSetDevice(0);
            for (size_t k = 0; k < grp[0].size(); ++k) {
                const int idx = grp[0][k];
                const int prev_wl = S[size_t(idx)].wlen;
                keep_slot_gpu0(idx, k0[k], prev_wl);
            }
            cudaSetDevice(1);
            packed_check_cuda(cudaStreamSynchronize(st1), "finish prime group 0 GPU1 keep");
            cudaSetDevice(0);
            packed_check_cuda(cudaStreamSynchronize(st0), "finish prime group 0 GPU0 keep");
            finish_profile();
            return true;
        }

        int cur = 0;
        int nxt = 1;
        int mb_cur = 0;
        int mb_nxt = 1;
        const int max_beats = std::max(1, burst * n_groups - 1);

        // Steady Multi-Group (2..4 groups, N=4..16) Packed Tik-Tok Beats:
        // GPU1 runs [keep1(cur) + draft(cur) -> stage1(nxt, mb_nxt)] CONCURRENTLY with
        // GPU0 [keep0(cur) + preload(enq) + stage0(enq, mb_cur)], where enq = (nxt + 1) % n_groups!
        for (int beat = 0; beat < max_beats; ++beat) {
            const auto timing = prof.steady_beat();
            cudaSetDevice(1);
            verify_group(cur, "wait steady beat verification");

            PendingGroupEmit pending_emit{};
            struct PendingGroupEmitFlushGuard {
                PendingGroupEmit& pge;
                decltype(flush_emitted_group)& fn;
                ~PendingGroupEmitFlushGuard() {
                    // A failed hand-off may have advanced only one card.
                    if (std::uncaught_exceptions() == 0) fn(pge);
                }
            } pge_guard{pending_emit, flush_emitted_group};

            int prev_wlens[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            for (size_t k = 0; k < grp[cur].size(); ++k) {
                prev_wlens[k] = S[size_t(grp[cur][k])].wlen;
            }

            std::vector<int> kept_cur;
            const bool cur_all_alive = emit_group(cur, kept_cur, &pending_emit);

            const int enq = (nxt + 1) % n_groups;
            bool cur_can_continue = cur_all_alive && (beat + 1 < max_beats);
            DeferredGroupStateRestore defer_st1{};
            PendingDrwbMerge pending_drwb{};
            // Wave N4-A + Wave X9-B: Defer hn_ copy2 & DRWB hits strictly when cur_can_continue
            // (immediately consumed by merged DRW2B / DRBT below; flushed losslessly on any fallback!).
            keep_group_gpu1(cur, kept_cur, &defer_st1, /*defer_hn_copy=*/cur_can_continue,
                            cur_can_continue ? &pending_drwb : nullptr);
            for (size_t k = 0; k < grp[cur].size(); ++k) {
                const int idx = grp[cur][k];
                const int s = S[size_t(idx)].seq;
                const int64_t pos_k = seq_pos_ref(e1, s);
                const SymSlotLayout& sl = slots[S[size_t(idx)].b];
                if (!sl.active || sl.stop || pos_k + 1 > e1->opt_.max_context || seq_image_at(e1, s, pos_k)) {
                    cur_can_continue = false;
                }
            }
            if (cur_can_continue && enq != cur) {
                for (size_t k = 0; k < grp[enq].size(); ++k) {
                    const int idx = grp[enq][k];
                    const int s = S[size_t(idx)].seq;
                    const int64_t pos_k = seq_pos_ref(e1, s);
                    const SymSlotLayout& sl = slots[S[size_t(idx)].b];
                    if (!sl.active || sl.stop || pos_k + 1 > e1->opt_.max_context || seq_image_at(e1, s, pos_k)) {
                        cur_can_continue = false;
                    }
                }
            }
            if (!cur_can_continue) {
                flush_pending_drwb(cur, &pending_drwb, /*defer_hn_copy=*/false);
                for (int idx : grp[cur]) flush_slot_hn_off(idx);
            }

            PackedRow0Preload preload_enq{};
            preload_enq.buf = preload_emb_buf.data();
            preload_enq.e_row = size_t(e0.n_embd_);
            draft_group_and_maybe_launch_nxt(
                cur, nxt, mb_nxt, mb_cur & 1, cur_can_continue, /*do_nxt=*/true, &defer_st1, &pending_drwb, [&]() {
                    cudaSetDevice(0);
                    for (size_t k = 0; k < grp[cur].size(); ++k) {
                        keep_slot_gpu0(grp[cur][k], kept_cur[k], prev_wlens[k]);
                    }
                    flush_emitted_group(pending_emit);
                    if (cur_can_continue) {
                        preload_group_row0(enq, preload_enq);
                    }
                });
            if (pending_drwb.deferred) {
                flush_pending_drwb(cur, &pending_drwb, /*defer_hn_copy=*/false);
            }
            if (defer_st1.n > 0) {
                cudaSetDevice(1);
                for (int di = 0; di < defer_st1.n; ++di) {
                    const auto& it = defer_st1.items[di];
                    if (it.bytes > 0 && it.dst && it.src) {
                        packed_check_cuda(cudaMemcpyAsync(it.dst, it.src, it.bytes, cudaMemcpyDeviceToDevice, st1),
                                      "commit deferred GPU1 state");
                    }
                }
                defer_st1.n = 0;
            }

            if (!cur_can_continue) {
                // Drain in-flight Grp[nxt] cleanly below!
                cur = nxt;
                break;
            }

            if (!launch_grp_stage0(enq, mb_cur, mb_nxt, &preload_enq)) {
                cur = nxt;
                break;
            }
            cur = nxt;
            nxt = enq;
            std::swap(mb_cur, mb_nxt);
        }

        // Final Drain: settle in-flight Grp[cur] on both GPUs so e0 & e1 are 100% position/state synchronized!
        cudaSetDevice(1);
        verify_group(cur, "wait final drain verification");
        std::vector<int> kept_fin;
        (void)emit_group(cur, kept_fin);
        keep_group_gpu1(cur, kept_fin, nullptr, /*defer_hn_copy=*/false);
        flush_all_hn_offs();
        cudaSetDevice(0);
        for (size_t k = 0; k < grp[cur].size(); ++k) {
            const int idx = grp[cur][k];
            const int prev_wl = S[size_t(idx)].wlen;
            keep_slot_gpu0(idx, kept_fin[k], prev_wl);
        }
        if (use_dparity_pp) {
            // Wave X11-A: Idempotent bank-0 re-homing so external state_ holds latest committed state on exit.
            cudaSetDevice(1);
            for (int idx = 0; idx < N; ++idx) {
                auto& ps = S[size_t(idx)];
                if (ps.parity1 != 0 && e1->rec_n_ > 0 && ps.snap1) {
                    packed_check_cuda(cudaMemcpyAsync(seq_state_ptr(e1, ps.seq), ps.snap1,
                                                      size_t(e1->rec_n_) * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, st1), "rehome GPU1 parity");
                    ps.parity1 = 0;
                }
            }
            cudaSetDevice(0);
            for (int idx = 0; idx < N; ++idx) {
                auto& ps = S[size_t(idx)];
                if (ps.parity0 != 0 && e0.rec_n_ > 0 && ps.snap0) {
                    packed_check_cuda(cudaMemcpyAsync(seq_state_ptr(&e0, ps.seq), ps.snap0,
                                                      size_t(e0.rec_n_) * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, st0), "rehome GPU0 parity");
                    ps.parity0 = 0;
                }
            }
        }
        cudaSetDevice(1);
        packed_check_cuda(cudaStreamSynchronize(st1), "finish final drain GPU1 keep");
        cudaSetDevice(0);
        packed_check_cuda(cudaStreamSynchronize(st0), "finish final drain GPU0 keep");
        finish_profile();
        return true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[herd-sym-pp] packed verify/commit failed: %s\n", ex.what());
        std::abort();
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] packed verify/commit failed\n");
        std::abort();
    }
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    // Wave M3 (O-13b): For N >= 4, dispatch 2-Group Packed Batch-MTP Tik-Tok first (before single-stream
    // SAW4 prepare_single!) so B=4 (2x2) and B=8 (2x4) amortize weights + 199 MiB lm_head across the group!
    if (active_b.size() >= 4 && musa_sym_pp_bgen_mtp_packed_tiktok(e0, session, slots, active_b, is_eos_fn)) {
        return true;
    }
    const int burst = sym_tiktok_burst();
    const int N = int(active_b.size());
    if (N < 2 ||
        burst <= 0 || !sym_pp_can_take_pair(&e0, 2)) {
        return false;
    }
    strata::poly::Engine* e1 = e0.next_.get();
    if (!e1 || e0.draft_ || !e1->draft_ || !e1->hn_ || !e1->d_picks_ || !e1->h_picks_ ||
        e0.opt_.window < 2 || e1->opt_.window < 2 ||
        e0.card_rows() < 2 * e0.n_used_ || e1->card_rows() < 2 * e1->n_used_ ||
        e0.wlogits_rows_ < 2 || e1->wlogits_rows_ < 3) {
        return false;
    }
    if ((e0.rec_n_ > 0 && !e0.step_snap_) || (e1->rec_n_ > 0 && !e1->step_snap_)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        if (sym_batch_mtp_map().count(&e0) != 0) return false;
    }

    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[2] = {0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        int32_t diag_top4[4] = {-1, -1, -1, -1};
        bool diag_has_top4 = false;
        int diag_total = 0;
        int diag_hit[4] = {0, 0, 0, 0};
    };
    auto seq_has_image = [&](int s, int64_t row) noexcept -> bool {
        if (s == e0.bound_) return e0.image_at(row) != nullptr;
        for (const auto& im : e0.seqs_[size_t(s)].images) {
            if (row >= im.at && row < im.at + im.n) return true;
        }
        return false;
    };

    constexpr int dr0_dst = 2;

    std::vector<TikMtpSlot> S(static_cast<size_t>(N));
    for (int idx = 0; idx < N; ++idx) {
        const int b = active_b[size_t(idx)];
        const int s = b + 1;
        if (s < 0 || s >= e0.sequences() || s >= e1->sequences()) return false;
        const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        if (p0 != p1 || p0 + 2 > e0.opt_.max_context || p1 + 2 > e1->opt_.max_context ||
            seq_has_image(s, p0) || seq_has_image(s, p0 + 1)) {
            return false;
        }
        S[size_t(idx)].b = b;
        S[size_t(idx)].seq = s;
        S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? (e0.step_snap_ + size_t(s) * size_t(e0.rec_n_)) : nullptr;
        S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? (e1->step_snap_ + size_t(s) * size_t(e1->rec_n_)) : nullptr;
        S[size_t(idx)].snap_key = 0x100 + s;
    }

    // Wave M2 (SAW4 hot_tail coherence Defect B): Before entering single-stream Graph capture/replay,
    // restore [pos & ~63, pos) from Cold SAW4 into hot_k/hot_v on both GPUs for any slot last updated by q4rows.
    if (herd_q4_hot_tail_prepare_single) {
        for (int idx = 0; idx < N; ++idx) {
            const int s = S[size_t(idx)].seq;
            const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
            const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
            herd_q4_hot_tail_prepare_single(&e0, s, p0);
            herd_q4_hot_tail_prepare_single(e1, s, p1);
        }
    }

    const bool prev_rec0 = std::exchange(e0.recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0.bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    cudaEvent_t ev_dr = nullptr;
    if (N == 2) {
        cudaSetDevice(1);
        if (cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            e0.recorded_ = e0.recorded_ || prev_rec0;
            e1->recorded_ = e1->recorded_ || prev_rec1;
            cudaSetDevice(prev_dev);
            return false;
        }
    }

    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);

    struct CleanupGuard {
        strata::poly::Engine* e0p;
        strata::poly::Engine* e1p;
        int h0, h1, pdev;
        bool pr0, pr1;
        cudaEvent_t ev;
        ~CleanupGuard() {
            cudaSetDevice(1);
            if (ev) (void)cudaEventDestroy(ev);
            try { e1p->hold(h1); } catch (...) {}
            cudaSetDevice(0);
            try { e0p->hold(h0); } catch (...) {}
            e0p->recorded_ = e0p->recorded_ || pr0;
            e1p->recorded_ = e1p->recorded_ || pr1;
            cudaSetDevice(pdev);
        }
    } cg{&e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1, ev_dr};
    size_t lds_b = 0;
    void* lds = imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));

    auto can_guess_next = [&](const SymSlotLayout& sl, int64_t pos) noexcept -> bool {
        return sl.active && !sl.stop &&
               (sl.produced + 1 < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + 3 <= e0.max_context()) &&
               (pos + 2 <= e0.opt_.max_context) &&
               !e1->image_at(pos) && !e1->image_at(pos + 1);
    };

    namespace bp = gm::bgen_prof;
    bp::BgenBurstProfile prof(N == 2 ? "b2_g1" : "ring", N, bp::level(), bp::trace_enabled());
    auto stage0_with_profile = [&](auto&& launch) {
        const auto timing = prof.time(bp::Host::st0_enq);
        return prof.gpu(bp::Gpu::st0, launch);
    };
    auto stage1_with_profile = [&](int idx, int mailbox, auto&& launch) {
        const auto* hits = prof.tracing() ? &sym_pp_tel().graph_hit[1] : nullptr;
        const auto before = hits ? hits->load(std::memory_order_relaxed) : 0;
        const bool ok = prof.gpu(bp::Gpu::st1, launch);
        if (ok && hits) {
            prof.trace_stage1(idx, mailbox, &S[size_t(idx)].wlen, 1,
                              hits->load(std::memory_order_relaxed) - before);
        }
        return ok;
    };
    auto wait_native_draft = [&] {
        const auto rc = prof.host(bp::Host::wait_dr, [&] { return cudaEventSynchronize(ev_dr); });
        bgen_check_cuda(rc, "wait for native draft pick");
    };
    auto finish_profile = [&] {
        bgen_check_cuda(cudaSetDevice(1), "select GPU1 for final commit");
        bgen_check_cuda(cudaStreamSynchronize(st1), "finish final GPU1 commit");
        bgen_check_cuda(cudaSetDevice(0), "select GPU0 for final commit");
        bgen_check_cuda(cudaStreamSynchronize(st0), "finish final GPU0 commit");
        prof.trace_event("final_drain_completed");
        prof.emit_summary();
#if defined(__MUSA_BUILD__)
        gm::imma_gr_graph_prof_dump(0, st0);
        gm::imma_gr_graph_prof_dump(1, st1);
        if (musa_mtp_topk_diag_enabled()) {
            int tot_all = 0;
            int hit_all[4] = {0, 0, 0, 0};
            std::fprintf(stderr, "[x70-topk-diag]");
            for (int i = 0; i < N; ++i) {
                const auto& st = S[size_t(i)];
                tot_all += st.diag_total;
                for (int k = 0; k < 4; ++k) hit_all[k] += st.diag_hit[k];
                const double d = st.diag_total > 0 ? (100.0 / double(st.diag_total)) : 0.0;
                std::fprintf(stderr, " slot%d(n=%d top1=%.2f%% top2=%.2f%% top3=%.2f%% top4=%.2f%%)",
                             st.b, st.diag_total, st.diag_hit[0] * d, st.diag_hit[1] * d,
                             st.diag_hit[2] * d, st.diag_hit[3] * d);
            }
            const double da = tot_all > 0 ? (100.0 / double(tot_all)) : 0.0;
            std::fprintf(stderr, " | all(n=%d top1=%.2f%% top2=%.2f%% top3=%.2f%% top4=%.2f%%)\n",
                         tot_all, hit_all[0] * da, hit_all[1] * da, hit_all[2] * da, hit_all[3] * da);
            std::fflush(stderr);
        }
#endif
    };

    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (!can_guess_next(sl, e1->pos_)) return false;
        e1->cover(e1->pos_ + 1);
        const bool submitted = prof.gpu(bp::Gpu::dr, [&] {
            const bool fused_ok = (q4_1 && sym_pp_draft_step_fused_argmax(
                q4_1, sl.next, /*i=*/0, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                dst_off, host_slot, /*split_blocks=*/0, /*need_own=*/false));
            if (!fused_ok) {
#if defined(__MUSA_BUILD__)
                if (musa_mtp_topk_diag_enabled()) {
                    int32_t *d_top4 = nullptr, *h_top4 = nullptr;
                    if (musa_mtp_topk_diag_buffers(1, &d_top4, &h_top4) && d_top4 && h_top4) {
                        (void)cudaMemsetAsync(d_top4, 0xFF, 4 * sizeof(int32_t), st1);
                        (void)cudaMemcpyAsync(h_top4, d_top4, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, st1);
                    }
                }
#endif
                e1->draft_step(sl.next, 0);
                if (!(lds && likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + dst_off,
                                                 lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                    strata::poly::likeliest(e1->logits_, dr, e1->d_picks_ + dst_off, e1->st_);
                }
                bgen_check_cuda(cudaMemcpyAsync(e1->h_picks_ + dst_off, e1->d_picks_ + dst_off,
                                                sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1), "copy native draft pick");
            }
            return true;
        });
        if (submitted) prof.record_draft(bp::Draft::fallback);
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = sl.next;
        if (ev_mark) bgen_check_cuda(cudaEventRecord(ev_mark, st1), "record native draft completion");
        return true;
    };

    auto keep_gpu0 = [&](int idx, int kept) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(0);
        e0.hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                const float* snap_src = S[size_t(idx)].snap0 + size_t(kept - 1) * size_t(e0.rec_n_);
                bgen_check_cuda(cudaMemcpyAsync(e0.state_, snap_src, size_t(e0.rec_n_) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, st0), "restore GPU0 snapshot");
            }
            e0.on_keep_truncate(e0.pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        e0.on_keep(e0.pos_, kept);
        e0.on_after_keep(e0.pos_ + kept);
        e0.pos_ += kept;
        e0.ahead_pos_ = -1;
        e0.stats_.tokens += kept;
        e0.win_ = 0;
    };

    // Wave M10-R3a: Defer 13-layer main GDN state_ D2D restore past ev_dr on B=2 miss beats.
    struct DeferredStateRestore {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
    };

    auto keep_gpu1 = [&](int idx, int kept, DeferredStateRestore* defer_state = nullptr) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                if (defer_state) {
                    defer_state->dst = e1->state_;
                    defer_state->src = snap_src;
                    defer_state->bytes = size_t(e1->rec_n_) * sizeof(float);
                } else {
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 snapshot");
                }
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[size_t(idx)].toks, first, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    // Wave M5-A1 + M10-F + CDM-13A + X13-A: Split pure-memory token bookkeeping from stdout printf/fflush (up to wlen=8 tokens).
    struct PendingEmit {
        int b = 0;
        int n_toks = 0;
        int32_t toks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const char* fin = nullptr;
        long long fin_produced = 0;
        double fin_ms = 0.0;
        bool flushed = true;
    };

    auto flush_emitted_tokens = [&](PendingEmit& pe) {
        if (pe.flushed) return;
        for (int i = 0; i < pe.n_toks; ++i) {
            std::printf("BT %d %d\n", pe.b, int(pe.toks[i]));
        }
        if (pe.fin) {
            std::printf("BDONE %d %lld %s %.1f\n", pe.b, pe.fin_produced, pe.fin, pe.fin_ms);
        }
        std::fflush(stdout);
        pe.flushed = true;
        prof.trace_event("stdout_flushed");
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        const auto timing = prof.time(bp::Host::emit_keep);
        PendingEmit local_pe{};
        PendingEmit& pe = deferred ? *deferred : local_pe;
        auto& slot_st = S[size_t(idx)];
        SymSlotLayout& sl = slots[slot_st.b];
        pe = PendingEmit{};
        pe.b = slot_st.b;
        pe.flushed = false;
        auto record_one = [&](int32_t tok) -> bool {
            ++sl.produced;
            if (pe.n_toks < 8) pe.toks[pe.n_toks++] = tok;
            const char* fin = is_eos_fn(session, tok) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : static_cast<long long>(sl.held.size()) + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (fin) {
                pe.fin = fin;
                pe.fin_produced = sl.produced;
                pe.fin_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - sl.t0)
                                .count();
                sl.active = false;
                return false;
            }
            return true;
        };

        sl.held.push_back(slot_st.toks[0]);
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
#if defined(__MUSA_BUILD__)
        if (slot_st.diag_has_top4) {
            ++slot_st.diag_total;
            for (int k = 0; k < 4; ++k) {
                if (t == slot_st.diag_top4[k]) {
                    for (int j = k; j < 4; ++j) ++slot_st.diag_hit[j];
                    break;
                }
            }
            slot_st.diag_has_top4 = false;
        }
#endif
        bool alive = record_one(t);
        for (int wi = 1; wi < slot_st.wlen; ++wi) {
            if (!alive || t != slot_st.toks[wi]) break;
            sl.held.push_back(t);
            out_kept = wi + 1;
            t = e1->h_picks_[wi].token;
            alive = record_one(t);
        }
        sl.next = t;
        prof.record_window(slot_st.wlen, out_kept);
        prof.record_beat();
        if (!deferred) flush_emitted_tokens(pe);
    };

    try {
        prof.init_gpu(st0, st1, 1);

        // Prime: draft initial guesses for all N slots on GPU1.
        std::vector<uint8_t> dr_ok(size_t(N), 0);
        {
            cudaSetDevice(1);
            e1->end_read();
            const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));
            for (int base = 0; base < N; base += prime_chunk) {
                const int end = std::min(N, base + prime_chunk);
                bool any_dr = false;
                for (int idx = base; idx < end; ++idx) {
                    const int off = idx - base;
                    dr_ok[size_t(idx)] = launch_draft_slot(idx, off, off & 1, nullptr) ? 1u : 0u;
                    any_dr = any_dr || (dr_ok[size_t(idx)] != 0u);
                }
                if (any_dr) bgen_check_cuda(cudaStreamSynchronize(st1), "finish native draft prime");
                for (int idx = base; idx < end; ++idx) {
                    const int off = idx - base;
                    const int32_t g = dr_ok[size_t(idx)] ? e1->h_picks_[off].token : -1;
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = (g >= 0) ? g : 0;
                    S[size_t(idx)].wlen = (g >= 0) ? 2 : 1;
                }
            }
        }

        // Prime Beat 0: GPU0 runs S[0](mb=0) -> GPU1 runs S[0](mb=0) CONCURRENTLY with GPU0 running S[1](mb=1)!
        cudaSetDevice(0);
        e0.hold(S[0].seq);
        if (!stage0_with_profile([&] {
                return sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen, nullptr, 0, -1, S[0].snap0, S[0].snap_key);
            })) {
            return false;
        }
        cudaSetDevice(1);
        e1->hold(S[0].seq);
        if (!stage1_with_profile(0, 0, [&] {
                return sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, /*picks=*/true, 0, 0, S[0].snap1, S[0].snap_key,
                                            /*split_lmhead=*/false, /*push_hn_slot=*/-1, /*prev_hn_slot=*/-1);
            })) {
            // The first snapshot is after row 0. GPU0 cannot repeat this window.
            throw std::runtime_error("submit initial GPU1 verification after GPU0 window");
        }
        prof.trace_event("prime_submitted", 0);
        cudaSetDevice(0);
        e0.hold(S[1].seq);
        const bool prime_s1_ok = stage0_with_profile([&] {
            return sym_pp_window_stage0(&e0, S[1].toks, S[1].wlen, nullptr, 1, 0, S[1].snap0, S[1].snap_key);
        });
        if (!prime_s1_ok) {
            bgen_check_cuda(cudaSetDevice(1), "select first verification device");
            bgen_check_cuda(cudaStreamSynchronize(st1), "finish first GPU1 verification");
            prof.verification_complete(true, 0);
            int k0 = 1;
            emit_mtp_slot(0, k0);
            keep_gpu1(0, k0);
            keep_gpu0(0, k0);
            finish_profile();
            return true;
        }

        int cur = 0;
        int nxt = 1;
        int mb_cur = 0;
        int mb_nxt = 1;
        int prev_draft_idx = -1; // For N >= 3: slot whose draft(h_picks_[2]) completes with st1 on the next beat
        int rounds_done = 0;
        const int max_beats = std::max(1, burst * N - 1);

        // Steady Cross-Step N-Slot Ring Tik-Tok + MTP Beats:
        // GPU1 runs [keep1(cur) + draft(cur) -> stage1(nxt, mb_nxt)] while GPU0 runs [keep0(cur) + stage0(nxt2, mb_cur)]!
        for (int beat = 0; beat < max_beats; ++beat) {
            const auto timing = prof.steady_beat();
            bgen_check_cuda(cudaSetDevice(1), "select verification device");
            const auto verified = prof.host(bp::Host::wait_st1, [&] { return cudaStreamSynchronize(st1); });
            bgen_check_cuda(verified, "finish GPU1 verification");
            prof.verification_complete(true, cur);

            // For N >= 3: draft(prev_draft_idx) ran on st1 BEFORE stage1(cur), so h_picks_[2] is 100% ready with 0 wait!
            if (N >= 3 && prev_draft_idx >= 0) {
                const int32_t g_prev = e1->h_picks_[2].token;
                S[size_t(prev_draft_idx)].toks[0] = slots[S[size_t(prev_draft_idx)].b].next;
                S[size_t(prev_draft_idx)].toks[1] = (g_prev >= 0) ? g_prev : 0;
                S[size_t(prev_draft_idx)].wlen = (g_prev >= 0) ? 2 : 1;
                prev_draft_idx = -1;
            }

            int kept_cur = 1;
            PendingEmit pending_emit{};
            emit_mtp_slot(cur, kept_cur, &pending_emit);
            struct PendingEmitFlushGuard {
                PendingEmit& pe;
                decltype(flush_emitted_tokens)& fn;
                ~PendingEmitFlushGuard() {
                    if (std::uncaught_exceptions() == 0) fn(pe);
                }
            } emit_guard{pending_emit, flush_emitted_tokens};

            const SymSlotLayout& sl_cur = slots[S[size_t(cur)].b];
            const int nxt2 = (nxt + 1) % N;

            if (N == 2) {
                e1->hold(S[size_t(cur)].seq);
                const int64_t pos_old = e1->pos_;
                const int64_t pos_after = pos_old + kept_cur;
                const bool cur_alive = sl_cur.active && !sl_cur.stop &&
                                       (pos_after + 1 <= e1->opt_.max_context) && !e1->image_at(pos_after);
                const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;

                // Enqueue GPU1 DRW2/draft + stage1(nxt) FIRST (zero host cudaSetDevice bubble on GPU1!),
                // then immediately enqueue keep_gpu0(cur) BEFORE ev_dr sync so it overlaps st1.
                bool drw2_ok = false;
                bool st1_nxt_ok = true;
                bool row0_preloaded = false;
                int32_t g_next = -1;
                bool has_dr = false;

                const bool try_drw2 = want_next_cur && kept_cur == 2 &&
                                      S[size_t(cur)].wlen == 2 &&
                                      q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                                      (S[size_t(cur)].toks[0] == e1->ahead_tok_) &&
                                      can_guess_next(sl_cur, pos_old + 2);
                if (try_drw2) {
                    drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                        return sym_pp_draft_rows1_step0_fused_argmax(
                            q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                            e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur,
                            /*split_blocks=*/0, /*need_own=*/false);
                    });
                    if (drw2_ok) {
                        prof.record_draft(bp::Draft::drw2);
                        e1->on_keep(pos_old, 2);
                        e1->on_after_keep(pos_old + 2);
                        e1->pos_ = pos_old + 2;
                        e1->ahead_pos_ = pos_old + 2;
                        e1->ahead_tok_ = sl_cur.next;
                        e1->stats_.tokens += 2;
                        e1->win_ = 0;
                        bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2 draft completion");
                        has_dr = true;
                    }
                }
                if (!drw2_ok) {
                    DeferredStateRestore defer_st1{};
                    keep_gpu1(cur, kept_cur, &defer_st1);
                    has_dr = want_next_cur ? launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr) : false;
                    if (defer_st1.bytes > 0) {
                        cudaSetDevice(1);
                        bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                        cudaMemcpyDeviceToDevice, st1),
                                        "commit deferred GPU1 state");
                    }
                }

                // Immediately enqueue stage1(nxt) onto GPU1 behind ev_dr (0 wait for GPU1!)
                cudaSetDevice(1);
                e1->hold(S[size_t(nxt)].seq);
                st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                    return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                /*picks=*/true, mb_nxt, 0, S[size_t(nxt)].snap1,
                                                S[size_t(nxt)].snap_key);
                });

                // Enqueue keep_gpu0(cur) now while GPU1 runs DRW2+stage1(nxt), strictly BEFORE ev_dr sync.
                keep_gpu0(cur, kept_cur);

                // Wave M5-A1: Flush stdout BT/BDONE lines AFTER GPU1 keep1+draft+stage1(nxt) are in-flight!
                flush_emitted_tokens(pending_emit);

                // Wave M6-B: Preload cur's row-0 CPU embedding into pinned h_r0[mb_cur] while waiting for ev_dr.
                if (want_next_cur && has_dr) {
                    row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                }

                // Only wait on ev_dr (~0.6-0.8 ms keep1 + draft), NEVER on stage1(nxt)!
                S[size_t(cur)].diag_has_top4 = false;
                if (has_dr) {
                    cudaSetDevice(1);
                    wait_native_draft();
                    g_next = e1->h_picks_[dr0_dst].token;
#if defined(__MUSA_BUILD__)
                    if (musa_mtp_topk_diag_enabled() && g_next >= 0) {
                        int32_t* h_top4 = nullptr;
                        if (musa_mtp_topk_diag_buffers(1, nullptr, &h_top4) && h_top4) {
                            for (int k = 0; k < 4; ++k) S[size_t(cur)].diag_top4[k] = h_top4[k];
                            S[size_t(cur)].diag_has_top4 = true;
                        }
                    }
#endif
                }

                ++rounds_done;

                if (!st1_nxt_ok) {
                    if (drw2_ok && q4_1) {
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        copy2(e1->hn_ + 2u * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                              nullptr, nullptr, 0, st1);
                    }
                    cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed");
                }
                if (!want_next_cur) break;

                S[size_t(cur)].toks[0] = sl_cur.next;
                S[size_t(cur)].toks[1] = (g_next >= 0) ? g_next : 0;
                S[size_t(cur)].wlen = (g_next >= 0) ? 2 : 1;

                cudaSetDevice(0);
                e0.hold(S[size_t(cur)].seq);
                if (!stage0_with_profile([&] {
                        return sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                                    mb_cur, mb_nxt, S[size_t(cur)].snap0, S[size_t(cur)].snap_key,
                                                    row0_preloaded, /*sibling_tree=*/false);
                    })) {
                    if (drw2_ok && q4_1) {
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        copy2(e1->hn_ + 2u * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                              nullptr, nullptr, 0, st1);
                    }
                    break; // Drain in-flight nxt cleanly below!
                }
                cur = nxt;
                nxt = nxt2;
                std::swap(mb_cur, mb_nxt);
            } else {
                // N >= 3 Ring: launch draft(cur) without ev_dr (collected at top of next beat after st1 sync!),
                // enqueue stage1(nxt, mb_nxt), and immediately launch stage0(nxt2, mb_cur) on GPU0 with ZERO draft stall!
                keep_gpu1(cur, kept_cur);
                const bool cur_alive = sl_cur.active && !sl_cur.stop &&
                                       (e1->pos_ + 1 <= e1->opt_.max_context) && !e1->image_at(e1->pos_);
                const bool want_continue = (beat + 1 < max_beats) && cur_alive;
                if (want_continue) {
                    if (launch_draft_slot(cur, 2, mb_cur, nullptr)) {
                        prev_draft_idx = cur;
                    } else {
                        S[size_t(cur)].toks[0] = sl_cur.next;
                        S[size_t(cur)].toks[1] = 0;
                        S[size_t(cur)].wlen = 1;
                    }
                }

                cudaSetDevice(1);
                e1->hold(S[size_t(nxt)].seq);
                const bool st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                    return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                /*picks=*/true, mb_nxt, 0, S[size_t(nxt)].snap1,
                                                S[size_t(nxt)].snap_key);
                });

                keep_gpu0(cur, kept_cur);
                ++rounds_done;

                if (!st1_nxt_ok) {
                    cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed");
                }
                const SymSlotLayout& sl_nxt2 = slots[S[size_t(nxt2)].b];
                if (!want_continue || !sl_nxt2.active || sl_nxt2.stop) break;

                cudaSetDevice(0);
                e0.hold(S[size_t(nxt2)].seq);
                if (e0.pos_ + S[size_t(nxt2)].wlen > e0.opt_.max_context || !stage0_with_profile([&] {
                        return sym_pp_window_stage0(&e0, S[size_t(nxt2)].toks, S[size_t(nxt2)].wlen, nullptr,
                                                    mb_cur, mb_nxt, S[size_t(nxt2)].snap0, S[size_t(nxt2)].snap_key);
                    })) {
                    break; // Drain in-flight nxt cleanly below!
                }
                cur = nxt;
                nxt = nxt2;
                std::swap(mb_cur, mb_nxt);
            }
        }

        // Finish the in-flight validation before the final keep on both GPUs.
        bgen_check_cuda(cudaSetDevice(1), "select final verification device");
        bgen_check_cuda(cudaStreamSynchronize(st1), "finish final GPU1 verification");
        prof.verification_complete(true, nxt);
        int kept_nxt = 1;
        emit_mtp_slot(nxt, kept_nxt);
        keep_gpu1(nxt, kept_nxt);
        keep_gpu0(nxt, kept_nxt);
        finish_profile();
        sym_pp_tel().bgen_beats.fetch_add(uint64_t(rounds_done + 1), std::memory_order_relaxed);
        return true;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "[herd-sym-pp] native MTP cannot continue: %s\n", err.what());
        std::abort();
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] native MTP cannot continue after unknown exception\n");
        std::abort();
    }
}
#endif // __MUSA_BUILD__
} // namespace

// Wave CDM-10B + Wave R3-A: Symmetric TP+EP=2 BGEN driver (NoDraft full-batch & --batch-mtp full-M=4 verify + m=2 parallel draft).
bool sym_tp2_bgen_step_pair(strata::poly::Engine& e0, void* session,
                            SymSlotLayout* slots, const std::vector<int>& active_b,
                            bool (*is_eos_fn)(const void*, int32_t)) {
    strata::poly::Engine* e1 = e0.next_.get();
    if (!e1 || active_b.empty()) return false;

    const bool prof_on = ::herd::env_flag_01("HERD_MUSA_BGEN_PROF", false);
#if defined(STRATA_USE_HIP)
    constexpr int kMaxMtpSlots = 8;
#else
    constexpr int kMaxMtpSlots = 4;
#endif
    const bool use_mtp = e0.opt_.batch_mtp && e0.draft_ && e1->draft_ &&
                         e0.step_snap_ && e1->step_snap_ &&
                         (active_b.size() >= 1 && active_b.size() <= size_t(kMaxMtpSlots));

    const int home0 = e0.bound_, home1 = e1->bound_;
    struct RestoreBoth {
        Engine* a; Engine* b; int ha; int hb;
        ~RestoreBoth() {
            if (a && a->bound_ != ha) { (void)cudaSetDevice(0); try { a->hold(ha); } catch (...) {} }
            if (b && b->bound_ != hb) { (void)cudaSetDevice(1); try { b->hold(hb); } catch (...) {} }
            (void)cudaSetDevice(0);
        }
    } rb{&e0, e1, home0, home1};

    if (!use_mtp) {
        // Full-batch symmetric NoDraft (e.g., B=2 runs m=2 in ONE dual-GPU 40L Graph pass!).
        int beats = 0;
        double sum_us = 0.0;
        std::vector<int> cur_b = active_b;
        while (!cur_b.empty()) {
            const int m = int(cur_b.size());
            if (m > 8) return false;
            int seqs[8]{};
            int32_t toks[8]{};
            for (int i = 0; i < m; ++i) {
                seqs[i] = cur_b[size_t(i)] + 1;
                toks[i] = slots[cur_b[size_t(i)]].next;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (!sym_tp2_run_rows_pair(&e0, e1, seqs, toks, m, nullptr,
                                       /*want_picks=*/true, /*want_logits=*/true,
                                       /*save_hn_eval=*/false, /*allow_graph=*/true)) {
                return false;
            }
            (void)cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            const auto t1 = std::chrono::steady_clock::now();
            if (beats > 0) {
                sum_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            }
            ++beats;

            std::vector<int> next_b;
            next_b.reserve(cur_b.size());
            for (int i = 0; i < m; ++i) {
                const int b = cur_b[size_t(i)];
                SymSlotLayout& sl = slots[b];
                sl.held.push_back(sl.next);
                const int32_t tok = e1->h_picks_[i].token;
                ++sl.produced;
                sl.next = tok;
                std::printf("BT %d %d\n", b, int(tok));
                const char* fin = is_eos_fn(session, tok) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                                  : nullptr;
                if (fin) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - sl.t0)
                                          .count();
                    std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                    sl.active = false;
                } else {
                    next_b.push_back(b);
                }
            }
            std::fflush(stdout);
            if (next_b.size() != cur_b.size()) break;
            cur_b = std::move(next_b);
        }
        if (prof_on && beats > 1) {
            std::fprintf(stderr,
                         "[herd-bgen-prof] mode=sym_tp2_nodraft slots=%zu beats=%d host_us(beat=%.3f)\n",
                         active_b.size(), beats, sum_us / double(beats - 1));
        }
        return true;
    }

    // Symmetric TP+EP=2 --batch-mtp: m-batched parallel blk.40 draft + full M=2*m parallel 40L verify!
    int beats = 0;
    int offered = 0, accepted = 0;
    double us_draft = 0.0, us_verify = 0.0, us_commit = 0.0;
    std::vector<int> cur_b = active_b;
    const size_t dh = size_t(e0.draft_h_floats());

    while (!cur_b.empty()) {
        const int m = int(cur_b.size());
        if (m < 1 || m > kMaxMtpSlots) return false;
        int seqs[kMaxMtpSlots]{};
        int32_t anchors[kMaxMtpSlots]{};
        bool all_room = true;
        for (int i = 0; i < m; ++i) {
            const int b = cur_b[size_t(i)];
            const SymSlotLayout& sl = slots[b];
            seqs[i] = b + 1;
            anchors[i] = sl.next;
            if ((long long)sl.held.size() + 3 > e0.max_context() || sl.produced + 1 >= sl.max_new) {
                all_room = false;
            }
        }
        if (!all_room) {
            // Single non-speculative tail beat when near length/context cap.
            if (!sym_tp2_run_rows_pair(&e0, e1, seqs, anchors, m, nullptr,
                                       true, true, false, true)) {
                return false;
            }
            (void)cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            for (int i = 0; i < m; ++i) {
                const int b = cur_b[size_t(i)];
                SymSlotLayout& sl = slots[b];
                sl.held.push_back(sl.next);
                const int32_t tok = e1->h_picks_[i].token;
                ++sl.produced;
                sl.next = tok;
                std::printf("BT %d %d\n", b, int(tok));
                const char* fin = is_eos_fn(session, tok) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                                  : nullptr;
                if (fin) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - sl.t0)
                                          .count();
                    std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                    sl.active = false;
                }
            }
            std::fflush(stdout);
            break;
        }

        const auto t_d0 = std::chrono::steady_clock::now();
        int32_t guesses[kMaxMtpSlots]{};
        for (int i = 0; i < m; ++i) guesses[i] = -1;
#if defined(STRATA_USE_HIP)
        SymTp2VerifyAnchorPrestage anchor_prestage{seqs, anchors, m, {}, false};
        if (!sym_tp2_draft_batch_pair(&e0, e1, seqs, anchors, m, guesses, true, 0, false, &anchor_prestage)) {
            return false;
        }
#else
        if (!sym_tp2_draft_batch_pair(&e0, e1, seqs, anchors, m, guesses, true)) {
            return false;
        }
#endif
        const auto t_d1 = std::chrono::steady_clock::now();

        int v_seqs[2 * kMaxMtpSlots]{};
        int32_t v_toks[2 * kMaxMtpSlots]{};
        int v_snap[2 * kMaxMtpSlots]{};
        int64_t v_at[2 * kMaxMtpSlots]{};
        for (int i = 0; i < m; ++i) {
            v_seqs[2 * i] = seqs[i];
            v_seqs[2 * i + 1] = seqs[i];
            v_toks[2 * i] = anchors[i];
            v_toks[2 * i + 1] = guesses[i];
            v_snap[2 * i] = i;
            v_snap[2 * i + 1] = -1;
        }
        if (!sym_tp2_run_rows_pair(&e0, e1, v_seqs, v_toks, 2 * m, v_snap,
                                   /*want_picks=*/true, /*want_logits=*/true,
                                   /*save_hn_eval=*/false, /*allow_graph=*/true, v_at
#if defined(STRATA_USE_HIP)
                                   , &anchor_prestage
#endif
                                   )) {
            return false;
        }
        (void)cudaSetDevice(1);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
        const auto t_v1 = std::chrono::steady_clock::now();

        std::vector<int> next_b;
        next_b.reserve(cur_b.size());
#if defined(STRATA_USE_HIP)
        int kept_arr[kMaxMtpSlots]{};
        int hit_slot_idx[kMaxMtpSlots]{};
        int hit_seqs[kMaxMtpSlots]{};
        int64_t hit_pos[kMaxMtpSlots]{};
        int64_t hit_turn[kMaxMtpSlots]{};
        int32_t hit_guess[kMaxMtpSlots]{};
        int k_hit = 0;

        for (int i = 0; i < m; ++i) {
            const int b = cur_b[size_t(i)];
            SymSlotLayout& sl = slots[b];
            const int32_t p0 = e1->h_picks_[2 * i].token;
            const int32_t p1 = e1->h_picks_[2 * i + 1].token;
            ++offered;
            const bool p0_ends = is_eos_fn(session, p0) || sl.stop || (sl.produced + 1 >= sl.max_new) ||
                                 ((long long)sl.held.size() + 3 > e0.max_context());
            const bool hit = (!p0_ends && p0 == guesses[i]);
            const int kept = hit ? 2 : 1;
            kept_arr[i] = kept;
            if (hit) {
                ++accepted;
                hit_slot_idx[k_hit] = i;
                hit_seqs[k_hit] = seqs[i];
                hit_pos[k_hit] = v_at[2 * i] + 1;
                hit_guess[k_hit] = guesses[i];
                ++k_hit;
            }

            // Emit p0 (and p1 on hit)
            sl.held.push_back(anchors[i]);
            ++sl.produced;
            std::printf("BT %d %d\n", b, int(p0));
            const char* fin = is_eos_fn(session, p0) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (hit) {
                sl.held.push_back(guesses[i]);
                ++sl.produced;
                sl.next = p1;
                std::printf("BT %d %d\n", b, int(p1));
                fin = is_eos_fn(session, p1) ? "stop"
                      : sl.stop ? "cancel"
                      : sl.produced >= sl.max_new ? "length"
                      : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                      : nullptr;
            } else {
                sl.next = p0;
            }
            if (fin) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - sl.t0)
                                      .count();
                std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                sl.active = false;
            } else {
                next_b.push_back(b);
            }
        }

        // Wave R8-B (HIP-only): Single dual-GPU parallel commit + batched blk.40 KV-append.
        // Zero-aliasing order:
        //   Phase A: read r_[2*hit_i] via sym_tp2_mtp_eh_concat_ptrs -> gr_xn_ BEFORE any hold/restore/cover/d_proj!
        //   Phase B: per-slot hold / state_ rollback / hn_ copy / cover / on_keep / pos_ update.
        //   Phase C: single batched blk.40 d_proj_ -> gr_read -> idx_store_pool_seqs -> herd_q4_attn_store_rows.
        using AttnStoreRowsFn = bool (*)(strata::poly::Qwen4*, strata::poly::Qwen4::Block*, int, bool);
        static const AttnStoreRowsFn attn_store_rows_fn =
            herd_q4_attn_store_rows
                ? &herd_q4_attn_store_rows
                : reinterpret_cast<AttnStoreRowsFn>(dlsym(RTLD_DEFAULT, "herd_q4_attn_store_rows"));

        auto* q4_0 = dynamic_cast<Qwen4*>(&e0);
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        const size_t e_row = size_t(e0.n_embd_);
        const int at_cap0 = std::max(e0.opt_.window, e0.opt_.batch + 1);
        const int at_cap1 = std::max(e1->opt_.window, e1->opt_.batch + 1);
        bool use_batch_blk40 =
                               k_hit > 0 && k_hit <= 8 &&
                               k_hit <= at_cap0 && k_hit <= at_cap1 &&
                               attn_store_rows_fn != nullptr &&
                               q4_0 != nullptr && q4_1 != nullptr &&
                               k_hit <= q4_0->rows_ && k_hit <= q4_1->rows_ &&
                               q4_0->block_layer_ && q4_1->block_layer_ &&
                               q4_0->n_layer_ >= 0 && q4_0->n_layer_ < int(q4_0->blocks_.size()) &&
                               q4_1->n_layer_ >= 0 && q4_1->n_layer_ < int(q4_1->blocks_.size()) &&
                               q4_0->h_r_ != nullptr && q4_1->h_r_ != nullptr &&
                               q4_0->h_at_ != nullptr && q4_1->h_at_ != nullptr &&
                               q4_0->cur_ != nullptr && q4_1->cur_ != nullptr &&
                               q4_0->at_ != nullptr && q4_1->at_ != nullptr &&
                               q4_0->gr_xn_ != nullptr && q4_1->gr_xn_ != nullptr;

        // Compute hit embeddings & turn axes once on CPU (reuse main-thread TLS buffer -> zero per-step heap alloc,
        // and pass explicit pointer to commit_all so GPU1 worker thread reads main thread's populated buffer!).
        thread_local std::vector<float> hit_emb_cpu;
        if (use_batch_blk40) {
            const size_t hit_need = size_t(k_hit) * e_row;
            if (hit_emb_cpu.size() < hit_need) hit_emb_cpu.resize(hit_need);
            const float scale = e0.embed_scale();
            (void)cudaSetDevice(0);
            for (int h = 0; h < k_hit; ++h) {
                const int seq = hit_seqs[h];
                const bool has_img = (seq == e0.bound_) ? !e0.images_.empty()
                                                        : !e0.seqs_[size_t(seq)].images.empty();
                if (has_img || hit_pos[h] + 1 > e0.opt_.max_context) {
                    use_batch_blk40 = false;
                    break;
                }
                e0.hold(seq);
                hit_turn[h] = e0.turn(hit_pos[h]);
                float* dst = hit_emb_cpu.data() + size_t(h) * e_row;
                if (!e0.input(hit_guess[h], hit_pos[h], dst) && scale != 1.f) {
                    for (size_t j = 0; j < e_row; ++j) dst[j] *= scale;
                }
            }
        }
        const float* const hit_emb_ptr = use_batch_blk40 ? hit_emb_cpu.data() : nullptr;

        auto commit_all = [&](Engine* eng) {
            (void)cudaSetDevice(eng->device_);
            cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
            auto* q4 = dynamic_cast<Qwen4*>(eng);

            // Phase A: Before any hold/restore/cover/d_proj mutates r_ or hn_, stage cur_/at_ via per-engine
            // pinned buffers (h_r_/h_at_ guarded by ev_hr_, zero stack-dangling async H2D) and launch ONE
            // batched sym_tp2_mtp_eh_concat_ptrs reading r_[2*hit_i] into gr_xn_.
            bool eng_batch_blk40 = use_batch_blk40 && hit_emb_ptr != nullptr && q4 != nullptr;
            if (eng_batch_blk40) {
                if (!eng->ev_hr_) {
                    cudaEvent_t ev = nullptr;
                    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
                        eng->ev_hr_ = ev;
                    }
                } else {
                    (void)cudaEventSynchronize(static_cast<cudaEvent_t>(eng->ev_hr_));
                }
                std::memcpy(eng->h_r_, hit_emb_ptr, size_t(k_hit) * e_row * sizeof(float));
                for (int h = 0; h < k_hit; ++h) {
                    eng->h_at_[2 * h] = hit_pos[h];
                    eng->h_at_[2 * h + 1] = hit_turn[h];
                }
                const cudaError_t err_cur = cudaMemcpyAsync(
                    eng->cur_, eng->h_r_, size_t(k_hit) * e_row * sizeof(float),
                    cudaMemcpyHostToDevice, st);
                const cudaError_t err_at = cudaMemcpyAsync(
                    eng->at_, eng->h_at_, size_t(k_hit) * 2u * sizeof(long long),
                    cudaMemcpyHostToDevice, st);
                if (eng->ev_hr_) {
                    (void)cudaEventRecord(static_cast<cudaEvent_t>(eng->ev_hr_), st);
                }
                gm::SymMtpHPtrs h_ptrs{};
                for (int h = 0; h < k_hit; ++h) {
                    h_ptrs.p[h] = eng->r_ + size_t(2 * hit_slot_idx[h]) * dh;
                }
                if (err_cur != cudaSuccess || err_at != cudaSuccess ||
                    !gm::sym_tp2_mtp_eh_concat_ptrs(
                        q4->cur_, h_ptrs,
                        static_cast<const float*>(q4->d_enorm_.p),
                        static_cast<const float*>(q4->d_hnorm_.p),
                        q4->gr_xn_, q4->n_embd_, q4->hc_, k_hit, q4->rms_eps_, st)) {
                    eng_batch_blk40 = false;
                }
            }

            // Phase B: Commit/rollback per-slot state_ / hn_ / cover / pos_.
            // Wave R14-A: Under HIP when eng_batch_blk40
            // holds, collect all hn_ copies (kept==1 & kept==2) and miss state_ rollbacks (kept==1)
            // into single sym_tp2_batched_copy_f32_ptrs launches (eliminates 8x ROCclr blit lock
            // contention while preserving full per-slot cudaMemcpyAsync and draft_rows fallbacks).
            const bool use_batch_copy = eng_batch_blk40 && (m <= 8);
            gm::SymTp2CopyDsts8 hn_dsts{}, st_dsts{};
            gm::SymTp2CopySrcs8 hn_srcs{}, st_srcs{};
            int n_hn_copy = 0, n_st_copy = 0;

            for (int i = 0; i < m; ++i) {
                const int64_t p_start = v_at[2 * i];
                const int32_t pair_toks[2] = {anchors[i], guesses[i]};
                eng->hold(seqs[i]);
                if (kept_arr[i] == 1) {
                    if (eng->rec_n_ > 0 && eng->step_snap_) {
                        if (use_batch_copy) {
                            st_dsts.p[n_st_copy] = eng->state_;
                            st_srcs.p[n_st_copy] = eng->step_snap_ + size_t(i) * eng->rec_n_;
                            ++n_st_copy;
                        } else {
                            (void)cudaMemcpyAsync(eng->state_, eng->step_snap_ + size_t(i) * eng->rec_n_,
                                                  eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st);
                        }
                    }
                    if (use_batch_copy) {
                        hn_dsts.p[n_hn_copy] = eng->hn_;
                        hn_srcs.p[n_hn_copy] = eng->r_ + size_t(2 * i) * dh;
                        ++n_hn_copy;
                    } else {
                        (void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i) * dh,
                                              dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                    eng->on_keep_truncate(p_start + 1, 1, 2);
                    eng->pos_ = p_start;
                    eng->on_keep(p_start, 1);
                    eng->on_after_keep(p_start + 1);
                    eng->pos_ = p_start + 1;
                    eng->ahead_pos_ = -1;
                } else if (eng_batch_blk40) {
                    // Promote row 1 (guesses[i]) residual directly to hn_; blk.40 KV follows in Phase C.
                    if (use_batch_copy) {
                        hn_dsts.p[n_hn_copy] = eng->hn_;
                        hn_srcs.p[n_hn_copy] = eng->r_ + size_t(2 * i + 1) * dh;
                        ++n_hn_copy;
                    } else {
                        (void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i + 1) * dh,
                                              dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                    eng->cover(p_start + 2);
                    eng->pos_ = p_start;
                    eng->on_keep(p_start, 2);
                    eng->on_after_keep(p_start + 2);
                    eng->pos_ = p_start + 2;
                    eng->ahead_pos_ = -1;
                } else {
                    // Fallback: original per-slot draft_rows(first=1, n=2) inside the parallel GPU closure.
                    (void)cudaMemcpyAsync(eng->hn_ + dh, eng->r_ + size_t(2 * i) * dh,
                                          2u * dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    eng->pos_ = p_start;
                    eng->draft_rows(pair_toks, /*first=*/1, /*n=*/2);
                    eng->on_keep(p_start, 2);
                    eng->on_after_keep(p_start + 2);
                    eng->pos_ = p_start + 2;
                    eng->ahead_pos_ = -1;
                }
            }

            if (n_st_copy > 0) {
                if (!gm::sym_tp2_batched_copy_f32_ptrs(st_dsts, st_srcs, eng->rec_n_, n_st_copy, st)) {
                    for (int k = 0; k < n_st_copy; ++k) {
                        (void)cudaMemcpyAsync(st_dsts.p[k], st_srcs.p[k],
                                              eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                }
            }
            if (n_hn_copy > 0) {
                if (!gm::sym_tp2_batched_copy_f32_ptrs(hn_dsts, hn_srcs, dh, n_hn_copy, st)) {
                    for (int k = 0; k < n_hn_copy; ++k) {
                        (void)cudaMemcpyAsync(hn_dsts.p[k], hn_srcs.p[k],
                                              dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                }
            }

            // Phase C: Single batched blk.40 projection + QSA index + FP16 KV store for all k_hit slots.
            if (eng_batch_blk40 && k_hit > 0) {
                g_allow_defer_moe_combine = false;
                g_moe_xn_cache = {};
                g_deferred_shared = {};
                q4->moe_left_ = false;
                q4->moe_left_scale_ = nullptr;

                auto& B = q4->blocks_[size_t(q4->n_layer_)];
                const int total_s = k_hit * q4->hc_;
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
                q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, k_hit);

                Engine::Row hit_rows[8]{};
                for (int h = 0; h < k_hit; ++h) {
                    hit_rows[h] = {hit_seqs[h], hit_pos[h], nullptr};
                }
                if (B.idx_block > 0 && B.idx_pool != nullptr && !q4->basinkv_on()) {
                    q4->lin(B.idx_k_proj, q4->xn_, q4->idx_kraw_, k_hit);
                    strata::poly::Q4IdxSeqs iseq{};
                    void* pools[strata::poly::Q4IdxSeqs::kMax]{};
                    for (int h = 0; h < k_hit; ++h) {
                        iseq.raw_ring[h] = static_cast<float*>(q4->seq_buf(hit_seqs[h], B.idx_raw_ring));
                        iseq.pool[h] = static_cast<float*>(q4->seq_buf(hit_seqs[h], B.idx_pool));
                        pools[h] = iseq.pool[h];
                    }
                    const int idx_fmt = herd_q4_idx_pool_fmt ? herd_q4_idx_pool_fmt(q4) : 0;
                    if (idx_fmt != 0 && herd_q4_idx_store_pool_seqs_quant) {
                        herd_q4_idx_store_pool_seqs_quant(
                            q4->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                            iseq.raw_ring, pools, q4->at_, q4->idx_dim_, B.idx_block,
                            q4->n_rot_, q4->theta_scale_, q4->sections_, k_hit, q4->rms_eps_, idx_fmt, st);
                    } else {
                        strata::poly::q4_idx_store_pool_seqs(
                            q4->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                            iseq, q4->at_, q4->idx_dim_, B.idx_block,
                            q4->n_rot_, q4->theta_scale_, q4->sections_, k_hit, q4->rms_eps_, st);
                    }
                }

                struct RowsGuard {
                    Qwen4* q;
                    ~RowsGuard() { q->rows_of_ = nullptr; q->n_rows_of_ = 0; }
                } rg{q4};
                q4->rows_of_ = hit_rows;
                q4->n_rows_of_ = k_hit;
                const bool store_ok = attn_store_rows_fn(q4, &B, k_hit, /*is_draft=*/true);
                q4->rows_of_ = nullptr;
                q4->n_rows_of_ = 0;

                if (!store_ok) {
                    // Transparent fallback when herd_q4_attn_store_rows declines (e.g. non-FP16 KV):
                    // gr_xn_ still holds the Phase-A eh_concat rows for all k_hit slots; complete each
                    // slot's blk.40 attn_store individually without corrupting hn_ or duplicating idx_pool.
                    for (int h = 0; h < k_hit; ++h) {
                        const int seq = hit_seqs[h];
                        q4->hold(seq);
                        q4->lin(q4->d_proj_,
                                q4->gr_xn_ + size_t(h) * size_t(q4->hc_) * size_t(2 * q4->n_embd_),
                                q4->r_, q4->hc_);
                        q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, 1);
                        const int64_t saved_pos = q4->pos_;
                        q4->pos_ = hit_pos[h];
                        q4->attn_store(B, hit_pos[h], 1, /*kv_proj_done=*/false);
                        q4->pos_ = saved_pos;
                    }
                }
            }
        };

        gm::sym_tp2_run_parallel_with_gpu1([&]() { commit_all(&e0); },
                                           [&]() { commit_all(e1); });
#else
        for (int i = 0; i < m; ++i) {
            const int b = cur_b[size_t(i)];
            SymSlotLayout& sl = slots[b];
            const int32_t p0 = e1->h_picks_[2 * i].token;
            const int32_t p1 = e1->h_picks_[2 * i + 1].token;
            ++offered;
            const bool p0_ends = is_eos_fn(session, p0) || sl.stop || (sl.produced + 1 >= sl.max_new) ||
                                 ((long long)sl.held.size() + 3 > e0.max_context());
            const bool hit = (!p0_ends && p0 == guesses[i]);
            const int kept = hit ? 2 : 1;
            if (hit) ++accepted;

            // Emit p0 (and p1 on hit)
            sl.held.push_back(anchors[i]);
            ++sl.produced;
            std::printf("BT %d %d\n", b, int(p0));
            const char* fin = is_eos_fn(session, p0) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (hit) {
                sl.held.push_back(guesses[i]);
                ++sl.produced;
                sl.next = p1;
                std::printf("BT %d %d\n", b, int(p1));
                fin = is_eos_fn(session, p1) ? "stop"
                      : sl.stop ? "cancel"
                      : sl.produced >= sl.max_new ? "length"
                      : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                      : nullptr;
            } else {
                sl.next = p0;
            }
            if (fin) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - sl.t0)
                                      .count();
                std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                sl.active = false;
            } else {
                next_b.push_back(b);
            }

            // Commit/rollback recurrent state, hn_, QSA hot_tail, and blk.40 KV symmetrically on BOTH GPUs.
            const int64_t p_start = v_at[2 * i];
            const int32_t pair_toks[2] = {anchors[i], guesses[i]};
            auto commit_one = [&](Engine* eng) {
                (void)cudaSetDevice(eng->device_);
                cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
                eng->hold(seqs[i]);
                if (kept == 1) {
                    if (eng->rec_n_ > 0 && eng->step_snap_) {
                        (void)cudaMemcpyAsync(eng->state_, eng->step_snap_ + size_t(i) * eng->rec_n_,
                                              eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                    (void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i) * dh,
                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    eng->on_keep_truncate(p_start + 1, 1, 2);
                    eng->pos_ = p_start;
                    eng->on_keep(p_start, 1);
                    eng->on_after_keep(p_start + 1);
                    eng->pos_ = p_start + 1;
                    eng->ahead_pos_ = -1;
                } else {
                    // Stage both window residual rows [2*i, 2*i+1] to hn_ + dh so draft_rows(first=1, n=2)
                    // appends guesses[i] into blk.40 KV at (p_start + 1) and promotes row 1 residual to hn_!
                    (void)cudaMemcpyAsync(eng->hn_ + dh, eng->r_ + size_t(2 * i) * dh,
                                          2u * dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    eng->pos_ = p_start;
                    eng->draft_rows(pair_toks, /*first=*/1, /*n=*/2);
                    eng->on_keep(p_start, 2);
                    eng->on_after_keep(p_start + 2);
                    eng->pos_ = p_start + 2;
                    eng->ahead_pos_ = -1;
                }
            };
            if (kept == 2) {
                // Parallel blk.40 KV append across both GPUs (0 BAR2 sync needed, purely local QSA K/V!).
                gm::sym_tp2_run_parallel_with_gpu1([&]() { commit_one(&e0); },
                                                   [&]() { commit_one(e1); });
            } else {
                commit_one(&e0);
                commit_one(e1);
            }
        }
#endif
        std::fflush(stdout);

        const auto t_c1 = std::chrono::steady_clock::now();
        if (beats > 0) {
            us_draft += std::chrono::duration<double, std::micro>(t_d1 - t_d0).count();
            us_verify += std::chrono::duration<double, std::micro>(t_v1 - t_d1).count();
            us_commit += std::chrono::duration<double, std::micro>(t_c1 - t_v1).count();
        }
        ++beats;
        if (next_b.size() != cur_b.size()) break;
        cur_b = std::move(next_b);
    }

    if (prof_on && beats > 1) {
        const double denom = double(beats - 1);
        const double acc_pct = offered > 0 ? (100.0 * double(accepted) / double(offered)) : 0.0;
        std::fprintf(stderr,
                     "[herd-bgen-prof] mode=sym_tp2_mtp slots=%zu beats=%d offered=%d accepted=%d acc_pct=%.3f "
                     "host_us(draft=%.3f verify=%.3f commit=%.3f beat=%.3f)\n",
                     active_b.size(), beats, offered, accepted, acc_pct,
                     us_draft / denom, us_verify / denom, us_commit / denom,
                     (us_draft + us_verify + us_commit) / denom);
    }
    return true;
}


#if defined(STRATA_USE_HIP)
static inline void tp3_check(cudaError_t status, const char* message) {
    if (status != cudaSuccess) throw std::runtime_error(message);
}

static inline bool sym_tp3_launch_graph_trio(cudaGraphExec_t ge0, void* st0,
                                             cudaGraphExec_t ge1, void* st1,
                                             cudaGraphExec_t ge2, void* st2) {
    if (!ge0 || !ge1 || !ge2) return false;
    cudaError_t l0 = cudaSuccess, l1 = cudaSuccess, l2 = cudaSuccess;
    gm::sym_tp3_run_parallel_3(
        [&]() {
            tp3_check(cudaSetDevice(0), "TP3: SetDevice failed");
            l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(st0));
        },
        [&]() {
            tp3_check(cudaSetDevice(1), "TP3: SetDevice failed");
            l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(st1));
        },
        [&]() {
            tp3_check(cudaSetDevice(2), "TP3: SetDevice failed");
            l2 = cudaGraphLaunch(ge2, static_cast<cudaStream_t>(st2));
        });
    // A peer may already have modified its KV or recurrent state.
    tp3_check(l0, "TP3: graph launch failed on rank 0");
    tp3_check(l1, "TP3: graph launch failed on rank 1");
    tp3_check(l2, "TP3: graph launch failed on rank 2");
    return true;
}
// Symmetric TP+EP=3 forward pass for n rows (n in [1..kSymTp3MaxRows]) across GPU0, GPU1 & GPU2.
// Non-graph lockstep path: CPU embed once -> H2D to 3 GPUs -> broadcast hc -> 3-rank parallel 40L ->
// concurrent segmented lm_head argmax (or cold full-logits gather/merge into e2->h_logits_).
struct SymTp3ReuseAnchorEmbed {
    const float* emb = nullptr;
    const long long* at = nullptr;
    int m = 0;
};

static bool sym_tp3_run_rows_trio(Engine* e0, Engine* e1, Engine* e2,
                                  const int* seqs, const int32_t* tokens, int n,
                                  const int* snap_slot_for_row,
                                  bool want_picks, bool want_logits,
                                  bool save_hn_eval, bool allow_graph,
                                  int64_t* out_at = nullptr,
                                  const SymTp3ReuseAnchorEmbed* reuse_anchor = nullptr) {
    if (!e0 || !e1 || !e2 || !seqs || !tokens) return false;
    if (n < 1 || n > gm::kSymTp3MaxRows) return false;
    const auto* tp0 = gm::sym_tp3_lookup_engine(e0);
    const auto* tp1 = gm::sym_tp3_lookup_engine(e1);
    const auto* tp2 = gm::sym_tp3_lookup_engine(e2);
    if (!tp0 || !tp1 || !tp2) return false;
    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    auto* q4_2 = dynamic_cast<Qwen4*>(e2);
    if (!q4_0 || !q4_1 || !q4_2) return false;

    const int home0 = e0->bound_, home1 = e1->bound_, home2 = e2->bound_;
    struct RestoreTrio {
        Engine* r[3];
        int h[3];
        ~RestoreTrio() {
            for (int i = 0; i < 3; ++i) {
                if (r[i] && r[i]->bound_ != h[i]) {
                    (void)cudaSetDevice(i);
                    try { r[i]->hold(h[i]); } catch (...) {}
                }
            }
            (void)cudaSetDevice(0);
        }
    } rt{{e0, e1, e2}, {home0, home1, home2}};

    Engine* trio[3] = {e0, e1, e2};
    for (int i = 0; i < 3; ++i) {
        tp3_check(cudaSetDevice(i), "TP3: SetDevice failed");
        trio[i]->end_read();
    }

    // Compute exact per-row positions (supports repeated seq IDs for future MTP verify).
    std::vector<int64_t> at(size_t(n), 0);
    std::vector<int> uniq_seqs;
    std::vector<int64_t> uniq_cur;
    std::vector<int64_t> uniq_end;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= e0->sequences() || s >= e1->sequences() || s >= e2->sequences()) return false;
        int idx_u = -1;
        for (size_t u = 0; u < uniq_seqs.size(); ++u) {
            if (uniq_seqs[u] == s) { idx_u = int(u); break; }
        }
        if (idx_u < 0) {
            const int64_t p = (s == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(s)].pos;
            uniq_seqs.push_back(s);
            uniq_cur.push_back(p);
            uniq_end.push_back(p);
            idx_u = int(uniq_seqs.size()) - 1;
        }
        at[size_t(i)] = uniq_cur[size_t(idx_u)];
        uniq_cur[size_t(idx_u)] += 1;
        uniq_end[size_t(idx_u)] = uniq_cur[size_t(idx_u)];
        if (uniq_end[size_t(idx_u)] > e0->opt_.max_context) {
            throw std::runtime_error("the context is full (" + std::to_string(e0->opt_.max_context) + " tokens)");
        }
    }
    if (out_at) {
        for (int i = 0; i < n; ++i) out_at[i] = at[size_t(i)];
    }

    const auto* out_u4_0 = gm::imma_lookup_u4_dense(e0->output_.p);
    const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
    const auto* out_u4_2 = gm::imma_lookup_u4_dense(e2->output_.p);
    size_t ds0_b = 0, ds1_b = 0, ds2_b = 0;
    void* ds0 = gm::imma_lookup_decode_scratch(e0, &ds0_b);
    void* ds1 = gm::imma_lookup_decode_scratch(e1, &ds1_b);
    void* ds2 = gm::imma_lookup_decode_scratch(e2, &ds2_b);
    const bool can_fast_picks = want_picks &&
                                out_u4_0 && out_u4_0->is_u3 &&
                                out_u4_1 && out_u4_1->is_u3 &&
                                out_u4_2 && out_u4_2->is_u3 &&
                                ds0 && ds1 && ds2 &&
                                e2->d_picks_ && e2->h_picks_;
    if (want_picks && !can_fast_picks) return false;
    const bool dump_rows = want_logits && tp3_dump_logits_path();
    const auto& layout = tp0->vocab;
    if (dump_rows) {
        const gm::ImmaU4DenseMeta* heads[] = {out_u4_0, out_u4_1, out_u4_2};
        if (!layout.valid() || !(n == 1 ? e2->h_logits_ : e2->h_wlogits_))
            throw std::runtime_error("TP3: missing logits output or invalid vocabulary");
        int draft = 0, tail = layout.draft_vocab;
        for (int r = 0; r < 3; ++r) {
            if (!heads[r] || heads[r]->n_out != layout.local_rows[r] || trio[r]->n_vocab_ != layout.total_vocab ||
                layout.draft_start[r] != draft || layout.tail_start[r] != tail ||
                (n == 1 ? !trio[r]->logits_ : (!trio[r]->wlogits_ || n > trio[r]->wlogits_rows_)))
                throw std::runtime_error("TP3: inconsistent local logits shape");
            draft += layout.local_draft[r];
            tail += layout.local_tail[r];
        }
    }

    // Prepare KV cover & hot-tail on all 3 ranks.
    for (int r = 0; r < 3; ++r) {
        tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
        for (size_t u = 0; u < uniq_seqs.size(); ++u) {
            trio[r]->hold(uniq_seqs[u]);
            trio[r]->cover(uniq_end[u]);
        }
    }
    if (n == 1 && herd_q4_hot_tail_prepare_single) {
        for (int r = 0; r < 3; ++r) {
            tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
            herd_q4_hot_tail_prepare_single(trio[r], seqs[0], -1);
        }
    } else if (n > 1 && herd_q4_hot_tail_prepare_batch) {
        tp3_check(cudaSetDevice(0), "TP3: SetDevice failed");
        herd_q4_hot_tail_prepare_batch(e0, uniq_seqs.data(), int(uniq_seqs.size()));
    }

    // Single CPU embed pass -> H2D outside graph capture (graph sees fixed device ptrs).
    const size_t e_row = size_t(e0->n_embd_);
    const size_t need_emb = size_t(n) * e_row;
    const bool use_graph = allow_graph && n <= 32 &&
                           e0->opt_.graphs && e1->opt_.graphs && e2->opt_.graphs &&
                           !e0->prompt_scratch_ && !e1->prompt_scratch_ && !e2->prompt_scratch_;
    SymTp2RunRowsPinned* pin[3] = {
        (n <= 32) ? sym_tp2_acquire_run_rows_pinned(0, need_emb, n) : nullptr,
        (n <= 32) ? sym_tp2_acquire_run_rows_pinned(1, need_emb, n) : nullptr,
        (n <= 32) ? sym_tp2_acquire_run_rows_pinned(2, need_emb, n) : nullptr,
    };
    const bool use_pin = (pin[0] && pin[1] && pin[2]);
    std::vector<float> h_emb;
    std::vector<long long> h_at;
    if (use_pin) {
        for (int r = 0; r < 3; ++r) {
            if (pin[r]->ev) tp3_check(cudaEventSynchronize(pin[r]->ev), "TP3: EventSynchronize failed");
        }
    } else {
        h_emb.resize(need_emb);
        h_at.resize(size_t(n) * 2u);
    }
    const float scale = e0->embed_scale();
    tp3_check(cudaSetDevice(0), "TP3: SetDevice failed");
    float* emb0 = use_pin ? pin[0]->emb : h_emb.data();
    long long* at0 = use_pin ? pin[0]->at : h_at.data();
    const bool can_reuse_anchor = (reuse_anchor && reuse_anchor->emb && reuse_anchor->at &&
                                   reuse_anchor->m * 2 == n);
    for (int i = 0; i < n; ++i) {
        float* dst = emb0 + size_t(i) * e_row;
        if (can_reuse_anchor && ((i & 1) == 0)) {
            const int k = i >> 1;
            std::memcpy(dst, reuse_anchor->emb + size_t(k) * e_row, e_row * sizeof(float));
            at0[size_t(2 * i)] = reuse_anchor->at[size_t(2 * k)];
            at0[size_t(2 * i + 1)] = reuse_anchor->at[size_t(2 * k + 1)];
        } else {
            e0->hold(seqs[i]);
            if (!e0->input(tokens[i], at[size_t(i)], dst) && scale != 1.f) {
                for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;
            }
            at0[size_t(2 * i)] = at[size_t(i)];
            at0[size_t(2 * i + 1)] = e0->turn(at[size_t(i)]);
        }
    }
    if (use_pin) {
        for (int r = 1; r < 3; ++r) {
            std::memcpy(pin[r]->emb, emb0, need_emb * sizeof(float));
            std::memcpy(pin[r]->at, at0, size_t(n) * 2u * sizeof(long long));
        }
    }
    for (int r = 0; r < 3; ++r) {
        tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
        cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
        const float* src_e = use_pin ? pin[r]->emb : emb0;
        const long long* src_a = use_pin ? pin[r]->at : at0;
        if (cudaMemcpyAsync(trio[r]->cur_, src_e, need_emb * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(trio[r]->at_, src_a, size_t(n) * 2u * sizeof(long long),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            throw std::runtime_error("sym_tp3_run_rows_trio: H2D failed");
        }
        if (use_pin && pin[r]->ev) tp3_check(cudaEventRecord(pin[r]->ev, st), "TP3: EventRecord failed");
    }

    const bool single_row = (n == 1);
    thread_local std::vector<Engine::Row> tl_rows[3];
    for (int r = 0; r < 3; ++r) {
        if (tl_rows[r].capacity() < 32) tl_rows[r].reserve(32);
        if (tl_rows[r].size() < size_t(n)) tl_rows[r].resize(size_t(n));
        for (int i = 0; i < n; ++i) {
            float* sn = (snap_slot_for_row && snap_slot_for_row[i] >= 0 && trio[r]->step_snap_ && trio[r]->rec_n_ > 0)
                            ? (trio[r]->step_snap_ + size_t(snap_slot_for_row[i]) * trio[r]->rec_n_)
                            : nullptr;
            tl_rows[r][size_t(i)] = {seqs[i], at[size_t(i)], sn};
        }
    }

    const bool ple_outside = use_graph;
    constexpr bool vk_at = false;
    const bool want_pair = use_graph;
    const auto capability = use_graph
        ? gm::tp3_pair_room(q4_0, q4_1, q4_2, n, seqs, snap_slot_for_row, at.data(), ple_outside, vk_at)
        : gm::Tp3PairRoom{};
    const bool qsa_pair = want_pair && gm::tp3_qsa_pair_coordinates(capability, at.data(), at0) &&
                          gm::tp3_qsa_pair_rank(*q4_0, seqs) && gm::tp3_qsa_pair_rank(*q4_1, seqs) &&
                          gm::tp3_qsa_pair_rank(*q4_2, seqs);
    if (ple_outside) {
        for (int r = 0; r < 3; ++r) {
            Engine* er = trio[r];
            tp3_check(cudaSetDevice(er->device_), "TP3: SetDevice failed");
            er->tok_ = tokens;
            er->rows_of_ = single_row ? nullptr : tl_rows[r].data();
            er->n_rows_of_ = single_row ? 0 : n;
            er->begin_step(tokens, n);
            er->rows_of_ = nullptr;
            er->n_rows_of_ = 0;
        }
    }

    auto build_work = [&](Engine* e, Qwen4* q4, const gm::SymTp3EngineInfo* tp,
                          const gm::ImmaU4DenseMeta* out_u4, void* ds, size_t ds_b,
                          Engine::Row* rvec, bool emit_picks_d2h) {
        return [e, q4, tp, out_u4, ds, ds_b, rvec, emit_picks_d2h,
                tokens, n, single_row, want_logits,
                save_hn_eval, can_fast_picks, ple_outside, qsa_pair]() {
            struct PairScope {
                const Qwen4* previous;
                ~PairScope() { tp3_pair_engine = previous; }
            } scope{tp3_pair_engine};
            tp3_pair_engine = qsa_pair ? q4 : nullptr;
            tp3_check(cudaSetDevice(e->device_), "TP3: SetDevice failed");
            cudaStream_t st = static_cast<cudaStream_t>(e->st_);
            e->moe_left_ = false;
            e->moe_left_scale_ = nullptr;
            e->bell_ = false;
            e->bell_defer_ = false;
            e->windowed_ = false;
            e->snap_bits_ = 0;
            e->tok_ = tokens;
            e->reset_call();
            if (!gm::sym_tp2_broadcast_hc_rows(e->cur_, e->r_, n, e->streams(), e->n_embd_, e->st_))
                throw std::runtime_error("TP3: row broadcast failed");
            e->rows_of_ = single_row ? nullptr : rvec;
            e->n_rows_of_ = single_row ? 0 : n;
            if (!ple_outside) e->begin_step(tokens, n);
            e->rows_of_ = nullptr;
            e->n_rows_of_ = 0;

            struct WholeRecGuard {
                bool& on;
                bool prev;
                ~WholeRecGuard() { on = prev; }
            } wrg{e->whole_rec_, e->whole_rec_};
            e->whole_rec_ = true;
            e->moe_left_ = false;
            e->moe_left_scale_ = nullptr;
            g_allow_defer_moe_combine = false;
            for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
                Layer& L = e->layers_[size_t(il)];
                e->rows_of_ = single_row ? nullptr : rvec;
                e->n_rows_of_ = single_row ? 0 : n;
                e->layer_head(L, il, n);
                e->rows_of_ = nullptr;
                e->n_rows_of_ = 0;
                if (!L.moe) continue;
                e->moe_shared(L, il, n);
                e->moe_card(L, il, n, false, -1, 0, false);
                const int nxt = e->next_layer(il);
                g_allow_defer_tp2_moe_ar =
                    q4 != nullptr && nxt < e->hi_ && nxt < int(q4->blocks_.size()) &&
                    !q4->blocks_[size_t(nxt)].has_ple && !q4->df2_ && !q4->opt_.dump;
                e->layer_tail(L, il, n);
                g_allow_defer_tp2_moe_ar = false;
            }
            flush_pending_moe_combine();
            if (save_hn_eval && e->draft_ && e->hn_) {
                const size_t dh = size_t(e->draft_h_floats());
                copy2(e->r_, e->hn_ + dh, n * int(dh), nullptr, nullptr, 0, e->st_);
            }
            if (want_logits || can_fast_picks) {
                q4->output_rows(0, n, e->xn_);
                if (can_fast_picks) {
                    void* out_dst = emit_picks_d2h ? static_cast<void*>(e->d_picks_) : nullptr;
                    if (!sym_tp3_lmhead_argmax_segmented(
                            tp->rank, tp->vocab, *out_u4, e->xn_, n, e->n_vocab_, e->output_.scale,
                            out_dst, ds, imma_work_scratch_bytes(ds_b), e->st_)) {
                        throw std::runtime_error("sym_tp3_lmhead_argmax_segmented failed");
                    }
                    if (emit_picks_d2h && cudaMemcpyAsync(e->h_picks_, e->d_picks_, size_t(n) * sizeof(Likeliest),
                                                         cudaMemcpyDeviceToHost, st) != cudaSuccess)
                        throw std::runtime_error("TP3: failed to return verification picks");
                } else if (want_logits && out_u4 && ds) {
                    float* dst_y = (n == 1) ? e->logits_ : e->wlogits_;
                    if (!dst_y || !gm::imma_u4_dense_decode(*out_u4, e->xn_, dst_y, n, e->st_,
                                                            ds, imma_work_scratch_bytes(ds_b),
                                                            nullptr, e->output_.scale)) {
                        throw std::runtime_error("sym_tp3 full-logits imma_u4_dense_decode failed");
                    }
                }
            }
        };
    };

    auto work0 = build_work(e0, q4_0, tp0, out_u4_0, ds0, ds0_b, tl_rows[0].data(), false);
    auto work1 = build_work(e1, q4_1, tp1, out_u4_1, ds1, ds1_b, tl_rows[1].data(), false);
    auto work2 = build_work(e2, q4_2, tp2, out_u4_2, ds2, ds2_b, tl_rows[2].data(), true);
    bool ran_graph = false;
    if (use_graph) {
        const int vkey_flags = (can_fast_picks ? 1 : 0) | (save_hn_eval ? 2 : 0) | (want_logits ? 4 : 0) |
                               (qsa_pair ? 8 : 0);
        const auto& room = capability;
        auto fill_tp3_vkey = [&](Engine* e, std::vector<int>& k) {
            k.clear();
            const size_t est = size_t(8 + n * (3 + (e->hi_ - e->lo_)));
            if (k.capacity() < est) k.reserve(est);
            k.push_back(room.key_space());
            k.push_back(n);
            k.push_back(vkey_flags);
            const int64_t keep_pos = e->pos_;
            for (int i = 0; i < n; ++i) {
                e->pos_ = at[size_t(i)];
                k.push_back(seqs[i]);
                k.push_back(snap_slot_for_row ? snap_slot_for_row[i] : -1);
                if (vk_at) k.push_back(int(at[size_t(i)]));
                const int rows = room.head_rows(i);
                for (int il = e->lo_; il < e->hi_; ++il) k.push_back(e->head_key(il, rows));
            }
            e->pos_ = keep_pos;
        };
        thread_local std::vector<int> tl_tp3_vk[3];
        cudaGraphExec_t ge[3] = {nullptr, nullptr, nullptr};
        for (int r = 0; r < 3; ++r) {
            fill_tp3_vkey(trio[r], tl_tp3_vk[r]);
            ge[r] = sym_tp2_lookup_cached_graph(trio[r], tl_tp3_vk[r]);
        }
        if (!ge[0]) ge[0] = sym_tp2_capture_graph_only<true>(e0, tl_tp3_vk[0], work0);
        if (ge[0] && !ge[1]) ge[1] = sym_tp2_capture_graph_only<true>(e1, tl_tp3_vk[1], work1);
        if (ge[0] && ge[1] && !ge[2]) ge[2] = sym_tp2_capture_graph_only<true>(e2, tl_tp3_vk[2], work2);
        static const bool glog = ::herd::env_flag_01("HERD_ROCM_TP3_GRAPH_LOG", false);
        static int glog_cnt = 0;
        if (glog && glog_cnt < 12) {
            std::fprintf(stderr, "[tp3-glog] call=%d n=%d has_ple=%d/%d/%d hit=%d%d%d seq=%d,%d at=%lld,%lld,%lld,%lld snap=%d,%d,%d,%d tok=%d,%d,%d,%d\n", glog_cnt++, n, int(q4_0?q4_0->has_ple_:-1), int(q4_1?q4_1->has_ple_:-1), int(q4_2?q4_2->has_ple_:-1), int(ge[0]!=nullptr), int(ge[1]!=nullptr), int(ge[2]!=nullptr), n>0?seqs[0]:-1, n>2?seqs[2]:-1, n>0?(long long)at[0]:-1LL, n>1?(long long)at[1]:-1LL, n>2?(long long)at[2]:-1LL, n>3?(long long)at[3]:-1LL, (snap_slot_for_row&&n>0)?snap_slot_for_row[0]:-1, (snap_slot_for_row&&n>1)?snap_slot_for_row[1]:-1, (snap_slot_for_row&&n>2)?snap_slot_for_row[2]:-1, (snap_slot_for_row&&n>3)?snap_slot_for_row[3]:-1, n>0?tokens[0]:-1, n>1?tokens[1]:-1, n>2?tokens[2]:-1, n>3?tokens[3]:-1);
        }
        if (ge[0] && ge[1] && ge[2]) {
            ran_graph = sym_tp3_launch_graph_trio(ge[0], e0->st_, ge[1], e1->st_, ge[2], e2->st_);
        } else if (((::herd::env_flag_01("HERD_ROCM_TP3_VERIFY_PROF", false)) || (::herd::env_flag_01("HERD_MUSA_BGEN_PROF", false)))) {
            static int _fb_c = 0;
            if (_fb_c++ < 6) { std::fprintf(stderr, "[tp3-graph] fallback-trio ge=[%p,%p,%p]\n", (void*)ge[0], (void*)ge[1], (void*)ge[2]); std::fflush(stderr); }
        }
    }
    if (!ran_graph) {
        gm::sym_tp3_run_parallel_3(work0, work1, work2);
    }

    // Do not infer completion of peers from a rank-2 pick: a timed-out
    // legacy head wait could produce a pick before a peer retires its rows.
    if (n == 4 && snap_slot_for_row) {
        for (int r = 0; r < 3; ++r) {
            if (cudaSetDevice(r) != cudaSuccess ||
                cudaStreamSynchronize(static_cast<cudaStream_t>(trio[r]->st_)) != cudaSuccess)
                throw std::runtime_error("TP3 U8: rank completion failed before verification commit");
        }
        gm::check_rocm_tp3_gr_u8();
    } else if (want_picks) {
        tp3_check(cudaSetDevice(2), "TP3: pick device selection failed");
        tp3_check(cudaStreamSynchronize(static_cast<cudaStream_t>(e2->st_)), "TP3: picks not ready");
    }


    // Dump after the production head. Reuse its input and scratch on the same
    // stream, without changing the picks used to accept or reject a draft.
    if (dump_rows && can_fast_picks) {
        auto project = [&](Engine* e, const gm::ImmaU4DenseMeta* head, void* ds, size_t bytes) {
            float* dst = n == 1 ? e->logits_ : e->wlogits_;
            if (cudaSetDevice(e->device_) != cudaSuccess ||
                !gm::imma_u4_dense_decode(*head, e->xn_, dst, n, e->st_, ds,
                                          imma_work_scratch_bytes(bytes), nullptr, e->output_.scale))
                throw std::runtime_error("TP3: failed to compute diagnostic logits");
        };
        project(e0, out_u4_0, ds0, ds0_b);
        project(e1, out_u4_1, ds1, ds1_b);
        project(e2, out_u4_2, ds2, ds2_b);
    }
    if (want_logits && (!can_fast_picks || dump_rows)) {
        const auto& lay = layout;
        if (lay.valid()) {
            std::vector<float> h_loc[3];
            for (int r = 0; r < 3; ++r) {
                const int lr = lay.local_rows[r];
                h_loc[r].resize(size_t(n) * size_t(lr));
                cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
                if (cudaSetDevice(r) != cudaSuccess ||
                    cudaMemcpyAsync(h_loc[r].data(), n == 1 ? trio[r]->logits_ : trio[r]->wlogits_,
                                    h_loc[r].size() * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess)
                    throw std::runtime_error("TP3: failed to read diagnostic logits");
            }
            float* dst_h = (n == 1) ? e2->h_logits_ : e2->h_wlogits_;
            if (dst_h) {
                for (int row = 0; row < n; ++row) {
                    float* dr = dst_h + size_t(row) * size_t(e2->n_vocab_);
                    for (int r = 0; r < 3; ++r) {
                        const int ld = lay.local_draft[r];
                        const int lt = lay.local_tail[r];
                        const float* sr = h_loc[r].data() + size_t(row) * size_t(lay.local_rows[r]);
                        if (ld > 0) std::memcpy(dr + size_t(lay.draft_start[r]), sr, size_t(ld) * sizeof(float));
                        if (lt > 0) std::memcpy(dr + size_t(lay.tail_start[r]), sr + size_t(ld), size_t(lt) * sizeof(float));
                    }
                }
                const Tp3VerifyRows coords{seqs, at.data(), tokens, snap_slot_for_row, e2->h_picks_};
                tp3_dump_logits_f32(dst_h, n, e2->n_vocab_, want_picks ? &coords : nullptr);
            }
        }
    }

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) {
            for (int r = 0; r < 3; ++r) {
                trio[r]->stats_.gpu_experts += int64_t(n) * int64_t(trio[r]->n_used_);
            }
        }
    }
    for (int r = 0; r < 3; ++r) {
        tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
        for (size_t u = 0; u < uniq_seqs.size(); ++u) {
            trio[r]->hold(uniq_seqs[u]);
            trio[r]->pos_ = uniq_end[u];
            trio[r]->ahead_pos_ = -1;
        }
        trio[r]->stats_.tokens += n;
    }
    tp3_check(cudaSetDevice(0), "TP3: SetDevice failed");
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);
        herd_q4_hot_tail_mark_hot_ahead(e1, seqs[0]);
        herd_q4_hot_tail_mark_hot_ahead(e2, seqs[0]);
    }
    return true;
}

static bool sym_tp3_draft_batch_trio(Engine* e0, Engine* e1, Engine* e2,
                                     const int* seqs, const int32_t* tokens, int m,
                                     int32_t* out_guesses,
                                     SymTp3ReuseAnchorEmbed* out_anchor = nullptr) {
    constexpr int kMaxDraftM = 8;
    if (!e0 || !e1 || !e2 || !seqs || !tokens || !out_guesses || m < 1 || m > kMaxDraftM) return false;
    Engine* trio[3] = {e0, e1, e2};
    Qwen4* q4s[3] = {dynamic_cast<Qwen4*>(e0), dynamic_cast<Qwen4*>(e1), dynamic_cast<Qwen4*>(e2)};
    const gm::SymTp3EngineInfo* tps[3] = {
        gm::sym_tp3_lookup_engine(e0),
        gm::sym_tp3_lookup_engine(e1),
        gm::sym_tp3_lookup_engine(e2),
    };
    const gm::ImmaU4DenseMeta* out_u4s[3] = {nullptr, nullptr, nullptr};
    void* ds[3] = {nullptr, nullptr, nullptr};
    size_t ds_b[3] = {0, 0, 0};
    for (int r = 0; r < 3; ++r) {
        if (!q4s[r] || !tps[r] || !trio[r]->draft_ || !trio[r]->hn_) return false;
        out_u4s[r] = gm::imma_lookup_u4_dense(trio[r]->output_.p);
        ds[r] = gm::imma_lookup_decode_scratch(trio[r], &ds_b[r]);
        if (!out_u4s[r] || !out_u4s[r]->is_u3 || !ds[r]) return false;
    }
    if (!e2->d_picks_ || !e2->h_picks_) return false;
    const int il = e0->n_layer_;
    if (il < 0 || il >= int(e0->layers_.size()) || il >= int(q4s[0]->blocks_.size())) return false;

    const int dr = std::max(1, std::min(e2->draft_rows(), e2->n_vocab_));
    const size_t e_row = size_t(e0->n_embd_);
    const size_t need_floats = size_t(m) * e_row;
    int64_t pos_arr[kMaxDraftM] = {};
    int64_t turn_arr[kMaxDraftM] = {};
    thread_local Engine::Row rows[3][kMaxDraftM]{};
    gm::SymMtpHPtrs h_ptrs[3]{};

    SymTp2RunRowsPinned* dpin[3] = {
        sym_tp2_acquire_draft_pinned(0, need_floats, m),
        sym_tp2_acquire_draft_pinned(1, need_floats, m),
        sym_tp2_acquire_draft_pinned(2, need_floats, m),
    };
    const bool use_draft_pin = (dpin[0] && dpin[1] && dpin[2]);
    std::vector<float> h_emb_fb;
    long long h_at_fb[2 * kMaxDraftM] = {};
    if (use_draft_pin) {
        for (int r = 0; r < 3; ++r) {
            if (dpin[r]->ev) tp3_check(cudaEventSynchronize(dpin[r]->ev), "TP3: EventSynchronize failed");
        }
    } else {
        h_emb_fb.resize(need_floats);
    }

    const float scale = e0->embed_scale();
    tp3_check(cudaSetDevice(0), "TP3: SetDevice failed");
    for (int k = 0; k < m; ++k) {
        const int sk = seqs[k];
        e0->hold(sk);
        pos_arr[k] = e0->pos_;
        turn_arr[k] = e0->turn(pos_arr[k]);
        float* dst = use_draft_pin ? (dpin[0]->emb + size_t(k) * e_row) : (h_emb_fb.data() + size_t(k) * e_row);
        if (!e0->input(tokens[k], pos_arr[k], dst) && scale != 1.f) {
            for (size_t j = 0; j < e_row; ++j) dst[j] *= scale;
        }
        if (use_draft_pin) {
            dpin[0]->at[2 * k] = pos_arr[k];
            dpin[0]->at[2 * k + 1] = turn_arr[k];
        } else {
            h_at_fb[2 * k] = pos_arr[k];
            h_at_fb[2 * k + 1] = turn_arr[k];
        }
    }
    if (out_anchor) {
        *out_anchor = {};
        if (use_draft_pin) {
            out_anchor->emb = dpin[0]->emb;
            out_anchor->at = dpin[0]->at;
            out_anchor->m = m;
        }
    }
    // Bind main-thread address of thread_local `rows` before parallel 3-rank dispatch:
    // C++ `[&]` does not capture thread_local variables, so writing `rows[r][k]` inside
    // sym_tp3_run_parallel_3 workers silently writes worker-private TLS instead of main `rows`.
    Engine::Row (*const rows_shared)[kMaxDraftM] = rows;
    auto prepare_draft_rank = [&](int r) {
        if (use_draft_pin && r > 0) {
            std::memcpy(dpin[r]->emb, dpin[0]->emb, need_floats * sizeof(float));
            std::memcpy(dpin[r]->at, dpin[0]->at, size_t(m) * 2u * sizeof(long long));
        }
        tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
        for (int k = 0; k < m; ++k) {
            const int sk = seqs[k];
            trio[r]->hold(sk);
            trio[r]->cover(pos_arr[k] + 1);
            h_ptrs[r].p[k] = trio[r]->seq_state(sk, trio[r]->hn_);
            rows_shared[r][k] = {sk, pos_arr[k], nullptr};
        }
        cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
        const float* src_emb = use_draft_pin ? dpin[r]->emb : h_emb_fb.data();
        const long long* src_at = use_draft_pin ? dpin[r]->at : h_at_fb;
        if (cudaMemcpyAsync(trio[r]->cur_, src_emb, need_floats * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(trio[r]->at_, src_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            throw std::runtime_error("TP3: draft upload failed");
        }
        if (use_draft_pin && dpin[r]->ev) {
            tp3_check(cudaEventRecord(dpin[r]->ev, st), "TP3: EventRecord failed");
        }
    };
    gm::sym_tp3_run_parallel_3(
        [&]() { prepare_draft_rank(0); },
        [&]() { prepare_draft_rank(1); },
        [&]() { prepare_draft_rank(2); });

    const bool use_dgraph = e0->opt_.graphs && e1->opt_.graphs && e2->opt_.graphs &&
                            !e0->prompt_scratch_ && !e1->prompt_scratch_ && !e2->prompt_scratch_;
    constexpr bool draft_skip_dead_shared = true;
    gm::tp3_dc::DraftQsaPairQuery dq{};
    dq.m = m;
    dq.graph_enabled = use_dgraph;
    dq.flag_enabled = true;
    dq.qsa_topk_and_attend_ready = (original_rocm_qsa_topk != nullptr && original_rocm_qsa_attend != nullptr);
    // The explicit weak bridge (herd_q4_attn_pair_try) runs from either hook order;
    // keep the draft pair eligible when the engine geometry is upstream FP16 KV.
    dq.turboquant_active = false;
    dq.all_three_ranks_ok =
        (m == 2 &&
         [&]() {
             for (int r = 0; r < 3; ++r) {
                 const auto& b = q4s[r]->blocks_[size_t(il)];
                 if (b.gdn || b.idx_block <= 0 || q4s[r]->qsa_top_blocks(b.idx_block) <= 0 ||
                     q4s[r]->opt_.kv_format != KvFmt::kFp16 || q4s[r]->kv_ring() != 0 || q4s[r]->basinkv_on() ||
                     !b.idx_q_proj.p || !b.idx_k_proj.p || !b.idx_q_norm.p || !b.idx_k_norm.p ||
                     !b.wq.p || !b.wk.p || !b.wv.p || !b.wo.p || !b.q_norm.p || !b.k_norm.p ||
                     !b.idx_raw_ring || !b.idx_pool || !b.keys || !b.vals ||
                     !gm::tp3_qsa_disjoint(gm::tp3_qsa_cache(*q4s[r], b, seqs[0]),
                                           gm::tp3_qsa_cache(*q4s[r], b, seqs[1]), q4s[r]->n_kv_)) {
                     return false;
                 }
             }
             return true;
         }());
    if (m >= 1) {
        dq.pos[0] = pos_arr[0];
        dq.turn[0] = turn_arr[0];
        dq.seq[0] = seqs[0];
    }
    if (m >= 2) {
        dq.pos[1] = pos_arr[1];
        dq.turn[1] = turn_arr[1];
        dq.seq[1] = seqs[1];
    }
    const int l40_idx_block = q4s[0]->blocks_[size_t(il)].idx_block;
    dq.sparse_from = (l40_idx_block > 0 && q4s[0]->qsa_dense_limit(l40_idx_block) > 0)
                         ? int64_t(q4s[0]->qsa_dense_limit(l40_idx_block)) + 1
                         : 2048;
    dq.max_context = e0->max_context();
    const auto dq_dec = gm::tp3_dc::check_draft_qsa_pair(dq);
    const bool draft_qsa_pair = dq_dec.eligible;
    const int dkey_flags = (draft_qsa_pair ? gm::tp3_dc::kDraftKeyFlagQsaPair : 0) |
                           (draft_skip_dead_shared ? gm::tp3_dc::kDraftKeyFlagSkipDeadShared : 0);

    auto make_draft_body = [&](int r, bool emit_d2h) {
        Qwen4* q4 = q4s[r];
        const gm::SymTp3EngineInfo* tp = tps[r];
        const gm::ImmaU4DenseMeta* out_u4 = out_u4s[r];
        void* d_sc = ds[r];
        size_t d_sc_b = ds_b[r];
        gm::SymMtpHPtrs hp = h_ptrs[r];
        Engine::Row* rvec = rows[r];
        return [q4, tp, out_u4, d_sc, d_sc_b, hp, rvec, emit_d2h, il, m, dr, e_row,
                draft_qsa_pair, draft_skip_dead_shared]() {
            tp3_check(cudaSetDevice(q4->device_), "TP3: SetDevice failed");
            struct DraftPairScope {
                const Qwen4* prev;
                ~DraftPairScope() { tp3_draft_pair_engine = prev; }
            } dp_scope{tp3_draft_pair_engine};
            tp3_draft_pair_engine = draft_qsa_pair ? q4 : nullptr;
            struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{q4->whole_rec_, q4->whole_rec_};
            HipDeferMulsigGuard hip_defer_mulsig_guard{};
            HipDeferTp2MoeArGuard hip_defer_tp2_moe_ar_guard{};
            q4->whole_rec_ = false;
            g_allow_defer_moe_combine = false;
            g_allow_defer_tp2_moe_ar = false;
            g_moe_xn_cache = {};
            g_deferred_shared = {};
            q4->moe_left_ = false;
            q4->moe_left_scale_ = nullptr;

            Layer& L = q4->layers_[size_t(il)];
            auto& B = q4->blocks_[size_t(il)];
            if (!gm::sym_tp2_mtp_eh_concat_ptrs(q4->cur_, hp,
                                                static_cast<const float*>(q4->d_enorm_.p),
                                                static_cast<const float*>(q4->d_hnorm_.p),
                                                q4->gr_xn_, q4->n_embd_, q4->hc_, m, q4->rms_eps_, q4->st_)) {
                throw std::runtime_error("sym_tp3_draft_batch_trio: sym_tp2_mtp_eh_concat_ptrs failed");
            }
            const int total_s = m * q4->hc_;
            if (total_s <= q4->rows_) {
                q4->lin(q4->d_proj_, q4->gr_xn_, q4->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, q4->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    q4->lin(q4->d_proj_, q4->gr_xn_ + size_t(s) * size_t(2 * q4->n_embd_),
                            q4->r_ + size_t(s) * e_row, ms);
                }
            }
            q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, m);
            q4->rows_of_ = rvec;
            q4->n_rows_of_ = m;
            q4->block_attend(0, m);
            q4->rows_of_ = nullptr;
            q4->n_rows_of_ = 0;
            q4->gr_read_after_write(B.hc_ffn, q4->r_, q4->ao_, q4->gr_inj_attn_, q4->xn_, q4->xq_, q4->gr_inj_ffn_, m);
            q4->moe_router(L, m);
            const auto sh_dec = gm::tp3_dc::decide_draft_shared(tp->rank, draft_skip_dead_shared, tp->geom.run_shared);
            if (!sh_dec.skip_shared_kernels) {
                q4->moe_shared(L, il, m);
            } else if (sh_dec.must_zero_fo) {
                tp3_check(cudaMemsetAsync(q4->fo_, 0, size_t(m) * size_t(q4->n_embd_) * sizeof(float),
                                          static_cast<cudaStream_t>(q4->st_)),
                          "TP3: draft dead-shared fo_ zeroing failed");
            }
            q4->tok_ = nullptr;
            if (!q4->moe_card(L, il, m, false, -1, 0, false)) {
                if (q4->moe(L, il, m)) q4->moe_add(m);
            }
            q4->layer_tail(L, il, m);
            q4->gr_read(q4->d_hc_head_, q4->r_, q4->xn_, q4->xq_, nullptr, m);
            flush_pending_moe_combine();
            void* out_dst = emit_d2h ? static_cast<void*>(q4->d_picks_) : nullptr;
            if (!sym_tp3_lmhead_argmax_segmented(
                    tp->rank, tp->vocab, *out_u4, q4->xn_, m, dr, q4->output_.scale,
                    out_dst, d_sc, imma_work_scratch_bytes(d_sc_b), q4->st_)) {
                throw std::runtime_error("sym_tp3_draft_batch_trio: lmhead_argmax_segmented failed");
            }
            if (emit_d2h) {
                tp3_check(cudaMemcpyAsync(q4->h_picks_, q4->d_picks_, size_t(m) * sizeof(Likeliest),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(q4->st_)), "TP3: MemcpyAsync failed");
            }
        };
    };

    auto work0 = make_draft_body(0, false);
    auto work1 = make_draft_body(1, false);
    auto work2 = make_draft_body(2, true);
    bool ran_dgraph = false;
    if (use_dgraph) {
        auto fill_tp3_dkey = [&](Engine* e, std::vector<int>& k) {
            const int64_t keep_pos = e->pos_;
            constexpr bool dk_at = false;
            int head_keys[kMaxDraftM] = {};
            for (int i = 0; i < m; ++i) {
                e->pos_ = pos_arr[i];
                head_keys[i] = e->head_key(il, 1);
            }
            e->pos_ = keep_pos;
            gm::tp3_dc::build_draft_graph_key(m, dr, dkey_flags, dk_at, seqs, pos_arr, head_keys, k);
        };
        thread_local std::vector<int> tl_tp3_dk[3];
        cudaGraphExec_t dge[3] = {nullptr, nullptr, nullptr};
        for (int r = 0; r < 3; ++r) {
            fill_tp3_dkey(trio[r], tl_tp3_dk[r]);
            dge[r] = sym_tp2_lookup_cached_graph(trio[r], tl_tp3_dk[r]);
        }
        if (!dge[0]) dge[0] = sym_tp2_capture_graph_only<true>(e0, tl_tp3_dk[0], work0);
        if (dge[0] && !dge[1]) dge[1] = sym_tp2_capture_graph_only<true>(e1, tl_tp3_dk[1], work1);
        if (dge[0] && dge[1] && !dge[2]) dge[2] = sym_tp2_capture_graph_only<true>(e2, tl_tp3_dk[2], work2);
        if (dge[0] && dge[1] && dge[2]) {
            ran_dgraph = sym_tp3_launch_graph_trio(dge[0], e0->st_, dge[1], e1->st_, dge[2], e2->st_);
        }
    }
    if (!ran_dgraph) {
        gm::sym_tp3_run_parallel_3(work0, work1, work2);
    }

    tp3_check(cudaSetDevice(2), "TP3: SetDevice failed");
    tp3_check(cudaStreamSynchronize(static_cast<cudaStream_t>(e2->st_)), "TP3: StreamSynchronize failed");
    for (int k = 0; k < m; ++k) {
        out_guesses[k] = e2->h_picks_[k].token;
    }
    return true;
}

static bool tp3_decline(int completed) {
    if (completed) throw std::runtime_error("TP3: cannot fall back after completed beats");
    return false;
}

// Symmetric TP+EP=3 BGEN driver (NoDraft full-batch; checks all 3 engines' draft_/step_snap_ for MTP).
static bool sym_tp3_bgen_step_trio(strata::poly::Engine& e0, void* session,
                                   SymSlotLayout* slots, const std::vector<int>& active_b,
                                   bool (*is_eos_fn)(const void*, int32_t)) {
    strata::poly::Engine* e1 = e0.next_.get();
    strata::poly::Engine* e2 = e1 ? e1->next_.get() : nullptr;
    if (!e1 || !e2 || active_b.empty()) return false;

    const bool prof_on = ::herd::env_flag_01("HERD_MUSA_BGEN_PROF", false);
    const bool use_mtp = e0.opt_.batch_mtp &&
                         e0.draft_ && e1->draft_ && e2->draft_ &&
                         e0.step_snap_ && e1->step_snap_ && e2->step_snap_ &&
                         (active_b.size() >= 1 && active_b.size() <= 8) &&
                         sym_tp3_can_take_trio(&e0, int(active_b.size()) * 2);
    if (use_mtp) {
        const int home0 = e0.bound_;
        const int home1 = e1->bound_;
        const int home2 = e2->bound_;
        struct RestoreTrioMtp {
            Engine* r[3];
            int h[3];
            ~RestoreTrioMtp() {
                for (int i = 0; i < 3; ++i) {
                    if (r[i] && r[i]->bound_ != h[i]) {
                        (void)cudaSetDevice(i);
                        try { r[i]->hold(h[i]); } catch (...) {}
                    }
                }
                (void)cudaSetDevice(0);
            }
        } rt{{&e0, e1, e2}, {home0, home1, home2}};

        constexpr int kMaxMtpSlots = 8;
        int beats = 0;
        int64_t offered = 0, accepted = 0;
        double sum_d_us = 0.0, sum_v_us = 0.0, sum_c_us = 0.0, sum_tot_us = 0.0;
        std::vector<int> cur_b = active_b;
        while (!cur_b.empty()) {
            const int m = int(cur_b.size());
            if (m < 1 || m > kMaxMtpSlots || !sym_tp3_can_take_trio(&e0, 2 * m)) return tp3_decline(beats);
            int seqs[kMaxMtpSlots]{};
            int32_t anchors[kMaxMtpSlots]{};
            bool all_room = true;
            for (int i = 0; i < m; ++i) {
                const int b = cur_b[size_t(i)];
                const SymSlotLayout& sl = slots[b];
                seqs[i] = b + 1;
                anchors[i] = sl.next;
                if ((long long)sl.held.size() + 3 > e0.max_context() || sl.produced + 1 >= sl.max_new) {
                    all_room = false;
                }
            }
            if (!all_room) {
                if (!sym_tp3_run_rows_trio(&e0, e1, e2, seqs, anchors, m, nullptr,
                                           true, true, false, false)) {
                    return tp3_decline(beats);
                }
                for (int i = 0; i < m; ++i) {
                    const int b = cur_b[size_t(i)];
                    SymSlotLayout& sl = slots[b];
                    sl.held.push_back(sl.next);
                    const int32_t tok = e2->h_picks_[i].token;
                    ++sl.produced;
                    sl.next = tok;
                    std::printf("BT %d %d\n", b, int(tok));
                    const char* fin = is_eos_fn(session, tok) ? "stop"
                                      : sl.stop ? "cancel"
                                      : sl.produced >= sl.max_new ? "length"
                                      : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                                      : nullptr;
                    if (fin) {
                        const double ms = std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - sl.t0)
                                              .count();
                        std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                        sl.active = false;
                    }
                }
                std::fflush(stdout);
                break;
            }

            const auto t_d0 = std::chrono::steady_clock::now();
            int32_t guesses[kMaxMtpSlots]{};
            for (int i = 0; i < m; ++i) guesses[i] = -1;
            SymTp3ReuseAnchorEmbed reuse_anchor{};
            if (!sym_tp3_draft_batch_trio(&e0, e1, e2, seqs, anchors, m, guesses,
                                          &reuse_anchor)) {
                return tp3_decline(beats);
            }
            const auto t_d1 = std::chrono::steady_clock::now();

            int v_seqs[2 * kMaxMtpSlots]{};
            int32_t v_toks[2 * kMaxMtpSlots]{};
            int v_snap[2 * kMaxMtpSlots]{};
            int64_t v_at[2 * kMaxMtpSlots]{};
            for (int i = 0; i < m; ++i) {
                v_seqs[2 * i] = seqs[i];
                v_seqs[2 * i + 1] = seqs[i];
                v_toks[2 * i] = anchors[i];
                v_toks[2 * i + 1] = guesses[i];
                v_snap[2 * i] = i;
                v_snap[2 * i + 1] = -1;
            }
            if (!sym_tp3_run_rows_trio(&e0, e1, e2, v_seqs, v_toks, 2 * m, v_snap,
                                       /*want_picks=*/true, /*want_logits=*/true,
                                       /*save_hn_eval=*/false, /*allow_graph=*/true, v_at,
                                       reuse_anchor.emb ? &reuse_anchor : nullptr)) {
                throw std::runtime_error("TP3: verification declined after draft");
            }
            const auto t_v1 = std::chrono::steady_clock::now();

            int kept_arr[kMaxMtpSlots]{};
            std::vector<int> next_b;
            next_b.reserve(cur_b.size());
            for (int i = 0; i < m; ++i) {
                const int b = cur_b[size_t(i)];
                SymSlotLayout& sl = slots[b];
                const int32_t p0 = e2->h_picks_[2 * i].token;
                ++offered;
                const bool p0_ends = is_eos_fn(session, p0) || sl.stop || (sl.produced + 1 >= sl.max_new) ||
                                     ((long long)sl.held.size() + 3 > e0.max_context());
                const bool hit = (!p0_ends && p0 == guesses[i]);
                kept_arr[i] = hit ? 2 : 1;
                if (hit) ++accepted;
            }

            Qwen4* cq4[3] = {dynamic_cast<Qwen4*>(&e0), dynamic_cast<Qwen4*>(e1), dynamic_cast<Qwen4*>(e2)};
            Engine* c_trio[3] = {&e0, e1, e2};
            gm::tp3_dc::CommitPlan cplan{};
            if ((m == 1 || m == 2) && cq4[0] && cq4[1] && cq4[2]) {
                gm::tp3_dc::CommitSlotInput c_in[2]{};
                for (int i = 0; i < m; ++i) {
                    c_in[i].seq = seqs[i];
                    c_in[i].kept = kept_arr[i];
                    c_in[i].p_start = v_at[2 * i];
                    c_in[i].has_rec_state = (e0.rec_n_ > 0 && e0.step_snap_ != nullptr);
                    c_in[i].has_hn = (e0.hn_ != nullptr);
                }
                const bool block_layer_ok = (cq4[0]->block_layer_ && cq4[1]->block_layer_ && cq4[2]->block_layer_ &&
                                             cq4[0]->opt_.kv_format == KvFmt::kFp16 &&
                                             cq4[1]->opt_.kv_format == KvFmt::kFp16 &&
                                             cq4[2]->opt_.kv_format == KvFmt::kFp16 &&
                                             herd::find("turboquant-kv.qwen4_attn") == nullptr &&
                                             cq4[0]->kv_ring() == 0 && cq4[1]->kv_ring() == 0 && cq4[2]->kv_ring() == 0);
                const bool any_basinkv = (cq4[0]->basinkv_on() || cq4[1]->basinkv_on() || cq4[2]->basinkv_on());
                const bool any_df2 = (cq4[0]->df2_ || cq4[1]->df2_ || cq4[2]->df2_);
                cplan = gm::tp3_dc::plan_tp3_commit(
                    c_in, m, /*cur_preserved_after_verify=*/true, block_layer_ok, any_basinkv, any_df2);
            }

            const bool use_dc1_graph =
                cplan.eligible &&
                e0.opt_.graphs && e1->opt_.graphs && e2->opt_.graphs &&
                !e0.prompt_scratch_ && !e1->prompt_scratch_ && !e2->prompt_scratch_;

            if (use_dc1_graph) {
                const int il_draft = e0.n_layer_;
                const size_t dh = size_t(e0.draft_h_floats());
                const size_t e_row = size_t(e0.n_embd_);
                long long hit_at_host[4] = {0, 0, 0, 0};
                if (cplan.hit_count > 0) {
                    tp3_check(cudaSetDevice(0), "TP3 commit: SetDevice failed");
                    for (int h = 0; h < cplan.hit_count; ++h) {
                        const int si = cplan.hit_slot_indices[h];
                        e0.hold(seqs[si]);
                        hit_at_host[2 * h] = cplan.hit_pos[h];
                        hit_at_host[2 * h + 1] = e0.turn(cplan.hit_pos[h]);
                    }
                    // Tiny 16B/32B coordinate-only upload (zero CPU embedding, zero 16 KiB H2D).
                    for (int r = 0; r < 3; ++r) {
                        tp3_check(cudaSetDevice(r), "TP3 commit: SetDevice failed");
                        tp3_check(cudaMemcpyAsync(c_trio[r]->at_, hit_at_host,
                                                  size_t(cplan.hit_count) * 2u * sizeof(long long),
                                                  cudaMemcpyHostToDevice,
                                                  static_cast<cudaStream_t>(c_trio[r]->st_)),
                                  "TP3 commit: tiny at_ H2D failed");
                    }
                }

                auto make_commit_graph_work = [&](int r) {
                    Qwen4* q4 = cq4[r];
                    return [q4, r, &seqs, &cplan, m, il_draft, dh, e_row]() {
                        tp3_check(cudaSetDevice(q4->device_), "TP3 commit graph: SetDevice failed");
                        cudaStream_t st = static_cast<cudaStream_t>(q4->st_);
                        // 1. Copy hn_ out of r_ BEFORE d_proj_ overwrites r_.
                        gm::SymMtpHPtrs hit_h_ptrs{};
                        for (int i = 0; i < m; ++i) {
                            float* dst_hn = q4->seq_state(seqs[i], q4->hn_);
                            if (dst_hn) {
                                tp3_check(cudaMemcpyAsync(dst_hn,
                                                          q4->r_ + size_t(cplan.hn_dst_r_row_idx[i]) * dh,
                                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                          "TP3 commit graph: hn_ dst copy failed");
                            }
                        }
                        for (int h = 0; h < cplan.hit_count; ++h) {
                            const int si = cplan.hit_slot_indices[h];
                            float* slot_hn = q4->seq_state(seqs[si], q4->hn_);
                            if (slot_hn) {
                                tp3_check(cudaMemcpyAsync(slot_hn + dh,
                                                          q4->r_ + size_t(cplan.hit_r_row_idx[h]) * dh,
                                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                          "TP3 commit graph: hn_ + dh copy failed");
                                hit_h_ptrs.p[h] = slot_hn + dh;
                            }
                            // Compact Verify's preserved token-1 embedding cur_[2*si+1] -> cur_[h] (8 KiB D2D).
                            if (cplan.hit_cur_row_idx[h] != h) {
                                tp3_check(cudaMemcpyAsync(q4->cur_ + size_t(h) * e_row,
                                                          q4->cur_ + size_t(cplan.hit_cur_row_idx[h]) * e_row,
                                                          e_row * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                          "TP3 commit graph: cur_ compact D2D failed");
                            }
                        }
                        // 2. Batched HIT block_rows (m_hit == 1 or 2) with zero CPU embed / zero embedding H2D.
                        if (cplan.hit_count > 0) {
                            const int mh = cplan.hit_count;
                            auto& B = q4->blocks_[size_t(il_draft)];
                            if (!gm::sym_tp2_mtp_eh_concat_ptrs(q4->cur_, hit_h_ptrs,
                                                                static_cast<const float*>(q4->d_enorm_.p),
                                                                static_cast<const float*>(q4->d_hnorm_.p),
                                                                q4->gr_xn_, q4->n_embd_, q4->hc_, mh, q4->rms_eps_, q4->st_)) {
                                throw std::runtime_error("TP3 commit graph: sym_tp2_mtp_eh_concat_ptrs failed");
                            }
                            const int total_s = mh * q4->hc_;
                            q4->lin(q4->d_proj_, q4->gr_xn_, q4->r_, total_s);
                            q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, mh);
                            if (B.idx_block > 0) {
                                Q4IdxSeqs idx{};
                                for (int h = 0; h < mh; ++h) {
                                    const auto cache = gm::tp3_qsa_cache(*q4, B, seqs[cplan.hit_slot_indices[h]]);
                                    idx.raw_ring[h] = cache.raw;
                                    idx.pool[h] = cache.pool;
                                }
                                q4->lin(B.idx_k_proj, q4->xn_, q4->idx_kraw_, mh);
                                q4_idx_store_pool_seqs(q4->idx_kraw_, fp(B.idx_k_norm), idx, q4->at_,
                                                       q4->idx_dim_, B.idx_block, q4->n_rot_, q4->theta_scale_,
                                                       q4->sections_, mh, q4->rms_eps_, q4->st_);
                            }
                            q4->lin_pair(B.wk, B.wv, q4->xn_, q4->kraw_, q4->v_, mh, q4->xq_);
                            head_norm_rope_rows(q4->kraw_, q4->head_dim_, fp(B.k_norm), q4->k_, q4->head_dim_,
                                                q4->n_kv_, q4->n_rot_, q4->theta_scale_, mh, q4->rms_eps_,
                                                q4->st_, q4->sections_, q4->at_ + 1);
                            const int kv_stride = q4->n_kv_ * q4->head_dim_;
                            for (int h = 0; h < mh; ++h) {
                                const auto cache = gm::tp3_qsa_cache(*q4, B, seqs[cplan.hit_slot_indices[h]]);
                                store_f16_at(q4->k_ + size_t(h) * size_t(kv_stride), cache.keys, kv_stride,
                                             q4->at_ + 2 * h, 1, 0, q4->st_);
                                store_f16_at(q4->v_ + size_t(h) * size_t(kv_stride), cache.vals, kv_stride,
                                             q4->at_ + 2 * h, 1, 0, q4->st_);
                            }
                        }
                        // 3. Inline MISS GDN state_ rollback inside commit graph.
                        if (q4->rec_n_ > 0 && q4->step_snap_) {
                            for (int ms = 0; ms < cplan.miss_count; ++ms) {
                                const int si = cplan.miss_slot_indices[ms];
                                float* dst_state = q4->seq_state(seqs[si], q4->state_);
                                if (dst_state) {
                                    tp3_check(cudaMemcpyAsync(dst_state,
                                                              q4->step_snap_ + size_t(si) * q4->rec_n_,
                                                              q4->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st),
                                              "TP3 commit graph: inline miss state_ rollback failed");
                                }
                            }
                        }
                    };
                };

                thread_local std::vector<int> tl_tp3_ck[3];
                cudaGraphExec_t cge[3] = {nullptr, nullptr, nullptr};
                for (int r = 0; r < 3; ++r) {
                    int head_keys[2] = {0, 0};
                    const int64_t keep_pos = c_trio[r]->pos_;
                    for (int i = 0; i < m; ++i) {
                        c_trio[r]->pos_ = v_at[2 * i] + (kept_arr[i] == 2 ? 1 : 0);
                        head_keys[i] = c_trio[r]->head_key(il_draft, 1);
                    }
                    c_trio[r]->pos_ = keep_pos;
                    gm::tp3_dc::build_commit_graph_key(
                        r, m, cplan.pattern_mask, seqs, head_keys, tl_tp3_ck[r]);
                    cge[r] = sym_tp2_lookup_cached_graph(c_trio[r], tl_tp3_ck[r]);
                }
                auto cw0 = make_commit_graph_work(0);
                auto cw1 = make_commit_graph_work(1);
                auto cw2 = make_commit_graph_work(2);
                if (!cge[0]) cge[0] = sym_tp2_capture_graph_only<true>(&e0, tl_tp3_ck[0], cw0);
                if (cge[0] && !cge[1]) cge[1] = sym_tp2_capture_graph_only<true>(e1, tl_tp3_ck[1], cw1);
                if (cge[0] && cge[1] && !cge[2]) cge[2] = sym_tp2_capture_graph_only<true>(e2, tl_tp3_ck[2], cw2);
                if (cge[0] && cge[1] && cge[2]) {
                    sym_tp3_launch_graph_trio(cge[0], e0.st_, cge[1], e1->st_, cge[2], e2->st_);
                } else {
                    gm::sym_tp3_run_parallel_3(cw0, cw1, cw2);
                }

                // 5. Update host sequence bookkeeping on all 3 ranks.
                for (int r = 0; r < 3; ++r) {
                    Engine* eng = c_trio[r];
                    for (int i = 0; i < m; ++i) {
                        const int64_t p_start = v_at[2 * i];
                        eng->hold(seqs[i]);
                        if (kept_arr[i] == 1) {
                            eng->on_keep_truncate(p_start + 1, 1, 2);
                            eng->pos_ = p_start;
                            eng->on_keep(p_start, 1);
                            eng->on_after_keep(p_start + 1);
                            eng->pos_ = p_start + 1;
                            eng->ahead_pos_ = -1;
                        } else {
                            eng->pos_ = p_start;
                            eng->on_keep(p_start, 2);
                            eng->on_after_keep(p_start + 2);
                            eng->pos_ = p_start + 2;
                            eng->ahead_pos_ = -1;
                        }
                        eng->stats_.tokens += kept_arr[i];
                    }
                }
            } else {
                auto commit_one = [&](Engine* eng) {
                    return [eng, &seqs, &anchors, &guesses, &v_at, &kept_arr, m]() {
                        tp3_check(cudaSetDevice(eng->device_), "TP3: SetDevice failed");
                        cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
                        const size_t dh = size_t(eng->draft_h_floats());
                        for (int i = 0; i < m; ++i) {
                            const int64_t p_start = v_at[2 * i];
                            const int32_t pair_toks[2] = {anchors[i], guesses[i]};
                            eng->hold(seqs[i]);
                            if (kept_arr[i] == 1) {
                                if (eng->rec_n_ > 0 && eng->step_snap_) {
                                    tp3_check(cudaMemcpyAsync(eng->state_, eng->step_snap_ + size_t(i) * eng->rec_n_,
                                                          eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                                }
                                if (eng->hn_) {
                                    tp3_check(cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i) * dh,
                                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                                }
                                eng->on_keep_truncate(p_start + 1, 1, 2);
                                eng->pos_ = p_start;
                                eng->on_keep(p_start, 1);
                                eng->on_after_keep(p_start + 1);
                                eng->pos_ = p_start + 1;
                                eng->ahead_pos_ = -1;
                            } else {
                                if (eng->hn_) {
                                    tp3_check(cudaMemcpyAsync(eng->hn_ + dh, eng->r_ + size_t(2 * i) * dh,
                                                          2u * dh * sizeof(float), cudaMemcpyDeviceToDevice, st), "TP3: MemcpyAsync failed");
                                }
                                eng->pos_ = p_start;
                                eng->draft_rows(pair_toks, /*first=*/1, /*n=*/2);
                                eng->on_keep(p_start, 2);
                                eng->on_after_keep(p_start + 2);
                                eng->pos_ = p_start + 2;
                                eng->ahead_pos_ = -1;
                            }
                            eng->stats_.tokens += kept_arr[i];
                        }
                    };
                };
                auto c0 = commit_one(&e0);
                auto c1 = commit_one(e1);
                auto c2 = commit_one(e2);
                gm::sym_tp3_run_parallel_3(c0, c1, c2);
            }
            for (int i = 0; i < m; ++i) {
                const int b = cur_b[size_t(i)];
                SymSlotLayout& sl = slots[b];
                const int32_t p0 = e2->h_picks_[2 * i].token;
                const int32_t p1 = e2->h_picks_[2 * i + 1].token;
                const bool hit = kept_arr[i] == 2;
                sl.held.push_back(anchors[i]);
                ++sl.produced;
                std::printf("BT %d %d\n", b, int(p0));
                const char* fin = is_eos_fn(session, p0) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                                  : nullptr;
                if (hit) {
                    sl.held.push_back(guesses[i]);
                    ++sl.produced;
                    sl.next = p1;
                    std::printf("BT %d %d\n", b, int(p1));
                    fin = is_eos_fn(session, p1) ? "stop"
                          : sl.stop ? "cancel"
                          : sl.produced >= sl.max_new ? "length"
                          : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                          : nullptr;
                } else {
                    sl.next = p0;
                }
                if (fin) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - sl.t0)
                                          .count();
                    std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                    sl.active = false;
                } else {
                    next_b.push_back(b);
                }
            }

            const auto t_c1 = std::chrono::steady_clock::now();

            if (beats > 0) {
                sum_d_us += std::chrono::duration<double, std::micro>(t_d1 - t_d0).count();
                sum_v_us += std::chrono::duration<double, std::micro>(t_v1 - t_d1).count();
                sum_c_us += std::chrono::duration<double, std::micro>(t_c1 - t_v1).count();
                sum_tot_us += std::chrono::duration<double, std::micro>(t_c1 - t_d0).count();
            }
            ++beats;
            std::fflush(stdout);
            cur_b.swap(next_b);
        }
        {
            Engine* engs[3] = {&e0, e1, e2};
            for (int r = 0; r < 3; ++r) {
                tp3_check(cudaSetDevice(engs[r]->device_), "TP3: SetDevice failed");
                tp3_check(cudaStreamSynchronize(static_cast<cudaStream_t>(engs[r]->st_)), "TP3: StreamSynchronize failed");
            }
            tp3_check(cudaSetDevice(0), "TP3: SetDevice failed");
        }
        if (prof_on && beats > 1) {
            const double d = double(beats - 1) * 1000.0;
            const double acc_pct = offered > 0 ? (100.0 * double(accepted) / double(offered)) : 0.0;
            std::fprintf(stderr,
                         "[herd-sym-tp3] bgen_step MTP beats=%d avg_beat_ms=%.3f draft_ms=%.3f verify_ms=%.3f commit_ms=%.3f accept=%lld/%lld (%.1f%%)\n",
                         beats, sum_tot_us / d, sum_d_us / d, sum_v_us / d, sum_c_us / d,
                         static_cast<long long>(accepted), static_cast<long long>(offered), acc_pct);
        }
        return true;
    }

    const int home0 = e0.bound_, home1 = e1->bound_, home2 = e2->bound_;
    struct RestoreTrio {
        Engine* r[3];
        int h[3];
        ~RestoreTrio() {
            for (int i = 0; i < 3; ++i) {
                if (r[i] && r[i]->bound_ != h[i]) {
                    (void)cudaSetDevice(i);
                    try { r[i]->hold(h[i]); } catch (...) {}
                }
            }
            (void)cudaSetDevice(0);
        }
    } rt{{&e0, e1, e2}, {home0, home1, home2}};

    int beats = 0;
    double sum_us = 0.0;
    std::vector<int> cur_b = active_b;
    while (!cur_b.empty()) {
        const int m = int(cur_b.size());
        if (m < 1 || m > gm::kSymTp3MaxRows || !sym_tp3_can_take_trio(&e0, m)) return tp3_decline(beats);
        int seqs[gm::kSymTp3MaxRows]{};
        int32_t toks[gm::kSymTp3MaxRows]{};
        for (int i = 0; i < m; ++i) {
            seqs[i] = cur_b[size_t(i)] + 1;
            toks[i] = slots[cur_b[size_t(i)]].next;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!sym_tp3_run_rows_trio(&e0, e1, e2, seqs, toks, m, nullptr,
                                   /*want_picks=*/true, /*want_logits=*/true,
                                   /*save_hn_eval=*/false, /*allow_graph=*/true)) {
            return tp3_decline(beats);
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (beats > 0) {
            sum_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        ++beats;

        std::vector<int> next_b;
        next_b.reserve(cur_b.size());
        for (int i = 0; i < m; ++i) {
            const int b = cur_b[size_t(i)];
            SymSlotLayout& sl = slots[b];
            sl.held.push_back(sl.next);
            const int32_t tok = e2->h_picks_[i].token;
            ++sl.produced;
            sl.next = tok;
            std::printf("BT %d %d\n", b, int(tok));
            const char* fin = is_eos_fn(session, tok) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (fin) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - sl.t0)
                                      .count();
                std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                sl.active = false;
            } else {
                next_b.push_back(b);
            }
        }
        std::fflush(stdout);
        cur_b.swap(next_b);
    }
    if (prof_on && beats > 1) {
        std::fprintf(stderr, "[herd-sym-tp3] bgen_step NoDraft beats=%d avg_beat_ms=%.3f\n",
                     beats, (sum_us / double(beats - 1)) / 1000.0);
    }
    return true;
}
#endif // STRATA_USE_HIP

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)

// The weak BGEN ABI returns false for a clean decline as well as an error.
// Only the immediate caller on this thread may consume the distinction.
static thread_local bool tp3_step_error = false;
bool musa_sym_pp_bgen_failed() noexcept { return tp3_step_error; }

bool musa_sym_pp_bgen_step(strata::poly::Engine& e0, void* session,
                           const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    tp3_step_error = false;
    if (::herd::debug_trace_enabled()) {
        static std::atomic<int> seen{0};
        if (seen.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[herd-sym-pp] ENTER musa_sym_pp_bgen_step(slots=%d, e0=%p)\n", slot_count, (void*)&e0);
        }
    }
#if defined(STRATA_USE_HIP)
    const bool is_sym_tp3 = sym_tp3_can_take_trio(&e0, slot_count);
#else
    const bool is_sym_tp3 = false;
#endif
    const bool is_sym_tp2 = !is_sym_tp3 && sym_tp2_can_take_pair(&e0, slot_count);
    if (!slots_vec || !is_eos_fn || slot_count < 1 || (!is_sym_tp3 && !is_sym_tp2 && !sym_pp_can_take_pair(&e0, slot_count))) {
        return false;
    }

    const auto* vec_ptrs = static_cast<const std::byte* const*>(slots_vec);
    auto* begin = const_cast<std::byte*>(vec_ptrs[0]);
    auto* end = const_cast<std::byte*>(vec_ptrs[1]);
    if (reinterpret_cast<std::uintptr_t>(end) - reinterpret_cast<std::uintptr_t>(begin) !=
        size_t(slot_count) * sizeof(SymSlotLayout)) {
        return false;
    }
    auto* slots = reinterpret_cast<SymSlotLayout*>(begin);

    std::vector<int> active_b;
    active_b.reserve(size_t(slot_count));
    for (int b = 0; b < slot_count; ++b) {
        if (!slots[b].active) continue;
        if (!sym_slot_greedy(slots[b])) return false; // non-greedy falls back cleanly to upstream sampler
        active_b.push_back(b);
    }
    if (active_b.empty()) return false;
#if defined(STRATA_USE_HIP)
    if (is_sym_tp3) {
        try {
            return sym_tp3_bgen_step_trio(e0, session, slots, active_b, is_eos_fn);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[herd-sym-tp3] bgen_step exception: %s\n", ex.what());
        } catch (...) {
            std::fprintf(stderr, "[herd-sym-tp3] unknown bgen_step exception\n");
        }
        tp3_step_error = true;
        return false;
    }
#endif
    if (is_sym_tp2) {
        try {
            return sym_tp2_bgen_step_pair(e0, session, slots, active_b, is_eos_fn);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[herd-sym-tp2] bgen_step exception: %s\n", ex.what());
            return false;
        }
    }
    if (e0.steps_guesses()) {
        return musa_sym_pp_bgen_mtp_tiktok(e0, session, slots, active_b, is_eos_fn);
    }

    strata::poly::Engine* e1 = e0.next_.get();
    const auto emit_group = [&](const std::vector<int>& group_b) -> bool {
        bool all_alive = true;
        for (size_t i = 0; i < group_b.size(); ++i) {
            const int b = group_b[i];
            SymSlotLayout& sl = slots[b];
            sl.held.push_back(sl.next);
            const int32_t tok = e1->h_picks_[i].token;
            ++sl.produced;
            sl.next = tok;
            std::printf("BT %d %d\n", b, int(tok));
            const char* fin = is_eos_fn(session, tok) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (fin) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - sl.t0)
                                      .count();
                std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                sl.active = false;
                all_alive = false;
            }
        }
        std::fflush(stdout);
        return all_alive;
    };

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    try {
        // Single active slot or burst == 0:
        // Run single full-batch beat with Whole-Pass Graphs + Direct DMA D2D + 8B GPU picks!
        const int burst = sym_tiktok_burst();
        if (active_b.size() < 2 || burst <= 0) {
            const int n = int(active_b.size());
            std::vector<int> seqs(static_cast<size_t>(n));
            std::vector<int32_t> feed(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                seqs[size_t(i)] = active_b[size_t(i)] + 1;
                feed[size_t(i)] = slots[active_b[size_t(i)]].next;
            }
            if (n == 1) {
                if (herd_q4_hot_tail_prepare_single) {
                    herd_q4_hot_tail_prepare_single(&e0, seqs[0], -1);
                    herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
                }
            } else if (herd_q4_hot_tail_prepare_batch) {
                herd_q4_hot_tail_prepare_batch(&e0, seqs.data(), n);
            }
            if (!sym_pp_launch_stage0(&e0, seqs.data(), feed.data(), n, 0, -1, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            if (!sym_pp_launch_stage1(e1, seqs.data(), feed.data(), n, 0, /*picks=*/true, false, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0.st_));
            cudaSetDevice(prev_dev);
            (void)emit_group(active_b);
            return true;
        }

        // Plan A Continuous Cross-Token Interleaved Tik-Tok Pipeline (B >= 2):
        // Partition active slots into Group 0 (Tik) and Group 1 (Tok).
        const size_t mid = active_b.size() / 2;
        std::vector<int> grp[2];
        grp[0].assign(active_b.begin(), active_b.begin() + ptrdiff_t(mid));
        grp[1].assign(active_b.begin() + ptrdiff_t(mid), active_b.end());

        auto fill_batch = [&](int g, std::vector<int>& seqs, std::vector<int32_t>& feed) {
            const size_t m = grp[g].size();
            seqs.resize(m);
            feed.resize(m);
            for (size_t i = 0; i < m; ++i) {
                seqs[i] = grp[g][i] + 1;
                feed[i] = slots[grp[g][i]].next;
            }
        };

        std::vector<int> seqs0, seqs1;
        std::vector<int32_t> feed0, feed1;

        // Wave M8-D (Bug A2): Sync QSA hot-tail per Tik-Tok group before launching beats
        // (1-seq groups use q4attn hot-tail -> prepare_single; >=2-seq groups use q4rows cold -> prepare_batch).
        for (int g = 0; g < 2; ++g) {
            fill_batch(g, seqs0, feed0);
            if (seqs0.size() == 1) {
                if (herd_q4_hot_tail_prepare_single) {
                    herd_q4_hot_tail_prepare_single(&e0, seqs0[0], -1);
                    herd_q4_hot_tail_prepare_single(e1, seqs0[0], -1);
                }
            } else if (!seqs0.empty() && herd_q4_hot_tail_prepare_batch) {
                herd_q4_hot_tail_prepare_batch(&e0, seqs0.data(), int(seqs0.size()));
            }
        }

        // Prime Beat 0: launch Group 0 on GPU0 -> Direct DMA D2D to GPU1 inbox1[0]
        fill_batch(0, seqs0, feed0);
        if (!sym_pp_launch_stage0(&e0, seqs0.data(), feed0.data(), int(seqs0.size()), 0, -1, true)) {
            cudaSetDevice(prev_dev);
            return false;
        }

        int inflight = 0; // Group currently landed/in-flight to GPU1 inbox1[inflight]
        int prev_dma_slot = 0;
        int rounds_done = 0;
        const int max_beats = std::max(1, burst * 2 - 1);

        // Steady-state Tik-Tok beats:
        // GPU1 runs Group[inflight] L20..39 + 8B picks CONCURRENTLY with GPU0 running Group[other] L0..19 + DMA!
        for (int beat = 0; beat < max_beats; ++beat) {
            const int cur_g1 = inflight;
            const int cur_g0 = 1 - inflight;
            fill_batch(cur_g1, seqs1, feed1);
            fill_batch(cur_g0, seqs0, feed0);

            // Launch GPU1 first, then immediately launch GPU0 (single host thread, 0 sync between them -> 100% parallel!)
            if (!sym_pp_launch_stage1(e1, seqs1.data(), feed1.data(), int(seqs1.size()), cur_g1, /*picks=*/true, false, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            if (!sym_pp_launch_stage0(&e0, seqs0.data(), feed0.data(), int(seqs0.size()), cur_g0, prev_dma_slot, true)) {
                cudaSetDevice(1);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
                cudaSetDevice(prev_dev);
                return false;
            }
            prev_dma_slot = cur_g0;

            // Harvest GPU1's 8B picks for Group[cur_g1] while GPU0 finishes Group[cur_g0] in parallel!
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            const bool g1_all_alive = emit_group(grp[cur_g1]);
            inflight = cur_g0;
            ++rounds_done;

            if (!g1_all_alive) break; // Any slot finished -> drain final in-flight group cleanly!
            // Also check if next beat's Group[cur_g1] (which just produced) still has all slots active
            bool next_g0_ok = true;
            for (int b : grp[cur_g1]) {
                if (!slots[b].active || slots[b].stop) next_g0_ok = false;
            }
            if (!next_g0_ok) break;
        }

        // Drain Beat: finish the single in-flight group on GPU1 so e0 & e1 end 100% synchronized!
        fill_batch(inflight, seqs1, feed1);
        if (sym_pp_launch_stage1(e1, seqs1.data(), feed1.data(), int(seqs1.size()), inflight, /*picks=*/true, false, true)) {
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            (void)emit_group(grp[inflight]);
        }
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0.st_));
        cudaSetDevice(prev_dev);
        sym_pp_tel().bgen_beats.fetch_add(uint64_t(rounds_done + 1), std::memory_order_relaxed);
        return true;
    } catch (const std::exception& err) {
        cudaSetDevice(prev_dev);
        std::fprintf(stderr, "[herd-sym-pp] bgen Tik-Tok fallback after error: %s\n", err.what());
        return false;
    }
}
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif
#endif

} // namespace herd::grouped_moe

extern "C" __attribute__((visibility("default"))) void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept {
    auto* q4 = static_cast<strata::poly::Qwen4*>(qwen4_ptr);
    if (!q4) return;
    const auto* existing = herd::grouped_moe::sym_tp2_lookup_engine(q4);
    if (!existing) return;
    if (existing->geom_applied) return;

    const bool ok_geom =
        (q4->k_heads_ > 0 && (q4->k_heads_ % 2 == 0)) &&
        (q4->v_heads_ > 0 && (q4->v_heads_ % 2 == 0)) &&
        (q4->d_inner_ > 0 && (q4->d_inner_ % 2 == 0)) &&
        (q4->conv_dim_ > 0 && (q4->conv_dim_ % 2 == 0)) &&
        (q4->n_head_ == 16 && q4->n_kv_ == 2) &&
        (q4->n_ff_shexp_ == 512) &&
        (q4->n_expert_ > 0 && (q4->n_expert_ % 2 == 0)) &&
        (q4->n_used_ == 8) &&
        (q4->n_vocab_ >= 256);
    if (!ok_geom) {
        std::fprintf(stderr,
                     "[herd-sym-tp2] incompatible Qwen4 geometry (k=%d v=%d h=%d kv=%d sh=%d exp=%d used=%d); disabling\n",
                     q4->k_heads_, q4->v_heads_, q4->n_head_, q4->n_kv_,
                     q4->n_ff_shexp_, q4->n_expert_, q4->n_used_);
        herd::grouped_moe::sym_tp2_unregister_engine(q4);
        return;
    }

    herd::grouped_moe::SymTp2EngineInfo info = *existing;
    info.orig_k_heads = q4->k_heads_;
    info.orig_v_heads = q4->v_heads_;
    info.orig_d_inner = q4->d_inner_;
    info.orig_conv_dim = q4->conv_dim_;
    info.orig_n_head = q4->n_head_;
    info.orig_n_kv = q4->n_kv_;
    info.orig_n_ff_shexp = q4->n_ff_shexp_;
    info.orig_n_expert = q4->n_expert_;
    info.orig_n_used = q4->n_used_;
    const int dv = q4->opt_.draft_vocab > 0 ? q4->opt_.draft_vocab : q4->draft_rows();
    info.vocab = herd::grouped_moe::sym_tp2_make_vocab_layout(q4->n_vocab_, dv);
    info.geom_applied = true;
    (void)herd::grouped_moe::sym_tp2_register_engine(info);

    // Apply exact half-width geometry before Engine::load() allocates dense arena, caches & scratch!
    q4->k_heads_ /= 2;
    q4->v_heads_ /= 2;
    q4->d_inner_ /= 2;
    q4->conv_dim_ /= 2;
    q4->n_head_ /= 2;
    q4->n_kv_ /= 2;
    q4->n_ff_shexp_ /= 2;

    std::fprintf(stderr,
                 "[herd-sym-tp2] rank=%d half-width geometry active: GDN(k=%d,v=%d,conv=%d,inner=%d) "
                 "QSA(h=%d,kv=%d) Shared(ff=%d) Vocab(local=%d, draft_half=%d)\n",
                 info.rank, q4->k_heads_, q4->v_heads_, q4->conv_dim_, q4->d_inner_,
                 q4->n_head_, q4->n_kv_, q4->n_ff_shexp_,
                 info.vocab.local_rows(info.rank), info.vocab.half_draft);
}
#if defined(STRATA_USE_HIP)
extern "C" __attribute__((visibility("default"))) void herd_musa_sym_tp3_on_q4_geometry(void* qwen4_ptr) noexcept {
    auto* q4 = static_cast<strata::poly::Qwen4*>(qwen4_ptr);
    if (!q4) return;
    const auto* existing = herd::grouped_moe::sym_tp3_lookup_engine(q4);
    if (!existing) return;
    if (existing->orig_n_head > 0) return;

    const auto geom = herd::grouped_moe::sym_tp3_geometry_for_rank(existing->rank);
    const bool ok_geom =
        geom.valid &&
        (q4->k_heads_ == 16 && q4->v_heads_ == 32) &&
        (q4->d_inner_ == 4096 && q4->conv_dim_ == 8192) &&
        (q4->n_head_ == 16 && q4->n_kv_ == 2) &&
        (q4->n_ff_shexp_ == 512) &&
        (q4->n_expert_ > 0 && q4->n_expert_ == 256) &&
        (q4->n_used_ == 8) &&
        (q4->n_vocab_ >= 256 && (q4->n_vocab_ & 63) == 0);
    if (!ok_geom) {
        std::fprintf(stderr,
                     "[herd-sym-tp3] incompatible Qwen4 geometry (k=%d v=%d inner=%d conv=%d h=%d kv=%d sh=%d exp=%d used=%d vocab=%d); disabling\n",
                     q4->k_heads_, q4->v_heads_, q4->d_inner_, q4->conv_dim_,
                     q4->n_head_, q4->n_kv_, q4->n_ff_shexp_, q4->n_expert_, q4->n_used_, q4->n_vocab_);
        herd::grouped_moe::sym_tp3_unregister_engine(q4);
        return;
    }

    herd::grouped_moe::SymTp3EngineInfo info = *existing;
    info.geom = geom;
    info.orig_n_head = q4->n_head_;
    info.orig_n_kv = q4->n_kv_;
    info.orig_k_heads = q4->k_heads_;
    info.orig_v_heads = q4->v_heads_;
    info.orig_d_inner = q4->d_inner_;
    info.orig_conv_dim = q4->conv_dim_;
    info.orig_n_ff_shexp = q4->n_ff_shexp_;
    const int dv = q4->opt_.draft_vocab > 0 ? q4->opt_.draft_vocab : q4->draft_rows();
    info.vocab = herd::grouped_moe::sym_tp3_make_vocab_layout(q4->n_vocab_, dv);
    herd::grouped_moe::sym_tp3_register_engine(info);

    q4->k_heads_ = geom.gdn_k_heads;
    q4->v_heads_ = geom.gdn_v_heads;
    q4->d_inner_ = geom.gdn_d_inner;
    q4->conv_dim_ = geom.gdn_conv_dim;
    q4->n_head_ = geom.qsa_n_head;
    q4->n_kv_ = geom.qsa_n_kv;
    q4->n_ff_shexp_ = geom.sh_ff;

    std::fprintf(stderr,
                 "[herd-sym-tp3] rank=%d geometry active: GDN(k=%d,v=%d,conv=%d,inner=%d) "
                 "QSA(h=%d,kv=%d,wo_in=%d) Shared(run=%d,ff=%d,off=%d) ExpertRem=%d Vocab(local=%d,draft=%d)\n",
                 info.rank, q4->k_heads_, q4->v_heads_, q4->conv_dim_, q4->d_inner_,
                 q4->n_head_, q4->n_kv_, geom.qsa_wo_n_in,
                 geom.run_shared ? 1 : 0, geom.sh_ff, geom.sh_off,
                 geom.expert_rem, info.vocab.local_rows[info.rank], info.vocab.local_draft[info.rank]);
}
#endif
// Wave L2A (#4) + Wave R3-C: Zero-coupling C export queried via dlsym(RTLD_DEFAULT, ...) by leapquant-v3
// so GDN raw-FP16 kernels skip dead wo_q8 quantization ONLY when b.wo is actually repacked as U4!
extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_dense(const void* ptr) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    const auto* u4 = ptr ? herd::grouped_moe::imma_lookup_u4_dense(ptr) : nullptr;
    return u4 != nullptr && !u4->is_u3;
}
#endif // HERD_IMMA_REPACK_ENGINE
