#if defined(HERD_IMMA_REPACK_ENGINE)
// ============================================================================
// Wave CDM-10B + Wave R3-A: Symmetric Zero-Host BAR2/Coherent-Host TP+EP=2 Dual-Engine Orchestrator
// ============================================================================

template <bool Strict = false, typename Fn>
cudaGraphExec_t sym_tp2_capture_graph_only(Engine* e, const std::vector<int>& wkey, Fn&& work) {
    const bool _gdbg = ((::herd::env_flag_01("HERD_ROCM_TP3_VERIFY_PROF", false)) || (::herd::env_flag_01("HERD_MUSA_BGEN_PROF", false)));
    if (!e || !e->opt_.graphs || e->prompt_scratch_ || wkey.empty()) { if (_gdbg) { static int _c1 = 0; if (_c1++ < 6) { std::fprintf(stderr, "[tp3-graph] fail-guard dev=%d graphs=%d pscratch=%d wkey=%zu\n", e ? e->device_ : -1, e ? (int)e->opt_.graphs : -1, e ? (int)e->prompt_scratch_ : -1, wkey.size()); std::fflush(stderr); } } return nullptr; }
    const int dev = e->device_;
    if (cudaSetDevice(dev) != cudaSuccess && Strict) throw std::runtime_error("TP3 capture: device selection failed");
    void*& cached = e->step_passes_[wkey];
    if (cached) {
        e->rec_made_[cached] = e->rec_call_;
        return static_cast<cudaGraphExec_t>(cached);
    }
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
#if defined(STRATA_USE_HIP)
    if (cudaStreamBeginCapture(st, hipStreamCaptureModeRelaxed) != cudaSuccess) {
#else
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
#endif
        const cudaError_t _berr = cudaGetLastError();
        if (_gdbg) { std::fprintf(stderr, "[tp3-graph] fail-begin dev=%d err=%d (%s)\n", dev, (int)_berr, cudaGetErrorString(_berr)); std::fflush(stderr); }
        return nullptr;
    }
    e->recording_ = true;
    bool work_ok = true;
    try {
        work();
    } catch (...) {
        if constexpr (Strict) {
            e->recording_ = false;
            cudaGraph_t discarded = nullptr;
            (void)cudaStreamEndCapture(st, &discarded);
            if (discarded) (void)cudaGraphDestroy(discarded);
            throw;
        }
        work_ok = false;
    }
    e->recording_ = false;
    cudaGraph_t g = nullptr;
    const cudaError_t cerr = cudaStreamEndCapture(st, &g);
    if (!work_ok || cerr != cudaSuccess || !g) {
        (void)cudaGetLastError();
        if (_gdbg) { std::fprintf(stderr, "[tp3-graph] fail-end dev=%d work_ok=%d cerr=%d (%s) g=%p\n", dev, (int)work_ok, (int)cerr, cudaGetErrorString(cerr), (void*)g); std::fflush(stderr); }
        if (g) (void)cudaGraphDestroy(g);
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t ierr = cudaGraphInstantiateWithFlags(&exec, g, 0);
    (void)cudaGraphDestroy(g);
    if (ierr != cudaSuccess || !exec) {
        (void)cudaGetLastError();
        if (_gdbg) { std::fprintf(stderr, "[tp3-graph] fail-inst dev=%d ierr=%d (%s)\n", dev, (int)ierr, cudaGetErrorString(ierr)); std::fflush(stderr); }
        return nullptr;
    }
    cached = exec;
    e->graphs_.push_back(exec);
    e->rec_made_[exec] = e->rec_call_;
    e->recorded_ = true;
    if (_gdbg) { std::fprintf(stderr, "[tp3-graph] capture-ok dev=%d wkey_sz=%zu\n", dev, wkey.size()); std::fflush(stderr); }
    return exec;
}

static inline int sym_tp2_popcount(uint32_t x) noexcept {
#if __cplusplus >= 202002L
    return std::popcount(x);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    int c = 0;
    while (x) { x &= (x - 1u); ++c; }
    return c;
#endif
}

static inline int sym_tp2_bit_width(uint32_t x) noexcept {
#if __cplusplus >= 202002L
    return int(std::bit_width(x));
#elif defined(__GNUC__) || defined(__clang__)
    return x ? (32 - __builtin_clz(x)) : 0;
#else
    int w = 0;
    while (x) { x >>= 1u; ++w; }
    return w;
#endif
}

static inline void sym_tp2_wait_hr_event(Engine* e) {
    if (!e) return;
    (void)cudaSetDevice(e->device_);
    if (!e->ev_hr_) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
            e->ev_hr_ = ev;
        }
    } else {
        (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
    }
}

static inline void sym_tp2_record_hr_event(Engine* e) {
    if (e && e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), static_cast<cudaStream_t>(e->st_));
    }
}

#if defined(STRATA_USE_HIP)
// Wave R14-A: Dedicated per-device pinned host staging for sym_tp2_run_rows_pair (covers n <= 32,
// including b8_mtp verify n=16 where e->h_at_ cap may only be batch+1=9). Guarded per device by
// paired cudaEventSynchronize (before CPU write) and cudaEventRecord (after async H2D), and
// released deterministically in rocm_engine_destroy (zero UAF / double-free / leak).
struct SymTp2RunRowsPinned {
    float* emb = nullptr;
    long long* at = nullptr;
    cudaEvent_t ev = nullptr;
    size_t emb_floats = 0;
    int max_rows = 0;
};
static SymTp2RunRowsPinned g_sym_tp2_rr_pinned[3]{};

static inline void sym_tp2_release_run_rows_pinned(int dev) noexcept {
    if (dev < 0 || dev > 2) return;
    SymTp2RunRowsPinned& p = g_sym_tp2_rr_pinned[dev];
    if (!p.emb && !p.at && !p.ev) return;
    (void)cudaSetDevice(dev);
    if (p.ev) {
        (void)cudaEventSynchronize(p.ev);
        (void)cudaEventDestroy(p.ev);
        p.ev = nullptr;
    }
    if (p.emb) {
        (void)cudaFreeHost(p.emb);
        p.emb = nullptr;
    }
    if (p.at) {
        (void)cudaFreeHost(p.at);
        p.at = nullptr;
    }
    p.emb_floats = 0;
    p.max_rows = 0;
}

static inline SymTp2RunRowsPinned* sym_tp2_acquire_run_rows_pinned(int dev, size_t need_floats,
                                                                   int need_rows) noexcept {
    if (dev < 0 || dev > 2 || need_rows <= 0 || need_rows > 32 || need_floats == 0) return nullptr;
    SymTp2RunRowsPinned& p = g_sym_tp2_rr_pinned[dev];
    if (p.emb && p.at && p.ev && p.emb_floats >= need_floats && p.max_rows >= need_rows) {
        return &p;
    }
    sym_tp2_release_run_rows_pinned(dev);
    (void)cudaSetDevice(dev);
    const int cap_rows = std::max(need_rows, 32);
    const size_t row_stride = (need_floats + size_t(need_rows) - 1u) / size_t(need_rows);
    const size_t cap_floats = std::max(need_floats, size_t(cap_rows) * row_stride);
    void* emb_ptr = nullptr;
    void* at_ptr = nullptr;
    cudaEvent_t ev = nullptr;
    if (cudaHostAlloc(&emb_ptr, cap_floats * sizeof(float), cudaHostAllocDefault) != cudaSuccess || !emb_ptr ||
        cudaHostAlloc(&at_ptr, size_t(cap_rows) * 2u * sizeof(long long), cudaHostAllocDefault) != cudaSuccess || !at_ptr ||
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
        if (ev) (void)cudaEventDestroy(ev);
        if (at_ptr) (void)cudaFreeHost(at_ptr);
        if (emb_ptr) (void)cudaFreeHost(emb_ptr);
        (void)cudaGetLastError();
        return nullptr;
    }
    p.emb = static_cast<float*>(emb_ptr);
    p.at = static_cast<long long*>(at_ptr);
    p.ev = ev;
    p.emb_floats = cap_floats;
    p.max_rows = cap_rows;
    return &p;
}

// Wave R16-A (A2): Dedicated per-device pinned host staging for sym_tp2_draft_batch_pair so
// Draft never blocks on commit_all Phase A's e->ev_hr_ / e->h_r_. Released in rocm_engine_destroy.
static SymTp2RunRowsPinned g_sym_tp2_draft_pinned[3]{};

static inline void sym_tp2_release_draft_pinned(int dev) noexcept {
    if (dev < 0 || dev > 2) return;
    SymTp2RunRowsPinned& p = g_sym_tp2_draft_pinned[dev];
    if (!p.emb && !p.at && !p.ev) return;
    (void)cudaSetDevice(dev);
    if (p.ev) {
        (void)cudaEventSynchronize(p.ev);
        (void)cudaEventDestroy(p.ev);
        p.ev = nullptr;
    }
    if (p.emb) {
        (void)cudaFreeHost(p.emb);
        p.emb = nullptr;
    }
    if (p.at) {
        (void)cudaFreeHost(p.at);
        p.at = nullptr;
    }
    p.emb_floats = 0;
    p.max_rows = 0;
}

static inline SymTp2RunRowsPinned* sym_tp2_acquire_draft_pinned(int dev, size_t need_floats,
                                                                int need_rows) noexcept {
    if (dev < 0 || dev > 2 || need_rows <= 0 || need_rows > 16 || need_floats == 0) return nullptr;
    SymTp2RunRowsPinned& p = g_sym_tp2_draft_pinned[dev];
    if (p.emb && p.at && p.ev && p.emb_floats >= need_floats && p.max_rows >= need_rows) {
        return &p;
    }
    sym_tp2_release_draft_pinned(dev);
    (void)cudaSetDevice(dev);
    const int cap_rows = std::max(need_rows, 16);
    const size_t row_stride = (need_floats + size_t(need_rows) - 1u) / size_t(need_rows);
    const size_t cap_floats = std::max(need_floats, size_t(cap_rows) * row_stride);
    void* emb_ptr = nullptr;
    void* at_ptr = nullptr;
    cudaEvent_t ev = nullptr;
    if (cudaHostAlloc(&emb_ptr, cap_floats * sizeof(float), cudaHostAllocDefault) != cudaSuccess || !emb_ptr ||
        cudaHostAlloc(&at_ptr, size_t(cap_rows) * 2u * sizeof(long long), cudaHostAllocDefault) != cudaSuccess || !at_ptr ||
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
        if (ev) (void)cudaEventDestroy(ev);
        if (at_ptr) (void)cudaFreeHost(at_ptr);
        if (emb_ptr) (void)cudaFreeHost(emb_ptr);
        (void)cudaGetLastError();
        return nullptr;
    }
    p.emb = static_cast<float*>(emb_ptr);
    p.at = static_cast<long long*>(at_ptr);
    p.ev = ev;
    p.emb_floats = cap_floats;
    p.max_rows = cap_rows;
    return &p;
}

// Wave R16-A (A1/A2): Read-only per-engine graph cache lookup (safe to run concurrently on e0 & e1).
static inline cudaGraphExec_t sym_tp2_lookup_cached_graph(Engine* e, const std::vector<int>& wkey) noexcept {
    if (!e || !e->opt_.graphs || e->prompt_scratch_ || wkey.empty()) return nullptr;
    auto it = e->step_passes_.find(wkey);
    if (it == e->step_passes_.end() || !it->second) return nullptr;
    e->rec_made_[it->second] = e->rec_call_;
    return static_cast<cudaGraphExec_t>(it->second);
}

// Wave R16-A (A3): Draft-in-Flight anchor prestage descriptor. Filled strictly via read-only CPU
// embedding lookup into Verify pinned staging while GPU executes Draft Graph (zero GPU stream touch,
// zero cover() calls). Verified against exact seqs/anchors/positions inside sym_tp2_run_rows_pair.
struct SymTp2VerifyAnchorPrestage {
    const int* seqs = nullptr;
    const int32_t* anchors = nullptr;
    int m = 0;
    int64_t at_even[8]{};
    bool ready = false;
};
#endif

// Wave R9-A: DRY dual-GPU graph launch helper. Under HIP (when PAR_GRAPH_LAUNCH is ON),
// launches ge0 on GPU0 and ge1 on GPU1 concurrently via SymTp2PeerWorker on HIP to eliminate
// cross-GPU BAR2 startup skew; under MUSA, keeps serial launch.
static inline bool sym_tp2_launch_graph_pair(cudaGraphExec_t ge0, void* st0,
                                             cudaGraphExec_t ge1, void* st1) {
    if (!ge0 || !ge1) return false;
#if defined(STRATA_USE_HIP)
    cudaError_t l0 = cudaSuccess;
    cudaError_t l1 = cudaSuccess;
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() {
            (void)cudaSetDevice(0);
            l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(st0));
        },
        [&]() {
            (void)cudaSetDevice(1);
            l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(st1));
        });
    if (l0 == cudaSuccess && l1 == cudaSuccess) return true;
    (void)cudaGetLastError();
    return false;
#else
    (void)cudaSetDevice(0);
    const cudaError_t l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(st0));
    (void)cudaSetDevice(1);
    const cudaError_t l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(st1));
    if (l0 == cudaSuccess && l1 == cudaSuccess) return true;
    (void)cudaGetLastError();
    return false;
#endif
}

#if defined(STRATA_USE_HIP)
static inline bool sym_tp3_lmhead_argmax_segmented(int rank, const gm::SymTp3VocabLayout& vocab,
                                                   const gm::ImmaU4DenseMeta& w_local, const float* x_local,
                                                   int rows, int eff_vocab, float out_scale,
                                                   void* out_likeliest, void* scratch, size_t scratch_bytes,
                                                   void* stream) noexcept {
    if (rank < 0 || rank >= gm::kSymTp3World || !w_local.base || !w_local.is_u3 || !x_local || !scratch || !stream) {
        return false;
    }
    if (rows < 1 || rows > gm::kSymTp3MaxRows || w_local.n_in != 2048) return false;
    const int local_eff = (eff_vocab >= vocab.total_vocab)
                              ? vocab.local_rows[rank]
                              : std::min(vocab.local_draft[rank], vocab.local_rows[rank]);
    if (local_eff < 1 || local_eff > w_local.n_out) return false;
    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;
    int blocks = 0;
    if (!gm::imma_u3_lmhead_block_reduce_launch(w_local, x_local, rows, local_eff, out_scale,
                                                scratch, scratch_bytes, stream,
                                                &d_bmax, &d_bidx, &d_bsum, &blocks)) {
        return false;
    }
    return gm::sym_tp3_lmhead_reduce_merge(rank, d_bmax, d_bidx, d_bsum, blocks, rows, vocab, out_likeliest, stream);
}

static inline bool sym_tp3_can_take_trio(const Engine* e0, int n) noexcept {
    if (!e0 || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || !e1->next_ || e1->device_ != 1) return false;
    const Engine* e2 = e1->next_.get();
    if (!e2 || e2->next_ || e2->device_ != 2) return false;
    if (!gm::sym_tp3_is_ready()) return false;
    const Engine* trio[3] = {e0, e1, e2};
    for (int r = 0; r < 3; ++r) {
        const Engine* er = trio[r];
        if (!gm::sym_tp3_lookup_engine(er)) return false;
        if (n < 1 || n > gm::kSymTp3MaxRows || n > er->rows_) return false;
        if (er->opt_.dump || !er->all_cached() || er->carry_rows() != 0 || er->opt_.defer_rank >= 0) return false;
    }
    return true;
}

static inline void sym_tp3_eval_trio(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    Engine* e1 = e0 ? e0->next_.get() : nullptr;
    Engine* e2 = e1 ? e1->next_.get() : nullptr;
    if (!e0 || !e1 || !e2 || !tokens || n <= 0) {
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    if (e1->bound_ != e0->bound_) {
        (void)cudaSetDevice(1);
        e1->hold(e0->bound_);
    }
    if (e2->bound_ != e0->bound_) {
        (void)cudaSetDevice(2);
        e2->hold(e0->bound_);
    }
    (void)cudaSetDevice(0);

    std::unique_ptr<Engine> saved_n0 = std::move(e0->next_);
    std::unique_ptr<Engine> saved_n1 = std::move(e1->next_);
    const float* saved_p0 = std::exchange(e0->pass_, nullptr);
    const float* saved_p1 = std::exchange(e1->pass_, nullptr);
    const float* saved_p2 = std::exchange(e2->pass_, nullptr);
    struct ReattachTrio {
        Engine* r0;
        Engine* r1;
        Engine* r2;
        std::unique_ptr<Engine>& s0;
        std::unique_ptr<Engine>& s1;
        const float* p0;
        const float* p1;
        const float* p2;
        ~ReattachTrio() {
            r0->pass_ = p0;
            r1->pass_ = p1;
            r2->pass_ = p2;
            r1->next_ = std::move(s1);
            r0->next_ = std::move(s0);
        }
    } reattach{e0, e1, e2, saved_n0, saved_n1, saved_p0, saved_p1, saved_p2};

    e0->eval_picks_ = false;
    e1->eval_picks_ = false;
    e2->eval_picks_ = false;
    const int prefill_n = want_logits ? (n - 1) : n;
    if (prefill_n > 0) {
        gm::sym_tp3_run_parallel_3(
            [&]() { original_sym_eval(e0, tokens, prefill_n, false); },
            [&]() { original_sym_eval(e1, tokens, prefill_n, false); },
            [&]() { original_sym_eval(e2, tokens, prefill_n, false); });
    }
    if (want_logits) {
        const int32_t* last_tok_p = tokens + (n - 1);
        gm::sym_tp3_run_parallel_3(
            [&]() { original_sym_eval(e0, last_tok_p, 1, true); },
            [&]() { original_sym_eval(e1, last_tok_p, 1, true); },
            [&]() { original_sym_eval(e2, last_tok_p, 1, true); });
        const auto* tp3_info = gm::sym_tp3_lookup_engine(e0);
        if (tp3_info && tp3_info->vocab.valid() && e0->h_logits_ && e1->h_logits_ && e2->h_logits_) {
            const auto& lay = tp3_info->vocab;
            const int nv = lay.total_vocab;
            std::vector<float> buf(size_t(nv), -1.0e30f);
            float* dst_base = &buf[0];
            Engine* trio[3] = {e0, e1, e2};
            for (int r = 0; r < 3; ++r) {
                const float* src = trio[r]->h_logits_;
                const int ld = lay.local_draft[r];
                const int lt = lay.local_tail[r];
                if (ld > 0) {
                    std::memcpy(dst_base + size_t(lay.draft_start[r]), src, size_t(ld) * sizeof(float));
                }
                if (lt > 0) {
                    std::memcpy(dst_base + size_t(lay.tail_start[r]), src + size_t(ld), size_t(lt) * sizeof(float));
                }
            }
            std::memcpy(e2->h_logits_, dst_base, size_t(nv) * sizeof(float));
            tp3_dump_logits_f32(e2->h_logits_, 1, nv);
        }
    }
    (void)cudaSetDevice(0);
}

static inline bool sym_tp3_read_trio(Engine* e0, const int32_t* tokens, int n,
                                     const Engine::Mark* marks, int n_marks,
                                     const std::function<bool(int, int)>* turn,
                                     const Engine::CoRead* co, int n_co) {
    sym_fast_picks_clear_window();
    Engine* e1 = e0 ? e0->next_.get() : nullptr;
    Engine* e2 = e1 ? e1->next_.get() : nullptr;
    if (!e0 || !e1 || !e2) {
        return original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co);
    }
    if (e1->bound_ != e0->bound_) {
        (void)cudaSetDevice(1);
        e1->hold(e0->bound_);
    }
    if (e2->bound_ != e0->bound_) {
        (void)cudaSetDevice(2);
        e2->hold(e0->bound_);
    }
    (void)cudaSetDevice(0);

    std::unique_ptr<Engine> saved_n0 = std::move(e0->next_);
    std::unique_ptr<Engine> saved_n1 = std::move(e1->next_);
    const float* saved_p0 = std::exchange(e0->pass_, nullptr);
    const float* saved_p1 = std::exchange(e1->pass_, nullptr);
    const float* saved_p2 = std::exchange(e2->pass_, nullptr);
    struct ReattachTrio {
        Engine* r0;
        Engine* r1;
        Engine* r2;
        std::unique_ptr<Engine>& s0;
        std::unique_ptr<Engine>& s1;
        const float* p0;
        const float* p1;
        const float* p2;
        ~ReattachTrio() {
            r0->pass_ = p0;
            r1->pass_ = p1;
            r2->pass_ = p2;
            r1->next_ = std::move(s1);
            r0->next_ = std::move(s0);
        }
    } reattach{e0, e1, e2, saved_n0, saved_n1, saved_p0, saved_p1, saved_p2};

    if (n_co == 0 && n > 0 && tokens && e0->all_cached() && e1->all_cached() && e2->all_cached()) {
        for (int k = 0; k < n_marks; ++k) {
            if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n) {
                throw std::logic_error("read: the marks rise, above 0 and below the tokens read");
            }
        }
        const int max_rows = std::max(1, std::min(e0->rows_, std::min(e1->rows_, e2->rows_)));
        struct Chunk { int at, m, mark; };
        std::vector<Chunk> chunks;
        for (int at = 0, k = 0; at < n;) {
            const int m = std::min(max_rows, (k < n_marks ? marks[k].at : n) - at);
            const bool ends = (k < n_marks && at + m == marks[k].at);
            chunks.push_back({at, m, ends ? k : -1});
            at += m;
            k += ends ? 1 : 0;
        }
        e0->eval_picks_ = false;
        e1->eval_picks_ = false;
        e2->eval_picks_ = false;
        const int total_calls = int(chunks.size());
        static const bool measure_wall = ::herd::parse_strict_01_getenv("herd-sym-tp3", "HERD_ROCM_TP3_PP_WALL", false);
        auto drain = [&] {
            auto sync = [](Engine* e) {
                if (cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_)) != cudaSuccess)
                    throw std::runtime_error("TP3: prefill stream synchronization failed");
            };
            gm::sym_tp3_run_parallel_3([&] { sync(e0); }, [&] { sync(e1); }, [&] { sync(e2); });
        };
        std::chrono::steady_clock::time_point start;
        if (measure_wall) {
            if (tp3_pp_prof_enabled() || tp3_kl_causal_probe_enabled() || tp3_dump_logits_path())
                throw std::runtime_error("TP3: measure prefill without profiling or logits diagnostics");
            drain();
            start = std::chrono::steady_clock::now();
        }
        for (int c = 0; c < total_calls; ++c) {
            const Chunk& ch = chunks[size_t(c)];
            const bool do_pp_prof = tp3_pp_prof_enabled() && ch.m > gm::kSymTp3MaxRows;
            const auto t_ch0 = do_pp_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            gm::sym_tp3_run_parallel_3(
                [&]() {
                    const int ci = do_pp_prof ? tp3_pp_prof_begin(0, kTp3ProfChunk, e0->st_) : -1;
                    original_sym_eval(e0, tokens + ch.at, ch.m, false);
                    if (ci >= 0) tp3_pp_prof_end(0, kTp3ProfChunk, ci, e0->st_);
                },
                [&]() {
                    const int ci = do_pp_prof ? tp3_pp_prof_begin(1, kTp3ProfChunk, e1->st_) : -1;
                    original_sym_eval(e1, tokens + ch.at, ch.m, false);
                    if (ci >= 0) tp3_pp_prof_end(1, kTp3ProfChunk, ci, e1->st_);
                },
                [&]() {
                    const int ci = do_pp_prof ? tp3_pp_prof_begin(2, kTp3ProfChunk, e2->st_) : -1;
                    original_sym_eval(e2, tokens + ch.at, ch.m, false);
                    if (ci >= 0) tp3_pp_prof_end(2, kTp3ProfChunk, ci, e2->st_);
                });
            if (do_pp_prof) {
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ch0).count();
                tp3_pp_prof_flush(c, total_calls, ch.m, wall_ms);
            }
            if (ch.mark >= 0 && marks && marks[ch.mark].state) {
                const size_t s0 = e0->card_state_bytes();
                const size_t s1 = e1->card_state_bytes();
                (void)cudaSetDevice(0);
                e0->save_state(marks[ch.mark].state);
                (void)cudaSetDevice(1);
                e1->save_state(marks[ch.mark].state + s0);
                (void)cudaSetDevice(2);
                e2->save_state(marks[ch.mark].state + s0 + s1);
                (void)cudaSetDevice(0);
            }
            if (turn && c + 1 < total_calls && !(*turn)(c + 1, total_calls)) {
                return false;
            }
        }
        if (measure_wall) {
            drain();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            std::fprintf(stderr, "[tp3-pp-wall] rows=%d chunks=%d first=%d last=%d marks=%d wall_ms=%.6f\n",
                         n, total_calls, chunks.front().m, chunks.back().m, n_marks, ms);
        }
        return true;
    }

    std::vector<Engine::Mark> marks1, marks2;
    if (n_marks > 0 && marks) {
        marks1.assign(marks, marks + n_marks);
        marks2.assign(marks, marks + n_marks);
        const size_t off1 = e0->card_state_bytes();
        const size_t off2 = off1 + e1->card_state_bytes();
        for (auto& m : marks1) { if (m.state) m.state += off1; }
        for (auto& m : marks2) { if (m.state) m.state += off2; }
    }
    bool ok0 = false, ok1 = false, ok2 = false;
    gm::sym_tp3_run_parallel_3(
        [&]() { ok0 = original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co); },
        [&]() { ok1 = original_sym_read(e1, tokens, n, marks1.empty() ? nullptr : marks1.data(), n_marks, nullptr, co, n_co); },
        [&]() { ok2 = original_sym_read(e2, tokens, n, marks2.empty() ? nullptr : marks2.data(), n_marks, nullptr, co, n_co); });
    return ok0 && ok1 && ok2;
}
#endif

bool sym_tp2_can_take_pair(const Engine* e0, int n) noexcept {
    if (!e0 || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1) return false;
    if (!gm::sym_tp2_is_ready()) return false;
    if (!gm::sym_tp2_lookup_engine(e0) || !gm::sym_tp2_lookup_engine(e1)) return false;
    if (n < 1 || n > 32 || n > e0->rows_ || n > e1->rows_) return false;
    if (e0->opt_.dump || e1->opt_.dump) return false;
    if (!e0->all_cached() || !e1->all_cached()) return false;
    if (e0->carry_rows() != 0 || e1->carry_rows() != 0) return false;
    if (e0->opt_.defer_rank >= 0 || e1->opt_.defer_rank >= 0) return false;
    return true;
}

// Execute a symmetric 40-layer TP+EP=2 forward pass for `n` rows (n in [1..8]) across GPU0 & GPU1.
// Supports repeated seq IDs (e.g., B=2 --batch-mtp M=4: [s0, s0, s1, s1]) with per-row snap pointers!
// Hot path (want_picks && graphs): captures ge0 on GPU0 & ge1 on GPU1 sequentially (0 GPU execution ->
// 0 deadlock) then launches ge0 & ge1 back-to-back (~4 us host overhead, 80x BAR2 AllReduce + 12B/row
// segmented-balanced lm_head argmax merge). Cold path (!want_picks or graph fallback): lockstep GPU0||GPU1!
bool sym_tp2_run_rows_pair(Engine* e0, Engine* e1,
                           const int* seqs, const int32_t* tokens, int n,
                           const int* snap_slot_for_row,
                           bool want_picks, bool want_logits,
                           bool save_hn_eval, bool allow_graph,
                           int64_t* out_at = nullptr
#if defined(STRATA_USE_HIP)
                           , const SymTp2VerifyAnchorPrestage* prestage = nullptr
#endif
                           ) {
    const auto* tp0 = gm::sym_tp2_lookup_engine(e0);
    const auto* tp1 = gm::sym_tp2_lookup_engine(e1);
#if defined(STRATA_USE_HIP)
    constexpr int kMaxSymTp2Rows = 16;
#else
    constexpr int kMaxSymTp2Rows = 8;
#endif
    if (!tp0 || !tp1 || !seqs || !tokens || n < 1 || n > kMaxSymTp2Rows) return false;
    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    if (!q4_0 || !q4_1) return false;

    const int home0 = e0->bound_;
    const int home1 = e1->bound_;
    struct RestoreBoth {
        Engine* a;
        Engine* b;
        int ha;
        int hb;
        ~RestoreBoth() {
            if (a && a->bound_ != ha) {
                (void)cudaSetDevice(0);
                try { a->hold(ha); } catch (...) {}
            }
            if (b && b->bound_ != hb) {
                (void)cudaSetDevice(1);
                try { b->hold(hb); } catch (...) {}
            }
        }
    } rb{e0, e1, home0, home1};

    (void)cudaSetDevice(0);
    e0->end_read();
    (void)cudaSetDevice(1);
    e1->end_read();

    // Compute exact per-row positions (handles repeated seqs in MTP verification!).
    std::vector<int64_t> at(size_t(n), 0);
    std::vector<int> uniq_seqs;
    std::vector<int64_t> uniq_cur;
    std::vector<int64_t> uniq_end;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= e0->sequences() || s >= e1->sequences()) return false;
        int idx = -1;
        for (size_t u = 0; u < uniq_seqs.size(); ++u) {
            if (uniq_seqs[u] == s) { idx = int(u); break; }
        }
        if (idx < 0) {
            const int64_t p = (s == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(s)].pos;
            uniq_seqs.push_back(s);
            uniq_cur.push_back(p);
            uniq_end.push_back(p);
            idx = int(uniq_seqs.size()) - 1;
        }
        at[size_t(i)] = uniq_cur[size_t(idx)];
        uniq_cur[size_t(idx)] += 1;
        uniq_end[size_t(idx)] = uniq_cur[size_t(idx)];
        if (uniq_end[size_t(idx)] > e0->opt_.max_context) {
            throw std::runtime_error("the context is full (" + std::to_string(e0->opt_.max_context) + " tokens)");
        }
    }
    if (out_at) {
        for (int i = 0; i < n; ++i) out_at[i] = at[size_t(i)];
    }

    const auto* out_u4_0 = gm::imma_lookup_u4_dense(e0->output_.p);
    const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
    size_t ds0_b = 0, ds1_b = 0;
    void* ds0 = gm::imma_lookup_decode_scratch(e0, &ds0_b);
    void* ds1 = gm::imma_lookup_decode_scratch(e1, &ds1_b);
    const bool can_fast_picks = want_picks && out_u4_0 && out_u4_0->is_u3 &&
                                out_u4_1 && out_u4_1->is_u3 && ds0 && ds1 &&
                                e1->d_picks_ && e1->h_picks_;

    bool whole_ok = allow_graph &&
                    e0->opt_.graphs && e1->opt_.graphs &&
                    !e0->prompt_scratch_ && !e1->prompt_scratch_ &&
                    (can_fast_picks || !want_logits);
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L0 = e0->layers_[size_t(il)];
        const Layer& L1 = e1->layers_[size_t(il)];
        whole_ok = L0.fixed && L1.fixed &&
                   (!L0.moe || (L0.card == 1 && !e0->batched(L0, n))) &&
                   (!L1.moe || (L1.card == 1 && !e1->batched(L1, n)));
    }

    // Cover KV cache & sync hot-tail on both GPUs before graph capture/replay.
    const size_t e_row = size_t(e0->n_embd_);
    const size_t need_emb = size_t(n) * e_row;
#if defined(STRATA_USE_HIP)
    const bool graph_absorbs_broadcast = whole_ok;
    SymTp2RunRowsPinned* pin0 = (n <= 32) ? sym_tp2_acquire_run_rows_pinned(0, need_emb, n) : nullptr;
    SymTp2RunRowsPinned* pin1 = pin0 ? sym_tp2_acquire_run_rows_pinned(1, need_emb, n) : nullptr;
    const bool use_pinned_rr = (pin0 != nullptr && pin1 != nullptr);

    // Wave R16-A (A3): Validate Draft-in-Flight prestaged even-row anchor embeddings before trusting.
    bool anchors_prestaged = false;
    if (use_pinned_rr && prestage && prestage->ready &&
        prestage->m > 0 && n == 2 * prestage->m && n <= 16 &&
        prestage->seqs && prestage->anchors) {
        anchors_prestaged = true;
        for (int k = 0; k < prestage->m; ++k) {
            if (seqs[2 * k] != prestage->seqs[k] ||
                tokens[2 * k] != prestage->anchors[k] ||
                at[size_t(2 * k)] != prestage->at_even[k]) {
                anchors_prestaged = false;
                break;
            }
        }
    }

    const int vkey_flags = (can_fast_picks ? 1 : 0) | (save_hn_eval ? 2 : 0) |
                           (want_logits ? 4 : 0) | (graph_absorbs_broadcast ? 8 : 0);
    auto fill_verify_key = [&](Engine* e, std::vector<int>& k) {
        k.clear();
        const size_t est = size_t(8 + n * (3 + (e->hi_ - e->lo_)));
        if (k.capacity() < est) k.reserve(est);
        k.push_back(0x53545032); // 'STP2' symmetric TP+EP=2 namespace
        k.push_back(n);
        k.push_back(vkey_flags);
        const int64_t keep_pos = e->pos_;
        for (int i = 0; i < n; ++i) {
            e->pos_ = at[size_t(i)];
            k.push_back(seqs[i]);
            k.push_back(snap_slot_for_row ? snap_slot_for_row[i] : -1);
            for (int il = e->lo_; il < e->hi_; ++il) k.push_back(e->head_key(il, 1));
        }
        e->pos_ = keep_pos;
    };

    thread_local std::vector<int> tl_vkey0;
    thread_local std::vector<int> tl_vkey1;
    std::vector<int>* const vkey0_buf = &tl_vkey0;
    std::vector<int>* const vkey1_buf = &tl_vkey1;
    const std::vector<int>* key0_ptr = nullptr;
    const std::vector<int>* key1_ptr = nullptr;
    cudaGraphExec_t ge0 = nullptr;
    cudaGraphExec_t ge1 = nullptr;

    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() {
            (void)cudaSetDevice(0);
            for (size_t u = 0; u < uniq_seqs.size(); ++u) {
                e0->hold(uniq_seqs[u]);
                e0->cover(uniq_end[u]);
            }
            if (n == 1 && herd_q4_hot_tail_prepare_single) {
                herd_q4_hot_tail_prepare_single(e0, seqs[0], -1);
            }
            if (use_pinned_rr && !anchors_prestaged) (void)cudaEventSynchronize(pin0->ev);
            if (whole_ok) {
                fill_verify_key(e0, *vkey0_buf);
                key0_ptr = vkey0_buf;
                ge0 = sym_tp2_lookup_cached_graph(e0, *vkey0_buf);
            }
        },
        [&]() {
            (void)cudaSetDevice(1);
            for (size_t u = 0; u < uniq_seqs.size(); ++u) {
                e1->hold(uniq_seqs[u]);
                e1->cover(uniq_end[u]);
            }
            if (n == 1 && herd_q4_hot_tail_prepare_single) {
                herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
            }
            if (use_pinned_rr && !anchors_prestaged) (void)cudaEventSynchronize(pin1->ev);
            if (whole_ok) {
                fill_verify_key(e1, *vkey1_buf);
                key1_ptr = vkey1_buf;
                ge1 = sym_tp2_lookup_cached_graph(e1, *vkey1_buf);
            }
        });
    // q4_hot_tail_prepare_batch_seq walks e0 -> e0->next_ internally; invoke once on e0 outside
    // the parallel block so both ranks never mutate e1 concurrently.
    if (n > 1 && herd_q4_hot_tail_prepare_batch) {
        (void)cudaSetDevice(0);
        herd_q4_hot_tail_prepare_batch(e0, uniq_seqs.data(), int(uniq_seqs.size()));
    }

    // Single CPU embed pass -> compact [n, n_embd] pinned H2D to both GPUs + GPU 1->streams broadcast!
    std::vector<float> h_emb;
    std::vector<long long> h_at;
    float* emb_dst0 = nullptr;
    long long* at_dst0 = nullptr;
    if (use_pinned_rr) {
        emb_dst0 = pin0->emb;
        at_dst0 = pin0->at;
    } else {
        h_emb.resize(need_emb);
        h_at.resize(size_t(n) * 2u);
        emb_dst0 = h_emb.data();
        at_dst0 = h_at.data();
    }
    const float scale = e0->embed_scale();
    (void)cudaSetDevice(0);
    if (anchors_prestaged) {
        // Even rows (anchors) already populated into BOTH pin0 & pin1 during Draft-in-Flight;
        // compute only odd rows (guesses) and mirror each odd row into pin1 for symmetric launch!
        for (int i = 1; i < n; i += 2) {
            e0->hold(seqs[i]);
            float* dst0 = pin0->emb + size_t(i) * e_row;
            if (!e0->input(tokens[i], at[size_t(i)], dst0) && scale != 1.f) {
                for (size_t k = 0; k < e_row; ++k) dst0[k] *= scale;
            }
            std::memcpy(pin1->emb + size_t(i) * e_row, dst0, e_row * sizeof(float));
            const long long t_val = e0->turn(at[size_t(i)]);
            pin0->at[size_t(2 * i)] = at[size_t(i)];
            pin0->at[size_t(2 * i + 1)] = t_val;
            pin1->at[size_t(2 * i)] = at[size_t(i)];
            pin1->at[size_t(2 * i + 1)] = t_val;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            e0->hold(seqs[i]);
            float* dst = emb_dst0 + size_t(i) * e_row;
            if (!e0->input(tokens[i], at[size_t(i)], dst) && scale != 1.f) {
                for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;
            }
            at_dst0[size_t(2 * i)] = at[size_t(i)];
            at_dst0[size_t(2 * i + 1)] = e0->turn(at[size_t(i)]);
        }
    }
#else
    for (size_t u = 0; u < uniq_seqs.size(); ++u) {
        (void)cudaSetDevice(0);
        e0->hold(uniq_seqs[u]);
        e0->cover(uniq_end[u]);
        (void)cudaSetDevice(1);
        e1->hold(uniq_seqs[u]);
        e1->cover(uniq_end[u]);
    }
    if (n == 1 && herd_q4_hot_tail_prepare_single) {
        (void)cudaSetDevice(0); herd_q4_hot_tail_prepare_single(e0, seqs[0], -1);
        (void)cudaSetDevice(1); herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
    } else if (n > 1 && herd_q4_hot_tail_prepare_batch) {
        (void)cudaSetDevice(0); herd_q4_hot_tail_prepare_batch(e0, uniq_seqs.data(), int(uniq_seqs.size()));
        (void)cudaSetDevice(1); herd_q4_hot_tail_prepare_batch(e1, uniq_seqs.data(), int(uniq_seqs.size()));
    }

    // Single CPU embed pass -> compact [n, n_embd] H2D to both GPUs + GPU 1->streams broadcast!
    std::vector<float> h_emb(need_emb);
    std::vector<long long> h_at(size_t(n) * 2u);
    const float scale = e0->embed_scale();
    (void)cudaSetDevice(0);
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        float* dst = h_emb.data() + size_t(i) * e_row;
        if (!e0->input(tokens[i], at[size_t(i)], dst) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;
        }
        h_at[size_t(2 * i)] = at[size_t(i)];
        h_at[size_t(2 * i + 1)] = e0->turn(at[size_t(i)]);
    }
#endif

    const bool single_row = (n == 1);
    thread_local std::vector<Engine::Row> tl_rows0;
    thread_local std::vector<Engine::Row> tl_rows1;
    if (tl_rows0.size() < size_t(n)) tl_rows0.resize(size_t(n));
    if (tl_rows1.size() < size_t(n)) tl_rows1.resize(size_t(n));
    Engine::Row* const rows0 = tl_rows0.data();
    Engine::Row* const rows1 = tl_rows1.data();
    for (int i = 0; i < n; ++i) {
        float* sn0 = (snap_slot_for_row && snap_slot_for_row[i] >= 0 && e0->step_snap_ && e0->rec_n_ > 0)
                         ? (e0->step_snap_ + size_t(snap_slot_for_row[i]) * e0->rec_n_)
                         : nullptr;
        float* sn1 = (snap_slot_for_row && snap_slot_for_row[i] >= 0 && e1->step_snap_ && e1->rec_n_ > 0)
                         ? (e1->step_snap_ + size_t(snap_slot_for_row[i]) * e1->rec_n_)
                         : nullptr;
        rows0[size_t(i)] = {seqs[i], at[size_t(i)], sn0};
        rows1[size_t(i)] = {seqs[i], at[size_t(i)], sn1};
    }

#if defined(STRATA_USE_HIP)
    auto stage_inputs_hip = [&](Engine* e, Engine::Row* rvec, SymTp2RunRowsPinned* pin,
                                bool copy_from_pin0, bool skip_broadcast, bool& ok_out) {
        if (use_pinned_rr && copy_from_pin0) {
            std::memcpy(pin->emb, pin0->emb, need_emb * sizeof(float));
            std::memcpy(pin->at, pin0->at, size_t(n) * 2u * sizeof(long long));
        }
        (void)cudaSetDevice(e->device_);
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        e->bell_ = false;
        e->bell_defer_ = false;
        e->windowed_ = false;
        e->snap_bits_ = 0;
        e->tok_ = tokens;
        e->reset_call();
        const float* src_emb = use_pinned_rr ? pin->emb : h_emb.data();
        const long long* src_at = use_pinned_rr ? pin->at : h_at.data();
        if (cudaMemcpyAsync(e->cur_, src_emb, need_emb * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(e->at_, src_at, size_t(n) * 2u * sizeof(long long),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            ok_out = false;
            return;
        }
        if (use_pinned_rr) {
            (void)cudaEventRecord(pin->ev, st);
        }
        if (!skip_broadcast) {
            (void)gm::sym_tp2_broadcast_hc_rows(e->cur_, e->r_, n, e->streams(), e->n_embd_, e->st_);
        }
        e->rows_of_ = single_row ? nullptr : rvec;
        e->n_rows_of_ = single_row ? 0 : n;
        e->begin_step(tokens, n);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
    };
    bool stage_ok0 = true, stage_ok1 = true;
    const bool hot_fused_launch = whole_ok && ge0 && ge1;
    cudaError_t launch_err0 = cudaSuccess, launch_err1 = cudaSuccess;
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() {
            stage_inputs_hip(e0, rows0, pin0, false, graph_absorbs_broadcast, stage_ok0);
            if (hot_fused_launch && stage_ok0) {
                launch_err0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(e0->st_));
            }
        },
        [&]() {
            stage_inputs_hip(e1, rows1, pin1, !anchors_prestaged, graph_absorbs_broadcast, stage_ok1);
            if (hot_fused_launch && stage_ok1) {
                launch_err1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(e1->st_));
            }
        });
    if (!stage_ok0 || !stage_ok1) {
        throw std::runtime_error("sym_tp2_run_rows_pair: H2D failed");
    }
    bool ran_graph = false;
    if (hot_fused_launch) {
        ran_graph = (launch_err0 == cudaSuccess && launch_err1 == cudaSuccess);
        if (!ran_graph) (void)cudaGetLastError();
    }
#else
    const bool graph_absorbs_broadcast = false;
    auto stage_inputs = [&](Engine* e, Engine::Row* rvec) {
        (void)cudaSetDevice(e->device_);
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        e->bell_ = false;
        e->bell_defer_ = false;
        e->windowed_ = false;
        e->snap_bits_ = 0;
        e->tok_ = tokens;
        e->reset_call();
        if (cudaMemcpyAsync(e->cur_, h_emb.data(), need_emb * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(e->at_, h_at.data(), size_t(n) * 2u * sizeof(long long),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            throw std::runtime_error("sym_tp2_run_rows_pair: H2D failed");
        }
        (void)gm::sym_pp_broadcast_hc_rows(e->cur_, e->r_, n, e->streams(), e->n_embd_, e->st_);
        e->rows_of_ = single_row ? nullptr : rvec;
        e->n_rows_of_ = single_row ? 0 : n;
        e->begin_step(tokens, n);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
    };
    stage_inputs(e0, rows0);
    stage_inputs(e1, rows1);
    bool ran_graph = false;
#endif

    if (!ran_graph) {
        auto build_body = [&](Engine* e, Qwen4* q4, const gm::SymTp2EngineInfo* tp,
                              const gm::ImmaU4DenseMeta* out_u4, void* ds, size_t ds_b,
                              Engine::Row* rvec, bool emit_picks_d2h) {
            return [e, q4, tp, out_u4, ds, ds_b, rvec, emit_picks_d2h,
                    single_row, n, want_logits, save_hn_eval, can_fast_picks,
                    graph_absorbs_broadcast]() {
                struct WholeRecGuard {
                    bool& on;
                    bool prev;
                    ~WholeRecGuard() { on = prev; }
                } wrg{e->whole_rec_, e->whole_rec_};
#if defined(STRATA_USE_HIP)
                HipDeferMulsigGuard hip_defer_mulsig_guard{};
                HipDeferTp2MoeArGuard hip_defer_tp2_moe_ar_guard{};
                if (graph_absorbs_broadcast) {
                    (void)gm::sym_tp2_broadcast_hc_rows(e->cur_, e->r_, n, e->streams(), e->n_embd_, e->st_);
                }
#else
                (void)graph_absorbs_broadcast;
#endif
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
#if defined(STRATA_USE_HIP)
                    const int nxt = e->next_layer(il);
                    g_allow_defer_tp2_moe_ar =
                        q4 != nullptr && nxt < e->hi_ && nxt < int(q4->blocks_.size()) &&
                        !q4->blocks_[size_t(nxt)].has_ple && !q4->df2_ && !q4->opt_.dump;
#endif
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
                        if (!gm::sym_tp2_lmhead_argmax_segmented(
                                tp->rank, tp->vocab, *out_u4, e->xn_, n, e->n_vocab_, e->output_.scale,
                                out_dst, ds, imma_work_scratch_bytes(ds_b), e->st_)) {
                            throw std::runtime_error("sym_tp2_lmhead_argmax_segmented failed");
                        }
                        if (emit_picks_d2h) {
                            (void)cudaMemcpyAsync(e->h_picks_, e->d_picks_, size_t(n) * sizeof(Likeliest),
                                                  cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        }
                    } else if (want_logits && out_u4 && ds) {
                        // Cold full-logits path (non-greedy / --dump): compute local half-vocab into e->logits_.
                        float* dst_y = (n == 1) ? e->logits_ : e->wlogits_;
                        if (!dst_y || !gm::imma_u4_dense_decode(*out_u4, e->xn_, dst_y, n, e->st_,
                                                                ds, imma_work_scratch_bytes(ds_b),
                                                                nullptr, e->output_.scale)) {
                            throw std::runtime_error("sym_tp2 full-logits imma_u4_dense_decode failed");
                        }
                    }
                }
            };
        };

        auto work0 = build_body(e0, q4_0, tp0, out_u4_0, ds0, ds0_b, rows0, false);
        auto work1 = build_body(e1, q4_1, tp1, out_u4_1, ds1, ds1_b, rows1, true);

        if (whole_ok) {
#if defined(STRATA_USE_HIP)
            std::vector<int> key0_fb, key1_fb;
            if (!key0_ptr) {
                fill_verify_key(e0, key0_fb);
                key0_ptr = &key0_fb;
            }
            if (!key1_ptr) {
                fill_verify_key(e1, key1_fb);
                key1_ptr = &key1_fb;
            }
            if (!ge0) ge0 = sym_tp2_capture_graph_only(e0, *key0_ptr, work0);
            if (ge0 && !ge1) ge1 = sym_tp2_capture_graph_only(e1, *key1_ptr, work1);
#else
            auto make_key = [&](Engine* e) {
                std::vector<int> k;
                k.reserve(size_t(8 + n * (3 + (e->hi_ - e->lo_))));
                k.push_back(0x53545032); // 'STP2' symmetric TP+EP=2 namespace
                k.push_back(n);
                k.push_back((can_fast_picks ? 1 : 0) | (save_hn_eval ? 2 : 0) | (want_logits ? 4 : 0));
                const int64_t keep_pos = e->pos_;
                for (int i = 0; i < n; ++i) {
                    e->pos_ = at[size_t(i)];
                    k.push_back(seqs[i]);
                    k.push_back(snap_slot_for_row ? snap_slot_for_row[i] : -1);
                    for (int il = e->lo_; il < e->hi_; ++il) k.push_back(e->head_key(il, 1));
                }
                e->pos_ = keep_pos;
                return k;
            };
            const auto key0 = make_key(e0);
            const auto key1 = make_key(e1);
            cudaGraphExec_t ge0 = sym_tp2_capture_graph_only(e0, key0, work0);
            cudaGraphExec_t ge1 = ge0 ? sym_tp2_capture_graph_only(e1, key1, work1) : nullptr;
#endif
            if (ge0 && ge1) {
                ran_graph = sym_tp2_launch_graph_pair(ge0, e0->st_, ge1, e1->st_);
            }
        }

        if (!ran_graph) {
            gm::sym_tp2_run_parallel_with_gpu1(work0, work1);
        }
    }

    // Cold full-logits path: gather & scatter both half-vocabs into e1->h_logits_ / e1->h_wlogits_.
    if (want_logits && !can_fast_picks) {
        const int lr0 = tp0->vocab.local_rows(0);
        const int lr1 = tp1->vocab.local_rows(1);
        std::vector<float> h0(size_t(n) * size_t(lr0));
        std::vector<float> h1(size_t(n) * size_t(lr1));
        (void)cudaSetDevice(0);
        (void)cudaMemcpyAsync(h0.data(), (n == 1) ? e0->logits_ : e0->wlogits_,
                              h0.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(e0->st_));
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        (void)cudaSetDevice(1);
        (void)cudaMemcpyAsync(h1.data(), (n == 1) ? e1->logits_ : e1->wlogits_,
                              h1.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(e1->st_));
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
        float* dst_h = (n == 1) ? e1->h_logits_ : e1->h_wlogits_;
        if (dst_h) {
            for (int r = 0; r < n; ++r) {
                float* dr = dst_h + size_t(r) * size_t(e1->n_vocab_);
                const float* s0 = h0.data() + size_t(r) * size_t(lr0);
                const float* s1 = h1.data() + size_t(r) * size_t(lr1);
                for (int j = 0; j < lr0; ++j) dr[tp0->vocab.local_to_global(0, j)] = s0[j];
                for (int j = 0; j < lr1; ++j) dr[tp1->vocab.local_to_global(1, j)] = s1[j];
            }
        }
    }

    // Update stats & advance sequence positions symmetrically on both GPUs (grouped by device, zero ping-pong).
    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(n) * int64_t(e0->n_used_);
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(n) * int64_t(e1->n_used_);
    }
    (void)cudaSetDevice(0);
    for (size_t u = 0; u < uniq_seqs.size(); ++u) {
        e0->hold(uniq_seqs[u]);
        e0->pos_ = uniq_end[u];
        e0->ahead_pos_ = -1;
    }
    (void)cudaSetDevice(1);
    for (size_t u = 0; u < uniq_seqs.size(); ++u) {
        e1->hold(uniq_seqs[u]);
        e1->pos_ = uniq_end[u];
        e1->ahead_pos_ = -1;
    }
    (void)cudaSetDevice(0);
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);
        herd_q4_hot_tail_mark_hot_ahead(e1, seqs[0]);
    }
    e0->stats_.tokens += n;
    e1->stats_.tokens += n;
    return true;
}

// Symmetric TP+EP=2 Engine::eval(tokens, n, want_logits) handling BOTH prefill (n > 1) and G1 decode (n == 1).
void sym_tp2_eval_pair(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    Engine* e1 = e0->next_.get();
    if (!e1 || n <= 0) return;

    // 1. Prefill prefix (n > 1): temporarily detach e0->next_ under RAII so GPU0 & GPU1 run
    //    upstream original_sym_eval(..., want_logits=false) in true lockstep (zero lm_head,
    //    automatic prompt_batch chunking, PLE, draft_rows KV sync, and 2x BAR2 AllReduce/layer!).
    const int prefill_n = want_logits ? (n - 1) : n;
    if (prefill_n > 0) {
        if (e1->bound_ != e0->bound_) {
            (void)cudaSetDevice(1);
            e1->hold(e0->bound_);
            (void)cudaSetDevice(0);
        }
        std::unique_ptr<Engine> saved_next = std::move(e0->next_);
        const float* saved_p0 = std::exchange(e0->pass_, nullptr);
        const float* saved_p1 = std::exchange(e1->pass_, nullptr);
        struct ReattachNext {
            Engine* head;
            Engine* tail;
            std::unique_ptr<Engine>& saved;
            const float* p0;
            const float* p1;
            ~ReattachNext() {
                head->pass_ = p0;
                tail->pass_ = p1;
                head->next_ = std::move(saved);
            }
        } reattach{e0, e1, saved_next, saved_p0, saved_p1};
        e0->eval_picks_ = false;
        e1->eval_picks_ = false;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() { original_sym_eval(e0, tokens, prefill_n, false); },
            [&]() { original_sym_eval(e1, tokens, prefill_n, false); });
    }
    if (!want_logits) return;

    // 2. Final token (n == 1 or tail of prefill): symmetric dual-GPU MUSA Graph + segmented lm_head!
    const int seq = e0->bound_;
    const int32_t last_tok = tokens[n - 1];
    const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible &&
                                 e1->d_picks_ != nullptr && e1->h_picks_ != nullptr && e1->h_logits_ != nullptr &&
                                 !e1->opt_.dump &&
                                 out_u4_1 != nullptr && out_u4_1->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    const int64_t pos_before = e1->pos_;
    const bool had_ahead = e1->draft_ && (e1->ahead_pos_ == pos_before) && (last_tok == e1->ahead_tok_);

    if (!sym_tp2_run_rows_pair(e0, e1, &seq, &last_tok, 1, nullptr,
                               eff_picks, /*want_logits=*/true, /*save_hn_eval=*/true,
                               /*allow_graph=*/true)) {
        throw std::runtime_error("sym_tp2_eval_pair: sym_tp2_run_rows_pair failed");
    }
    if (eff_picks) {
        (void)cudaSetDevice(1);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    }
    e1->picks_ = eff_picks;
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e1->h_logits_;
        g_fast_picks.vocab = e1->n_vocab_;
        g_fast_picks.valid_rows = 1;
        g_fast_picks.picks_ptr = e1->h_picks_;
    }
    // Keep blk.40 draft KV synchronized symmetrically on both GPUs if draft block is enabled.
    if (e0->draft_ && e1->draft_) {
        const int first = had_ahead ? 1 : 0;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() {
                e0->pos_ = pos_before;
                e0->draft_rows(&last_tok, first, 1);
                e0->pos_ = pos_before + 1;
            },
            [&]() {
                e1->pos_ = pos_before;
                e1->draft_rows(&last_tok, first, 1);
                e1->pos_ = pos_before + 1;
            });
    }
    (void)cudaSetDevice(0);
}

// Symmetric TP+EP=2 batched blk.40 draft for m in [1..kMaxDraftM] sequences (50/50 split blk.40 + 50/50 draft_vocab!).
// Wave R3-C: step_i >= 0 & save_own enable multi-step chained single-stream MTP (window=3/4) mirroring Qwen4::draft_step.
// Wave R5-B: HIP extends m up to 8 for B=8 --batch-mtp single-pass parallel blk.40 draft.
bool sym_tp2_draft_batch_pair(Engine* e0, Engine* e1,
                              const int* seqs, const int32_t* tokens, int m,
                              int32_t* out_guesses, bool allow_graph = true,
                              int step_i = 0, bool save_own = false
#if defined(STRATA_USE_HIP)
                              , SymTp2VerifyAnchorPrestage* prestage = nullptr
#endif
                              ) {
#if defined(STRATA_USE_HIP)
    constexpr int kMaxDraftM = 8;
#else
    constexpr int kMaxDraftM = 4;
#endif
    if (!e0 || !e1 || !seqs || !tokens || !out_guesses || m < 1 || m > kMaxDraftM || step_i < 0) return false;
    if (step_i > 0 && m != 1) return false;
    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const auto* tp0 = gm::sym_tp2_lookup_engine(e0);
    const auto* tp1 = gm::sym_tp2_lookup_engine(e1);
    if (!q4_0 || !q4_1 || !tp0 || !tp1 || !e0->draft_ || !e1->draft_) return false;
    if ((step_i > 0 || save_own) && (!e0->hn_ || !e1->hn_)) return false;
    const int il = e0->n_layer_;
    if (il < 0 || il >= int(e0->layers_.size()) || il >= int(q4_0->blocks_.size())) return false;
    const auto* out_u4_0 = gm::imma_lookup_u4_dense(e0->output_.p);
    const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
    size_t ds0_b = 0, ds1_b = 0;
    void* ds0 = gm::imma_lookup_decode_scratch(e0, &ds0_b);
    void* ds1 = gm::imma_lookup_decode_scratch(e1, &ds1_b);
    if (!out_u4_0 || !out_u4_0->is_u3 || !out_u4_1 || !out_u4_1->is_u3 || !ds0 || !ds1 ||
        !e1->d_picks_ || !e1->h_picks_) {
        return false;
    }

    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    const size_t e_row = size_t(e0->n_embd_);
    int64_t pos_arr[kMaxDraftM] = {};
    int64_t turn_arr[kMaxDraftM] = {};
    Engine::Row rows0[kMaxDraftM]{}, rows1[kMaxDraftM]{};
    gm::SymMtpHPtrs h_ptrs0{};
    gm::SymMtpHPtrs h_ptrs1{};

    const int at_cap0 = std::max(e0->opt_.window, e0->opt_.batch + 1);
    const int at_cap1 = std::max(e1->opt_.window, e1->opt_.batch + 1);
#if defined(STRATA_USE_HIP)
    SymTp2RunRowsPinned* dpin0 = sym_tp2_acquire_draft_pinned(0, size_t(m) * e_row, m);
    SymTp2RunRowsPinned* dpin1 = dpin0 ? sym_tp2_acquire_draft_pinned(1, size_t(m) * e_row, m) : nullptr;
    const bool use_draft_pin = (dpin0 != nullptr && dpin1 != nullptr);
#else
    const bool use_draft_pin = false;
#endif
    const bool use_pinned = (!use_draft_pin &&
                             e0->h_r_ != nullptr && e1->h_r_ != nullptr &&
                             e0->h_at_ != nullptr && e1->h_at_ != nullptr &&
                             m <= e0->rows_ && m <= e1->rows_ &&
                             m <= at_cap0 && m <= at_cap1);
    std::vector<float> h_emb_fb;
    long long h_at[2 * kMaxDraftM]{};
    float* emb_dst0 = nullptr;
    long long* at_dst0 = nullptr;
#if defined(STRATA_USE_HIP)
    if (use_draft_pin) {
        emb_dst0 = dpin0->emb;
        at_dst0 = dpin0->at;
    } else
#endif
    if (use_pinned) {
        sym_tp2_wait_hr_event(e0);
        sym_tp2_wait_hr_event(e1);
        emb_dst0 = e0->h_r_;
        at_dst0 = e0->h_at_;
    } else {
        h_emb_fb.resize(size_t(m) * e_row);
        emb_dst0 = h_emb_fb.data();
        at_dst0 = h_at;
    }

    const float scale = e0->embed_scale();
    const int home0 = e0->bound_, home1 = e1->bound_;
    struct RestoreBoth {
        Engine* a; Engine* b; int ha; int hb;
        ~RestoreBoth() {
            if (a && a->bound_ != ha) { (void)cudaSetDevice(0); try { a->hold(ha); } catch (...) {} }
            if (b && b->bound_ != hb) { (void)cudaSetDevice(1); try { b->hold(hb); } catch (...) {} }
        }
    } rb{e0, e1, home0, home1};

#if defined(STRATA_USE_HIP)
    const bool can_draft_graph =
        allow_graph && e0->opt_.graphs && e1->opt_.graphs &&
        !e0->prompt_scratch_ && !e1->prompt_scratch_;
    auto fill_draft_key = [&](Engine* e, const int64_t* p_arr, std::vector<int>& k) {
        k.clear();
        const size_t est = size_t(8 + 2 * m);
        if (k.capacity() < est) k.reserve(est);
        k.push_back(0x53544452); // 'STDR' symmetric TP2 draft namespace
        k.push_back(m);
        k.push_back(dr);
        k.push_back(step_i);
        k.push_back(save_own ? 1 : 0);
        const int64_t keep_pos = e->pos_;
        for (int i = 0; i < m; ++i) {
            e->pos_ = p_arr[i];
            k.push_back(seqs[i]);
            k.push_back(e->head_key(il, 1));
        }
        e->pos_ = keep_pos;
    };

    thread_local std::vector<int> tl_dkey0;
    thread_local std::vector<int> tl_dkey1;
    std::vector<int>* const dkey0_buf = &tl_dkey0;
    std::vector<int>* const dkey1_buf = &tl_dkey1;
    const std::vector<int>* dkey0_ptr = nullptr;
    const std::vector<int>* dkey1_ptr = nullptr;
    cudaGraphExec_t dge0 = nullptr;
    cudaGraphExec_t dge1 = nullptr;
    bool hot_draft_ran = false;

    {
        bool ctx_ok0 = true, ctx_ok1 = true;
        int64_t pos_arr1[kMaxDraftM] = {};
        // Parallel block #1: cover KV, build h_ptrs/rows, sync dedicated draft_pin->ev, and lookup graph cache!
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() {
                (void)cudaSetDevice(0);
                for (int k = 0; k < m; ++k) {
                    const int sk = seqs[k];
                    e0->hold(sk);
                    const int64_t p_cur = e0->pos_ + step_i;
                    if (p_cur + 1 > e0->opt_.max_context) { ctx_ok0 = false; return; }
                    e0->cover(p_cur + 1);
                    pos_arr[k] = p_cur;
                    turn_arr[k] = e0->turn(p_cur);
                    h_ptrs0.p[k] = (step_i == 0) ? e0->seq_state(sk, e0->hn_) : (e0->hn_ + size_t(e0->draft_h_floats()));
                    rows0[k] = {sk, p_cur, nullptr};
                }
                if (use_draft_pin) (void)cudaEventSynchronize(dpin0->ev);
                if (can_draft_graph) {
                    fill_draft_key(e0, pos_arr, *dkey0_buf);
                    dkey0_ptr = dkey0_buf;
                    dge0 = sym_tp2_lookup_cached_graph(e0, *dkey0_buf);
                }
            },
            [&]() {
                (void)cudaSetDevice(1);
                for (int k = 0; k < m; ++k) {
                    const int sk = seqs[k];
                    e1->hold(sk);
                    const int64_t p_cur = e1->pos_ + step_i;
                    if (p_cur + 1 > e1->opt_.max_context) { ctx_ok1 = false; return; }
                    e1->cover(p_cur + 1);
                    pos_arr1[k] = p_cur;
                    h_ptrs1.p[k] = (step_i == 0) ? e1->seq_state(sk, e1->hn_) : (e1->hn_ + size_t(e1->draft_h_floats()));
                    rows1[k] = {sk, p_cur, nullptr};
                }
                if (use_draft_pin) (void)cudaEventSynchronize(dpin1->ev);
                if (can_draft_graph) {
                    fill_draft_key(e1, pos_arr1, *dkey1_buf);
                    dkey1_ptr = dkey1_buf;
                    dge1 = sym_tp2_lookup_cached_graph(e1, *dkey1_buf);
                }
            });
        if (!ctx_ok0 || !ctx_ok1) return false;

        // Single CPU embed pass for m rows -> mirror into dpin1 before parallel launch so GPU0 & GPU1 are 100% symmetric!
        (void)cudaSetDevice(0);
        for (int k = 0; k < m; ++k) {
            e0->hold(seqs[k]);
            float* dst = emb_dst0 + size_t(k) * e_row;
            if (!e0->input(tokens[k], pos_arr[k], dst) && scale != 1.f) {
                for (size_t j = 0; j < e_row; ++j) dst[j] *= scale;
            }
            at_dst0[2 * k] = pos_arr[k];
            at_dst0[2 * k + 1] = turn_arr[k];
        }
        if (use_draft_pin) {
            std::memcpy(dpin1->emb, dpin0->emb, size_t(m) * e_row * sizeof(float));
            std::memcpy(dpin1->at, dpin0->at, size_t(m) * 2u * sizeof(long long));
        } else if (use_pinned) {
            std::memcpy(e1->h_r_, e0->h_r_, size_t(m) * e_row * sizeof(float));
            std::memcpy(e1->h_at_, e0->h_at_, size_t(m) * 2u * sizeof(long long));
        }

        auto stage_draft_fast = [&](Engine* e, SymTp2RunRowsPinned* dp) {
            (void)cudaSetDevice(e->device_);
            cudaStream_t st = static_cast<cudaStream_t>(e->st_);
            const float* src_emb = use_draft_pin ? dp->emb : (use_pinned ? e->h_r_ : h_emb_fb.data());
            const long long* src_at = use_draft_pin ? dp->at : (use_pinned ? e->h_at_ : h_at);
            (void)cudaMemcpyAsync(e->cur_, src_emb, size_t(m) * e_row * sizeof(float),
                                  cudaMemcpyHostToDevice, st);
            (void)cudaMemcpyAsync(e->at_, src_at, size_t(m) * 2u * sizeof(long long),
                                  cudaMemcpyHostToDevice, st);
            if (use_draft_pin) (void)cudaEventRecord(dp->ev, st);
            else if (use_pinned) sym_tp2_record_hr_event(e);
        };
        const bool hot_draft_fused = can_draft_graph && dge0 && dge1;
        cudaError_t dl0 = cudaSuccess, dl1 = cudaSuccess;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() {
                stage_draft_fast(e0, dpin0);
                if (hot_draft_fused) dl0 = cudaGraphLaunch(dge0, static_cast<cudaStream_t>(e0->st_));
            },
            [&]() {
                stage_draft_fast(e1, dpin1);
                if (hot_draft_fused) dl1 = cudaGraphLaunch(dge1, static_cast<cudaStream_t>(e1->st_));
            });
        if (hot_draft_fused) {
            hot_draft_ran = (dl0 == cudaSuccess && dl1 == cudaSuccess);
            if (!hot_draft_ran) (void)cudaGetLastError();
        }
    }
#else
    for (int k = 0; k < m; ++k) {
        const int sk = seqs[k];
        (void)cudaSetDevice(0);
        e0->hold(sk);
        const int64_t p_cur = e0->pos_ + step_i;
        if (p_cur + 1 > e0->opt_.max_context) return false;
        e0->cover(p_cur + 1);
        pos_arr[k] = p_cur;
        turn_arr[k] = e0->turn(pos_arr[k]);
        float* dst = emb_dst0 + size_t(k) * e_row;
        if (!e0->input(tokens[k], pos_arr[k], dst) && scale != 1.f) {
            for (size_t j = 0; j < e_row; ++j) dst[j] *= scale;
        }
        at_dst0[2 * k] = pos_arr[k];
        at_dst0[2 * k + 1] = turn_arr[k];
        h_ptrs0.p[k] = (step_i == 0) ? e0->seq_state(sk, e0->hn_) : (e0->hn_ + size_t(e0->draft_h_floats()));
        rows0[k] = {sk, pos_arr[k], nullptr};

        (void)cudaSetDevice(1);
        e1->hold(sk);
        e1->cover(pos_arr[k] + 1);
        h_ptrs1.p[k] = (step_i == 0) ? e1->seq_state(sk, e1->hn_) : (e1->hn_ + size_t(e1->draft_h_floats()));
        rows1[k] = {sk, pos_arr[k], nullptr};
    }
    if (use_pinned) {
        std::memcpy(e1->h_r_, e0->h_r_, size_t(m) * e_row * sizeof(float));
        std::memcpy(e1->h_at_, e0->h_at_, size_t(m) * 2u * sizeof(long long));
    }

    auto stage_draft = [&](Engine* e) {
        (void)cudaSetDevice(e->device_);
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        const float* src_emb = use_pinned ? e->h_r_ : h_emb_fb.data();
        const long long* src_at = use_pinned ? e->h_at_ : h_at;
        (void)cudaMemcpyAsync(e->cur_, src_emb, size_t(m) * e_row * sizeof(float),
                              cudaMemcpyHostToDevice, st);
        (void)cudaMemcpyAsync(e->at_, src_at, size_t(m) * 2u * sizeof(long long),
                              cudaMemcpyHostToDevice, st);
        if (use_pinned) sym_tp2_record_hr_event(e);
    };
    stage_draft(e0);
    stage_draft(e1);
#endif

    auto make_draft_body = [&](Qwen4* q4, const gm::SymTp2EngineInfo* tp,
                               const gm::ImmaU4DenseMeta* out_u4, void* ds, size_t ds_b,
                               gm::SymMtpHPtrs h_ptrs, Engine::Row* rvec, bool emit_d2h) {
        return [q4, tp, out_u4, ds, ds_b, h_ptrs, rvec, emit_d2h, il, m, dr, e_row, save_own]() {
            struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{q4->whole_rec_, q4->whole_rec_};
#if defined(STRATA_USE_HIP)
            HipDeferMulsigGuard hip_defer_mulsig_guard{};
            HipDeferTp2MoeArGuard hip_defer_tp2_moe_ar_guard{};
#endif
            q4->whole_rec_ = q4->recording_;
            g_allow_defer_moe_combine = false;
            g_moe_xn_cache = {};
            g_deferred_shared = {};
            q4->moe_left_ = false;
            q4->moe_left_scale_ = nullptr;

            Layer& L = q4->layers_[size_t(il)];
            auto& B = q4->blocks_[size_t(il)];
#if defined(STRATA_USE_HIP)
            if (!gm::sym_tp2_mtp_eh_concat_ptrs(q4->cur_, h_ptrs,
                                                static_cast<const float*>(q4->d_enorm_.p),
                                                static_cast<const float*>(q4->d_hnorm_.p),
                                                q4->gr_xn_, q4->n_embd_, q4->hc_, m, q4->rms_eps_, q4->st_)) {
                throw std::runtime_error("sym_tp2_draft_batch_pair: sym_tp2_mtp_eh_concat_ptrs failed");
            }
#else
            if (!gm::sym_mtp_eh_concat_ptrs(q4->cur_, h_ptrs,
                                            static_cast<const float*>(q4->d_enorm_.p),
                                            static_cast<const float*>(q4->d_hnorm_.p),
                                            q4->gr_xn_, q4->n_embd_, q4->hc_, m, q4->rms_eps_, q4->st_)) {
                throw std::runtime_error("sym_tp2_draft_batch_pair: sym_mtp_eh_concat_ptrs failed");
            }
#endif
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
            q4->moe_shared(L, il, m);
            q4->tok_ = nullptr;
            if (!q4->moe_card(L, il, m, false, -1, 0, false)) {
                if (q4->moe(L, il, m)) q4->moe_add(m);
            }
#if defined(STRATA_USE_HIP)
            g_allow_defer_tp2_moe_ar =
                !q4->opt_.dump && !(save_own && m == 1 && q4->hn_);
#endif
            q4->layer_tail(L, il, m);
            g_allow_defer_tp2_moe_ar = false;
            if (save_own && m == 1 && q4->hn_) {
                flush_pending_moe_combine();
                const size_t dh = size_t(q4->draft_h_floats());
                copy2(q4->r_, q4->hn_ + dh, int(dh), nullptr, nullptr, 0, q4->st_);
            }
            q4->gr_read(q4->d_hc_head_, q4->r_, q4->xn_, q4->xq_, nullptr, m);
            flush_pending_moe_combine();
            void* out_dst = emit_d2h ? static_cast<void*>(q4->d_picks_) : nullptr;
            if (!gm::sym_tp2_lmhead_argmax_segmented(
                    tp->rank, tp->vocab, *out_u4, q4->xn_, m, dr, q4->output_.scale,
                    out_dst, ds, imma_work_scratch_bytes(ds_b), q4->st_)) {
                throw std::runtime_error("sym_tp2_draft_batch_pair: lmhead_argmax_segmented failed");
            }
            if (emit_d2h) {
                (void)cudaMemcpyAsync(q4->h_picks_, q4->d_picks_, size_t(m) * sizeof(Likeliest),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(q4->st_));
            }
        };
    };

#if defined(STRATA_USE_HIP)
    bool ran_graph = hot_draft_ran;
#else
    bool ran_graph = false;
#endif
    if (!ran_graph) {
        auto work0 = make_draft_body(q4_0, tp0, out_u4_0, ds0, ds0_b, h_ptrs0, rows0, false);
        auto work1 = make_draft_body(q4_1, tp1, out_u4_1, ds1, ds1_b, h_ptrs1, rows1, true);

        if (allow_graph && e0->opt_.graphs && e1->opt_.graphs && !e0->prompt_scratch_ && !e1->prompt_scratch_) {
#if defined(STRATA_USE_HIP)
            std::vector<int> dk0_fb, dk1_fb;
            if (!dkey0_ptr) { fill_draft_key(e0, pos_arr, dk0_fb); dkey0_ptr = &dk0_fb; }
            if (!dkey1_ptr) { fill_draft_key(e1, pos_arr, dk1_fb); dkey1_ptr = &dk1_fb; }
            if (!dge0) dge0 = sym_tp2_capture_graph_only(e0, *dkey0_ptr, work0);
            if (dge0 && !dge1) dge1 = sym_tp2_capture_graph_only(e1, *dkey1_ptr, work1);
            if (dge0 && dge1) {
                ran_graph = sym_tp2_launch_graph_pair(dge0, e0->st_, dge1, e1->st_);
            }
#else
            auto make_dkey = [&](Engine* e) {
                std::vector<int> k;
                k.push_back(0x53544452); // 'STDR' symmetric TP2 draft namespace
                k.push_back(m);
                k.push_back(dr);
                k.push_back(step_i);
                k.push_back(save_own ? 1 : 0);
                const int64_t keep_pos = e->pos_;
                for (int i = 0; i < m; ++i) {
                    e->pos_ = pos_arr[i];
                    k.push_back(seqs[i]);
                    k.push_back(e->head_key(il, 1));
                }
                e->pos_ = keep_pos;
                return k;
            };
            cudaGraphExec_t ge0 = sym_tp2_capture_graph_only(e0, make_dkey(e0), work0);
            cudaGraphExec_t ge1 = ge0 ? sym_tp2_capture_graph_only(e1, make_dkey(e1), work1) : nullptr;
            if (ge0 && ge1) {
                ran_graph = sym_tp2_launch_graph_pair(ge0, e0->st_, ge1, e1->st_);
            }
#endif
        }
        if (!ran_graph) {
            gm::sym_tp2_run_parallel_with_gpu1(work0, work1);
        }
    }

#if defined(STRATA_USE_HIP)
    // Wave R16-A (A3): Draft-in-Flight anchor prestage — while GPUs execute ~1.5 ms Draft Graph,
    // CPU syncs previous Verify pinned events and populates even-row (anchor) embeddings & positions
    // into BOTH Verify pinned buffers using read-only static host tables (zero GPU stream touch, zero cover()).
    if (prestage && step_i == 0 && prestage->m == m && m >= 1 && m <= 8 &&
        prestage->seqs && prestage->anchors) {
        const int n_ver = 2 * m;
        const size_t ver_need_emb = size_t(n_ver) * e_row;
        SymTp2RunRowsPinned* vpin0 = sym_tp2_acquire_run_rows_pinned(0, ver_need_emb, n_ver);
        SymTp2RunRowsPinned* vpin1 = vpin0 ? sym_tp2_acquire_run_rows_pinned(1, ver_need_emb, n_ver) : nullptr;
        if (vpin0 && vpin1) {
            (void)cudaSetDevice(0);
            (void)cudaEventSynchronize(vpin0->ev);
            (void)cudaSetDevice(1);
            (void)cudaEventSynchronize(vpin1->ev);
            (void)cudaSetDevice(0);
            bool ok_pre = true;
            for (int k = 0; k < m; ++k) {
                const int sk = prestage->seqs[k];
                if (sk < 0 || sk >= e0->sequences()) { ok_pre = false; break; }
                e0->hold(sk);
                if (!e0->images_.empty() || e0->pos_ + 2 > e0->opt_.max_context) {
                    ok_pre = false;
                    break;
                }
                const int64_t p0 = e0->pos_;
                prestage->at_even[k] = p0;
                float* dst0 = vpin0->emb + size_t(2 * k) * e_row;
                if (!e0->input(prestage->anchors[k], p0, dst0) && scale != 1.f) {
                    for (size_t j = 0; j < e_row; ++j) dst0[j] *= scale;
                }
                std::memcpy(vpin1->emb + size_t(2 * k) * e_row, dst0, e_row * sizeof(float));
                const long long t0 = e0->turn(p0);
                vpin0->at[size_t(4 * k)] = p0;
                vpin0->at[size_t(4 * k + 1)] = t0;
                vpin1->at[size_t(4 * k)] = p0;
                vpin1->at[size_t(4 * k + 1)] = t0;
            }
            prestage->ready = ok_pre;
        }
    }
#endif

    (void)cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    for (int k = 0; k < m; ++k) {
        out_guesses[k] = e1->h_picks_[k].token;
    }
    if (step_i == 0) {
        (void)cudaSetDevice(0);
        for (int k = 0; k < m; ++k) {
            e0->hold(seqs[k]);
            e0->ahead_pos_ = pos_arr[k];
            e0->ahead_tok_ = tokens[k];
        }
        (void)cudaSetDevice(1);
        for (int k = 0; k < m; ++k) {
            e1->hold(seqs[k]);
            e1->ahead_pos_ = pos_arr[k];
            e1->ahead_tok_ = tokens[k];
        }
    }
    (void)cudaSetDevice(0);
    return true;
}

// Wave X42-B: Single-GPU Whole-Pass Seam (!split_ && !next_) enabling deferred MoE combine,
// fused U3 lm_head argmax (8 B/row D2H), and bounded sym_pp_exec_graph LRU pool (DP=2 fast path).
bool musa_single_gpu_can_take(const Engine* e, int n) noexcept {
    if (!e || e->split_ || e->next_) return false;
    if (e->device_ != 0 && e->device_ != 1) return false;
    if (dynamic_cast<const Qwen4*>(e) == nullptr) return false;
    if (!e->all_cached() || e->opt_.dump) return false;
    if (!e->batch_heads() || e->tail_by_rows() || e->carry_rows() != 0 || e->opt_.defer_rank >= 0) {
        return false;
    }
    if (!e->st_) return false;
    if (n < 1 || n > std::min(32, e->rows_)) return false;
    return true;
}

bool musa_single_gpu_run_rows(Engine* e, const int* seqs, const int32_t* tokens, int n,
                              bool picks, bool eval_logits_dst, bool allow_graph) {
    if (!e || !seqs || !tokens || !musa_single_gpu_can_take(e, n)) return false;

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

    e->end_read();
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= e->sequences()) return false;
        const int64_t sp = (seqs[i] == e->bound_) ? e->pos_ : e->seqs_[size_t(seqs[i])].pos;
        if (sp + 1 > e->opt_.max_context) {
            throw std::runtime_error("the context is full (" + std::to_string(e->opt_.max_context) + " tokens)");
        }
    }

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

    std::vector<int64_t> at(static_cast<size_t>(n));
    std::vector<Engine::Row> rows(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        e->hold(seqs[i]);
        if (e->image_at(e->pos_)) return false;
        e->cover(e->pos_ + 1);
        at[size_t(i)] = e->pos_;
        rows[size_t(i)] = {seqs[i], e->pos_, nullptr};
    }

    const size_t e_row = size_t(e->n_embd_);
    const size_t r_row = size_t(e->streams()) * e_row;
    const size_t r_bytes = size_t(n) * r_row * sizeof(float);
    std::vector<float> h_r(size_t(n) * r_row);
    std::vector<long long> h_at(size_t(n) * 2u);

    const float scale = e->embed_scale();
    for (int i = 0; i < n; ++i) {
        e->hold(seqs[i]);
        float* r = h_r.data() + size_t(i) * r_row;
        if (!e->input(tokens[i], at[size_t(i)], r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = at[size_t(i)];
        h_at[2 * i + 1] = e->turn(at[size_t(i)]);
    }

    e->picks_ = picks;
    e->step_picks_ = false;
    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    e->bell_ = false;
    e->bell_defer_ = false;
    e->windowed_ = false;
    e->snap_bits_ = 0;
    e->tok_ = tokens;
    e->reset_call();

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
        cudaMemcpyAsync(e->at_, h_at.data(), size_t(n) * 2u * sizeof(long long),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h2d_in_flight = true;

    const bool single_row = (n == 1);
    e->rows_of_ = single_row ? nullptr : rows.data();
    e->n_rows_of_ = single_row ? 0 : n;
    e->begin_step(tokens, n);
    e->rows_of_ = nullptr;
    e->n_rows_of_ = 0;

    bool whole_ok = allow_graph && e->opt_.graphs && !e->prompt_scratch_ &&
                    musa_b2_top2_diag_graph_ok();
    for (int il = e->lo_; il < e->hi_ && whole_ok; ++il) {
        const Layer& L = e->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e->batched(L, n)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(4 + n * (2 + (e->hi_ - e->lo_))));
        wkey.push_back(0x53475000 | (eval_logits_dst ? 2 : 0) | (picks ? 1 : 0) |
                       (e->draft_ ? 4 : 0) |
                       ((dynamic_cast<Qwen4*>(e) && dynamic_cast<Qwen4*>(e)->df2_) ? 16 : 0)); // 'SGP\0' single-GPU namespace
        wkey.push_back(n);
        const int64_t keep_pos = e->pos_;
        for (int i = 0; i < n; ++i) {
            e->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e->lo_; il < e->hi_; ++il) wkey.push_back(e->head_key(il, 1));
        }
        e->pos_ = keep_pos;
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
            e->rows_of_ = single_row ? nullptr : rows.data();
            e->n_rows_of_ = single_row ? 0 : n;
            e->layer_head(L, il, n);
            e->rows_of_ = nullptr;
            e->n_rows_of_ = 0;
            if (!L.moe) continue;
            e->moe_shared(L, il, n);
            const int nxt = e->next_layer(il);
            const bool is_df2_tap =
                (q4 != nullptr && q4->df2_ != nullptr &&
                 il < int(q4->df2_tap_slot_.size()) && q4->df2_tap_slot_[size_t(il)] >= 0);
            g_allow_defer_moe_combine =
                (q4 != nullptr && !is_df2_tap && !q4->opt_.dump &&
                 (nxt < e->hi_ ? (nxt < int(q4->blocks_.size()) && !q4->blocks_[size_t(nxt)].has_ple) : true));
            e->moe_card(L, il, n, false, -1, 0, false);
            e->layer_tail(L, il, n);
            g_allow_defer_moe_combine = false;
        }
        e->output_rows(0, n, e->xn_);
        flush_pending_moe_combine();
        if (e->draft_ && e->draft_h_from_residual() && e->hn_) {
            const size_t dh = size_t(e->draft_h_floats());
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(n) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st);
        }
        sym_pp_gpu1_tail_logits(e, n, picks, eval_logits_dst, st, /*out_row_off=*/0, /*split_lmhead=*/false,
                                at.data(), -1, nullptr);
    });

    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
        if (e->layers_[size_t(il)].moe) e->stats_.gpu_experts += int64_t(n) * int64_t(e->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e->hold(seqs[i]);
        e->pos_ = at[size_t(i)] + 1;
        e->ahead_pos_ = -1;
    }
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e, seqs[0]);
    }
    e->stats_.tokens += n;
    (void)cudaStreamSynchronize(st);
    h2d_in_flight = false;
    return true;
}

bool musa_single_gpu_step3(Engine* e, const int* seqs, const int32_t* tokens, int n) {
    if (!e || !seqs || !tokens || !musa_single_gpu_can_take(e, n)) return false;
    const bool orig_step_picks = e->step_picks_;
    const bool picks = std::exchange(e->step_picks_, false) && (e->d_picks_ != nullptr);
    if (n == 1) {
        if (herd_q4_hot_tail_prepare_single) herd_q4_hot_tail_prepare_single(e, seqs[0], -1);
    } else if (herd_q4_hot_tail_prepare_batch) {
        herd_q4_hot_tail_prepare_batch(e, seqs, n);
    }
    if (!musa_single_gpu_run_rows(e, seqs, tokens, n, picks, /*eval_logits_dst=*/false, /*allow_graph=*/true)) {
        e->step_picks_ = orig_step_picks;
        return false;
    }
    return true;
}

static bool sym_tp2_read_pair(Engine* e0, const int32_t* tokens, int n, const Engine::Mark* marks, int n_marks,
                              const std::function<bool(int, int)>* turn, const Engine::CoRead* co, int n_co) {
    sym_fast_picks_clear_window();
    Engine* e1 = e0->next_.get();
    if (!e1) return original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co);

    if (e1->bound_ != e0->bound_) {
        (void)cudaSetDevice(1);
        e1->hold(e0->bound_);
        (void)cudaSetDevice(0);
    }

    std::unique_ptr<Engine> saved_next = std::move(e0->next_);
    const float* saved_p0 = std::exchange(e0->pass_, nullptr);
    const float* saved_p1 = std::exchange(e1->pass_, nullptr);
    struct ReattachNext {
        Engine* head;
        Engine* tail;
        std::unique_ptr<Engine>& saved;
        const float* p0;
        const float* p1;
        ~ReattachNext() {
            head->pass_ = p0;
            tail->pass_ = p1;
            head->next_ = std::move(saved);
        }
    } reattach{e0, e1, saved_next, saved_p0, saved_p1};

    if (n_co == 0 && n > 0 && tokens && e0->all_cached() && e1->all_cached()) {
        for (int k = 0; k < n_marks; ++k) {
            if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n) {
                throw std::logic_error("read: the marks rise, above 0 and below the tokens read");
            }
        }
        const int max_rows = std::max(1, std::min(e0->rows_, e1->rows_));
        struct Chunk { int at, m, mark; };
        std::vector<Chunk> chunks;
        for (int at = 0, k = 0; at < n;) {
            const int m = std::min(max_rows, (k < n_marks ? marks[k].at : n) - at);
            const bool ends = (k < n_marks && at + m == marks[k].at);
            chunks.push_back({at, m, ends ? k : -1});
            at += m;
            k += ends ? 1 : 0;
        }
        e0->eval_picks_ = false;
        e1->eval_picks_ = false;
        const int total_calls = int(chunks.size());
        for (int c = 0; c < total_calls; ++c) {
            const Chunk& ch = chunks[size_t(c)];
            gm::sym_tp2_run_parallel_with_gpu1(
                [&]() { original_sym_eval(e0, tokens + ch.at, ch.m, false); },
                [&]() { original_sym_eval(e1, tokens + ch.at, ch.m, false); });
            if (ch.mark >= 0 && marks && marks[ch.mark].state) {
                (void)cudaSetDevice(0);
                e0->save_state(marks[ch.mark].state);
                (void)cudaSetDevice(1);
                e1->save_state(marks[ch.mark].state + e0->card_state_bytes());
                (void)cudaSetDevice(0);
            }
            if (turn && c + 1 < total_calls && !(*turn)(c + 1, total_calls)) {
                return false;
            }
        }
        return true;
    }

    std::vector<Engine::Mark> marks1;
    if (n_marks > 0 && marks) {
        marks1.assign(marks, marks + n_marks);
        const size_t off = e0->card_state_bytes();
        for (auto& m : marks1) {
            if (m.state) m.state += off;
        }
    }
    bool ok0 = false, ok1 = false;
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() { ok0 = original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co); },
        [&]() {
            ok1 = original_sym_read(e1, tokens, n, marks1.empty() ? nullptr : marks1.data(),
                                    n_marks, nullptr, co, n_co);
        });
    return ok0 && ok1;
}

static bool sym_tp2_draft_many_pair(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (!(e0 && seqs && tokens && guesses && n >= 1 && sym_tp2_can_take_pair(e0, 1))) return false;
    Engine* e1 = e0->next_.get();
    for (int off = 0; off < n; off += 4) {
        const int m = std::min(4, n - off);
        if (!sym_tp2_draft_batch_pair(e0, e1, seqs + off, tokens + off, m, guesses + off, true)) {
            for (int k = 0; k < m; ++k) guesses[off + k] = -1;
        }
    }
    return true;
}

bool musa_single_gpu_eval(Engine* e, const int32_t* tokens, int n, bool want_logits) {
    if (n != 1 || !want_logits || !tokens || !musa_single_gpu_can_take(e, 1)) return false;
    if ((e->draft_ && !musa_sym_pp_draft_enabled()) || e->image_at(e->pos_)) return false;
    const int seq = e->bound_;
    const int64_t pos_before = e->pos_;
    const bool had_ahead = e->draft_ && (e->ahead_pos_ == pos_before) && (tokens[0] == e->ahead_tok_);
    const bool orig_eval_picks = e->eval_picks_;
    const bool picks = std::exchange(e->eval_picks_, false) && (e->d_picks_ != nullptr);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible &&
                                 e->d_picks_ != nullptr && e->h_picks_ != nullptr && e->h_logits_ != nullptr &&
                                 !e->opt_.dump &&
                                 (dynamic_cast<Qwen4*>(e) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e, seq, -1);
    }
    if (!musa_single_gpu_run_rows(e, &seq, tokens, 1, eff_picks, /*eval_logits_dst=*/true, /*allow_graph=*/true)) {
        e->eval_picks_ = orig_eval_picks;
        return false;
    }
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e->h_logits_;
        g_fast_picks.vocab = e->n_vocab_;
        g_fast_picks.valid_rows = 1;
        g_fast_picks.picks_ptr = e->h_picks_;
    }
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
    if (e->draft_) {
        const int64_t pos_after = e->pos_;
        e->pos_ = pos_before;
        e->draft_rows(tokens, had_ahead ? 1 : 0, 1);
        e->pos_ = pos_after;
    }
    e->on_eval_done(pos_before, 1);
    return true;
}

static bool sym_tp2_window_pair(Engine* e0, const int32_t* tokens, int t) {
    if (e0 && tokens && t >= 2 && t <= 8 && sym_tp2_can_take_pair(e0, t)) {
        Engine* e1 = e0->next_.get();
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        const auto* tp0 = gm::sym_tp2_lookup_engine(e0);
        const auto* tp1 = gm::sym_tp2_lookup_engine(e1);
        const auto* out_u4_0 = gm::imma_lookup_u4_dense(e0->output_.p);
        const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
        size_t ds0_b = 0, ds1_b = 0;
        void* ds0 = gm::imma_lookup_decode_scratch(e0, &ds0_b);
        void* ds1 = gm::imma_lookup_decode_scratch(e1, &ds1_b);
        if (q4_0 && q4_1 && tp0 && tp1 && out_u4_0 && out_u4_0->is_u3 &&
            out_u4_1 && out_u4_1->is_u3 && ds0 && ds1 && e1->d_picks_ && e1->h_picks_) {
            // Wave R9-A P0 fix: use upstream snap_tokens(t) and verify popcount(sbits) fits in
            // BOTH GPUs' allocated snap_places_ BEFORE mutating eval_picks_ or issuing GPU writes.
            uint32_t sbits = 0u;
            if (e0->rec_n_ > 0 && e0->snap_) {
                if (!e1->snap_ || e0->snap_places_ <= 0 || e1->snap_places_ <= 0) {
                    return false;
                }
                sbits = e0->snap_tokens(t);
                const int min_places = std::min(e0->snap_places_, e1->snap_places_);
                if (sym_tp2_popcount(sbits) > min_places) {
                    return false;
                }
            }

            const int seq = e0->bound_;
            const int64_t pos0 = e0->pos_;
            const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                               (e1->d_picks_ != nullptr);
            const bool want_fast_picks = !picks && g_fast_picks.eligible && e1->h_wlogits_ != nullptr;
            const bool eff_picks = picks || want_fast_picks;
            e0->eval_picks_ = false;
            e1->eval_picks_ = false;
            e0->fused_draft_ready_ = false;
            e1->fused_draft_ready_ = false;

            (void)cudaSetDevice(0); e0->end_read(); e0->cover(pos0 + t);
            (void)cudaSetDevice(1); e1->end_read(); e1->cover(pos0 + t);
            if (herd_q4_hot_tail_prepare_single) {
                (void)cudaSetDevice(0); herd_q4_hot_tail_prepare_single(e0, seq, -1);
                (void)cudaSetDevice(1); herd_q4_hot_tail_prepare_single(e1, seq, -1);
            }

            const size_t e_row = size_t(e0->n_embd_);
            const int at_cap0 = std::max(e0->opt_.window, e0->opt_.batch + 1);
            const int at_cap1 = std::max(e1->opt_.window, e1->opt_.batch + 1);
            const bool use_pinned = (e0->h_r_ != nullptr && e1->h_r_ != nullptr &&
                                     e0->h_at_ != nullptr && e1->h_at_ != nullptr &&
                                     t <= e0->rows_ && t <= e1->rows_ &&
                                     t <= at_cap0 && t <= at_cap1);
            std::vector<float> h_emb_fb;
            std::vector<long long> h_at_fb;
            float* emb_dst0 = nullptr;
            long long* at_dst0 = nullptr;
            if (use_pinned) {
                sym_tp2_wait_hr_event(e0);
                sym_tp2_wait_hr_event(e1);
                emb_dst0 = e0->h_r_;
                at_dst0 = e0->h_at_;
            } else {
                h_emb_fb.resize(size_t(t) * e_row);
                h_at_fb.resize(size_t(t) * 2u);
                emb_dst0 = h_emb_fb.data();
                at_dst0 = h_at_fb.data();
            }

            const float scale = e0->embed_scale();
            (void)cudaSetDevice(0);
            for (int r = 0; r < t; ++r) {
                float* dst = emb_dst0 + size_t(r) * e_row;
                if (!e0->input(tokens[r], pos0 + r, dst) && scale != 1.f) {
                    for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;
                }
                at_dst0[size_t(2 * r)] = pos0 + r;
                at_dst0[size_t(2 * r + 1)] = e0->turn(pos0 + r);
            }
            if (use_pinned) {
                std::memcpy(e1->h_r_, e0->h_r_, size_t(t) * e_row * sizeof(float));
                std::memcpy(e1->h_at_, e0->h_at_, size_t(t) * 2u * sizeof(long long));
            }

            auto stage_win = [&](Engine* e) {
                (void)cudaSetDevice(e->device_);
                cudaStream_t st = static_cast<cudaStream_t>(e->st_);
                e->moe_left_ = false;
                e->moe_left_scale_ = nullptr;
                e->bell_ = false;
                e->bell_defer_ = false;
                e->windowed_ = true;
                e->snap_bits_ = sbits;
                e->snap_at_ = e->snap_;
                e->rows_of_ = nullptr;
                e->n_rows_of_ = 0;
                e->tok_ = tokens;
                e->reset_call();
                const float* src_emb = use_pinned ? e->h_r_ : h_emb_fb.data();
                const long long* src_at = use_pinned ? e->h_at_ : h_at_fb.data();
                (void)cudaMemcpyAsync(e->cur_, src_emb, size_t(t) * e_row * sizeof(float),
                                      cudaMemcpyHostToDevice, st);
                (void)cudaMemcpyAsync(e->at_, src_at, size_t(t) * 2u * sizeof(long long),
                                      cudaMemcpyHostToDevice, st);
                if (use_pinned) sym_tp2_record_hr_event(e);
#if defined(STRATA_USE_HIP)
                (void)gm::sym_tp2_broadcast_hc_rows(e->cur_, e->r_, t, e->streams(), e->n_embd_, e->st_);
#else
                (void)gm::sym_pp_broadcast_hc_rows(e->cur_, e->r_, t, e->streams(), e->n_embd_, e->st_);
#endif
                e->begin_step(tokens, t);
            };
            stage_win(e0);
            stage_win(e1);

            auto make_win_body = [&](Engine* e, Qwen4* q4, const gm::SymTp2EngineInfo* tp,
                                     const gm::ImmaU4DenseMeta* out_u4, void* ds, size_t ds_b,
                                     bool emit_d2h) {
                return [e, q4, tp, out_u4, ds, ds_b, emit_d2h, t, eff_picks]() {
                    struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e->whole_rec_, e->whole_rec_};
#if defined(STRATA_USE_HIP)
                    HipDeferMulsigGuard hip_defer_mulsig_guard{};
                    HipDeferTp2MoeArGuard hip_defer_tp2_moe_ar_guard{};
#endif
                    e->whole_rec_ = true;
                    e->moe_left_ = false;
                    e->moe_left_scale_ = nullptr;
                    g_allow_defer_moe_combine = false;
                    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
                        Layer& L = e->layers_[size_t(il)];
                        e->layer_head(L, il, t);
                        if (!L.moe) continue;
                        e->moe_shared(L, il, t);
                        e->moe_card(L, il, t, false, -1, 0, false);
#if defined(STRATA_USE_HIP)
                        const int nxt = e->next_layer(il);
                        g_allow_defer_tp2_moe_ar =
                            q4 != nullptr && nxt < e->hi_ && nxt < int(q4->blocks_.size()) &&
                            !q4->blocks_[size_t(nxt)].has_ple && !q4->df2_ && !q4->opt_.dump;
#endif
                        e->layer_tail(L, il, t);
                        g_allow_defer_tp2_moe_ar = false;
                    }
                    flush_pending_moe_combine();
                    if (e->draft_ && e->hn_) {
                        const size_t dh = size_t(e->draft_h_floats());
                        copy2(e->r_, e->hn_ + dh, t * int(dh), nullptr, nullptr, 0, e->st_);
                    }
                    q4->output_rows(0, t, e->xn_);
                    if (eff_picks) {
                        void* out_dst = emit_d2h ? static_cast<void*>(e->d_picks_) : nullptr;
                        if (!gm::sym_tp2_lmhead_argmax_segmented(
                                tp->rank, tp->vocab, *out_u4, e->xn_, t, e->n_vocab_, e->output_.scale,
                                out_dst, ds, imma_work_scratch_bytes(ds_b), e->st_)) {
                            throw std::runtime_error("sym_tp2_window: lmhead_argmax_segmented failed");
                        }
                        if (emit_d2h) {
                            (void)cudaMemcpyAsync(e->h_picks_, e->d_picks_, size_t(t) * sizeof(Likeliest),
                                                  cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        }
                    } else {
                        if (!e->wlogits_ || !gm::imma_u4_dense_decode(*out_u4, e->xn_, e->wlogits_, t, e->st_,
                                                                      ds, imma_work_scratch_bytes(ds_b),
                                                                      nullptr, e->output_.scale)) {
                            throw std::runtime_error("sym_tp2_window: full-logits decode failed");
                        }
                    }
                };
            };

            auto w0 = make_win_body(e0, q4_0, tp0, out_u4_0, ds0, ds0_b, false);
            auto w1 = make_win_body(e1, q4_1, tp1, out_u4_1, ds1, ds1_b, true);

            bool ran_graph = false;
            if (eff_picks && e0->opt_.graphs && e1->opt_.graphs && !e0->prompt_scratch_ && !e1->prompt_scratch_) {
                auto make_wkey = [&](Engine* e) {
                    std::vector<int> k;
                    k.push_back(0x5354574E); // 'STWN' symmetric TP2 window namespace
                    k.push_back(t);
                    k.push_back(seq);
                    k.push_back(int(sbits));
                    for (int il = e->lo_; il < e->hi_; ++il) k.push_back(e->head_key(il, t));
                    return k;
                };
                cudaGraphExec_t ge0 = sym_tp2_capture_graph_only(e0, make_wkey(e0), w0);
                cudaGraphExec_t ge1 = ge0 ? sym_tp2_capture_graph_only(e1, make_wkey(e1), w1) : nullptr;
                if (ge0 && ge1) {
                    ran_graph = sym_tp2_launch_graph_pair(ge0, e0->st_, ge1, e1->st_);
                }
            }
            if (!ran_graph) {
                gm::sym_tp2_run_parallel_with_gpu1(w0, w1);
            }

            if (eff_picks) {
                (void)cudaSetDevice(1);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            } else {
                const int lr0 = tp0->vocab.local_rows(0);
                const int lr1 = tp1->vocab.local_rows(1);
                std::vector<float> h0(size_t(t) * size_t(lr0)), h1(size_t(t) * size_t(lr1));
                (void)cudaSetDevice(0);
                (void)cudaMemcpyAsync(h0.data(), e0->wlogits_, h0.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e0->st_));
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
                (void)cudaSetDevice(1);
                (void)cudaMemcpyAsync(h1.data(), e1->wlogits_, h1.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e1->st_));
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
                if (e1->h_wlogits_) {
                    for (int r = 0; r < t; ++r) {
                        float* dr = e1->h_wlogits_ + size_t(r) * size_t(e1->n_vocab_);
                        const float* s0 = h0.data() + size_t(r) * size_t(lr0);
                        const float* s1 = h1.data() + size_t(r) * size_t(lr1);
                        for (int j = 0; j < lr0; ++j) dr[tp0->vocab.local_to_global(0, j)] = s0[j];
                        for (int j = 0; j < lr1; ++j) dr[tp1->vocab.local_to_global(1, j)] = s1[j];
                    }
                }
            }
            e0->windowed_ = false;
            e1->windowed_ = false;
            e0->snap_bits_ = 0;
            e1->snap_bits_ = 0;
            e0->win_ = t;
            e1->win_ = t;
            std::copy(tokens, tokens + t, e0->win_tok_);
            std::copy(tokens, tokens + t, e1->win_tok_);
            e1->picks_ = eff_picks;
            if (want_fast_picks) {
                g_fast_picks.base_ptr = e1->h_wlogits_;
                g_fast_picks.vocab = e1->n_vocab_;
                g_fast_picks.valid_rows = t;
                g_fast_picks.picks_ptr = e1->h_picks_;
            }
            if (herd_q4_hot_tail_mark_hot_ahead) {
                herd_q4_hot_tail_mark_hot_ahead(e0, seq);
                herd_q4_hot_tail_mark_hot_ahead(e1, seq);
            }
            (void)cudaSetDevice(0);
            return true;
        }
    }
    return false;
}
#endif // HERD_IMMA_REPACK_ENGINE
