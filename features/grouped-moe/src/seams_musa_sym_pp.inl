#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif
bool musa_sym_pp_draft_enabled() noexcept {
    static const bool on = ::herd::env_flag_01("HERD_MUSA_SYM_PP_DRAFT", true);
    return on;
}

// Wave L5 diag (512 fork): env-gated top2-margin sampler, default OFF.
// HERD_MUSA_B2_TOP2_DIAG: unset/""/"0" = OFF, "1" = ON, anything else aborts fail-closed.
// HERD_MUSA_B2_TOP2_POS: strict non-negative decimal absolute predicted position; unset/empty
// means DIAG=1 still samples nothing (host-side no-op, never logged per step).
struct B2Top2DiagCfg {
    bool on = false;
    bool has_pos = false;
    int64_t pos = -1;
};
struct B2Top2DiagBuf {
    float* d_row = nullptr;
    float* h_row = nullptr;
    int vocab = 0;
};

inline const B2Top2DiagCfg& musa_b2_top2_diag_cfg() noexcept {
    static const B2Top2DiagCfg cfg = []() noexcept -> B2Top2DiagCfg {
        B2Top2DiagCfg c;
        c.on = ::herd::parse_strict_01_getenv("herd-b2-top2-diag", "HERD_MUSA_B2_TOP2_DIAG", false);
        const char* p = ::herd::env_str("HERD_MUSA_B2_TOP2_POS");
        if (p && p[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            const long long v = std::strtoll(p, &end, 10);
            if (errno == ERANGE || end == p || *end != '\0' || v < 0) {
                std::fprintf(stderr,
                             "[herd-top2diag] HERD_MUSA_B2_TOP2_POS='%s' invalid "
                             "(expected strict non-negative decimal); aborting fail-closed\n",
                             p);
                (void)std::fflush(stderr);
                std::abort();
            }
            c.has_pos = true;
            c.pos = (int64_t) v;
        }
        return c;
    }();
    return cfg;
}

// When the diag is ON the sampler takes a host-side sync path, which can never be a graph
// capture: every tail call site folds this into whole_ok so capture is bypassed while ON.
inline bool musa_b2_top2_diag_graph_ok() noexcept {
    return !musa_b2_top2_diag_cfg().on;
}

inline void musa_b2_top2_diag_abort(const char* what, cudaError_t rc) noexcept {
    std::fprintf(stderr, "[herd-top2diag] %s failed: %s (%d); aborting fail-closed\n", what,
                 cudaGetErrorString(rc), (int) rc);
    (void)std::fflush(stderr);
    std::abort();
}

inline const char* musa_b2_top2_diag_arm_name(const B2Top2DiagCfg& cfg, Engine* e,
                                              const char* explicit_arm) noexcept {
    if (!cfg.on) return "off";
    if (explicit_arm && explicit_arm[0] != '\0') return explicit_arm;
    return (e && e->draft_) ? "mtp" : "nd";
}

inline int64_t musa_b2_top2_diag_row_pos(const Engine* e, const int64_t* row_positions, int64_t base_pos,
                                         int i) noexcept {
    if (!e || i < 0) return -1;
    if (base_pos == -2) return -1;  // packed multi-slot rows: no per-row position here, never sample
    if (row_positions) return row_positions[i] + 1;
    if (base_pos >= 0) return base_pos + (int64_t) i + 1;
    if (e->rows_of_ && i < e->n_rows_of_) return e->rows_of_[i].pos + 1;
    return e->pos_ + (int64_t) i + 1;
}

struct LayerDumpCfg {
    bool on = false;
    int64_t pos = -1;
};

inline const LayerDumpCfg& musa_layer_dump_cfg() noexcept {
    static const LayerDumpCfg cfg = []() noexcept -> LayerDumpCfg {
        LayerDumpCfg c;
        const char* p = ::herd::env_str("HERD_MUSA_LAYER_DUMP_POS");
        if (!p || p[0] == '\0') return c;
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (errno == ERANGE || end == p || *end != '\0' || v < 0) {
            std::fprintf(stderr,
                         "[herd-layerdump] HERD_MUSA_LAYER_DUMP_POS='%s' invalid "
                         "(expected strict non-negative decimal); aborting fail-closed\n",
                         p);
            (void)std::fflush(stderr);
            std::abort();
        }
        c.on = true;
        c.pos = (int64_t) v;
        return c;
    }();
    return cfg;
}

inline void herd_layer_dump_rows(Engine* e, int il, const char* phase, const float* src,
                                 int row_stride, const int64_t* row_positions, int64_t base_pos, int n) {
    const LayerDumpCfg& cfg = musa_layer_dump_cfg();
    if (!cfg.on || !e || !src || e->recording_ || n <= 0 || row_stride <= 0) return;
    for (int i = 0; i < n; ++i) {
        const int64_t rp = musa_b2_top2_diag_row_pos(e, row_positions, base_pos, i);
        if (rp != cfg.pos) continue;
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        if (prev_dev != e->device_) (void)cudaSetDevice(e->device_);
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            if (prev_dev != e->device_) (void)cudaSetDevice(prev_dev);
            return;
        }
        static thread_local std::vector<float> host_buf;
        if ((int)host_buf.size() != row_stride) host_buf.resize(size_t(row_stride));
        const float* row_ptr = src + size_t(i) * size_t(row_stride);
        if (cudaMemcpy(host_buf.data(), row_ptr, size_t(row_stride) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            double sum_d = 0.0;
            float absmax_f = 0.f;
            float first_f = host_buf[0];
            for (int k = 0; k < row_stride; ++k) {
                const float v = host_buf[size_t(k)];
                sum_d += (double)v;
                absmax_f = fmaxf(absmax_f, fabsf(v));
            }
            std::fprintf(stderr,
                         "[herd-layerdump] dev=%d il=%d phase=%s pos=%lld row=%d n=%d moe_left=%d "
                         "stride=%d sum=%.9g absmax=%.9g first=%.9g\n",
                         e->device_, il, phase ? phase : "?", (long long)rp, i, n,
                         e->moe_left_ ? 1 : 0, row_stride, sum_d, (double)absmax_f, (double)first_f);
            (void)std::fflush(stderr);
        }
        if (prev_dev != e->device_) (void)cudaSetDevice(prev_dev);
    }
}


// Samples one already-computed (normal_lg_ready) or freshly re-lined (picks) row.
// Host-side position gate first: a non-matching pos emits nothing at all.
inline void sym_pp_b2_top2_diag_sample(Engine* e, bool normal_lg_ready, const float* normal_lg_row,
                                       const float* xn_row, int64_t row_pos, int row_idx, const char* arm,
                                       const Likeliest* row_picks, int picks_valid_rows, int picked_idx,
                                       const char* branch, int mode, int64_t base_pos, int tail_n,
                                       int picks_i, int evaldst_i, int out_off_i, int split_i) {
    const B2Top2DiagCfg& cfg = musa_b2_top2_diag_cfg();
    if (!cfg.on || !cfg.has_pos) return;
    if (!e || (normal_lg_ready ? !normal_lg_row : !xn_row) || row_pos < 0 || row_pos != cfg.pos) return;
    if (e->recording_) return;
    const int nv = e->n_vocab_;
    if (nv <= 8242 || e->output_.n_in <= 0 || e->output_.n_out < nv) {
        std::fprintf(stderr,
                     "[herd-top2diag] vocab/output geometry unusable (nv=%d n_out=%d); aborting fail-closed\n",
                     nv, e->output_.n_out);
        (void)std::fflush(stderr);
        std::abort();
    }
    const int dev = e->device_;
    if (dev < 0 || dev > 1) {
        std::fprintf(stderr, "[herd-top2diag] engine device %d unsupported; aborting fail-closed\n", dev);
        (void)std::fflush(stderr);
        std::abort();
    }
    int prev_dev = -1;
    cudaError_t rc = cudaGetDevice(&prev_dev);
    if (rc != cudaSuccess) musa_b2_top2_diag_abort("cudaGetDevice", rc);
    struct DiagDevRestore {
        int prev;
        ~DiagDevRestore() {
            if (prev >= 0) (void) cudaSetDevice(prev);
        }
    } dev_restore{prev_dev};
    if (prev_dev != dev) {
        rc = cudaSetDevice(dev);
        if (rc != cudaSuccess) musa_b2_top2_diag_abort("cudaSetDevice(diag)", rc);
    }
    const float* h_row = nullptr;
    double xn_sum_d = 0.0;
    float xn_absmax_f = 0.f;
    float xn_first_f = 0.f;
    int xn_ok_i = 0;
    if (normal_lg_ready) {
        if (!normal_lg_row) return;
        static thread_local std::vector<float> scratch;
        if ((int) scratch.size() != nv) scratch.resize(size_t(nv));
        rc = cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        if (rc != cudaSuccess) musa_b2_top2_diag_abort("stream sync before diag normal D2H", rc);
        rc = cudaMemcpy(scratch.data(), normal_lg_row, size_t(nv) * sizeof(float), cudaMemcpyDeviceToHost);
        if (rc != cudaSuccess) musa_b2_top2_diag_abort("diag normal-row D2H single row", rc);
        h_row = scratch.data();
    } else {
        static std::array<B2Top2DiagBuf, 2> bufs{};
        static std::mutex bufs_mu;
        B2Top2DiagBuf* buf = nullptr;
        {
            std::lock_guard<std::mutex> lock(bufs_mu);
            B2Top2DiagBuf& b = bufs[size_t(dev)];
            if (b.vocab != nv) {
                if (b.d_row) {
                    (void) cudaFree(b.d_row);
                    b.d_row = nullptr;
                }
                if (b.h_row) {
                    (void) cudaFreeHost(b.h_row);
                    b.h_row = nullptr;
                }
                b.vocab = 0;
                rc = cudaMalloc(&b.d_row, size_t(nv) * sizeof(float));
                if (rc != cudaSuccess || !b.d_row) {
                    musa_b2_top2_diag_abort("cudaMalloc diag row",
                                            rc != cudaSuccess ? rc : cudaErrorUnknown);
                }
                rc = cudaMallocHost(&b.h_row, size_t(nv) * sizeof(float));
                if (rc != cudaSuccess || !b.h_row) {
                    musa_b2_top2_diag_abort("cudaMallocHost diag row",
                                            rc != cudaSuccess ? rc : cudaErrorUnknown);
                }
                b.vocab = nv;
            }
            buf = &b;
        }
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        rc = cudaStreamSynchronize(st);
        if (rc != cudaSuccess) musa_b2_top2_diag_abort("stream sync before diag lin", rc);
        if (e->n_embd_ > 0) {
            static thread_local std::vector<float> xn_host_scratch;
            if ((int) xn_host_scratch.size() != e->n_embd_) xn_host_scratch.resize(size_t(e->n_embd_));
            rc = cudaMemcpy(xn_host_scratch.data(), xn_row, size_t(e->n_embd_) * sizeof(float), cudaMemcpyDeviceToHost);
            if (rc != cudaSuccess) musa_b2_top2_diag_abort("diag xn checksum D2H", rc);
            for (int k = 0; k < e->n_embd_; ++k) {
                const float v = xn_host_scratch[size_t(k)];
                xn_sum_d += (double) v;
                xn_absmax_f = fmaxf(xn_absmax_f, fabsf(v));
                if (k == 0) xn_first_f = v;
            }
            xn_ok_i = 1;
        }
        e->lin(e->output_, xn_row, buf->d_row, 1);
        e->finish_logits(buf->d_row, 1);
        rc = cudaStreamSynchronize(st);
        if (rc != cudaSuccess) musa_b2_top2_diag_abort("stream sync after diag lin", rc);
        rc = cudaMemcpy(buf->h_row, buf->d_row, size_t(nv) * sizeof(float), cudaMemcpyDeviceToHost);
        if (rc != cudaSuccess) musa_b2_top2_diag_abort("diag lin D2H single row", rc);
        h_row = buf->h_row;
    }
    int top1 = 0;
    float v1 = h_row[0];
    int top2 = -1;
    float v2 = 0.f;
    bool have2 = false;
    for (int i = 1; i < nv; ++i) {
        const float v = h_row[i];
        if (v > v1) {
            top2 = top1;
            v2 = v1;
            have2 = true;
            top1 = i;
            v1 = v;
        } else if (!have2 || v > v2) {
            top2 = i;
            v2 = v;
            have2 = true;
        }
    }
    if (!have2 || top2 < 0) {
        std::fprintf(stderr, "[herd-top2diag] no runner-up in vocab %d; aborting fail-closed\n", nv);
        (void)std::fflush(stderr);
        std::abort();
    }
    int picked = top1;
    if (row_picks && picked_idx >= 0 && picked_idx < picks_valid_rows) {
        const int32_t t = row_picks[picked_idx].token;
        if (t >= 0 && t < nv) picked = (int) t;
    }
    const float logit271 = h_row[271];
    const float logit8242 = h_row[8242];
    const float margin = v1 - v2;
    std::fprintf(stderr,
                 "[herd-top2diag] arm=%s pos=%lld row=%d top1=%d:%.9g top2=%d:%.9g margin=%.9g "
                 "logit271=%.9g logit8242=%.9g picked=%d "
                 "branch=%s mode=%d base=%lld n=%d picks=%d evaldst=%d off=%d split=%d dev=%d draft=%d "
                 "xn_sum=%.9g xn_absmax=%.9g xn_first=%.9g xn_ok=%d\n",
                 arm ? arm : "?", (long long) row_pos, row_idx, top1, (double) v1, top2, (double) v2,
                 (double) margin, (double) logit271, (double) logit8242, picked,
                 branch ? branch : "?", mode, (long long) base_pos, tail_n, picks_i, evaldst_i,
                 out_off_i, split_i, dev, e->draft_ ? 1 : 0,
                 xn_sum_d, (double) xn_absmax_f, (double) xn_first_f, xn_ok_i);
    (void)std::fflush(stderr);
}

// Wave K (Road 1) + Wave M1B (O-22): DRY GPU1 tail logits & fused U3 argmax helper shared by sym_pp_launch_stage1 and sym_pp_window_stage1.
// Caller MUST run output_rows() + flush_pending_moe_combine() (+ optional MTP r_ -> hn_+dh copy) BEFORE calling this!
void sym_pp_gpu1_tail_logits(Engine* e1, int n, bool picks, bool eval_logits_dst, cudaStream_t st1,
                             int out_row_off = 0, bool split_lmhead = false,
                             const int64_t* diag_row_positions = nullptr, int64_t diag_base_pos = -1,
                             const char* diag_arm = nullptr) {
    const bool use_eval_buf = eval_logits_dst && n == 1 && out_row_off == 0;
    const int diag_mode = diag_row_positions ? 1 : (diag_base_pos == -2 ? 3 : (diag_base_pos >= 0 ? 2 : 0));
    float* lg = use_eval_buf ? e1->logits_ : (e1->wlogits_ + size_t(out_row_off) * size_t(e1->n_vocab_));
    if (picks && e1->d_picks_ && e1->h_picks_) {
        size_t lds_b = 0;
        void* lds = gm::imma_lookup_decode_scratch(e1, &lds_b);
        const bool is_qwen4 = (dynamic_cast<Qwen4*>(e1) != nullptr); // Qwen4::finish_logits is a pure no-op
        const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
#if defined(__MUSA_BUILD__)
        if (split_lmhead && out_row_off == 0 && n >= 1 && n <= 4 &&
            is_qwen4 && !e1->opt_.dump &&
            out_u4 && out_u4->is_u3 && lds &&
            gm::sym_lmhead_run_gpu1(*out_u4, e1->xn_, n, e1->n_vocab_, e1->output_.scale,
                                    e1->d_picks_, lds, imma_work_scratch_bytes(lds_b), e1->st_)) {
            (void)cudaMemcpyAsync(e1->h_picks_, e1->d_picks_,
                                  size_t(n) * sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
            if (musa_b2_top2_diag_cfg().on) {
                const char* arm = musa_b2_top2_diag_arm_name(musa_b2_top2_diag_cfg(), e1, diag_arm);
                for (int i = 0; i < n; ++i) {
                    const int64_t rp = musa_b2_top2_diag_row_pos(e1, diag_row_positions, diag_base_pos, i);
                    if (rp == musa_b2_top2_diag_cfg().pos && e1->n_embd_ > 0) {
                        sym_pp_b2_top2_diag_sample(e1, false, nullptr,
                                                   e1->xn_ + size_t(i) * size_t(e1->n_embd_), rp, i, arm,
                                                   e1->h_picks_, n, i,
                                                   "split_fused", diag_mode, diag_base_pos, n,
                                                   picks ? 1 : 0, eval_logits_dst ? 1 : 0, out_row_off,
                                                   split_lmhead ? 1 : 0);
                    }
                }
            }
            return;
        }
        // R3.6: If GPU0 was already armed for split_lmhead but GPU1 fell through, unlock GPU0 before falling back!
        if (split_lmhead) gm::sym_lmhead_abort_gpu0_wait(e1->st_);
#else
        (void)split_lmhead;
#endif
        if (is_qwen4 && !e1->opt_.dump &&
            out_u4 && out_u4->is_u3 && lds &&
            gm::imma_u3_lmhead_argmax(*out_u4, e1->xn_, n, e1->d_picks_ + out_row_off,
                                      lds, imma_work_scratch_bytes(lds_b), e1->st_, e1->output_.scale)) {
            (void)cudaMemcpyAsync(e1->h_picks_ + out_row_off, e1->d_picks_ + out_row_off,
                                  size_t(n) * sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
            if (musa_b2_top2_diag_cfg().on) {
                const char* arm = musa_b2_top2_diag_arm_name(musa_b2_top2_diag_cfg(), e1, diag_arm);
                for (int i = 0; i < n; ++i) {
                    const int64_t rp = musa_b2_top2_diag_row_pos(e1, diag_row_positions, diag_base_pos, i);
                    if (rp == musa_b2_top2_diag_cfg().pos && e1->n_embd_ > 0) {
                        sym_pp_b2_top2_diag_sample(e1, false, nullptr,
                                                   e1->xn_ + size_t(i) * size_t(e1->n_embd_), rp, i, arm,
                                                   e1->h_picks_ + out_row_off, n, i,
                                                   "fused_u3", diag_mode, diag_base_pos, n,
                                                   picks ? 1 : 0, eval_logits_dst ? 1 : 0, out_row_off,
                                                   split_lmhead ? 1 : 0);
                    }
                }
            }
            return;
        }
        e1->lin(e1->output_, e1->xn_, lg, n);
        e1->finish_logits(lg, n);
        if (!(lds && gm::likeliest_rows_musa(lg, e1->n_vocab_, n, e1->d_picks_ + out_row_off,
                                             lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
            likeliest_rows(lg, e1->n_vocab_, n, e1->d_picks_ + out_row_off, e1->st_);
        }
        (void)cudaMemcpyAsync(e1->h_picks_ + out_row_off, e1->d_picks_ + out_row_off,
                              size_t(n) * sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
        if (musa_b2_top2_diag_cfg().on) {
            const char* arm = musa_b2_top2_diag_arm_name(musa_b2_top2_diag_cfg(), e1, diag_arm);
            for (int i = 0; i < n; ++i) {
                const int64_t rp = musa_b2_top2_diag_row_pos(e1, diag_row_positions, diag_base_pos, i);
                if (rp == musa_b2_top2_diag_cfg().pos && lg && e1->n_vocab_ > 0) {
                    sym_pp_b2_top2_diag_sample(e1, true, lg + size_t(i) * size_t(e1->n_vocab_), nullptr, rp,
                                               i, arm, e1->h_picks_ + out_row_off, n, i,
                                               "picks_lin", diag_mode, diag_base_pos, n,
                                               picks ? 1 : 0, eval_logits_dst ? 1 : 0, out_row_off,
                                               split_lmhead ? 1 : 0);
                }
            }
        }
    } else {
#if defined(__MUSA_BUILD__)
        if (split_lmhead) gm::sym_lmhead_abort_gpu0_wait(e1->st_);
#else
        (void)split_lmhead;
#endif
        e1->lin(e1->output_, e1->xn_, lg, n);
        e1->finish_logits(lg, n);
        float* h_dst = use_eval_buf ? e1->h_logits_ : (e1->h_wlogits_ + size_t(out_row_off) * size_t(e1->n_vocab_));
        (void)cudaMemcpyAsync(h_dst, lg, size_t(n) * size_t(e1->n_vocab_) * sizeof(float),
                              cudaMemcpyDeviceToHost, st1);
        if (musa_b2_top2_diag_cfg().on) {
            const char* arm = musa_b2_top2_diag_arm_name(musa_b2_top2_diag_cfg(), e1, diag_arm);
            const Likeliest* host_picks = (e1->h_picks_ && e1->n_vocab_ > 0) ? (e1->h_picks_ + out_row_off) : nullptr;
            for (int i = 0; i < n; ++i) {
                const int64_t rp = musa_b2_top2_diag_row_pos(e1, diag_row_positions, diag_base_pos, i);
                if (rp == musa_b2_top2_diag_cfg().pos && lg && e1->n_vocab_ > 0) {
                    sym_pp_b2_top2_diag_sample(e1, true, lg + size_t(i) * size_t(e1->n_vocab_), nullptr, rp,
                                               i, arm, host_picks, n, i,
                                               "nopicks_lin", diag_mode, diag_base_pos, n,
                                               picks ? 1 : 0, eval_logits_dst ? 1 : 0, out_row_off,
                                               split_lmhead ? 1 : 0);
                }
            }
        }
    }
}

// Wave K (Slice 5 MTP): Accelerated GPU1-local Qwen4::draft_step using on-card Contig64 U4 experts
// (replaces upstream non-Metal `const bool draft_card = false;` slow host/moe path!).
// Fails closed to original_q4_draft_step whenever any precondition is unmet.
void musa_q4_draft_step(Qwen4* e, int32_t token, int i) {
#if defined(STRATA_USE_HIP)
    if (!gm::sym_pp_enabled_by_env()) {
        original_q4_draft_step(e, token, i);
        return;
    }
#endif
    static const bool mtp_draft_on = ::herd::env_flag_01("HERD_MUSA_MTP_DRAFT", true);
    if (!mtp_draft_on || !e || !e->all_cached() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe || !e->hn_ ||
        e->bell_ || e->card_far_ || e->opt_.dump || e->card_rows() < e->n_used_ ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        original_q4_draft_step(e, token, i);
        return;
    }

    flush_pending_moe_combine();
    g_moe_combine_already_done = {};
    g_moe_xn_cache = {};
    g_deferred_shared = {};
    g_allow_defer_moe_combine = false;

    const int il = e->n_layer_;
    Layer& L = e->layers_[size_t(il)];
    auto& B = e->blocks_[size_t(il)];
    float* own = e->hn_ + e->hc_dim_;

    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    e->draft_input_q4(&token, e->pos_ + i, i == 0 ? e->hn_ : own, 1, /*synced_metal=*/false);
    e->block_attend(e->pos_ + i, 1);
    e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
    e->moe_router(L, 1);
    e->moe_shared(L, il, 1);
    e->tok_ = nullptr;
    const bool card_ok = e->moe_card(L, il, 1, false, -1, 0, false);
    if (!card_ok) {
        // Fail-closed: if moe_card declined, finish via upstream moe + moe_add.
        if (e->moe(L, il, 1)) e->moe_add(1);
    }
    // layer_tail() + flush_pending_moe_combine() consumes moe_left_ (q4_moe_combine_gr_write) into e->r_
    // strictly BEFORE copying finalized r_ -> own!
    e->layer_tail(L, il, 1);
    flush_pending_moe_combine();
    (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float),
                          cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(e->st_));
    // Collapse 4 streams via nextn.hc_head_* then project via shared output.weight (honoring Engine::draft_rows()).
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    Dev head = e->output_;
    head.n_out = e->draft_rows();
    e->lin(head, e->xn_, e->logits_, 1, e->xq_);
    e->finish_logits(e->logits_, 1);
}

struct SymGraphLruSlot {
    Engine* eng = nullptr;
    std::vector<int> key;
    void* exec = nullptr;
};

struct SymPpTelemetry {
    std::atomic<uint64_t> eval_hits{0};
    std::atomic<uint64_t> window_hits{0};
    std::atomic<uint64_t> step3_hits{0};
    std::atomic<uint64_t> bgen_beats{0};
    std::atomic<uint64_t> graph_rec[2]{{0}, {0}};
    std::atomic<uint64_t> graph_hit[2]{{0}, {0}};
    std::atomic<uint64_t> graph_evict[2]{{0}, {0}};
    std::atomic<uint64_t> graph_fail[2]{{0}, {0}};
    std::atomic<bool> atexit_reg{false};
};

SymPpTelemetry& sym_pp_tel() noexcept {
    static SymPpTelemetry t;
    return t;
}

void sym_pp_register_tel_dump() noexcept {
    auto& t = sym_pp_tel();
    if (t.atexit_reg.exchange(true, std::memory_order_acq_rel)) return;
    if (::herd::debug_trace_enabled()) {
        std::atexit([]() noexcept {
            const auto& x = sym_pp_tel();
            std::fprintf(stderr,
                         "[herd-sym-pp] stats: eval=%llu window=%llu step3=%llu bgen_beats=%llu "
                         "gpu0(hit=%llu rec=%llu evict=%llu fail=%llu) "
                         "gpu1(hit=%llu rec=%llu evict=%llu fail=%llu)\n",
                         (unsigned long long)x.eval_hits.load(),
                         (unsigned long long)x.window_hits.load(),
                         (unsigned long long)x.step3_hits.load(),
                         (unsigned long long)x.bgen_beats.load(),
                         (unsigned long long)x.graph_hit[0].load(),
                         (unsigned long long)x.graph_rec[0].load(),
                         (unsigned long long)x.graph_evict[0].load(),
                         (unsigned long long)x.graph_fail[0].load(),
                         (unsigned long long)x.graph_hit[1].load(),
                         (unsigned long long)x.graph_rec[1].load(),
                         (unsigned long long)x.graph_evict[1].load(),
                         (unsigned long long)x.graph_fail[1].load());
        });
    }
}

int sym_pp_graph_cap() noexcept {
    static const int cap = [] {
        // Wave M1B/M4: Whole-Pass MUSA Graphs allocate substantial driver command-pool VRAM on mp_21
        // (~100-180 MiB per 340-node graph). Pair cap with sym_pp_graph_min_free_bytes() below so
        // multi-batch B=2/4/8 sweeps evict stale graphs BEFORE VRAM falls below prefill headroom!
        if (const char* v = ::herd::env_str("HERD_MUSA_SYM_GRAPH_CAP")) {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 64) return n;
        }
        return 24;
    }();
    return cap;
}

size_t sym_pp_graph_min_free_bytes() noexcept {
    static const size_t min_bytes = [] {
        if (const char* v = ::herd::env_str("HERD_MUSA_GRAPH_MIN_FREE_MIB")) {
            const long mib = std::atol(v);
            if (mib >= 0 && mib <= 8192) return size_t(mib) << 20;
        }
        return size_t(320) << 20; // Keep >= 320 MiB headroom (prevents 2M decode graph thrashing on S80 GPU1)
    }();
    return min_bytes;
}

std::vector<SymGraphLruSlot>& sym_graph_lru(int dev) noexcept {
    static std::vector<SymGraphLruSlot> lru[2];
    return lru[(dev != 0) ? 1 : 0];
}

// The map owns a recording. The LRU is an index, not a second owner: an
// external drop_recordings() can free an exec and the driver can reuse its address.
void sym_graph_retire(Engine* e, void*& owner) noexcept {
    const auto it = std::find(e->graphs_.begin(), e->graphs_.end(), owner);
    if (it == e->graphs_.end() || !e->rec_made_.count(owner) ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_)) != cudaSuccess ||
        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(owner)) != cudaSuccess) {
        std::fprintf(stderr, "[herd-sym-pp] cannot retire graph on device %d\n", e->device_);
        std::abort();
    }
    e->rec_made_.erase(owner);
    e->graphs_.erase(it);
    owner = nullptr; // References to the map value survive reclamation.
}

// Capture or replay a whole-pass MUSA Graph on `e->st_` with LRU eviction
// and full Engine::graphs_/rec_made_ ownership so drop_recordings() and ~Engine() reclaim cleanly.
template <class Fn>
void sym_pp_exec_graph(Engine* e, const std::vector<int>& wkey, bool allow_graph, Fn&& work) {
    const int cap = sym_pp_graph_cap();
    if (!allow_graph || cap <= 0) {
        work();
        return;
    }
    const int dev = (e->device_ != 0) ? 1 : 0;
    auto& lru = sym_graph_lru(dev);
    void*& cached = e->step_passes_[wkey];
    auto launch = [&] {
        const auto rc = cudaGraphLaunch(static_cast<cudaGraphExec_t>(cached), static_cast<cudaStream_t>(e->st_));
        if (rc == cudaSuccess) return true;
        (void)cudaGetLastError();
        sym_pp_tel().graph_fail[dev].fetch_add(1, std::memory_order_relaxed);
        sym_graph_retire(e, cached);
        return false;
    };
    if (cached) {
        // Most passes recur within a few launches. Avoid moving the MRU entry.
        auto it = std::find_if(lru.rbegin(), lru.rend(), [&](const SymGraphLruSlot& s) {
            return s.eng == e && s.exec == cached && s.key == wkey;
        });
        if (!launch()) {
            if (it != lru.rend()) lru.erase(it.base() - 1);
            work();
            return;
        }
        sym_pp_tel().graph_hit[dev].fetch_add(1, std::memory_order_relaxed);
        if (it != lru.rend() && it != lru.rbegin()) std::rotate(it.base() - 1, it.base(), lru.end());
        return;
    }

    // Only a miss can add a new owner. Discard its engine's expired keys
    // before counting slots, including handles now live under another key.
    size_t active = 0;
    lru.erase(std::remove_if(lru.begin(), lru.end(), [&](const SymGraphLruSlot& s) {
        if (s.eng != e) return false;
        const auto it = e->step_passes_.find(s.key);
        if (it == e->step_passes_.end() || it->second != s.exec) return true;
        ++active;
        return false;
    }), lru.end());
    if (e->graphs_.size() > active) {
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_)) != cudaSuccess) {
            std::fprintf(stderr, "[herd-sym-pp] graph stream not drained before drop\n");
            std::abort();
        }
        ++e->rec_call_;
        e->drop_recordings();
        lru.erase(std::remove_if(lru.begin(), lru.end(), [e](const SymGraphLruSlot& s) {
            return s.eng == e;
        }), lru.end());
        active = 0;
    }
    auto evict = [&] {
        const auto it = std::find_if(lru.begin(), lru.end(), [e](const SymGraphLruSlot& s) { return s.eng == e; });
        sym_graph_retire(e, e->step_passes_.at(it->key));
        lru.erase(it);
        --active;
        sym_pp_tel().graph_evict[dev].fetch_add(1, std::memory_order_relaxed);
    };
    while (active >= size_t(cap)) evict();
    // Wave M4 VRAM headroom guard: proactively evict older cached graphs before capture/instantiate
    // if free VRAM drops below sym_pp_graph_min_free_bytes() (prevents driver graph pool OOM and
    // preserves prefill_workspace headroom across B=2/4/8 sweeps).
    const size_t min_free = sym_pp_graph_min_free_bytes();
    if (min_free > 0) {
        const size_t critical_free = std::min(min_free, size_t(256) << 20);
        constexpr size_t min_keep = 2; // Preserve Tik-Tok Group 0 + Group 1 graphs while f_now >= critical_free
        size_t f_now = 0, t_now = 0;
        bool mem_ok = (cudaMemGetInfo(&f_now, &t_now) == cudaSuccess);
        while (active > 0 && mem_ok && f_now < min_free) {
            if (active <= min_keep && f_now >= critical_free) break;
            evict();
            mem_ok = (cudaMemGetInfo(&f_now, &t_now) == cudaSuccess);
        }
        (void)cudaGetLastError();
        if (mem_ok && f_now < critical_free) {
            work();
            return;
        }
    }

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    const bool dbg_mem = ::herd::debug_trace_enabled();
    size_t f_pre = 0, t_tot = 0, f_end = 0, f_inst = 0;
    if (dbg_mem) (void)cudaMemGetInfo(&f_pre, &t_tot);
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        work();
        return;
    }
    e->recording_ = true;
    e->recorded_ = true;
    g_moe_xn_cache = {};
    try {
        work();
    } catch (...) {
        g_moe_xn_cache = {};
        e->recording_ = false;
        cudaGraph_t g_abort = nullptr;
        (void)cudaStreamEndCapture(st, &g_abort);
        if (g_abort) (void)cudaGraphDestroy(g_abort);
        (void)cudaGetLastError();
        throw;
    }
    g_moe_xn_cache = {};
    e->recording_ = false;
    cudaGraph_t g = nullptr;
    const auto eerr = cudaStreamEndCapture(st, &g);
    if (dbg_mem) (void)cudaMemGetInfo(&f_end, &t_tot);
    if (eerr != cudaSuccess || !g) {
        (void)cudaGetLastError();
        if (g) (void)cudaGraphDestroy(g);
        sym_pp_tel().graph_fail[dev].fetch_add(1, std::memory_order_relaxed);
        work();
        return;
    }
#if defined(__MUSA_BUILD__)
    if (::herd::env_flag_01("HERD_MUSA_AUDIT_LMEM", false)) {
        static std::atomic<int> audited[2]{{0}, {0}};
        if (audited[dev].fetch_add(1, std::memory_order_relaxed) == 0) {
            size_t nn = 0;
            (void)musaGraphGetNodes(g, nullptr, &nn);
            std::vector<musaGraphNode_t> nodes(nn);
            if (nn > 0) (void)musaGraphGetNodes(g, nodes.data(), &nn);
            struct Info { int cnt = 0; size_t lmem = 0; size_t smem = 0; int regs = 0; unsigned gx = 0, bx = 0; };
            std::map<const void*, Info> by_fn;
            int k_nodes = 0, other_nodes = 0;
            for (size_t i = 0; i < nn; ++i) {
                musaGraphNodeType ty{};
                if (musaGraphNodeGetType(nodes[i], &ty) != musaSuccess) continue;
                if (ty == musaGraphNodeTypeKernel) {
                    ++k_nodes;
                    musaKernelNodeParams kp{};
                    if (musaGraphKernelNodeGetParams(nodes[i], &kp) == musaSuccess && kp.func) {
                        auto& inf = by_fn[kp.func];
                        if (inf.cnt == 0) {
                            musaFuncAttributes fa{};
                            if (musaFuncGetAttributes(&fa, kp.func) == musaSuccess) {
                                inf.lmem = fa.localSizeBytes;
                                inf.smem = fa.sharedSizeBytes;
                                inf.regs = fa.numRegs;
                            }
                            inf.gx = kp.gridDim.x * kp.gridDim.y * kp.gridDim.z;
                            inf.bx = kp.blockDim.x * kp.blockDim.y * kp.blockDim.z;
                        }
                        ++inf.cnt;
                    }
                } else {
                    ++other_nodes;
                }
            }
            size_t sum_lmem_bytes = 0;
            std::fprintf(stderr, "[herd-lmem-audit] dev=%d total_nodes=%zu (kernel=%d other=%d unique_fn=%zu)\n",
                         dev, nn, k_nodes, other_nodes, by_fn.size());
            for (const auto& [fn, inf] : by_fn) {
                if (inf.lmem > 0) {
                    sum_lmem_bytes += size_t(inf.cnt) * inf.lmem;
                    std::fprintf(stderr,
                                 "[herd-lmem-audit]   dev=%d func=%p cnt=%3d lmem=%5zu B smem=%5zu B regs=%3d grid=%u blk=%u\n",
                                 dev, fn, inf.cnt, inf.lmem, inf.smem, inf.regs, inf.gx, inf.bx);
                }
            }
            std::fprintf(stderr, "[herd-lmem-audit] dev=%d sum(cnt*lmem)=%zu B/thread\n", dev, sum_lmem_bytes);
            (void)cudaGetLastError();
        }
    }
#endif
    cudaGraphExec_t exec = nullptr;
    auto ierr = cudaGraphInstantiateWithFlags(&exec, g, 0);
    if ((ierr != cudaSuccess || !exec) && active) {
        (void)cudaGetLastError();
        // Evict remaining older graph(s) to free driver graph pool and retry once.
        while (active) evict();
        exec = nullptr;
        ierr = cudaGraphInstantiateWithFlags(&exec, g, 0);
    }
    if (dbg_mem) {
        (void)cudaMemGetInfo(&f_inst, &t_tot);
        std::fprintf(stderr, "[herd-sym-pp] graph dev=%d err=%d free_mib: pre=%zu end=%zu inst=%zu\n",
                     dev, int(ierr), f_pre >> 20, f_end >> 20, f_inst >> 20);
    }
    (void)cudaGraphDestroy(g);
    if (ierr != cudaSuccess || !exec) {
        (void)cudaGetLastError();
        sym_pp_tel().graph_fail[dev].fetch_add(1, std::memory_order_relaxed);
        work();
        return;
    }
    cached = exec;
    e->graphs_.push_back(exec);
    e->rec_made_[exec] = e->rec_call_;
    if (!launch()) {
        work();
        return;
    }
    lru.push_back(SymGraphLruSlot{e, wkey, exec});
    sym_pp_tel().graph_rec[dev].fetch_add(1, std::memory_order_relaxed);
}

bool sym_pp_can_take_pair(const Engine* e0, int n) noexcept {
    const auto fail_dbg = [&](const char* why) noexcept {
        if (::herd::debug_trace_enabled()) {
            static std::atomic<int> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 6) {
                const Engine* e1 = e0 ? e0->next_.get() : nullptr;
                std::fprintf(stderr,
                             "[herd-sym-pp] can_take_pair FALSE (%s): n=%d split=%d dev0=%d dev1=%d ready=%d "
                             "rows=(%d,%d) cached=(%d/%d,%d/%d) bh=(%d,%d) tbr=(%d,%d) carry=(%d,%d) swap=(%d,%d) defer=(%d,%d)\n",
                             why, n, e0 ? int(e0->split_) : -1, e0 ? e0->device_ : -1, e1 ? e1->device_ : -1,
                             int(gm::sym_pp_is_ready()),
                             e0 ? e0->rows_ : -1, e1 ? e1->rows_ : -1,
                             e0 ? e0->cached_ : -1, e0 ? e0->n_moe_ * e0->n_expert_ : -1,
                             e1 ? e1->cached_ : -1, e1 ? e1->n_moe_ * e1->n_expert_ : -1,
                             e0 ? int(e0->batch_heads()) : -1, e1 ? int(e1->batch_heads()) : -1,
                             e0 ? int(e0->tail_by_rows()) : -1, e1 ? int(e1->tail_by_rows()) : -1,
                             e0 ? e0->carry_rows() : -1, e1 ? e1->carry_rows() : -1,
                             e0 ? e0->n_swap_ : -1, e1 ? e1->n_swap_ : -1,
                             e0 ? e0->opt_.defer_rank : -9, e1 ? e1->opt_.defer_rank : -9);
            }
        }
        return false;
    };
    if (!e0 || !e0->split_ || !e0->next_ || e0->device_ != 0) return fail_dbg("e0_chain");
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1) return fail_dbg("e1_chain");
    if (!gm::sym_pp_enabled_by_env() || !gm::sym_pp_is_ready()) return fail_dbg("env_or_ready");
    if (n < 1 || n > 32 || n > e0->rows_ || n > e1->rows_) return fail_dbg("rows");
    // NOTE: Do NOT reject prompt_scratch_ here! Immediately after a prefill, prompt_scratch_ is still
    // true until sym_pp_launch_stage0/1 calls end_read() -> lend_prompt() -> use_scratch(false).
    if (e0->opt_.dump || e1->opt_.dump) return fail_dbg("dump");
    if (!e0->all_cached() || !e1->all_cached()) return fail_dbg("all_cached");
    if (!e0->batch_heads() || !e1->batch_heads() || e0->tail_by_rows() || e1->tail_by_rows()) return fail_dbg("heads_or_tail");
    if (e0->carry_rows() != 0 || e1->carry_rows() != 0) return fail_dbg("carry");
    if (e0->opt_.defer_rank >= 0 || e1->opt_.defer_rank >= 0) return fail_dbg("defer");
    sym_pp_register_tel_dump();
    return true;
}

// Launch GPU0 stage (layers [lo0, hi0)) asynchronously on e0->st_ + fork Direct DMA D2D to GPU1 inbox1[slot]!
// Returns false if context/state preconditions require fallback.
bool sym_pp_launch_stage0(Engine* e0, const int* seqs, const int32_t* tokens, int n,
                          int slot, int prev_slot_to_protect, bool allow_graph) {
    cudaSetDevice(0);
    e0->end_read();
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= e0->sequences()) return false;
        const int64_t sp = (seqs[i] == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(seqs[i])].pos;
        if (sp + 1 > e0->opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(e0->opt_.max_context) + " tokens)");
    }

    const int home = e0->bound_;
    struct RestoreBound {
        Engine& e;
        int h;
        ~RestoreBound() {
            if (e.bound_ != h) {
                try { e.hold(h); } catch (...) {}
            }
        }
    } rb{*e0, home};

    std::vector<int64_t> at(static_cast<size_t>(n));
    std::vector<Engine::Row> rows(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        e0->cover(e0->pos_ + 1);
        at[size_t(i)] = e0->pos_;
        rows[size_t(i)] = {seqs[i], e0->pos_, nullptr};
    }

    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(slot, size_t(n) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, size_t(n) * 2u);
    if (!h_r || !h_at) return false;

    // Wait only until the previous use of this double-buffered host slot finished H2D (0 us in steady state).
    gm::sym_pp_wait_h2d_done(0, slot);

    const float scale = e0->embed_scale();
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        float* r = h_r + size_t(i) * r_row;
        if (!e0->input(tokens[i], at[size_t(i)], r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e0->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = at[size_t(i)];
        h_at[2 * i + 1] = e0->turn(at[size_t(i)]);
    }

    // Protect e0->r_ from being overwritten before previous beat's Direct DMA finished reading it (0 us in steady state).
    if (prev_slot_to_protect >= 0) {
        (void)gm::sym_pp_protect_r0(prev_slot_to_protect, e0->st_);
    }

    e0->moe_left_ = false;
    e0->moe_left_scale_ = nullptr;
    e0->bell_ = false;
    e0->bell_defer_ = false;
    e0->windowed_ = false;
    e0->snap_bits_ = 0;
    e0->tok_ = tokens;
    e0->reset_call();

    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    const size_t r_bytes = size_t(n) * r_row * sizeof(float);
    if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
        cudaMemcpyAsync(e0->at_, h_at, size_t(n) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    const bool single_row = (n == 1);
    e0->rows_of_ = single_row ? nullptr : rows.data();
    e0->n_rows_of_ = single_row ? 0 : n;
    e0->begin_step(tokens, n);
    e0->rows_of_ = nullptr;
    gm::sym_pp_mark_h2d_done(0, slot, e0->st_);


    bool whole_ok = allow_graph && e0->opt_.graphs && !e0->prompt_scratch_;
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L = e0->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e0->batched(L, n)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(3 + n * (2 + (e0->hi_ - e0->lo_))));
        wkey.push_back(0x53594D00); // 'SYM\0' namespace avoids colliding with upstream step_passes_ keys
        wkey.push_back(n);
        const int64_t keep_pos = e0->pos_;
        for (int i = 0; i < n; ++i) {
            e0->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e0->lo_; il < e0->hi_; ++il) wkey.push_back(e0->head_key(il, 1));
        }
        e0->pos_ = keep_pos;
    }

    const char* prof_env = ::herd::env_str("HERD_MUSA_PROFILE_STAGE");
    const int prof_mode = (prof_env && prof_env[0] == '2') ? 2 : ((prof_env && prof_env[0] == '1') ? 1 : 0);
    static std::atomic<int> prof_cnt0[16]{};
    const int pslot0 = (n >= 0 && n < 16) ? n : 0;
    const bool do_prof = (prof_mode == 1 && prof_cnt0[0].fetch_add(1, std::memory_order_relaxed) == 5) ||
                         (prof_mode == 2 && (n == 1 || n == 2 || n == 4 || n == 8) &&
                          prof_cnt0[pslot0].fetch_add(1, std::memory_order_relaxed) == 8);
    if (do_prof) {
        cudaEvent_t ev[8];
        for (int k = 0; k < 8; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0, t_qsa = 0, t_sh = 0, t_moe = 0, t_tail = 0;
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e0->whole_rec_, e0->whole_rec_};
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        cudaEventRecord(ev[6], st0);
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = single_row ? nullptr : rows.data();
            e0->n_rows_of_ = single_row ? 0 : n;
            cudaEventRecord(ev[0], st0);
            e0->layer_head(L, il, n);
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
            cudaEventRecord(ev[1], st0);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0; cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) t_qsa += dt; else t_gdn += dt;
                continue;
            }
            e0->moe_shared(L, il, n);
            cudaEventRecord(ev[2], st0);
            e0->moe_card(L, il, n, false, -1, 0, false);
            cudaEventRecord(ev[3], st0);
            e0->layer_tail(L, il, n);
            cudaEventRecord(ev[4], st0);
            cudaEventSynchronize(ev[4]);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            cudaEventElapsedTime(&d0, ev[0], ev[1]);
            cudaEventElapsedTime(&d1, ev[1], ev[2]);
            cudaEventElapsedTime(&d2, ev[2], ev[3]);
            cudaEventElapsedTime(&d3, ev[3], ev[4]);
            if ((il & 3) == 3) t_qsa += d0; else t_gdn += d0;
            t_sh += d1; t_moe += d2; t_tail += d3;
        }
        cudaEventRecord(ev[7], st0);
        cudaEventSynchronize(ev[7]);
        float t_all = 0; cudaEventElapsedTime(&t_all, ev[6], ev[7]);
        std::fprintf(stderr,
                     "[herd-prof] GPU0 (L%d..%d, n=%d): total=%.2f ms | 15xGDN=%.2f (%.2f/L) | 5xQSA=%.2f (%.2f/L) | "
                     "20xShared=%.2f (%.2f/L) | 20xRouted=%.2f (%.2f/L) | 20xTail=%.2f (%.2f/L)\n",
                     e0->lo_, e0->hi_ - 1, n, t_all, t_gdn, t_gdn / 15.0, t_qsa, t_qsa / 5.0,
                     t_sh, t_sh / 20.0, t_moe, t_moe / 20.0, t_tail, t_tail / 20.0);
        for (int k = 0; k < 8; ++k) cudaEventDestroy(ev[k]);
    } else
    sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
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
            e0->rows_of_ = single_row ? nullptr : rows.data();
            e0->n_rows_of_ = single_row ? 0 : n;
            e0->layer_head(L, il, n);
            // Match upstream engine.cpp:9867 (!tail_by_rows() -> clear rows_of_ immediately after layer_head)
            // so Qwen4::moe_sum_later(n) stays TRUE for multi-row B=4 (n=2) & B=8 (n=4) Tik-Tok beats,
            // unlocking SharedAppend + Deferred MoE Combine + zero moe_sum/mul_sigmoid (-200 Graph nodes!).
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
            herd_layer_dump_rows(e0, il, "ffn_in", e0->xn_, e0->n_embd_, at.data(), -1, n);
            if (!L.moe) continue;
            e0->moe_shared(L, il, n);
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !q4_0->opt_.dump);
            e0->moe_card(L, il, n, false, -1, 0, false);
            e0->layer_tail(L, il, n);
            g_allow_defer_moe_combine = false;
            const int r_stride0 = q4_0 ? (e0->n_embd_ * q4_0->hc_) : e0->n_embd_;
            herd_layer_dump_rows(e0, il, "resid_post", e0->r_, r_stride0, at.data(), -1, n);
            herd_layer_dump_rows(e0, il, "moe_out", e0->fo_, e0->n_embd_, at.data(), -1, n);
        }
        flush_pending_moe_combine();
    });

    // Tell-Not-Ask 2-Engine Direct DMA D2D: GPU0 dma_st[0] pushes e0->r_ + 4B flag to GPU1!
    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_, nullptr, nullptr, 0u)) return false;

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(n) * int64_t(e0->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        e0->pos_ = at[size_t(i)] + 1;
        e0->ahead_pos_ = -1;
    }
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);
    }
    e0->stats_.tokens += n;
    return true;
}

// Launch GPU1 stage (Late-WaitFlag + layers [lo1, hi1) + logits/likeliest_rows) asynchronously on e1->st_!
bool sym_pp_launch_stage1(Engine* e1, const int* seqs, const int32_t* tokens, int n,
                          int slot, bool picks, bool eval_logits_dst, bool allow_graph,
                          bool split_lmhead = false) {
    cudaSetDevice(1);
    e1->end_read();
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= e1->sequences()) return false;
        const int64_t sp = (seqs[i] == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(seqs[i])].pos;
        if (sp + 1 > e1->opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(e1->opt_.max_context) + " tokens)");
    }

    const int home = e1->bound_;
    struct RestoreBound {
        Engine& e;
        int h;
        ~RestoreBound() {
            if (e.bound_ != h) {
                try { e.hold(h); } catch (...) {}
            }
        }
    } rb{*e1, home};

    std::vector<int64_t> at(static_cast<size_t>(n));
    std::vector<Engine::Row> rows(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        e1->hold(seqs[i]);
        e1->cover(e1->pos_ + 1);
        at[size_t(i)] = e1->pos_;
        rows[size_t(i)] = {seqs[i], e1->pos_, nullptr};
    }

    const size_t e_row = size_t(e1->n_embd_);
    const size_t r_row = size_t(e1->streams()) * e_row;
    const size_t r_bytes = size_t(n) * r_row * sizeof(float);
    long long* h_at = gm::sym_pp_host_at(1, slot, size_t(n) * 2u);
    if (!h_at) return false;

    gm::sym_pp_wait_h2d_done(1, slot);
    for (int i = 0; i < n; ++i) {
        h_at[2 * i] = at[size_t(i)];
        h_at[2 * i + 1] = e1->turn(at[size_t(i)]);
    }

    e1->picks_ = picks;
    e1->step_picks_ = false;
    e1->moe_left_ = false;
    e1->moe_left_scale_ = nullptr;
    e1->bell_ = false;
    e1->bell_defer_ = false;
    e1->windowed_ = false;
    e1->snap_bits_ = 0;
    e1->tok_ = tokens;
    e1->reset_call();

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    if (cudaMemcpyAsync(e1->at_, h_at, size_t(n) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(1, slot, e1->st_);

    // Late-WaitFlag (clock64() 8-cycle backoff) + local GPU1 inbox1[slot] -> e1->r_ copy (1 us)
    if (!gm::sym_pp_recv_r_async(slot, e1->r_, r_bytes, e1->st_)) return false;

    const bool single_row = (n == 1);
    e1->rows_of_ = single_row ? nullptr : rows.data();
    e1->n_rows_of_ = single_row ? 0 : n;
    e1->begin_step(tokens, n);
    e1->rows_of_ = nullptr;

    bool whole_ok = allow_graph && e1->opt_.graphs && !e1->prompt_scratch_ &&
                    musa_b2_top2_diag_graph_ok();
    for (int il = e1->lo_; il < e1->hi_ && whole_ok; ++il) {
        const Layer& L = e1->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e1->batched(L, n)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(4 + n * (2 + (e1->hi_ - e1->lo_))));
        wkey.push_back(0x53594D10 | (eval_logits_dst ? 2 : 0) | (picks ? 1 : 0) |
                       (e1->draft_ ? 4 : 0) | (split_lmhead ? 8 : 0) |
                       ((dynamic_cast<Qwen4*>(e1) && dynamic_cast<Qwen4*>(e1)->df2_) ? 16 : 0));
        wkey.push_back(n);
        const int64_t keep_pos = e1->pos_;
        for (int i = 0; i < n; ++i) {
            e1->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e1->lo_; il < e1->hi_; ++il) wkey.push_back(e1->head_key(il, 1));
        }
        e1->pos_ = keep_pos;
    }

    const char* prof_env1 = ::herd::env_str("HERD_MUSA_PROFILE_STAGE");
    const int prof_mode1 = (prof_env1 && prof_env1[0] == '2') ? 2 : ((prof_env1 && prof_env1[0] == '1') ? 1 : 0);
    static std::atomic<int> prof_cnt1[16]{};
    const int pslot1 = (n >= 0 && n < 16) ? n : 0;
    const bool do_prof1 = (prof_mode1 == 1 && prof_cnt1[0].fetch_add(1, std::memory_order_relaxed) == 5) ||
                          (prof_mode1 == 2 && (n == 1 || n == 2 || n == 4 || n == 8) &&
                           prof_cnt1[pslot1].fetch_add(1, std::memory_order_relaxed) == 8);
    if (do_prof1) {
        cudaEvent_t ev[9];
        for (int k = 0; k < 9; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0, t_qsa = 0, t_sh = 0, t_moe = 0, t_tail = 0;
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e1->whole_rec_, e1->whole_rec_};
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        cudaEventRecord(ev[6], st1);
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->rows_of_ = single_row ? nullptr : rows.data();
            e1->n_rows_of_ = single_row ? 0 : n;
            cudaEventRecord(ev[0], st1);
            e1->layer_head(L, il, n);
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
            cudaEventRecord(ev[1], st1);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0; cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) t_qsa += dt; else t_gdn += dt;
                continue;
            }
            e1->moe_shared(L, il, n);
            cudaEventRecord(ev[2], st1);
            e1->moe_card(L, il, n, false, -1, 0, false);
            cudaEventRecord(ev[3], st1);
            e1->layer_tail(L, il, n);
            cudaEventRecord(ev[4], st1);
            cudaEventSynchronize(ev[4]);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            cudaEventElapsedTime(&d0, ev[0], ev[1]);
            cudaEventElapsedTime(&d1, ev[1], ev[2]);
            cudaEventElapsedTime(&d2, ev[2], ev[3]);
            cudaEventElapsedTime(&d3, ev[3], ev[4]);
            if ((il & 3) == 3) t_qsa += d0; else t_gdn += d0;
            t_sh += d1; t_moe += d2; t_tail += d3;
        }
        cudaEventRecord(ev[5], st1);
        e1->output_rows(0, n, e1->xn_);
        flush_pending_moe_combine();
        sym_pp_gpu1_tail_logits(e1, n, picks, eval_logits_dst, st1, 0, split_lmhead, at.data(), -1, nullptr);
        cudaEventRecord(ev[7], st1);
        cudaEventSynchronize(ev[7]);
        float t_out = 0, t_all = 0;
        cudaEventElapsedTime(&t_out, ev[5], ev[7]);
        cudaEventElapsedTime(&t_all, ev[6], ev[7]);
        std::fprintf(stderr,
                     "[herd-prof] GPU1 (L%d..%d, n=%d): total=%.2f ms | 15xGDN=%.2f (%.2f/L) | 5xQSA=%.2f (%.2f/L) | "
                     "20xShared=%.2f (%.2f/L) | 20xRouted=%.2f (%.2f/L) | 20xTail=%.2f (%.2f/L) | Output=%.2f\n",
                     e1->lo_, e1->hi_ - 1, n, t_all, t_gdn, t_gdn / 15.0, t_qsa, t_qsa / 5.0,
                     t_sh, t_sh / 20.0, t_moe, t_moe / 20.0, t_tail, t_tail / 20.0, t_out);
        for (int k = 0; k < 9; ++k) cudaEventDestroy(ev[k]);
    } else
    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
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
            e1->rows_of_ = single_row ? nullptr : rows.data();
            e1->n_rows_of_ = single_row ? 0 : n;
            e1->layer_head(L, il, n);
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
            herd_layer_dump_rows(e1, il, "ffn_in", e1->xn_, e1->n_embd_, at.data(), -1, n);
            if (!L.moe) continue;
            e1->moe_shared(L, il, n);
            const int nxt = e1->next_layer(il);
            const bool is_df2_tap =
                (q4_1 != nullptr && q4_1->df2_ != nullptr &&
                 il < int(q4_1->df2_tap_slot_.size()) && q4_1->df2_tap_slot_[size_t(il)] >= 0);
            g_allow_defer_moe_combine =
                (q4_1 != nullptr && !is_df2_tap && !q4_1->opt_.dump &&
                 (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
            e1->moe_card(L, il, n, false, -1, 0, false);
            e1->layer_tail(L, il, n);
            g_allow_defer_moe_combine = false;
            const int r_stride1 = q4_1 ? (e1->n_embd_ * q4_1->hc_) : e1->n_embd_;
            herd_layer_dump_rows(e1, il, "resid_post", e1->r_, r_stride1, at.data(), -1, n);
            herd_layer_dump_rows(e1, il, "moe_out", e1->fo_, e1->n_embd_, at.data(), -1, n);
        }
        e1->output_rows(0, n, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
            const size_t dh = size_t(e1->draft_h_floats());
            (void)cudaMemcpyAsync(e1->hn_ + dh, e1->r_, size_t(n) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st1);
        }
        sym_pp_gpu1_tail_logits(e1, n, picks, eval_logits_dst, st1, 0, split_lmhead, at.data(), -1, nullptr);
    });


    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(n) * int64_t(e1->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e1->hold(seqs[i]);
        e1->pos_ = at[size_t(i)] + 1;
        e1->ahead_pos_ = -1;
    }
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e1, seqs[0]);
    }
    e1->stats_.tokens += n;
    return true;
}

// Seam for 3-arg Engine::step(seqs, tokens, n):
//   - Fixes GPU0 missing Whole-Pass Graph + uses 2-Engine Direct DMA D2D handoff!
//   - For n >= 2 under Plan A (non-EP2), overlaps G0 stage1 on GPU1 with G1 stage0 on GPU0!
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif
#endif // __MUSA_BUILD__ || STRATA_USE_HIP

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
