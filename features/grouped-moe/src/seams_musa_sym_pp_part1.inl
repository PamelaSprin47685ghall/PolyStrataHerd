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
