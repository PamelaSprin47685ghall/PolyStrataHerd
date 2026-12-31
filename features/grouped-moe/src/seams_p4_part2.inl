void moe_rows(Engine* e, Layer& layer, int index, int rows) {
#if defined(STRATA_USE_HIP)
    flush_pending_pf_moe_ar_gr_norm();
#endif
#if defined(HERD_IMMA_REPACK_ENGINE)
    if (
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
        imma_repack_active() &&
#endif
        e && rows >= 1 && e->all_cached() && !e->prompt_lent_ && !e->work_lent_ && !dump_blocks_imma(e) &&
        e->d_slots_ && e->mq_ && e->mq2_ && e->tab_ && e->hx_ && e->dx_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            ensure_musa_d_slots(e);
#if defined(STRATA_USE_HIP)
            const auto* tp3_eng_rt = gm::sym_tp3_lookup_engine(e);
            const int pf_rt_idx = (tp3_eng_rt && rows > gm::kSymTp3MaxRows)
                ? tp3_pp_prof_begin(tp3_eng_rt->rank, kTp3ProfRouter, e->st_) : -1;
#endif
            e->router_scores(layer, rows);
#if defined(STRATA_USE_HIP)
            tp3_kl_probe_router_in(e, index, rows);
#endif
            const bool routed_ok = e->route_card(index, rows, e->d_ids_, e->d_wts_);
#if defined(STRATA_USE_HIP)
            if (routed_ok) tp3_kl_probe_router_out(e, index, rows);
#endif
#if defined(STRATA_USE_HIP)
            if (pf_rt_idx >= 0) tp3_pp_prof_end(tp3_eng_rt->rank, kTp3ProfRouter, pf_rt_idx, e->st_);
#endif
            if (routed_ok) {
#if defined(STRATA_USE_HIP)
                const auto* tp3_eng_pf = gm::sym_tp3_lookup_engine(e);
                const bool run_sh_here = !(tp3_eng_pf && !tp3_eng_pf->geom.run_shared);
                if (tp3_eng_pf && tp3_eng_pf->rank == 0 && index == 0 && rows >= 512 && ::herd::env_flag_01("HERD_ROCM_TP3_DEBUG_AR_FP32", false)) {
                    static bool _xn_p0 = false;
                    if (!_xn_p0) {
                        _xn_p0 = true;
                        float _hxn[2048];
                        if (cudaMemcpyAsync(_hxn, e->xn_ + size_t(511) * 2048u, 2048u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_)) == cudaSuccess) {
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            double _xs = 0.0, _xl = 0.0;
                            for (int _j = 0; _j < 2048; ++_j) { _xs += double(_hxn[_j]); _xl += double(_hxn[_j]) * double(_hxn[_j]); }
                            int32_t _hi[8]; float _hw[8];
                            (void)cudaMemcpyAsync(_hi, e->d_ids_ + size_t(511) * 8u, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaMemcpyAsync(_hw, e->d_wts_ + size_t(511) * 8u, 8u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            std::fprintf(stderr, "[xn-l0] rank=0 idx=%d rows=%d xn_sum32=%.6f xn_l2=%.6f\n", index, rows, _xs, std::sqrt(_xl));
                            std::fprintf(stderr, "[crh-pre] ids=[%d,%d,%d,%d,%d,%d,%d,%d] wts=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]\n", _hi[0],_hi[1],_hi[2],_hi[3],_hi[4],_hi[5],_hi[6],_hi[7], _hw[0],_hw[1],_hw[2],_hw[3],_hw[4],_hw[5],_hw[6],_hw[7]);
                            std::fflush(stderr);
                        }
                    }
                }
                if (tp3_eng_pf && tp3_eng_pf->rank == 0 && index == 0 && rows == 512 && ::herd::env_flag_01("HERD_ROCM_TP3_DEBUG_AR_FP32", false)) {
                    static bool _xn_p0 = false;
                    if (!_xn_p0) {
                        _xn_p0 = true;
                        float _hxn[2048];
                        if (cudaMemcpyAsync(_hxn, e->xn_ + size_t(511) * 2048u, 2048u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_)) == cudaSuccess) {
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            double _xs = 0.0, _xl = 0.0;
                            for (int _j = 0; _j < 2048; ++_j) { _xs += double(_hxn[_j]); _xl += double(_hxn[_j]) * double(_hxn[_j]); }
                            int32_t _hi[8]; float _hw[8];
                            (void)cudaMemcpyAsync(_hi, e->d_ids_ + size_t(511) * 8u, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaMemcpyAsync(_hw, e->d_wts_ + size_t(511) * 8u, 8u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            std::fprintf(stderr, "[xn-l0] rank=0 idx=%d rows=%d xn_sum32=%.6f xn_l2=%.6f\n", index, rows, _xs, std::sqrt(_xl));
                            std::fprintf(stderr, "[crh-pre] ids=[%d,%d,%d,%d,%d,%d,%d,%d] wts=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]\n", _hi[0],_hi[1],_hi[2],_hi[3],_hi[4],_hi[5],_hi[6],_hi[7], _hw[0],_hw[1],_hw[2],_hw[3],_hw[4],_hw[5],_hw[6],_hw[7]);
                            std::fflush(stderr);
                        }
                    }
                }
                bool sh_async_pending = false;
                int sh_async_rank = -1;
                static cudaStream_t s_tp3_sh_st[3] = {nullptr, nullptr, nullptr};
                static cudaEvent_t s_tp3_sh_pre[3] = {nullptr, nullptr, nullptr};
                static cudaEvent_t s_tp3_sh_post[3] = {nullptr, nullptr, nullptr};
                void* orig_st_sh = e->st_;
                if (tp3_eng_pf && rows > gm::kSymTp3MaxRows && run_sh_here &&
                    tp3_eng_pf->rank >= 0 && tp3_eng_pf->rank < 3) {
                    const int r = tp3_eng_pf->rank;
                    if (!s_tp3_sh_st[r]) {
                        (void)cudaStreamCreateWithFlags(&s_tp3_sh_st[r], cudaStreamNonBlocking);
                        (void)cudaEventCreateWithFlags(&s_tp3_sh_pre[r], cudaEventDisableTiming);
                        (void)cudaEventCreateWithFlags(&s_tp3_sh_post[r], cudaEventDisableTiming);
                    }
                    (void)cudaEventRecord(s_tp3_sh_pre[r], static_cast<cudaStream_t>(orig_st_sh));
                    (void)cudaStreamWaitEvent(s_tp3_sh_st[r], s_tp3_sh_pre[r], 0);
                    const int pf_sh_idx = tp3_pp_prof_begin(r, kTp3ProfShared, s_tp3_sh_st[r]);
                    {
                        struct Tp3SharedStreamGuard {
                            void** st_slot;
                            void* orig_st;
                            void* blas;
                            bool blas_switched;
                            Tp3SharedStreamGuard(void** st_p, void* new_st, void* b)
                                : st_slot(st_p), orig_st(*st_p), blas(b), blas_switched(false) {
                                *st_slot = new_st;
                                if (blas) {
                                    (void)cublasSetStream(static_cast<cublasHandle_t>(blas),
                                                          static_cast<cudaStream_t>(new_st));
                                    blas_switched = true;
                                }
                            }
                            ~Tp3SharedStreamGuard() {
                                if (blas_switched) {
                                    (void)cublasSetStream(static_cast<cublasHandle_t>(blas),
                                                          static_cast<cudaStream_t>(orig_st));
                                }
                                *st_slot = orig_st;
                            }
                        } sh_guard(&e->st_, s_tp3_sh_st[r], e->blas_);
                        e->moe_shared(layer, index, rows);
                    }
                    if (pf_sh_idx >= 0) tp3_pp_prof_end(r, kTp3ProfShared, pf_sh_idx, s_tp3_sh_st[r]);
                    (void)cudaEventRecord(s_tp3_sh_post[r], s_tp3_sh_st[r]);
                    sh_async_pending = true;
                    sh_async_rank = r;
                } else {
                    const int pf_sh_idx = (tp3_eng_pf && rows > gm::kSymTp3MaxRows)
                        ? tp3_pp_prof_begin(tp3_eng_pf->rank, kTp3ProfShared, e->st_) : -1;
                    if (run_sh_here) {
                        e->moe_shared(layer, index, rows);
                    } else {
                        (void)cudaMemsetAsync(e->fo_, 0, size_t(rows) * size_t(e->n_embd_) * sizeof(float),
                                              static_cast<cudaStream_t>(e->st_));
                    }
                    if (pf_sh_idx >= 0) tp3_pp_prof_end(tp3_eng_pf->rank, kTp3ProfShared, pf_sh_idx, e->st_);
                }
#else
                e->moe_shared(layer, index, rows);
#endif
                const size_t cap = size_t(e->rows_) * size_t(e->n_used_);
                const size_t mq_bytes = Mmq::q8_bytes(int64_t(cap), e->n_embd_);
                const size_t mq2_bytes = Mmq::q8_bytes(int64_t(cap), e->n_ff_exp_);
                const size_t tab_ints = 2u * cap + size_t(e->n_expert_) + 1u;
                const void* const* layer_slots = musa_layer_slots(e, index);
#if defined(STRATA_USE_HIP)
                const int pf_moe_idx = (tp3_eng_pf && rows > gm::kSymTp3MaxRows)
                    ? tp3_pp_prof_begin(tp3_eng_pf->rank, kTp3ProfMoePf, e->st_) : -1;
#endif
#if defined(STRATA_USE_HIP)
                const int pf_eid_rem = tp3_eng_pf ? tp3_eng_pf->geom.expert_rem : 0;
                const int pf_eid_stride = tp3_eng_pf ? 3 : 1;
                const bool pf_ok = layer_slots && gm::imma_u4_moe_prefill(*u4e, layer_slots, e->d_ids_, e->xn_, e->hx_, e->dx_,
                                            e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                            e->tab_, tab_ints, rows, e->n_used_,
                                            e->clamp_exp_[size_t(index)], e->st_, pf_eid_rem, pf_eid_stride);
#else
                const bool pf_ok = layer_slots && gm::imma_u4_moe_prefill(*u4e, layer_slots, e->d_ids_, e->xn_, e->hx_, e->dx_,
                                            e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                            e->tab_, tab_ints, rows, e->n_used_,
                                            e->clamp_exp_[size_t(index)], e->st_);
#endif
#if defined(STRATA_USE_HIP)
                if (tp3_eng_pf) tp3_pp_prof_end(tp3_eng_pf->rank, kTp3ProfMoePf, pf_moe_idx, e->st_);
                if (sh_async_pending) {
                    (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(orig_st_sh), s_tp3_sh_post[sh_async_rank], 0);
                    sh_async_pending = false;
                }
                if (tp3_eng_pf && e->fo_) {
                    tp3_kl_probe_vec("shared_partial", tp3_eng_pf->rank, index, "shared",
                                     e->fo_, rows, e->n_embd_, e->st_);
                }
                if (tp3_eng_pf && tp3_eng_pf->rank == 0 && index == 0 && rows >= 512 && ::herd::env_flag_01("HERD_ROCM_TP3_DEBUG_AR_FP32", false)) {
                    static bool _crh_p = false;
                    if (!_crh_p) {
                        _crh_p = true;
                        int32_t _hi[8]; float _hw[8]; float _hfo[2048];
                        (void)cudaMemcpyAsync(_hi, e->d_ids_ + size_t(511) * 8u, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        (void)cudaMemcpyAsync(_hw, e->d_wts_ + size_t(511) * 8u, 8u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        (void)cudaMemcpyAsync(_hfo, e->fo_ + size_t(511) * 2048u, 2048u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                        double _fs = 0.0, _fl = 0.0;
                        for (int _j = 0; _j < 2048; ++_j) { _fs += double(_hfo[_j]); _fl += double(_hfo[_j]) * double(_hfo[_j]); }
                        std::fprintf(stderr, "[crh-post] fo_sum32=%.6f fo_l2=%.6f ids=[%d,%d,%d,%d,%d,%d,%d,%d] wts=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]\n", _fs, std::sqrt(_fl), _hi[0],_hi[1],_hi[2],_hi[3],_hi[4],_hi[5],_hi[6],_hi[7], _hw[0],_hw[1],_hw[2],_hw[3],_hw[4],_hw[5],_hw[6],_hw[7]);
                        std::fflush(stderr);
                    }
                }
#endif
                if (pf_ok) {
                    bool sum_ok = false;
#if defined(STRATA_USE_HIP)
                    if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
                        if (gm::sym_tp3_pf_moe_ar_gr_norm_enabled() &&
                            rows > gm::kSymTp3MaxRows && original_q4_gr_write &&
                            e->dx_ && e->d_ids_ && e->d_wts_ && e->fo_ && e->st_) {
                            if (auto* q4_pf = dynamic_cast<Qwen4*>(e)) {
                                const int nxt = index + 1;
                                if (!q4_pf->opt_.dump && !q4_pf->df2_ &&
                                    q4_pf->hc_ == 4 && q4_pf->n_embd_ == gm::kSymTp3MaxDim &&
                                    nxt < q4_pf->hi_ && nxt < int(q4_pf->blocks_.size()) &&
                                    !q4_pf->blocks_[size_t(nxt)].has_ple) {
                                    g_pending_pf_moe_ar_gr_norm = {};
                                    g_pending_pf_moe_ar_gr_norm.active = true;
                                    g_pending_pf_moe_ar_gr_norm.q4_gr_write_seen = false;
                                    g_pending_pf_moe_ar_gr_norm.eng = e;
                                    g_pending_pf_moe_ar_gr_norm.rank = tp3_eng->rank;
                                    g_pending_pf_moe_ar_gr_norm.d_buf = e->dx_;
                                    g_pending_pf_moe_ar_gr_norm.ids = e->d_ids_;
                                    g_pending_pf_moe_ar_gr_norm.wts = e->d_wts_;
                                    g_pending_pf_moe_ar_gr_norm.fo = e->fo_;
                                    g_pending_pf_moe_ar_gr_norm.n_embd = e->n_embd_;
                                    g_pending_pf_moe_ar_gr_norm.n_used = e->n_used_;
                                    g_pending_pf_moe_ar_gr_norm.rows = rows;
                                    g_pending_pf_moe_ar_gr_norm.stream = e->st_;
                                    g_pending_pf_moe_ar_gr_norm.layer = index;
                                    tp3_kl_probe_routed(tp3_eng->rank, index, "pending", e->dx_, e->d_ids_, e->d_wts_,
                                                        e->n_embd_, e->n_used_, rows, e->st_);
                                    return;
                                }
                            }
                        }
                        tp3_kl_probe_routed(tp3_eng->rank, index, "direct", e->dx_, e->d_ids_, e->d_wts_,
                                            e->n_embd_, e->n_used_, rows, e->st_);
                        const int pf_ar_idx = tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfMoeAr, e->st_);
                        sum_ok = gm::sym_tp3_moe_sum_allreduce_f32(tp3_eng->rank, e->dx_, e->d_ids_, e->d_wts_, e->fo_,
                                                                   e->n_embd_, e->n_used_, rows, e->st_, index);
                        tp3_pp_prof_end(tp3_eng->rank, kTp3ProfMoeAr, pf_ar_idx, e->st_);
                        if (sum_ok) tp3_kl_probe_vec("ar_post", tp3_eng->rank, index, "plain_f32", e->fo_, rows, e->n_embd_, e->st_);
                    } else
#endif
                    if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                        sum_ok = gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng->rank, e->dx_, e->d_ids_, e->d_wts_, e->fo_,
                                                                   e->n_embd_, e->n_used_, rows, e->st_);
                    } else {
                        moe_sum(e->dx_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                        sum_ok = true;
                    }
                    if (sum_ok) return;
                }
            }
        }
    }
#endif
    const auto model = family(e);
    if (model == Family::none || model == Family::lfm) return original_moe_rows(e, layer, index, rows);
    const PromptScope scope(e->st_, model);
    original_moe_rows(e, layer, index, rows);
}

#if !defined(STRATA_USE_HIP)
decltype(&gemm_iq_f16_grouped) original_f16_prefill;
decltype(&gemm_iq_i8_grouped) original_i8_prefill;
decltype(&native_mmvq_slots) original_slots;
#if defined(__MUSA_BUILD__)
decltype(&gemm_iq_i8_takes) original_i8_takes;

bool musa_i8_takes(int type, int k) {
    if (k <= 0) return false;
    if (type == 8) return k % 32 == 0;
    if (type == 12 || type == 13 || type == 14 ||
        type == 17 || type == 18 || type == 21 || type == 22)
        return k % 256 == 0;
    return original_i8_takes(type, k);
}

void musa_gemm_f32_seam(void* blas, const float* w, const float* x, float* y,
                        int n_in, int n_out, int rows_per_x, int rows) {
    if (!gm::musa_gemm_f32(blas, w, x, y, n_in, n_out, rows_per_x, rows))
        original_gemm_f32(blas, w, x, y, n_in, n_out, rows_per_x, rows);
}

void musa_gemv_f32_seam(const float* w, const float* x, float* y,
                        int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    if (!gm::musa_gemv_f32(w, x, y, n_in, n_out, rows_per_x, rows, stream))
        original_musa_gemv_f32(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

void musa_gemv_pair_seam(int type, const void* w1, const void* w2, const float* x,
                         float* y1, float* y2, int n_in, int n_out1, int n_out2,
                         int rows, void* stream) {
    if (!gm::musa_gemv_pair(type, w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, stream))
        original_musa_gemv_pair(type, w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, stream);
}
#endif
#endif

#include "seams_musa_moe_host.inl"

#if !defined(STRATA_USE_HIP)
bool slots(int type, const MmvqSlots& a, int count, int k, int n, void* stream) {
    if (count < 2 || !gm::cuda_direct(type, a, count, k, n, stream)) return original_slots(type, a, count, k, n, stream);
    const Family owner = n == 2304 ? Family::inkling : (a.lanes ? Family::qwen4 : Family::sage);
    trace_launch(owner, 1, type, count);
    return true;
}

bool i8_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                const int32_t* bounds, int experts, int max_rows, const int32_t* ids, float* y, int64_t ld,
                void* stream, const int32_t* from, const int64_t* offsets) {
    const auto model = prompt_family(stream);
#if defined(__MUSA_BUILD__)
    // MUSA mp_21 routes supported INT8 prefill types directly to our hardware __dp4a kernel
    // and fails closed instead of falling back to upstream Ampere mma.sync kernels.
    if (gm::cuda_prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld,
                            stream, from, offsets)) {
        if (model != Family::none) trace_launch(model, 2, type, 0);
        return true;
    }
    return false;
#else
    if (model != Family::none && gm::cuda_prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld,
                                                     stream, from, offsets)) {
        trace_launch(model, 2, type, 0);
        return true;
    }
    return original_i8_prefill(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld, stream, from, offsets);
#endif
}

bool f16_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int ldx,
                 const int32_t* bounds, int experts, int max_rows, float* y, int ldy, void* stream) {
    const auto model = prompt_family(stream);
    if (model != Family::none && gm::cuda_prefill(type, w, stride, n, k, x, ldx, bounds, experts, max_rows, y, ldy, stream)) {
        trace_launch(model, 2, type, 0);
        return true;
    }
    return original_f16_prefill(type, w, stride, n, k, x, ldx, bounds, experts, max_rows, y, ldy, stream);
}
#endif
void (*original_lin)(Engine*, const Dev&, const float*, float*, int, const void*, int, bool);
void (*original_lin_pair)(Engine*, const Dev&, const Dev&, const float*, float*, float*, int, const void*);

// Reuse the engine scratch for both cohort widths. Defer grouping until a
// product actually needs it, since some formats bypass the grouped kernels.
struct RouteCohort {
    Engine* engine;
    void* buffer;
    const int32_t* ids;
    bool group_consumer;
    bool ready = false;
    int quantized_width = 0;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const Layer* fused_layer = nullptr;
    int layer_index = 0;
    int assignments = 0;
    bool gate_up_fused = false;
#endif
#if !defined(STRATA_USE_HIP)
    Family model = Family::none;
#endif
};
thread_local RouteCohort* current_route;

#if defined(HERD_IMMA_REPACK_ENGINE)
// Wave F2: Per-layer pre-quantized CompactX(e->xn_) cache shared across
//   router_scores (lin_pair) -> moe_shared (shared_impl) -> moe_card (imma_u4_moe_decode).
// Poka-Yoke buffer isolation: lives exclusively in the top 128 KiB [ds_bytes - 128 KiB, ds_bytes)
// of Engine's 1 MiB resident decode_scratch, so sh_down / gr_finish / lin_raw running in
// [0, ds_bytes - 128 KiB) can NEVER overwrite it even for multi-row B=2/4/8 decode.
constexpr size_t kMoeXnCacheBytes = size_t(128) << 10;
constexpr size_t kMoeSlotBarBytes = 1024u; // 16 x 16 uint32 cache-line-aligned slots (O-05 16-bx Last-Arriver barrier)

inline size_t imma_work_scratch_bytes(size_t ds_bytes) noexcept {
    return (ds_bytes > kMoeXnCacheBytes) ? (ds_bytes - kMoeXnCacheBytes) : ds_bytes;
}

inline uint32_t* imma_moe_slot_bar_in_scratch(void* ds, size_t ds_bytes) noexcept {
    if (!ds || ds_bytes < kMoeXnCacheBytes) return nullptr;
    return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ds) + (ds_bytes - kMoeSlotBarBytes));
}

struct MoePreQuantXn {
    const Engine* eng = nullptr;
    const float* xn = nullptr;
    int rows = 0;
    gm::ImmaCompactX cx{};
    bool valid = false;
    int sh_gate_done_layer = -1;
    int sh_gu_done_layer = -1;
    const float* sh_h_buf = nullptr;
    int routed_done_layer = -1;
    int routed_parity_rank = -2;
#if defined(STRATA_USE_HIP)
    const gm::RocmRouteSlot* plan = nullptr;
    const void* plan_stream = nullptr;
    const int32_t* plan_ids = nullptr;
#endif
};

thread_local MoePreQuantXn g_moe_xn_cache{};

#if defined(STRATA_USE_HIP)
// The R4 CompactX ends after the aligned code, scale and sum arrays. Both
// projections finish reading the plan before this stream reuses the X slot.
gm::RocmRouteSlot* rocm_route_plan_slot(void* xn_slot) noexcept {
    const size_t off = gm::imma_compact_x_bytes(2048, 4);
    if (!xn_slot || (reinterpret_cast<uintptr_t>(xn_slot) & 15u) ||
        off + 32 * sizeof(gm::RocmRouteSlot) > kMoeXnCacheBytes - kMoeSlotBarBytes) return nullptr;
    return reinterpret_cast<gm::RocmRouteSlot*>(static_cast<uint8_t*>(xn_slot) + off);
}

bool rocm_route_r4(const Qwen4* e, const gm::SymTp3EngineInfo* tp, int il, int rows) noexcept {
    if (rows != 4 || !tp || !tp->geom.valid || tp->engine != e || tp->stream != e->st_ ||
        il < 0 || il >= e->n_layer_ || e->df2_ || e->prefetch_k_ > 0 ||
        e->n_embd_ != 2048 || e->n_ff_exp_ != 512 || e->n_expert_ != 256 || e->n_used_ != 8 ||
        e->n_ff_shexp_ != 256 || !e->rows_of_ || e->n_rows_of_ != 4) return false;
    const auto* r = e->rows_of_;
    return r[0].snap && r[2].snap && r[0].snap != r[2].snap && !r[1].snap && !r[3].snap &&
           r[0].seq != r[2].seq && r[0].seq == r[1].seq && r[2].seq == r[3].seq &&
           r[0].pos + 1 == r[1].pos && r[2].pos + 1 == r[3].pos;
}

const gm::RocmRouteSlot* take_rocm_route_plan(MoePreQuantXn& cache, const Engine* e, int il, int rows,
                                              int parity, const gm::ImmaU4ExpertLayer& weights,
                                              void* ds, size_t ds_bytes) noexcept {
    const auto* plan = cache.plan;
    cache.plan = nullptr;
    if (!plan || !cache.valid || cache.eng != e || cache.plan_stream != e->st_ || cache.plan_ids != e->d_ids_ ||
        cache.xn != e->xn_ || cache.routed_done_layer != il || cache.routed_parity_rank != parity ||
        cache.rows != rows || rows != 4 || e->n_used_ != 8 || weights.engine_key != e || weights.is_u3 ||
        weights.n_embd != 2048 || weights.n_ff != 512 || weights.n_expert != 256 ||
        !ds || ds_bytes < kMoeXnCacheBytes || cache.cx.n_in != 2048 || cache.cx.rows != rows) return nullptr;
    auto* slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
    return cache.cx.x_u32 == static_cast<void*>(slot) && plan == rocm_route_plan_slot(slot) ? plan : nullptr;
}
#endif

// Wave F4: Defer U4 Shared Expert (gate+up+swiglu + down) from shared_impl into the immediately
// following moe_card so it executes as extra assignment(s) [rr .. rr + n - 1] inside the SAME
// 2 MoE launches (eliminates 80 Graph nodes for B=1..8 with zero extra VRAM via idle e->g_!).
struct DeferredSharedExpert {
    const Engine* eng = nullptr;
    int layer = -1;
    int rows = 0;
    gm::ImmaU4SharedAppend app{};
    bool valid = false;
};

thread_local DeferredSharedExpert g_deferred_shared{};

// Wave F4: Defer previous-layer q4_moe_combine_gr_write into next-layer q4_gr_read_musa
// (fusing MoE combine + residual write + next-layer GR RMSNorm + 4-stream CompactX quant into 1 launch!).
struct PendingMoeCombine {
    float* r = nullptr;
    const float* fo = nullptr;
    const float* sg = nullptr;
    const float* d = nullptr;
    const float* w = nullptr;
    const float* inject = nullptr;
    int n_embd = 0;
    int n_used = 0;
    int hc = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
    const int32_t* ids = nullptr;
    int tp2_rank = -1;
    int tp3_rank = -1;
    bool tp3_run_shared = true;

    // Local GR cannot reduce rank partials or mask non-owned expert slots.
    bool can_fuse_local_gr(const float* residual, int count, int dim, int channels, const void* st) const noexcept {
        return valid && tp2_rank < 0 && tp3_rank < 0 && r == residual && rows == count &&
               n_embd == dim && hc == channels && stream == st;
    }
};

struct MoeCombineAlreadyDone {
    const Engine* eng = nullptr;
    const float* r = nullptr;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingMoeCombine g_pending_moe_combine{};
thread_local MoeCombineAlreadyDone g_moe_combine_already_done{};
thread_local bool g_allow_defer_moe_combine = false;
thread_local bool g_allow_defer_tp2_moe_ar = false;

// If the next GR can consume the expert outputs, it already owns combine.
// Otherwise commit the residual in DOWN before it leaves this stage.
// The zerosync combine kernel hard-asserts Rows==1||2; never widen the moe_card
// gate past rows==2 (seams.cpp can_down_combine).


// Wave G3: Defer QSA q4_mul_sigmoid_q8_1 into the immediately following U4 attn_output lin_raw
// (fuses 16x256 mul_sigmoid + 32x256 attn_output into ONE 32x512T Split-K=2 launch, zero q8_ traffic!).
struct PendingMulSigmoid {
    const float* att = nullptr;
    const float* qg = nullptr;
    void* q8 = nullptr;
    int head_dim = 0;
    int n_head = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingMulSigmoid g_pending_mulsig{};
thread_local bool g_allow_defer_mulsig = false;

// Wave X4-A: Zero-alloc Per-Head 128-element compact U8 handoff from GDN/QSA to immediately
// following U4 `wo` lin_raw (reuses e->q8_, skips fast_quant(4096) & FP32 att_/gated_ write).
struct PendingPerHead128 {
    const void* expected_x = nullptr;
    void* q8 = nullptr;
    int n_in = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingPerHead128 g_pending_ph128{};

inline void clear_pending_ph128() noexcept {
    g_pending_ph128 = {};
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
// Wave X11-A: Zero-cold-record 4-Byte d_parity 2-bank state ping-pong for packed_tiktok (B=4/8).
extern "C" __attribute__((weak)) bool herd_leapquant_qwen4_dparity_ready() noexcept;

inline bool musa_leapquant_dparity_ready() noexcept {
    using ReadyFn = bool (*)() noexcept;
    static const ReadyFn cached_fn = []() noexcept -> ReadyFn {
        if (herd_leapquant_qwen4_dparity_ready != nullptr) return &herd_leapquant_qwen4_dparity_ready;
        return reinterpret_cast<ReadyFn>(dlsym(RTLD_DEFAULT, "herd_leapquant_qwen4_dparity_ready"));
    }();
    const ReadyFn fn =
        (herd_leapquant_qwen4_dparity_ready != nullptr) ? &herd_leapquant_qwen4_dparity_ready : cached_fn;
    return (fn != nullptr) && fn();
}

#if defined(__MUSA_BUILD__)
struct PackedDParityState {
    const void* engine = nullptr;
    const uint8_t* d_parity = nullptr;
    bool active = false;
};

thread_local PackedDParityState g_packed_dparity{};

struct PackedDParityGuard {
    PackedDParityState prev{};
    bool armed = false;
    PackedDParityGuard(const void* engine, const uint8_t* d_parity) noexcept {
        if (engine != nullptr && d_parity != nullptr) {
            prev = g_packed_dparity;
            g_packed_dparity = PackedDParityState{engine, d_parity, true};
            armed = true;
        }
    }
    ~PackedDParityGuard() {
        if (armed) {
            g_packed_dparity = prev;
        }
    }
    PackedDParityGuard(const PackedDParityGuard&) = delete;
    PackedDParityGuard& operator=(const PackedDParityGuard&) = delete;
};
#endif
#endif

// Wave M10-S2C: Defer MTP q4_mtp_eh_concat into the immediately following U8 d_proj lin_raw
// (fuses eh_concat + fast_quant(4096) into ONE 64 B-SMEM launch, eliminating 128 KiB gr_xn_ traffic!).
struct PendingEhConcat {
    const float* e = nullptr;
    const float* h = nullptr;
    const float* w_enorm = nullptr;
    const float* w_hnorm = nullptr;
    float* eh_in = nullptr;
    int n_embd = 0;
    int hc = 0;
    int rows = 0;
    float eps = 0.0f;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingEhConcat g_pending_eh_concat{};

inline void flush_pending_eh_concat() {
    if (!g_pending_eh_concat.valid) return;
    const auto p = g_pending_eh_concat;
    g_pending_eh_concat = {};
    original_q4_mtp_eh_concat(p.e, p.h, p.w_enorm, p.w_hnorm, p.eh_in, p.n_embd, p.hc, p.rows, p.eps, p.stream);
}

inline void flush_pending_mulsig() {
    if (!g_pending_mulsig.valid) return;
    const auto p = g_pending_mulsig;
    g_pending_mulsig = {};
    if (!gm::q4_mul_sigmoid_q8_1_musa(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream)) {
        original_q4_mul_sigmoid_q8_1(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream);
    }
}

inline void flush_pending_moe_combine() {
    g_moe_combine_already_done = {};
    if (!g_pending_moe_combine.valid) return;
    const auto p = g_pending_moe_combine;
    g_pending_moe_combine = {};
#if defined(STRATA_USE_HIP)
    if (p.tp3_rank >= 0) {
        if (!gm::sym_tp3_moe_combine_allreduce_gr_write(
                p.tp3_rank, p.tp3_run_shared, p.r, p.fo, p.sg, p.d, p.w, p.ids, p.inject,
                nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream)) {
            throw std::runtime_error("flush_pending_moe_combine: sym_tp3_moe_combine_allreduce_gr_write failed");
        }
        return;
    }
#endif
    if (p.tp2_rank >= 0) {
        if (!gm::sym_tp2_moe_combine_allreduce_gr_write(
                p.tp2_rank, p.r, p.fo, p.sg, p.d, p.w, p.ids, p.inject,
                nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream)) {
            throw std::runtime_error("flush_pending_moe_combine: sym_tp2_moe_combine_allreduce_gr_write failed");
        }
        return;
    }
    if (!gm::q4_moe_combine_gr_write_musa(p.r, p.fo, p.sg, p.d, p.w, nullptr, nullptr, p.inject,
                                          nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream)) {
        original_q4_moe_combine_gr_write(p.r, p.fo, p.sg, p.d, p.w, nullptr, nullptr, p.inject,
                                         nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream);
    }
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
struct DeferMoeCombineGuard {
    bool prev_allow;
    bool prev_mulsig;
    explicit DeferMoeCombineGuard() noexcept
        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig) {
        g_allow_defer_moe_combine = false;
        g_allow_defer_mulsig = true;
    }
    ~DeferMoeCombineGuard() {
        clear_pending_ph128();
        flush_pending_eh_concat();
        flush_pending_mulsig();
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = prev_allow;
        g_allow_defer_mulsig = prev_mulsig;
    }
};
#endif

#if defined(STRATA_USE_HIP)
// Wave R13-D: Scoped HIP-only RAII guard enabling thread-local QSA mul_sigmoid deferral
// into U4 attn_output decode without altering g_allow_defer_moe_combine.
struct HipDeferMulsigGuard {
    bool prev_mulsig;
    explicit HipDeferMulsigGuard() noexcept : prev_mulsig(g_allow_defer_mulsig) {
        g_allow_defer_mulsig = true;
    }
    HipDeferMulsigGuard(const HipDeferMulsigGuard&) = delete;
    HipDeferMulsigGuard& operator=(const HipDeferMulsigGuard&) = delete;
    ~HipDeferMulsigGuard() noexcept(false) {
        g_allow_defer_mulsig = prev_mulsig;
        if (std::uncaught_exceptions()) {
            g_pending_mulsig = {};
            g_pending_moe_combine = {};
            g_moe_combine_already_done = {};
            return;
        }
        flush_pending_mulsig();
        flush_pending_moe_combine();
    }
};

struct HipDeferTp2MoeArGuard {
    bool prev_allow;
    explicit HipDeferTp2MoeArGuard() noexcept : prev_allow(g_allow_defer_tp2_moe_ar) {
        g_allow_defer_tp2_moe_ar = false;
    }
    HipDeferTp2MoeArGuard(const HipDeferTp2MoeArGuard&) = delete;
    HipDeferTp2MoeArGuard& operator=(const HipDeferTp2MoeArGuard&) = delete;
    ~HipDeferTp2MoeArGuard() noexcept(false) {
        g_allow_defer_tp2_moe_ar = prev_allow;
        if (std::uncaught_exceptions()) {
            g_pending_mulsig = {};
            g_pending_moe_combine = {};
            g_moe_combine_already_done = {};
            return;
        }
        flush_pending_moe_combine();
    }
};
#endif

// Wave G1: Skip rogue 20x/card PCIe D2H copy2_kernel(rl_, h_rl_, ..., xn_, h_x_, ...)
// inside whole-pass recordings when 100% of experts reside in VRAM (all_cached()).
void musa_moe_router(Engine* e, const Layer& L, int n) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_moe_router(e, L, n);
        return;
    }
#endif
    if (e && e->whole_rec_ && e->all_cached() && !dump_blocks_imma(e)) {
        e->router_scores(L, n);
        return;
    }
    original_moe_router(e, L, n);
}
#endif

bool moe_card(Engine* e, Layer& layer, int index, int rows,
              bool defer_active, int prev_il, int prev_pass, bool defer_cur) {
#if defined(HERD_IMMA_REPACK_ENGINE)
    if (
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
        imma_repack_active() &&
#endif
        e && rows >= 1 && rows * e->n_used_ <= e->card_rows() && e->all_cached() &&
        !e->bell_ && !e->card_far_ && !dump_blocks_imma(e) &&
        e->d_slots_ && e->d_ids_ && e->d_wts_ && e->xn_ && e->h_ && e->d_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            ensure_musa_d_slots(e);
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const bool is_qwen4 = (dynamic_cast<Qwen4*>(e) != nullptr);
            const auto* tp2_eng_mc = gm::sym_tp2_lookup_engine(e);
#if defined(STRATA_USE_HIP)
            const auto* tp3_eng_mc = gm::sym_tp3_lookup_engine(e);
            const bool split_parity_active = (tp2_eng_mc != nullptr || tp3_eng_mc != nullptr);
            const int exp_rem_mc = tp3_eng_mc ? tp3_eng_mc->geom.expert_rem : -1;
            const int parity_rank_mc = tp3_eng_mc ? ((gm::kSymTp3World << 4) | exp_rem_mc)
                                                  : (tp2_eng_mc ? tp2_eng_mc->rank : -1);
#else
            const bool split_parity_active = (tp2_eng_mc != nullptr);
            const int parity_rank_mc = tp2_eng_mc ? tp2_eng_mc->rank : -1;
#endif
            const bool already_routed =
                g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                g_moe_xn_cache.rows == rows &&
                g_moe_xn_cache.routed_done_layer == index &&
                g_moe_xn_cache.routed_parity_rank == parity_rank_mc;
            const bool can_inline_route =
                !already_routed &&
#if defined(STRATA_USE_HIP)
                (!tp3_eng_mc) &&
#endif
                (!split_parity_active || (rows == 1 && !u4e->is_u3)) &&
                ds && ds_bytes >= (size_t(1) << 20) && is_qwen4 &&
                e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 &&
                u4e->n_embd == 2048 && u4e->n_ff == 512 && e->rl_ != nullptr;
            bool routed_ok = already_routed || can_inline_route;
            if (!routed_ok && ds && ds_bytes >= (size_t(1) << 20)) {
                if (e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 && is_qwen4) {
                    routed_ok = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_,
#if defined(STRATA_USE_HIP)
                                                    tp3_eng_mc ? -1 : (tp2_eng_mc ? tp2_eng_mc->rank : -1));
                    if (routed_ok && tp3_eng_mc) {
                        (void)gm::sym_tp3_filter_experts_mod3(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                              exp_rem_mc, e->st_);
                    }
#else
                                                    tp2_eng_mc ? tp2_eng_mc->rank : -1);
#endif
                }
                if (!routed_ok) {
                    routed_ok = e->route_card(index, rows, e->d_ids_, e->d_wts_);
                    if (routed_ok && tp2_eng_mc) {
                        (void)gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                            tp2_eng_mc->rank, e->st_);
#if defined(STRATA_USE_HIP)
                    } else if (routed_ok && tp3_eng_mc) {
                        (void)gm::sym_tp3_filter_experts_mod3(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                              exp_rem_mc, e->st_);
#endif
                    }
                }
            }
            if (routed_ok) {
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                const size_t half = work_bytes / 2u;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + half;
                const gm::ImmaCompactX* pq =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                        ? &g_moe_xn_cache.cx
                        : nullptr;
                const gm::ImmaU4SharedAppend* sh_app =
                    (g_deferred_shared.valid && g_deferred_shared.eng == e &&
                     g_deferred_shared.layer == index && g_deferred_shared.rows == rows)
                        ? &g_deferred_shared.app
                        : nullptr;
                const gm::ImmaU4InlineRoute inl_rt{e->rl_, e->n_expert_, e->d_ids_, e->d_wts_, parity_rank_mc};
                // A combined DOWN writes all four HC streams, not the per-expert scratch.
                auto* q4_dc = dynamic_cast<Qwen4*>(e);
                const bool has_df2_tap =
                    (q4_dc && q4_dc->df2_ && !q4_dc->rows_of_ && !q4_dc->in_step_ &&
                     index >= 0 && index < int(q4_dc->df2_tap_slot_.size()) &&
                     q4_dc->df2_tap_slot_[size_t(index)] >= 0);
                const bool can_down_combine =
                    !split_parity_active && !g_allow_defer_moe_combine && q4_dc &&
                    (rows == 1 || rows == 2) && sh_app != nullptr &&
                    q4_dc->n_embd_ == 2048 && q4_dc->hc_ == 4 && e->n_used_ == 8 &&
                    e->moe_sum_later(rows) && !e->opt_.dump && (::herd::env_str("HERD_MUSA_LAYER_DUMP_POS") == nullptr) && !has_df2_tap &&
                    q4_dc->r_ && q4_dc->sg_ && e->d_wts_ && q4_dc->gr_inj_ffn_;
                const gm::ImmaU4DownCombine dc_desc =
                    can_down_combine
                        ? gm::ImmaU4DownCombine{q4_dc->r_, q4_dc->sg_, e->d_wts_, q4_dc->gr_inj_ffn_,
                                                q4_dc->hc_}
                        : gm::ImmaU4DownCombine{};
                bool down_combined = false;
                const void* const* layer_slots = musa_layer_slots(e, index);
#if defined(STRATA_USE_HIP)
                const auto* plan = g_moe_xn_cache.plan && tp3_eng_mc && already_routed && pq
                    ? take_rocm_route_plan(g_moe_xn_cache, e, index, rows, parity_rank_mc, *u4e, ds, ds_bytes)
                    : nullptr;
#endif
                bool ok = layer_slots != nullptr && gm::imma_u4_moe_decode(
                    *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                    x_sc, half, h_sc, work_bytes - half,
                    rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app,
                    can_inline_route ? &inl_rt : nullptr,
                    can_down_combine ? &dc_desc : nullptr, &down_combined
#if defined(STRATA_USE_HIP)
                    , plan
#endif
                );
                if (!ok && layer_slots && can_inline_route) {
                    // Fail-closed fallback: run standalone route before retry or upstream fallback.
                    bool rt_fb = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_,
#if defined(STRATA_USE_HIP)
                                                     tp3_eng_mc ? -1 : parity_rank_mc);
                    if (rt_fb && tp3_eng_mc) {
                        (void)gm::sym_tp3_filter_experts_mod3(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                              exp_rem_mc, e->st_);
                    }
#else
                                                     parity_rank_mc);
#endif
                    if (!rt_fb) {
                        rt_fb = e->route_card(index, rows, e->d_ids_, e->d_wts_);
                        if (rt_fb && tp2_eng_mc) {
                            (void)gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                                tp2_eng_mc->rank, e->st_);
                        }
                    }
                    if (rt_fb) {
                        down_combined = false;
                        ok = gm::imma_u4_moe_decode(
                            *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                            x_sc, half, h_sc, work_bytes - half,
                            rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app, nullptr,
                            can_down_combine ? &dc_desc : nullptr, &down_combined);
                    }
                }
                const gm::ImmaCompactX pq_snapshot = pq ? *pq : gm::ImmaCompactX{};
                g_moe_xn_cache = {};
                if (sh_app && !ok) {
                    // Fail-closed fallback: materialize deferred shared expert if combined launch declined.
                    const auto sa = *sh_app;
                    g_deferred_shared = {};
                    if (!sa.gu_already_done) {
                        gm::imma_u4_shared_gate_up_swiglu(*sa.w_gate, *sa.w_up, e->xn_, nullptr, sa.sh_h_buf,
                                                          rows, sa.clamp_limit, ds, work_bytes, e->st_,
                                                          sa.gate_scale, sa.up_scale, pq ? &pq_snapshot : nullptr);
                    }
                    gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, rows, e->st_,
                                             ds, work_bytes, nullptr, sa.down_scale);
                } else {
                    g_deferred_shared = {};
                }
                if (ok) {
                    layer.card = 1;
                    e->moe_left_scale_ = nullptr;
#if defined(STRATA_USE_HIP)
                    const bool _mb_on = (rows == 4 && tp3_eng_mc && tp3_eng_mc->rank == 0 && ::herd::env_flag_01("HERD_ROCM_TP3_VERIFY_PROF", false));
                    static int _mb_dc = 0, _mb_sl = 0, _mb_mc = 0, _mb_tot = 0, _mb_beat = 0;
                    if (_mb_on) {
                        if (down_combined) ++_mb_dc;
                        else if (e->moe_sum_later(rows)) ++_mb_sl;
                        else ++_mb_mc;
                        if (++_mb_tot == 40) {
                            if (_mb_beat < 3) { std::fprintf(stderr, "[moe-br] beat=%d rows=%d down_combined=%d moe_sum_later=%d tp3_eng_mc=%d\n", _mb_beat, rows, _mb_dc, _mb_sl, _mb_mc); std::fflush(stderr); }
                            _mb_dc = _mb_sl = _mb_mc = _mb_tot = 0; ++_mb_beat;
                        }
                    }
#endif
                    if (down_combined) {
                        g_moe_combine_already_done = {e, q4_dc->r_, rows, e->st_, true};
                        e->moe_left_ = true;
                    } else if (e->moe_sum_later(rows)) {
                        g_moe_combine_already_done = {};
                        e->moe_left_ = true;
#if defined(STRATA_USE_HIP)
                    } else if (tp3_eng_mc) {
                        g_moe_combine_already_done = {};
                        const int pf_mc_idx = tp3_pp_prof_begin(tp3_eng_mc->rank, kTp3ProfMoeAr, e->st_);
                        (void)gm::sym_tp3_moe_sum_allreduce_f32(tp3_eng_mc->rank, e->d_, e->d_ids_, e->d_wts_,
                                                                e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                        tp3_pp_prof_end(tp3_eng_mc->rank, kTp3ProfMoeAr, pf_mc_idx, e->st_);
#endif
                    } else if (tp2_eng_mc) {
                        g_moe_combine_already_done = {};
                        (void)gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng_mc->rank, e->d_, e->d_ids_, e->d_wts_,
                                                                e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                    } else {
                        g_moe_combine_already_done = {};
                        moe_sum(e->d_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                    }
                    return true;
                }
            }
        }
    }
    if (g_deferred_shared.valid) {
        const auto sa = g_deferred_shared.app;
        const int sr = g_deferred_shared.rows;
        g_deferred_shared = {};
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        if (ds && sa.w_down && (sa.gu_already_done || (sa.w_gate && sa.w_up))) {
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            if (!sa.gu_already_done) {
                gm::imma_u4_shared_gate_up_swiglu(*sa.w_gate, *sa.w_up, e->xn_, nullptr, sa.sh_h_buf,
                                                  sr, sa.clamp_limit, ds, work_bytes, e->st_,
                                                  sa.gate_scale, sa.up_scale, nullptr);
            }
            gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, sr, e->st_,
                                     ds, work_bytes, nullptr, sa.down_scale);
        }
    }
#endif
    const int count = rows * e->n_used_;
#if !defined(STRATA_USE_HIP)
    const auto model = family(e);
    if (model == Family::none)
        return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
#endif
#if defined(__MUSA_BUILD__)
    // On MTT S80 (warpSize=128), rows==1 in upstream bx=32 wastes 75% of SIMD lanes;
    // route singleton decode through 128-lane fused gate/up and tiled expert kernels.
    const bool native_scalar = false;
#elif defined(STRATA_USE_HIP)
    const bool native_scalar = rows == 1;
#else
    const bool native_scalar = rows == 1;
#endif
    if (native_scalar || rows < 1 || rows > gm::max_rows || count > gm::max_assignments)
        return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
    // A one-row route cannot reuse weights between token rows. Keep its
    // native reduction and avoid building an empty-reuse expert grouping.
#if defined(__MUSA_BUILD__)
    void* buffer = count >= 2 ? e->d_grp_ : nullptr;
#else
    void* buffer = rows >= 2 && count >= 2 ? e->d_grp_ : nullptr;
#endif
    const bool group_consumer = buffer &&
        (gm::routed_supported(layer.gu_type, e->n_embd_, (layer.mixed() ? 1 : 2) * e->n_ff_exp_, e->n_used_, count) ||
         (layer.mixed() && gm::routed_supported(layer.u_type, e->n_embd_, e->n_ff_exp_, e->n_used_, count)) ||
         gm::routed_supported(layer.d_type, e->n_ff_exp_, e->n_embd_, 1, count));
    RouteCohort current{e, buffer, e->d_ids_, group_consumer};
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool allow_fused = !e->lane_slots_ || dynamic_cast<Qwen4*>(e) != nullptr;
    if (e->n_used_ == 8 && allow_fused && !(e->situ_beta_ > 0) && !e->gelu_ &&
        (layer.mixed() ? gm::mixed_gate_up_supported(layer.gu_type, layer.u_type, e->n_embd_, e->n_ff_exp_, count) :
                        gm::routed_gate_up_supported(layer.gu_type, e->n_embd_, e->n_ff_exp_, count))) {
        current.fused_layer = &layer;
        current.layer_index = index;
        current.assignments = count;
    }
#endif
#if !defined(STRATA_USE_HIP)
    current.model = model;
#endif
    struct Restore {
        RouteCohort* previous;
        ~Restore() { current_route = previous; }
    } restore{current_route};
    current_route = &current;
    return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
}

bool route_card(Qwen35* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ <= 128 || e->n_expert_ > 256 ||
        (e->block_pass_ && e->coreset_ > 0.0f))
        return original_route_card(e, il, rows, ids, weights);
    gm::route_groups(e->rl_, e->n_expert_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

bool q4_route_card(Qwen4* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    // Qwen4 has the same normalized softmax here, but no Sage coreset.
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ < 128 || e->n_expert_ > 256) {
#if defined(HERD_IMMA_REPACK_ENGINE)
        if (
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
            imma_repack_active() &&
#endif
            e && e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256) {
#if defined(STRATA_USE_HIP)
            if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
                if (gm::musa_route_top8(e->rl_, e->n_expert_, rows, ids, weights, e->st_, -1)) {
                    (void)gm::sym_tp3_filter_experts_mod3(ids, weights, rows * e->n_used_, tp3_eng->geom.expert_rem, e->st_);
                    return true;
                }
            }
#endif
            const auto* tp2_eng = gm::sym_tp2_lookup_engine(e);
            if (gm::musa_route_top8(e->rl_, e->n_expert_, rows, ids, weights, e->st_,
                                    tp2_eng ? tp2_eng->rank : -1)) {
                return true;
            }
        }
#endif
        const bool ok = original_q4_route_card(e, il, rows, ids, weights);
#if defined(HERD_IMMA_REPACK_ENGINE)
        if (ok) {
#if defined(STRATA_USE_HIP)
            if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
                (void)gm::sym_tp3_filter_experts_mod3(ids, weights, rows * e->n_used_, tp3_eng->geom.expert_rem, e->st_);
            } else
#endif
            if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                (void)gm::sym_tp2_filter_parity_ids(ids, weights, rows * e->n_used_, tp2_eng->rank, e->st_);
            }
        }
#endif
        return ok;
    }
    gm::route_groups(e->rl_, e->n_expert_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

bool ink_route_card(Inkling2* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ != 128)
        return original_ink_route_card(e, il, rows, ids, weights);
    const auto& b = e->blocks_[il].probs_b_dev;
    // A RouteCohort is at most 16 rows, below Inkling's prompt threshold of 32.
    const float* bias = e->cache_b_ ? e->cache_b_ + size_t(il) * e->n_expert_ :
                      static_cast<const float*>(b.p);
    gm::route_sigmoid_groups(e->rl_, bias, e->w_scale_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

void swiglu_rows(const float* gate_up, float* out, int width, int count, float limit,
                 void* stream, const ExpertScales* scales) {
    auto* c = current_route;
    if (!c ||
#if !defined(STRATA_USE_HIP)
        !c->ready || (c->model != Family::inkling && c->model != Family::sage && c->model != Family::qwen4) ||
#endif
        gate_up != c->engine->g_ || out != c->engine->h_ || stream != c->engine->st_ ||
        width != c->engine->n_ff_exp_ || width % 32 || (scales && (scales->gate || scales->up) && !scales->ids)) {
        original_swiglu_rows(gate_up, out, width, count, limit, stream, scales);
        return;
    }
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    // The audited fused gate/up producer has already written Q8_1.
    if (c->gate_up_fused) c->gate_up_fused = false;
    else
#endif
        gm::routed_swiglu_q8(gate_up, out, c->engine->q8_, width, count, limit,
                            scales ? *scales : ExpertScales{}, stream);
    c->quantized_width = width * count;
}

#if !defined(STRATA_GPU_METAL)
void swiglu_q8_rows(const float* gate_up, void* q8, int width, int count, float limit,
                    void* stream, const ExpertScales* scales) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    auto* c = current_route;
    if (c && c->gate_up_fused && gate_up == c->engine->g_ && q8 == c->engine->q8_ &&
        stream == c->engine->st_ && width == c->engine->n_ff_exp_) {
        c->gate_up_fused = false;
        return;
    }
#endif
    original_swiglu_q8_rows(gate_up, q8, width, count, limit, stream, scales);
}
#endif

void quantize(const float* x, void* q, int width, int cols, void* stream) {
    auto* c = current_route;
    // In the pinned moe_card, the only other operation between these calls
    // changes routing weights, not the activation or Q8 scratch.
    if (c && c->quantized_width && c->quantized_width == width && x == c->engine->h_ && q == c->engine->q8_ &&
        cols == 1 && stream == c->engine->st_) {
        c->quantized_width = 0;
        return;
    }
#if defined(__MUSA_BUILD__)
    g_musa_last_q8_1_src = {q, x, width, cols, stream};
    if (gm::quantize_q8_1_musa(x, q, width, cols, stream)) return;
#endif
    original_quantize(x, q, width, cols, stream);
}

#if defined(__MUSA_BUILD__)
void musa_native_mmvq(int type, const void* w, const void* xq, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    const auto* u4_full = gm::imma_lookup_u4_dense(w);
    const bool u3_shape = u4_full != nullptr && u4_full->is_u3 && u4_full->n_in == 2048 &&
                          n_in == 2048 && n_out > 0 && n_out <= u4_full->n_out &&
                          (n_out % 64) == 0 && u4_full->asym_group == 0;
    const bool u3_shape_full = u3_shape && n_out == u4_full->n_out &&
                               u4_full->scales_off == gm::imma_u3_meta_off(2048, u4_full->n_out_padded > 0 ? u4_full->n_out_padded : u4_full->n_out);
    const bool u3_shape_slice = u3_shape && n_out < u4_full->n_out &&
                                u4_full->n_out_padded == u4_full->n_out &&
                                u4_full->scales_off == gm::imma_u3_meta_off(2048, u4_full->n_out);
    gm::ImmaU4DenseMeta u4_slice_storage{};
    const gm::ImmaU4DenseMeta* u4 = nullptr;
    if (u3_shape_full) {
        u4 = u4_full;
    } else if (u3_shape_slice) {
        u4_slice_storage = *u4_full;
        u4_slice_storage.n_out = n_out;
        u4_slice_storage.n_out_padded = n_out;
        u4 = &u4_slice_storage;
    }
    if (u3_shape && !u4) {
        std::fprintf(stderr, "[herd-df2] FATAL: refusing U3 head rows=%d for full rows=%d padded=%d meta_off=%zu expected=%zu\n",
                     n_out, u4_full->n_out, u4_full->n_out_padded, u4_full->scales_off,
                     gm::imma_u3_meta_off(2048, u4_full->n_out_padded > 0 ? u4_full->n_out_padded : u4_full->n_out));
        std::abort();
    }
    if (u4 && ncols >= 1 && ncols <= 32 && xq && y && stream) {
        const size_t q8_bytes = strata::kernels::native_q8_1_bytes(n_in, ncols);
        const float* src_x =
            (g_musa_last_q8_1_src.q == xq && g_musa_last_q8_1_src.width == n_in &&
             g_musa_last_q8_1_src.cols == ncols && g_musa_last_q8_1_src.stream == stream)
                ? g_musa_last_q8_1_src.x
                : nullptr;
        if (src_x && gm::imma_u4_dense_decode(*u4, src_x, y, ncols, stream,
                                              const_cast<void*>(xq), q8_bytes, nullptr, 1.0f)) {
            return;
        }
        // Fail-closed Poka-Yoke: never pass U3_g256-repacked bytes into raw GGUF native_mmvq.
        static void* fb_scratch[8] = {};
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if (dev >= 0 && dev < 8) {
            constexpr size_t kFbBytes = 65536u;
            if (!fb_scratch[dev]) (void)cudaMalloc(&fb_scratch[dev], kFbBytes);
            if (fb_scratch[dev] &&
                gm::imma_u4_dense_decode(*u4, nullptr, y, ncols, stream, fb_scratch[dev], kFbBytes, xq, 1.0f)) {
                return;
            }
        }
    }
    original_native_mmvq(type, w, xq, y, n_in, n_out, ncols, stream);
}
#endif

#if defined(STRATA_USE_HIP)
void fp32(const float* w, const float* x, float* y, int k, int n, int per, int rows, void* stream) {
    if (k == gm::fp32_k && per == n && rows >= 1 && rows <= gm::max_rows)
        gm::fp32(w, x, y, n, rows, stream);
    else original_fp32(w, x, y, k, n, per, rows, stream);
}

void fp32_pair(int type, const void* w, const void* w2, const float* x, float* y, float* y2,
               int k, int n, int n2, int rows, void* stream) {
    if (type == 0 && k == gm::fp32_k && rows >= 1 && rows <= gm::max_rows)
        gm::fp32(static_cast<const float*>(w), x, y, n, rows, stream, static_cast<const float*>(w2), y2, n2);
    else original_fp32_pair(type, w, w2, x, y, y2, k, n, n2, rows, stream);
}

#endif

void make_groups(const int32_t* ids, int count, void* scratch, void* stream) {
    const auto* c = current_route;
#if !defined(STRATA_USE_HIP)
    if (!c || !c->group_consumer || c->ids != ids || c->buffer != scratch)
        original_group(ids, count, scratch, stream);
#else
    if (c && c->ids == ids && c->buffer == scratch) return;
    if (scratch && ids && stream && count >= 2 && count <= gm::max_assignments)
        gm::group(ids, count, scratch, stream);
#endif
}

