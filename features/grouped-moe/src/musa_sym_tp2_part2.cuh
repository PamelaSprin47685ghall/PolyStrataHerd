bool sym_tp2_enabled_by_env() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static const bool enabled = sym_tp2_parse_rocm_env_value(::herd::env_str("HERD_ROCM_SYM_TP2"));
    return enabled;
#else
    static const bool enabled =
        ::herd::parse_strict_01_getenv("herd-sym-tp2", "HERD_MUSA_SYM_TP2", false);
    return enabled;
#endif
}

bool sym_tp2_is_ready() noexcept {
    return sym_tp2_rt().ready.load(std::memory_order_acquire);
}

void sym_tp2_cleanup_all() noexcept {
    sym_tp2_cleanup_impl();
}

bool sym_tp2_init_runtime() noexcept {
    auto& rt = sym_tp2_rt();
    if (rt.ready.load(std::memory_order_acquire)) return true;
    if (!sym_tp2_enabled_by_env()) return false;
    if (rt.init_attempted.exchange(true, std::memory_order_acq_rel)) {
        return rt.ready.load(std::memory_order_acquire);
    }

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        std::fprintf(stderr, "[herd-sym-tp2] disabled: need >= 2 ROCm HIP GPUs (found %d)\n", ndev);
#else
        std::fprintf(stderr, "[herd-sym-tp2] disabled: need >= 2 MUSA GPUs (found %d)\n", ndev);
#endif
        (void)cudaSetDevice(prev_dev);
        return false;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    int can01 = 0, can10 = 0;
    (void)cudaDeviceCanAccessPeer(&can01, 0, 1);
    (void)cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) {
        std::fprintf(stderr, "[herd-sym-tp2] disabled: BAR2 P2P unavailable (0->1=%d, 1->0=%d)\n", can01, can10);
        (void)cudaSetDevice(prev_dev);
        return false;
    }
#endif

    auto rollback = [&]() noexcept {
        rt.ready.store(true, std::memory_order_release);
        sym_tp2_cleanup_impl();
        (void)cudaSetDevice(prev_dev);
        return false;
    };

    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) return rollback();
        (void)cudaFree(nullptr);
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
        cudaError_t pe = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            pe = cudaSuccess;
        }
        if (pe != cudaSuccess) {
            std::fprintf(stderr, "[herd-sym-tp2] EnablePeerAccess(%d->%d) failed: %s\n",
                         d, 1 - d, cudaGetErrorString(pe));
            return rollback();
        }
        rt.peer_enabled[d] = true;
#endif

        for (int s = 0; s < kSymTp2Slots; ++s) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (sym_tp2_alloc_coherent_host(&rt.ar_inbox_host[d][s], &rt.ar_inbox[d][s],
                                            kSymTp2ArElems * sizeof(float)) != cudaSuccess) {
                return rollback();
            }
            if (cudaMalloc(&rt.ar_local[d][s], size_t(kSymTp2CombMaxRows) * size_t(kSymTp2ArMaxDim) * sizeof(float)) !=
                cudaSuccess) {
                return rollback();
            }
            uint32_t* f = nullptr;
            const size_t ar_flag_bytes =
                size_t(kSymTp2PerRowMaxRows) * size_t(kSymTp2PerRowFlagStride) * sizeof(uint32_t);
            if (sym_tp2_alloc_coherent_host(&rt.ar_flag_host[d][s], &f, ar_flag_bytes) != cudaSuccess) {
                return rollback();
            }
            rt.ar_flag[d][s] = f;

            if (sym_tp2_alloc_coherent_host(&rt.lm_inbox_host[d][s], &rt.lm_inbox[d][s],
                                            size_t(kSymTp2LmMaxRows) * sizeof(SymTp2LmPartial)) != cudaSuccess) {
                return rollback();
            }
            uint32_t* lf = nullptr;
            const size_t lm_flag_bytes =
                size_t(kSymTp2PerRowMaxRows) * size_t(kSymTp2PerRowFlagStride) * sizeof(uint32_t);
            if (sym_tp2_alloc_coherent_host(&rt.lm_flag_host[d][s], &lf, lm_flag_bytes) != cudaSuccess) {
                return rollback();
            }
            rt.lm_flag[d][s] = lf;
#else
            if (cudaMalloc(&rt.ar_inbox[d][s], kSymTp2ArElems * sizeof(float)) != cudaSuccess) {
                return rollback();
            }
            if (cudaMalloc(&rt.ar_local[d][s], size_t(kSymTp2CombMaxRows) * size_t(kSymTp2ArMaxDim) * sizeof(float)) !=
                cudaSuccess) {
                return rollback();
            }
            uint32_t* f = nullptr;
            if (cudaMalloc(&f, sizeof(uint32_t)) != cudaSuccess) return rollback();
            (void)cudaMemset(f, 0, sizeof(uint32_t));
            rt.ar_flag[d][s] = f;

            if (cudaMalloc(&rt.lm_inbox[d][s], size_t(kSymTp2LmMaxRows) * sizeof(SymTp2LmPartial)) != cudaSuccess) {
                return rollback();
            }
            uint32_t* lf = nullptr;
            if (cudaMalloc(&lf, sizeof(uint32_t)) != cudaSuccess) return rollback();
            (void)cudaMemset(lf, 0, sizeof(uint32_t));
            rt.lm_flag[d][s] = lf;
#endif
        }
        if (cudaMalloc(&rt.ar_seq[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.ar_done_cnt[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.lm_seq[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.lm_done_cnt[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        (void)cudaMemset(rt.ar_seq[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.ar_done_cnt[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.lm_seq[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.lm_done_cnt[d], 0, sizeof(uint32_t));
    }

    (void)cudaSetDevice(prev_dev);

    static bool cleanup_hooks_installed = false;
    if (!cleanup_hooks_installed) {
        cleanup_hooks_installed = true;
        std::atexit([]() noexcept { sym_tp2_cleanup_impl(); });
        static std::terminate_handler prev_term = std::set_terminate([]() noexcept {
            sym_tp2_cleanup_impl();
            if (prev_term) prev_term();
            std::abort();
        });
        (void)prev_term;
        auto sig_cleanup = [](int sig) {
            sym_tp2_cleanup_impl();
            std::signal(sig, SIG_DFL);
            std::raise(sig);
        };
        if (auto prev = std::signal(SIGTERM, sig_cleanup); prev != SIG_DFL && prev != SIG_ERR) {
            std::signal(SIGTERM, prev);
        }
        if (auto prev = std::signal(SIGINT, sig_cleanup); prev != SIG_DFL && prev != SIG_ERR) {
            std::signal(SIGINT, prev);
        }
    }

    rt.ready.store(true, std::memory_order_release);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    std::fprintf(stderr,
                 "[herd-sym-tp2] ACTIVE on 2x ROCm HIP GPUs: Symmetric Dual-Engine TP+EP=2 + "
                 "Double-Buffered Ping-Pong BAR2 AllReduce + Segmented-Balanced lm_head\n");
#else
    std::fprintf(stderr,
                 "[herd-sym-tp2] ACTIVE on 2x MTT S80: Symmetric Dual-Engine TP+EP=2 + "
                 "Double-Buffered Ping-Pong BAR2 AllReduce + Segmented-Balanced lm_head\n");
#endif
    return true;
}

bool sym_tp2_register_engine(const SymTp2EngineInfo& info) noexcept {
    if (!info.engine || (info.rank != 0 && info.rank != 1)) return false;
    auto& r = sym_tp2_reg();
    r.acq();
    const int n = r.count.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine == info.engine) {
            r.entries[i] = info;
            r.rel();
            return true;
        }
    }
    if (n >= SymTp2EngineRegistry::kMax) {
        r.rel();
        return false;
    }
    r.entries[n] = info;
    r.count.store(n + 1, std::memory_order_release);
    r.rel();
    return true;
}

void sym_tp2_update_engine_stream(const void* engine, void* stream) noexcept {
    if (!engine) return;
    auto& r = sym_tp2_reg();
    r.acq();
    const int n = r.count.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine == engine) {
            r.entries[i].stream = stream;
            break;
        }
    }
    r.rel();
}

void sym_tp2_unregister_engine(const void* engine) noexcept {
    if (!engine) return;
    auto& r = sym_tp2_reg();
    r.acq();
    const int n = r.count.load(std::memory_order_relaxed);
    int dst = 0;
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine != engine) {
            if (dst != i) r.entries[dst] = r.entries[i];
            ++dst;
        }
    }
    r.count.store(dst, std::memory_order_release);
    r.rel();
}

const SymTp2EngineInfo* sym_tp2_lookup_engine(const void* engine) noexcept {
    if (!engine) return nullptr;
    auto& r = sym_tp2_reg();
    const int n = r.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].engine == engine) return &r.entries[i];
    }
    return nullptr;
}

const SymTp2EngineInfo* sym_tp2_lookup_stream(const void* stream) noexcept {
    if (!stream) return nullptr;
    auto& r = sym_tp2_reg();
    const int n = r.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (r.entries[i].stream == stream) return &r.entries[i];
    }
    return nullptr;
}

void sym_tp2_run_parallel_with_gpu1(std::function<void()> fn0, std::function<void()> fn1) {
    sym_tp2_rt().worker.run_parallel(std::move(fn0), std::move(fn1));
}

bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !buf || !stream || rows < 1 || dim <= 0 || (dim & 3) != 0) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if ((dim & 7) == 0) {
        const int row_vec8 = dim >> 3;
        if (rows <= kSymTp2PerRowMaxRows && row_vec8 <= 256 &&
            rt.ar_done_cnt[rank] != nullptr && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
            sym_tp2_allreduce_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
                buf,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], row_vec8, rows);
            return true;
        }
        if (rows <= 3 && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
            const int n_vec8 = (rows * dim) >> 3;
            sym_tp2_allreduce_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(
                buf,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], n_vec8);
            return true;
        }
        const int max_chunk_rows = std::max(1, int(kSymTp2ArElems / size_t(dim)));
        const unsigned bdim = (rows <= 8) ? 128u : 256u;
        for (int r0 = 0; r0 < rows; r0 += max_chunk_rows) {
            const int rc = std::min(max_chunk_rows, rows - r0);
            const int n_vec8 = (rc * dim) >> 3;
            float* ptr = buf + size_t(r0) * size_t(dim);
            const unsigned grid = std::min<unsigned>(128u, unsigned((n_vec8 + int(bdim) - 1) / int(bdim)));
            sym_tp2_ar_push_fp16_kernel<<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[peer][0], rt.ar_inbox[peer][1], rt.ar_seq[rank], n_vec8);
            sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank]);
            sym_tp2_ar_add_fp16_kernel<<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[rank][0], rt.ar_inbox[rank][1], rt.ar_seq[rank], n_vec8);
        }
        return true;
    }
#endif

    // Fast 1-CTA zero-atomic path for single-row Decode (8 KiB) or explicit 1CTA override.
    if (rows == 1 && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
        const int n_vec4 = (rows * dim) >> 2;
        sym_tp2_allreduce_1cta_f32_kernel<<<1u, 256u, 0, st>>>(
            buf,
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], n_vec4);
        return true;
    }

    // Multi-CTA 128T/256T float4 zero-atomic path for Decode rows >= 2 (16 CTAs @ rows=4) & Prefill.
    const int max_chunk_rows = std::max(1, int(kSymTp2ArElems / size_t(dim)));
    const unsigned bdim = (rows <= 8) ? 128u : 256u;
    for (int r0 = 0; r0 < rows; r0 += max_chunk_rows) {
        const int rc = std::min(max_chunk_rows, rows - r0);
        const int n_vec4 = (rc * dim) >> 2;
        float* ptr = buf + size_t(r0) * size_t(dim);
        const unsigned grid = std::min<unsigned>(128u, unsigned((n_vec4 + int(bdim) - 1) / int(bdim)));
        sym_tp2_ar_push_vec4_kernel<<<grid, bdim, 0, st>>>(
            ptr, rt.ar_inbox[peer][0], rt.ar_inbox[peer][1], rt.ar_seq[rank], n_vec4);
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank]);
        sym_tp2_ar_add_vec4_kernel<false><<<grid, bdim, 0, st>>>(
            ptr, rt.ar_inbox[rank][0], rt.ar_inbox[rank][1], rt.ar_seq[rank], n_vec4);
    }
    return true;
}

bool sym_tp2_moe_combine_allreduce_gr_write(int rank,
                                            float* r_io, const float* fo_partial, const float* sg,
                                            const float* d_buf, const float* wts, const int32_t* ids,
                                            const float* inject, float* tap_out, int64_t tap_stride,
                                            int n_embd, int n_used, int hc, int rows,
                                            void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !r_io || !fo_partial || !sg || !d_buf || !wts || !ids || !inject || !stream ||
        rows < 1 || rows > kSymTp2CombMaxRows || n_embd <= 0 || n_embd > kSymTp2ArMaxDim ||
        (n_embd & 3) != 0 || n_used < 1 || hc < 1) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_partial) |
           reinterpret_cast<uintptr_t>(d_buf)) & 15u) == 0u);

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (aligned16 && (n_embd & 7) == 0) {
        if (rows <= kSymTp2PerRowMaxRows && (n_embd >> 3) <= 256 &&
            rt.ar_done_cnt[rank] != nullptr) {
            sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_embd, n_used, hc, rows);
            return true;
        }
        if (rows <= 3) {
            sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                rt.ar_local[rank][0], rt.ar_local[rank][1],
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], n_embd, n_used, hc, rows);
            return true;
        }
        const int n_vec8 = n_embd >> 3;
        const dim3 g(unsigned((n_vec8 + 127) / 128), unsigned(rows));
        sym_tp2_moe_combine_push_fp16_kernel<<<g, 128u, 0, st>>>(
            fo_partial, sg, d_buf, wts, ids,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_seq[rank], n_embd, n_used, rows);
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank]);
        sym_tp2_ar_gr_write_fp16_kernel<<<g, 128u, 0, st>>>(
            r_io, inject, tap_out, tap_stride,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_seq[rank], n_embd, hc, rows);
        return true;
    }
#endif

    // Multi-CTA 128T float4 Combine+Push -> 1-CTA Signal/Wait -> Multi-CTA 128T float4 Add+GR-Write!
    if (aligned16) {
        const int n_vec4 = n_embd >> 2;
        const dim3 g(unsigned((n_vec4 + 127) / 128), unsigned(rows));
        sym_tp2_moe_combine_push_vec4_kernel<<<g, 128u, 0, st>>>(
            fo_partial, sg, d_buf, wts, ids,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_seq[rank], n_embd, n_used, rows);
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank]);
        sym_tp2_ar_gr_write_vec4_kernel<false><<<g, 128u, 0, st>>>(
            r_io, inject, tap_out, tap_stride,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_seq[rank], n_embd, hc, rows);
        return true;
    }

    if (rows <= 8) {
        sym_tp2_moe_combine_ar_gr_write_1cta_kernel<<<1u, 256u, 0, st>>>(
            r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
            rt.ar_local[rank][0], rt.ar_local[rank][1],
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], n_embd, n_used, hc, rows);
        return true;
    }

    // rows in [9..32] fallback when unaligned: multi-CTA local combine -> BAR2 AllReduce -> multi-CTA GR write.
    float* tmp = rt.ar_local[rank][0];
    const dim3 g(unsigned((n_embd + 255) / 256), unsigned(rows));
    sym_tp2_moe_combine_local_kernel<<<g, 256u, 0, st>>>(
        tmp, fo_partial, sg, d_buf, wts, ids, n_embd, n_used, rows);
    if (!sym_tp2_allreduce_f32_inplace(rank, tmp, rows, n_embd, stream)) return false;
    sym_tp2_gr_write_from_buf_kernel<<<g, 256u, 0, st>>>(
        r_io, tmp, inject, tap_out, tap_stride, n_embd, hc, rows);
    return true;
}

bool sym_tp2_moe_sum_allreduce_f32(int rank,
                                   const float* d_buf, const int32_t* ids, const float* wts,
                                   float* fo_inout, int n_embd, int n_used, int rows,
                                   void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !d_buf || !ids || !wts || !fo_inout || !stream || rows < 1 || n_embd <= 0 || n_used < 1) {
        return false;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 g(unsigned((n_embd + 255) / 256), unsigned(rows));
    sym_tp2_moe_sum_local_skip_neg_kernel<<<g, 256u, 0, st>>>(
        d_buf, ids, wts, fo_inout, n_embd, n_used, rows);
    return sym_tp2_allreduce_f32_inplace(rank, fo_inout, rows, n_embd, stream);
}

bool sym_tp2_filter_parity_ids(int32_t* ids, float* wts, int total_slots, int rank,
                               void* stream) noexcept {
    if (!ids || !stream || total_slots < 1 || (rank != 0 && rank != 1)) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid = unsigned((total_slots + 255) / 256);
    sym_tp2_filter_parity_ids_kernel<<<grid, 256u, 0, st>>>(ids, wts, total_slots, rank);
    return true;
}

bool sym_tp2_lmhead_argmax_segmented(int rank, const SymTp2VocabLayout& vocab,
                                     const ImmaU4DenseMeta& w_local, const float* x_local,
                                     int rows, int eff_vocab, float out_scale,
                                     void* out_likeliest, void* scratch, size_t scratch_bytes,
