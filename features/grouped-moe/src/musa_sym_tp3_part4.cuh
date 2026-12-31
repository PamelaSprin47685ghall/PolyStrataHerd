// ============================================================================
// 7. Public Host API Implementation
// ============================================================================

bool sym_tp3_enabled_by_env() noexcept {
    static const bool on = sym_tp3_parse_rocm_env_value(::herd::env_str("HERD_ROCM_SYM_TP3"));
    return on;
}

bool sym_tp3_pingpong_enabled_by_env() noexcept {
    return true;
}

bool sym_tp3_is_ready() noexcept {
    return tp3_rt().ready.load(std::memory_order_acquire);
}

bool sym_tp3_p2p_enabled_by_env() noexcept {
    static const bool kOn = sym_tp3_parse_rocm_p2p_env_value(::herd::env_str("HERD_ROCM_SYM_TP3_P2P"));
    return kOn;
}

bool sym_tp3_p2p_active() noexcept {
    return tp3_rt().p2p_active;
}

void sym_tp3_cleanup_all() noexcept {
    SymTp3Runtime& rt = tp3_rt();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.ready.store(false, std::memory_order_release);
    rt.pool.stop_and_join();
    sym_tp3_free_all_locked(rt);
}

bool sym_tp3_init_runtime() noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (rt.ready.load(std::memory_order_acquire)) return true;

    std::lock_guard<std::mutex> lk(rt.mu);
    if (rt.ready.load(std::memory_order_relaxed)) return true;

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < kSymTp3World) {
        (void)hipGetLastError();
        std::fprintf(stderr, "[herd-sym-tp3] requires >= 3 ROCm GPUs, found %d\n", count);
        return false;
    }

    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    bool ok = true;

    for (int src = 0; src < kSymTp3World && ok; ++src) {
        for (int b = 0; b < kSymTp3Banks && ok; ++b) {
            for (int s = 0; s < kSymTp3Slots && ok; ++s) {
                void* devs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.tx_buf_h[src][b][s], devs, kSymTp3DecodeSlotU32 * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.tx_buf_d[v][src][b][s] = static_cast<uint32_t*>(devs[v]);
                }
                if (ok) {
                    void* fdevs[kSymTp3World] = {};
                    ok = sym_tp3_alloc_coherent_all3(rt.tx_flag_h[src][b][s], fdevs,
                                                     kSymTp3FlagElemsPerSlot * sizeof(uint32_t));
                    if (ok) {
                        for (int v = 0; v < kSymTp3World; ++v) {
                            rt.tx_flag_d[v][src][b][s] = static_cast<uint32_t*>(fdevs[v]);
                        }
                    }
                }
                if (ok) {
                    void* lp = nullptr;
                    ok = sym_tp3_alloc_dev_zero(src, &lp, kSymTp3DecodeSlotU32 * sizeof(uint32_t));
                    if (ok) rt.local_buf_d[src][b][s] = static_cast<uint32_t*>(lp);
                }
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.push_seq_d[src][b] = static_cast<uint32_t*>(p);
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.push_done_d[src][b] = static_cast<uint32_t*>(p);
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.wait_seq_d[src][b] = static_cast<uint32_t*>(p);
            }
            if (ok) {
                void* p = nullptr;
                ok = sym_tp3_alloc_dev_zero(src, &p, sizeof(uint32_t));
                if (ok) rt.wait_done_d[src][b] = static_cast<uint32_t*>(p);
            }
        }
        for (int s = 0; s < kSymTp3Slots && ok; ++s) {
            void* devs[kSymTp3World] = {};
            ok = sym_tp3_alloc_coherent_all3(rt.sync_buf_h[src][s], devs, kSymTp3DecodeSlotU32 * sizeof(uint32_t));
            if (ok) {
                for (int v = 0; v < kSymTp3World; ++v) rt.sync_buf_d[v][src][s] = static_cast<uint32_t*>(devs[v]);
            }
            if (ok) {
                void* fdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.sync_flag_h[src][s], fdevs,
                                                 kSymTp3FlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.sync_flag_d[v][src][s] = static_cast<uint32_t*>(fdevs[v]);
                }
            }
            if (ok) {
                void* pdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.prefill_buf_h[src][s], pdevs,
                                                 sym_tp3_prefill_slot_u32() * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.prefill_buf_d[v][src][s] = static_cast<uint32_t*>(pdevs[v]);
                }
            }
            if (ok) {
                void* pfdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.prefill_flag_h[src][s], pfdevs,
                                                 kSymTp3PrefillFlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) {
                        rt.prefill_flag_d[v][src][s] = static_cast<uint32_t*>(pfdevs[v]);
                    }
                }
            }
            if (ok) {
                void* padevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.prefill_ack_h[src][s], padevs,
                                                 kSymTp3PrefillFlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) {
                        rt.prefill_ack_d[v][src][s] = static_cast<uint32_t*>(padevs[v]);
                    }
                }
            }
            if (ok) {
                void* ldevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.lm_buf_h[src][s], ldevs,
                                                 size_t(kSymTp3LmMaxRows) * sizeof(SymTp3LmPartial));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) {
                        rt.lm_buf_d[v][src][s] = static_cast<SymTp3LmPartial*>(ldevs[v]);
                    }
                }
            }
            if (ok) {
                void* lfdevs[kSymTp3World] = {};
                ok = sym_tp3_alloc_coherent_all3(rt.lm_flag_h[src][s], lfdevs,
                                                 kSymTp3LmFlagElemsPerSlot * sizeof(uint32_t));
                if (ok) {
                    for (int v = 0; v < kSymTp3World; ++v) rt.lm_flag_d[v][src][s] = static_cast<uint32_t*>(lfdevs[v]);
                }
            }
        }
        auto alloc_pair = [&](uint32_t*& sq, uint32_t*& dn) {
            if (!ok) return;
            void* p0 = nullptr;
            void* p1 = nullptr;
            ok = sym_tp3_alloc_dev_zero(src, &p0, sizeof(uint32_t)) &&
                 sym_tp3_alloc_dev_zero(src, &p1, sizeof(uint32_t));
            if (ok) {
                sq = static_cast<uint32_t*>(p0);
                dn = static_cast<uint32_t*>(p1);
            } else {
                if (p0) { (void)hipSetDevice(src); (void)hipFree(p0); }
                if (p1) { (void)hipSetDevice(src); (void)hipFree(p1); }
            }
        };
        alloc_pair(rt.sync_seq_d[src], rt.sync_done_d[src]);
        alloc_pair(rt.prefill_seq_d[src], rt.prefill_done_d[src]);
        alloc_pair(rt.prefill_tt_epoch_d[src], rt.prefill_tt_done_d[src]);
        if (ok) {
            void* lp = nullptr;
            ok = sym_tp3_alloc_dev_zero(src, &lp, 2u * sym_tp3_prefill_slot_u32() * sizeof(uint32_t));
            if (ok) {
                rt.prefill_local_d[src] = static_cast<uint32_t*>(lp);
            } else if (lp) {
                (void)hipSetDevice(src);
                (void)hipFree(lp);
            }
        }
        alloc_pair(rt.lm_seq_d[src], rt.lm_done_d[src]);
    }

    if (!ok) {
        sym_tp3_free_all_locked(rt);
        if (have_prev) (void)hipSetDevice(prev_dev);
        std::fprintf(stderr, "[herd-sym-tp3] failed allocating Coherent-Host 3-GPU mailboxes\n");
        return false;
    }

    // Optional BAR2 P2P Direct-VRAM Mutual Push initialization (fail-soft fallback to Coherent-Host).
    if (sym_tp3_p2p_enabled_by_env()) {
        bool all_can = true;
        for (int src = 0; src < kSymTp3World && all_can; ++src) {
            for (int dst = 0; dst < kSymTp3World && all_can; ++dst) {
                if (src == dst) continue;
                int can = 0;
                hipError_t ce = hipDeviceCanAccessPeer(&can, src, dst);
                if (ce != hipSuccess || !can) {
                    (void)hipGetLastError();
                    std::fprintf(stderr,
                                 "[herd-sym-tp3] P2P requested but hipDeviceCanAccessPeer(%d->%d)=%d (err=%d); "
                                 "falling back to Coherent-Host\n",
                                 src, dst, can, static_cast<int>(ce));
                    all_can = false;
                }
            }
        }
        bool p2p_ok = all_can;
        if (p2p_ok) {
            for (int src = 0; src < kSymTp3World && p2p_ok; ++src) {
                if (hipSetDevice(src) != hipSuccess) {
                    (void)hipGetLastError();
                    p2p_ok = false;
                    break;
                }
                for (int dst = 0; dst < kSymTp3World && p2p_ok; ++dst) {
                    if (src == dst) continue;
                    hipError_t pe = hipDeviceEnablePeerAccess(dst, 0);
                    bool borrowed_peer_edge = false;
                    if (pe == hipErrorPeerAccessAlreadyEnabled) {
                        (void)hipGetLastError();
                        pe = hipSuccess;
                        borrowed_peer_edge = true;
                    }
                    if (pe != hipSuccess) {
                        (void)hipGetLastError();
                        std::fprintf(stderr,
                                     "[herd-sym-tp3] P2P requested but hipDeviceEnablePeerAccess(%d->%d) failed: %s; "
                                     "falling back to Coherent-Host\n",
                                     src, dst, hipGetErrorString(pe));
                        p2p_ok = false;
                        break;
                    }
                    // Track only self-owned edges so teardown never disables pre-existing borrowed peer edges.
                    if (!borrowed_peer_edge) {
                        rt.peer_enabled[src][dst] = true;
                    }
                }
            }
        }
        if (p2p_ok) {
            const size_t buf_bytes = sym_tp3_prefill_slot_u32() * sizeof(uint32_t);
            const size_t flag_bytes = kSymTp3PrefillFlagElemsPerSlot * sizeof(uint32_t);
            for (int dst = 0; dst < kSymTp3World && p2p_ok; ++dst) {
                for (int src = 0; src < kSymTp3World && p2p_ok; ++src) {
                    if (src == dst) continue;
                    for (int s = 0; s < kSymTp3Slots && p2p_ok; ++s) {
                        void* pb = nullptr;
                        void* pf = nullptr;
                        void* pa = nullptr;
                        auto alloc_uc = [](int dev, void** out, size_t bytes) -> bool {
                            *out = nullptr;
                            if (hipSetDevice(dev) != hipSuccess) return false;
                            if (hipExtMallocWithFlags(out, bytes, hipDeviceMallocUncached) != hipSuccess || !*out) return false;
                            if (hipMemset(*out, 0, bytes) != hipSuccess) { (void)hipFree(*out); *out = nullptr; return false; }
                            return true;
                        };
                        p2p_ok = alloc_uc(dst, &pb, buf_bytes) &&
                                 alloc_uc(dst, &pf, flag_bytes) &&
                                 alloc_uc(dst, &pa, flag_bytes);
                        if (p2p_ok) {
                            rt.p2p_prefill_buf_d[dst][src][s] = static_cast<uint32_t*>(pb);
                            rt.p2p_prefill_flag_d[dst][src][s] = static_cast<uint32_t*>(pf);
                            rt.p2p_prefill_ack_d[dst][src][s] = static_cast<uint32_t*>(pa);
                        } else {
                            if (pb) { (void)hipSetDevice(dst); (void)hipFree(pb); }
                            if (pf) { (void)hipSetDevice(dst); (void)hipFree(pf); }
                            if (pa) { (void)hipSetDevice(dst); (void)hipFree(pa); }
                        }
                    }
                }
            }
        }
        if (p2p_ok) {
            rt.p2p_active = true;
        } else {
            for (int dst = 0; dst < kSymTp3World; ++dst) {
                for (int src = 0; src < kSymTp3World; ++src) {
                    for (int s = 0; s < kSymTp3Slots; ++s) {
                        if (rt.p2p_prefill_buf_d[dst][src][s]) {
                            (void)hipSetDevice(dst);
                            (void)hipFree(rt.p2p_prefill_buf_d[dst][src][s]);
                            rt.p2p_prefill_buf_d[dst][src][s] = nullptr;
                        }
                        if (rt.p2p_prefill_flag_d[dst][src][s]) {
                            (void)hipSetDevice(dst);
                            (void)hipFree(rt.p2p_prefill_flag_d[dst][src][s]);
                            rt.p2p_prefill_flag_d[dst][src][s] = nullptr;
                        }
                        if (rt.p2p_prefill_ack_d[dst][src][s]) {
                            (void)hipSetDevice(dst);
                            (void)hipFree(rt.p2p_prefill_ack_d[dst][src][s]);
                            rt.p2p_prefill_ack_d[dst][src][s] = nullptr;
                        }
                    }
                }
            }
            for (int src = 0; src < kSymTp3World; ++src) {
                for (int dst = 0; dst < kSymTp3World; ++dst) {
                    if (rt.peer_enabled[src][dst]) {
                        (void)hipSetDevice(src);
                        (void)hipDeviceDisablePeerAccess(dst);
                        rt.peer_enabled[src][dst] = false;
                    }
                }
            }
            (void)hipGetLastError();
            rt.p2p_active = false;
        }
    }

    if (!rt.atexit_registered) {
        std::atexit(sym_tp3_cleanup_all);
        rt.atexit_registered = true;
    }
    rt.pool.ensure_started();
    rt.ready.store(true, std::memory_order_release);
    if (have_prev) (void)hipSetDevice(prev_dev);
    std::fprintf(stderr,
                 "[herd-sym-tp3] ROCm 3-GPU %s Direct All-to-All ready "
                 "(fmt=fp16, pingpong=1, pf_tiktok=0, p2p=%d, 0-ULP (v0+v1)+v2)\n",
                 rt.p2p_active ? "BAR2-P2P" : "Coherent-Host",
                 rt.p2p_active ? 1 : 0);
    return true;
}

static float* avs_get_partial(int dev, hipStream_t st);

void sym_tp3_register_engine(const SymTp3EngineInfo& info) noexcept {
    {
        int d = 0;
        if (hipGetDevice(&d) == hipSuccess) (void)avs_get_partial(d, nullptr);
    }

    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].engine == info.engine) {
            reg.entries[i] = info;
            return;
        }
    }
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (!reg.used[i]) {
            reg.entries[i] = info;
            reg.used[i] = true;
            return;
        }
    }
}

void sym_tp3_unregister_engine(const void* engine) noexcept {
    if (!engine) return;
    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].engine == engine) {
            reg.used[i] = false;
            reg.entries[i] = {};
        }
    }
}

const SymTp3EngineInfo* sym_tp3_lookup_engine(const void* engine) noexcept {
    if (!engine) return nullptr;
    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].engine == engine) return &reg.entries[i];
    }
    return nullptr;
}

const SymTp3EngineInfo* sym_tp3_lookup_stream(const void* stream) noexcept {
    if (!stream) return nullptr;
    SymTp3Registry& reg = tp3_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (int i = 0; i < SymTp3Registry::kMax; ++i) {
        if (reg.used[i] && reg.entries[i].stream == stream) return &reg.entries[i];
    }
    return nullptr;
}

void sym_tp3_run_parallel_3(std::function<void()> fn0,
                            std::function<void()> fn1,
                            std::function<void()> fn2) {
    tp3_rt().pool.run_parallel_3(std::move(fn0), std::move(fn1), std::move(fn2));
}

static int sym_tp3_vprof_begin(int rank, int rows, int k, hipStream_t st) noexcept;
static void sym_tp3_vprof_end(int idx, hipStream_t st) noexcept;

template <bool FUSE_MOE, typename... Args>
static inline void launch_sym_tp3_bulk_fp16(unsigned pf_ctas, hipStream_t st, Args... args) {
    sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, false, 0, false><<<pf_ctas, 256u, 0, st>>>(args...);
}

static bool sym_tp3_allreduce_inplace_impl(int rank, float* buf, int rows, int dim, void* stream, int vprof_kind = 1) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!buf || !stream || rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (rows <= kSymTp3MaxRows) {
        const int _vp_idx = sym_tp3_vprof_begin(rank, rows, vprof_kind, st);
        sym_tp3_allreduce_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
            rank, buf,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], rows);
        sym_tp3_vprof_end(_vp_idx, st);
        return hipGetLastError() == hipSuccess;
    }

    constexpr unsigned pf_ctas = kSymTp3PrefillCtas;
    if (rt.p2p_active && rows >= 256) {
        const int m0 = rows / 2;
        const int m1 = rows - m0;
        float* buf1 = buf + size_t(m0) * size_t(dim);
        if (!sym_tp3_push_bulk_fp16(rank, buf, m0, dim, 0u, stream)) return false;
        if (!sym_tp3_push_bulk_fp16(rank, buf1, m1, dim, 1u, stream)) return false;
        if (!sym_tp3_wait_reduce_bulk_fp16(rank, buf, m0, dim, 0u, 0u, stream)) return false;
        if (!sym_tp3_wait_reduce_bulk_fp16(rank, buf1, m1, dim, 1u, 2u, stream)) return false;
        return true;
    }
    const int n_vec8 = rows * (dim >> 3);
    launch_sym_tp3_bulk_fp16<false>(pf_ctas, st,
        rank, buf, rt.prefill_local_d[rank],
        rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
        rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
        rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
        rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
        rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
        rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
        rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
        nullptr, nullptr, nullptr, 0);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_push_bulk_fp16(int rank, const float* buf, int rows, int dim, uint32_t seq_off, void* stream,
                            const float* d_buf, const int32_t* ids,
                            const float* wts, int n_used) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!buf || !stream || rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    constexpr unsigned pf_ctas = kSymTp3PrefillCtas;
    const int n_vec8 = rows * (dim >> 3);
    const size_t local_slot_u4 = sym_tp3_prefill_slot_u32() / 4u;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (rt.p2p_active) {
        if (d_buf && ids && wts && n_used > 0) {
            sym_tp3_push_bulk_fp16_p2p_kernel<true><<<pf_ctas, 256u, 0, st>>>(
                rank, buf, rt.prefill_local_d[rank], local_slot_u4,
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.prefill_tt_epoch_d[rank],
                rt.prefill_seq_d[rank], seq_off, n_vec8,
                d_buf, ids, wts, n_used);
        } else {
            sym_tp3_push_bulk_fp16_p2p_kernel<false><<<pf_ctas, 256u, 0, st>>>(
                rank, buf, rt.prefill_local_d[rank], local_slot_u4,
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.prefill_tt_epoch_d[rank],
                rt.prefill_seq_d[rank], seq_off, n_vec8,
                nullptr, nullptr, nullptr, 0);
        }
        return hipGetLastError() == hipSuccess;
    }
    if (d_buf && ids && wts && n_used > 0) {
        sym_tp3_push_bulk_fp16_kernel<true><<<pf_ctas, 256u, 0, st>>>(
            rank, buf, rt.prefill_local_d[rank], local_slot_u4,
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_ack_d[rank][pa][0], rt.prefill_ack_d[rank][pa][1],
            rt.prefill_ack_d[rank][pb][0], rt.prefill_ack_d[rank][pb][1],
            rt.prefill_tt_epoch_d[rank],
            rt.prefill_seq_d[rank], seq_off, n_vec8,
            d_buf, ids, wts, n_used);
    } else {
        sym_tp3_push_bulk_fp16_kernel<false><<<pf_ctas, 256u, 0, st>>>(
            rank, buf, rt.prefill_local_d[rank], local_slot_u4,
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_ack_d[rank][pa][0], rt.prefill_ack_d[rank][pa][1],
            rt.prefill_ack_d[rank][pb][0], rt.prefill_ack_d[rank][pb][1],
            rt.prefill_tt_epoch_d[rank],
            rt.prefill_seq_d[rank], seq_off, n_vec8,
            nullptr, nullptr, nullptr, 0);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_bulk_fp16(int rank, float* buf, int rows, int dim,
                                   uint32_t seq_off, uint32_t advance_n, void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!buf || !stream || rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    constexpr unsigned pf_ctas = kSymTp3PrefillCtas;
    const int n_vec8 = rows * (dim >> 3);
    const size_t local_slot_u4 = sym_tp3_prefill_slot_u32() / 4u;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (rt.p2p_active) {
        sym_tp3_wait_reduce_bulk_fp16_p2p_kernel<false><<<pf_ctas, 256u, 0, st>>>(
            rank, buf, rt.prefill_local_d[rank], local_slot_u4,
            rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
            rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
            rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
            rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
            rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
            rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
            rt.prefill_tt_epoch_d[rank], rt.prefill_tt_done_d[rank],
            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], seq_off, advance_n, n_vec8);
        return hipGetLastError() == hipSuccess;
    }
    sym_tp3_wait_reduce_bulk_fp16_kernel<false><<<pf_ctas, 256u, 0, st>>>(
        rank, buf, rt.prefill_local_d[rank], local_slot_u4,
        rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
        rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
        rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
        rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
        rt.prefill_ack_d[rank][rank][0], rt.prefill_ack_d[rank][rank][1],
        rt.prefill_tt_epoch_d[rank], rt.prefill_tt_done_d[rank],
        rt.prefill_seq_d[rank], rt.prefill_done_d[rank], seq_off, advance_n, n_vec8);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_allreduce_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    return sym_tp3_allreduce_inplace_impl(rank, buf, rows, dim, stream, 1);
}

bool sym_tp3_gr_norm_quant_xn_enabled() noexcept { return true; }

bool sym_tp3_pf_ar_gr_norm_enabled() noexcept { return true; }

bool sym_tp3_allreduce_bulk_fp16_gr_norm(int rank,
                                         float* r_io,
                                         const float* block_out,
                                         const float* prev_inject,
                                         const float* w_norm,
                                         float* gr_xn,
                                         int rows, int dim, int hc,
                                         float eps, void* stream,
                                         uint32_t* x_u32_out,
                                         float* x_scales,
                                         uint32_t* x_sums) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!r_io || !block_out || !prev_inject || !w_norm || !gr_xn || !stream) return false;
    if (rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim || hc != 4) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(block_out) |
          reinterpret_cast<uintptr_t>(w_norm) | reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    const bool want_qxn = (x_u32_out != nullptr && x_scales != nullptr && x_sums != nullptr);
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    constexpr unsigned pf_ctas = kSymTp3PrefillCtas;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (rt.p2p_active) {
        auto call_p2p = [&](auto qx_tag) {
            constexpr bool QX = decltype(qx_tag)::value;
            sym_tp3_allreduce_bulk_fp16_gr_norm_p2p_kernel<false, true, QX><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        };
        if (want_qxn) call_p2p(std::true_type{});
        else          call_p2p(std::false_type{});
        return hipGetLastError() == hipSuccess;
    }
    auto call_k = [&](auto qx_tag) {
        constexpr bool QX = decltype(qx_tag)::value;
        sym_tp3_allreduce_bulk_fp16_gr_norm_kernel<false, true, QX, false, false><<<pf_ctas, 256u, 0, st>>>(
            rank, r_io, block_out, prev_inject, w_norm, gr_xn,
            rt.prefill_local_d[rank],
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
            x_u32_out, x_scales, x_sums);
    };
    if (want_qxn) call_k(std::true_type{});
    else          call_k(std::false_type{});
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_pf_moe_ar_gr_norm_enabled() noexcept { return true; }

static bool sym_tp3_kl_causal_probe_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_TP3_KL_CAUSAL_PROBE", false);
    return kOn;
}

static bool sym_tp3_kl_causal_capture(hipStream_t st) noexcept {
    if (!st) return false;
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    const hipError_t err = hipStreamIsCapturing(st, &status);
    return err == hipSuccess && status != hipStreamCaptureStatusNone;
}

static uint64_t sym_tp3_kl_hash_float_row(const float* v, int dim, double& sum, double& l2, double& mx) noexcept {
    uint64_t h = 14695981039346656037ULL;
    sum = 0.0;
    l2 = 0.0;
    mx = 0.0;
    for (int i = 0; i < dim; ++i) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v + i);
        for (size_t b = 0; b < sizeof(float); ++b) {
            h ^= uint64_t(p[b]);
            h *= 1099511628211ULL;
        }
        const double d = double(v[i]);
        sum += d;
        l2 += d * d;
        if (std::fabs(d) > mx) mx = std::fabs(d);
    }
    return h;
}

static std::atomic<unsigned long long>& sym_tp3_kl_ar_seq(int rank) noexcept {
    static std::atomic<unsigned long long> seq[3] = {{0}, {0}, {0}};
    return seq[(rank >= 0 && rank < 3) ? rank : 0];
}

static void sym_tp3_kl_ar_local_probe(int rank, int layer, const char* path,
                                        const float* fo_inout, const float* d_buf,
                                        const int32_t* ids, const float* wts,
                                        int n_used, int rows, int dim,
                                        hipStream_t st) noexcept {
    if (!sym_tp3_kl_causal_probe_enabled() || !fo_inout || !d_buf || !ids || !wts || !st ||
        rank < 0 || rank >= 3 || rows < 1 || dim < 1 || dim > 4096 || n_used < 1 || n_used > 64) return;
    if (sym_tp3_kl_causal_capture(st)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[kl-causal] skipped during graph capture\n");
            std::fflush(stderr);
        }
        return;
    }
    const int row_candidates[3] = {0, rows / 2, rows - 1};
    int chosen[3] = {-1, -1, -1};
    int nchosen = 0;
    for (int r : row_candidates) {
        bool seen = false;
        for (int i = 0; i < nchosen; ++i) if (chosen[i] == r) seen = true;
        if (!seen) chosen[nchosen++] = r;
    }
    thread_local static float h_fo[4096];
    thread_local static float h_d[64 * 4096];
    thread_local static int32_t h_ids[64];
    thread_local static float h_wts[64];
    static std::mutex mu;
    for (int ci = 0; ci < nchosen; ++ci) {
        const int row = chosen[ci];
        if (hipMemcpyAsync(h_fo, fo_inout + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipMemcpyAsync(h_ids, ids + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipMemcpyAsync(h_wts, wts + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipMemcpyAsync(h_d, d_buf + size_t(row) * size_t(n_used) * size_t(dim), size_t(n_used) * size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        if (hipStreamSynchronize(st) != hipSuccess) continue;
        double fo_sum, fo_l2sq, fo_mx;
        const uint64_t fo_hash = sym_tp3_kl_hash_float_row(h_fo, dim, fo_sum, fo_l2sq, fo_mx);
        double all_sum = 0.0, all_l2sq = 0.0, all_mx = 0.0;
        uint64_t routed_hash = 14695981039346656037ULL;
        uint64_t local_hash = 14695981039346656037ULL;
        uint64_t packed_hash = 14695981039346656037ULL;
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[k] < 0) continue;
            const unsigned char* rp = reinterpret_cast<const unsigned char*>(h_d + size_t(k) * size_t(dim));
            for (size_t b = 0; b < size_t(dim) * sizeof(float); ++b) {
                routed_hash ^= uint64_t(rp[b]);
                routed_hash *= 1099511628211ULL;
            }
        }
        for (int j = 0; j < dim; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                if (h_ids[k] >= 0) acc = fmaf(h_wts[k], h_d[size_t(k) * size_t(dim) + size_t(j)], acc);
            }
            const float local = h_fo[j] + acc;
            const unsigned char* lb = reinterpret_cast<const unsigned char*>(&local);
            for (size_t b = 0; b < sizeof(float); ++b) {
                local_hash ^= uint64_t(lb[b]);
                local_hash *= 1099511628211ULL;
            }
            const float packed = __half2float(__float2half_rn(local));
            const unsigned char* pb = reinterpret_cast<const unsigned char*>(&packed);
            for (size_t b = 0; b < sizeof(float); ++b) {
                packed_hash ^= uint64_t(pb[b]);
                packed_hash *= 1099511628211ULL;
            }
            all_sum += double(local);
            all_l2sq += double(local) * double(local);
            if (std::fabs(double(local)) > all_mx) all_mx = std::fabs(double(local));
        }
        char slotbuf[2048]{};
        size_t used = 0;
        for (int k = 0; k < n_used; ++k) {
            double ss, ll, mm;
            uint64_t hh = 14695981039346656037ULL;
            if (h_ids[k] >= 0) hh = sym_tp3_kl_hash_float_row(h_d + size_t(k) * size_t(dim), dim, ss, ll, mm);
            if (used < sizeof(slotbuf)) {
                const int w = std::snprintf(slotbuf + used, sizeof(slotbuf) - used,
                                             "%s%d:0x%016llx", k ? "," : "", int(h_ids[k]),
                                             (unsigned long long)hh);
                if (w > 0) used += size_t(w);
            }
        }
        const unsigned long long seq = sym_tp3_kl_ar_seq(rank).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=ar_local_pre path=%s rows=%d row=%d fo_hash=0x%016llx fo_sum=%.9g routed_hash=0x%016llx local_pre_hash=0x%016llx local_pre_sum=%.9g local_pre_l2=%.9g packed16_hash=0x%016llx slots=[%s]\n",
            rank, layer, seq, path, rows, row, (unsigned long long)fo_hash, fo_sum,
            (unsigned long long)routed_hash, (unsigned long long)local_hash, all_sum, std::sqrt(all_l2sq),
            (unsigned long long)packed_hash, slotbuf);
        std::fflush(stderr);
    }
}

static void sym_tp3_kl_ar_post_probe(int rank, int layer, const char* path,
                                       const float* post, const float* gr_xn,
                                       int rows, int dim, hipStream_t st) noexcept {
    if (!sym_tp3_kl_causal_probe_enabled() || !post || !st || rank < 0 || rank >= 3 || rows < 1 || dim < 1 || dim > 4096) return;
    if (sym_tp3_kl_causal_capture(st)) return;
    const int row_candidates[3] = {0, rows / 2, rows - 1};
    int chosen[3] = {-1, -1, -1};
    int nchosen = 0;
    for (int r : row_candidates) {
        bool seen = false;
        for (int i = 0; i < nchosen; ++i) if (chosen[i] == r) seen = true;
        if (!seen) chosen[nchosen++] = r;
    }
    thread_local static float h[4096];
    thread_local static float hg[4096];
    static std::mutex mu;
    for (int ci = 0; ci < nchosen; ++ci) {
        const int row = chosen[ci];
        if (hipMemcpyAsync(h, post + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) continue;
        const bool has_gr = gr_xn && hipMemcpyAsync(hg, gr_xn + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) == hipSuccess;
        if (hipStreamSynchronize(st) != hipSuccess) continue;
        double ps, pl, pm, gs = 0.0, gl = 0.0, gm = 0.0;
        const uint64_t ph = sym_tp3_kl_hash_float_row(h, dim, ps, pl, pm);
        const uint64_t gh = has_gr ? sym_tp3_kl_hash_float_row(hg, dim, gs, gl, gm) : 0ULL;
        const unsigned long long seq = sym_tp3_kl_ar_seq(rank).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=ar_post path=%s rows=%d row=%d post_hash=0x%016llx post_sum=%.9g post_l2=%.9g post_max=%.9g gr_xn_hash=0x%016llx\n",
            rank, layer, seq, path, rows, row, (unsigned long long)ph, ps, std::sqrt(pl), pm,
            (unsigned long long)gh);
        std::fflush(stderr);
    }
}

static bool sym_tp3_log_layer_hash_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_TP3_LOG_LAYER_HASH", false);
    return kOn;
}
static void sym_tp3_log_layer_vec(int rank, const float* buf, int rows, int dim, hipStream_t st) noexcept {
    if (rank != 0 || !buf || rows < 1 || dim < 1 || dim > 4096) return;
    static std::atomic<int> cnt{0};
    const int idx = cnt.fetch_add(1, std::memory_order_relaxed);
    if (idx >= 120) return;
    float h[4096];
    if (hipMemcpyAsync(h, buf + size_t(rows - 1) * size_t(dim), size_t(dim) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    (void)hipStreamSynchronize(st);
    double sum = 0.0, l2 = 0.0, mx = 0.0;
    for (int i = 0; i < dim; ++i) { double v = h[i]; sum += v; l2 += v * v; if (std::fabs(v) > mx) mx = std::fabs(v); }
    std::fprintf(stderr, "[kl-probe] idx=%d layer=%d rows=%d sum=%.6f l2=%.6f max=%.6f\n", idx, idx % 40, rows, sum, std::sqrt(l2), mx);
}

static bool sym_tp3_debug_ar_fp32_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_TP3_DEBUG_AR_FP32", false);
    return kOn;
}

static void sym_tp3_debug_ar_fp32_probe(int rank,
                                        const float* fo_inout,
                                        const float* d_buf,
                                        const int32_t* ids,
                                        const float* wts,
                                        int n_used,
                                        int rows,
                                        int dim,
                                        hipStream_t st) noexcept {
    if (rank < 0 || rank >= 3 || !fo_inout || !d_buf || !ids || !wts || rows < 1 || dim != 2048 || n_used < 1 || n_used > 64) return;
    static std::atomic<int> cnt[3] = {{0}, {0}, {0}};
    const int idx = cnt[rank].fetch_add(1, std::memory_order_relaxed);
    if (idx >= 40) return;
    const int row = rows - 1;
    float h_fo[2048];
    int32_t h_ids[64];
    float h_wts[64];
    float h_d[64 * 2048];
    if (hipMemcpyAsync(h_fo, fo_inout + size_t(row) * 2048u, 2048u * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    if (hipMemcpyAsync(h_ids, ids + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    if (hipMemcpyAsync(h_wts, wts + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    if (hipMemcpyAsync(h_d, d_buf + size_t(row) * size_t(n_used) * 2048u, size_t(n_used) * 2048u * sizeof(float), hipMemcpyDeviceToHost, st) != hipSuccess) return;
    (void)hipStreamSynchronize(st);
    double l2_fp32 = 0.0, l2_diff = 0.0, max_abs = 0.0;
    double sum_fp32 = 0.0, sum_fp16 = 0.0;
    double fo_sum32 = 0.0, fo_l2 = 0.0, rt_sum32 = 0.0, rt_l2 = 0.0;
    for (int j = 0; j < 2048; ++j) {
        float r_acc = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[k] >= 0) {
                r_acc += h_wts[k] * h_d[size_t(k) * 2048u + size_t(j)];
            }
        }
        float a = h_fo[j] + r_acc;
        fo_sum32 += double(h_fo[j]); fo_l2 += double(h_fo[j]) * double(h_fo[j]);
        rt_sum32 += double(r_acc); rt_l2 += double(r_acc) * double(r_acc);
        float ah = __half2float(__float2half(a));
        double df = double(a) - double(ah);
        l2_fp32 += double(a) * double(a);
        l2_diff += df * df;
        sum_fp32 += double(a);
        sum_fp16 += double(ah);
        if (std::fabs(df) > max_abs) max_abs = std::fabs(df);
    }
    l2_fp32 = std::sqrt(l2_fp32);
    l2_diff = std::sqrt(l2_diff);
    double rel_l2 = l2_fp32 > 0.0 ? l2_diff / l2_fp32 : 0.0;
    char idbuf[512];
    int pos = 0;
    for (int k = 0; k < n_used && pos < 480; ++k) {
        pos += std::snprintf(idbuf + pos, sizeof(idbuf) - size_t(pos), "%s%d", k ? "," : "", h_ids[k]);
    }
    std::fprintf(stderr, "[ar-fp32-dbg] rank=%d idx=%d layer=%d rows=%d n_used=%d sum32=%.6f sum16=%.6f l2_32=%.6f l2_diff=%.6e max_abs=%.6e rel_l2=%.6e ids=[%s]\n",
                 rank, idx, idx % 40, rows, n_used, sum_fp32, sum_fp16, l2_fp32, l2_diff, max_abs, rel_l2, idbuf);
    if (idx == 0) {
        char wtbuf[256]; int wp = 0;
        for (int k = 0; k < n_used && k < 8 && wp < 220; ++k) {
            wp += std::snprintf(wtbuf + wp, sizeof(wtbuf) - size_t(wp), "%s%.6f", k ? "," : "", h_wts[k]);
        }
        std::fprintf(stderr, "[ar-fp32-l0] rank=%d rows=%d fo_sum32=%.6f fo_l2=%.6f rt_sum32=%.6f rt_l2=%.6f wts=[%s]\n",
                     rank, rows, fo_sum32, std::sqrt(fo_l2), rt_sum32, std::sqrt(rt_l2), wtbuf);
    }
    std::fflush(stderr);
}

static bool sym_tp3_verify_prof_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_TP3_VERIFY_PROF", false);
    return kOn;
}

struct SymTp3VerifyProf {
    static constexpr int kLayers = 40;
    static constexpr int kSlots = 2 * kLayers;
    bool inited = false;
    int beat = 0;
    int cur_slot = 0;
    int cur_rows = 0;
    int kind[kSlots];
    hipEvent_t ev_s[kSlots];
    hipEvent_t ev_e[kSlots];
    void ensure_init() noexcept {
        if (inited) return;
        for (int i = 0; i < kSlots; ++i) {
            (void)hipEventCreate(&ev_s[i]);
            (void)hipEventCreate(&ev_e[i]);
            kind[i] = 0;
        }
        inited = true;
    }
    int pend_n = 0;
    int pend_rows = 0;
    int pend_kind[kSlots];
    hipEvent_t pev_s[kSlots];
    hipEvent_t pev_e[kSlots];
    bool p_inited = false;
    void ensure_pinit() noexcept {
        if (p_inited) return;
        for (int i = 0; i < kSlots; ++i) {
            (void)hipEventCreate(&pev_s[i]);
            (void)hipEventCreate(&pev_e[i]);
            pend_kind[i] = 0;
        }
        p_inited = true;
    }
    void try_drain_pending() noexcept {
        if (pend_n <= 0) return;
        hipError_t qe = hipEventQuery(pev_e[pend_n - 1]); (void)hipGetLastError(); if (qe != hipSuccess) return;
        double attn_ms = 0.0, moe_ms = 0.0, gap_attn_ms = 0.0, gap_moe_ms = 0.0;
        int n_attn = 0, n_moe = 0;
        for (int i = 0; i < pend_n; ++i) {
            float dt = 0.0f;
            if (hipEventElapsedTime(&dt, pev_s[i], pev_e[i]) == hipSuccess) {
                if (pend_kind[i] == 1) { attn_ms += dt; ++n_attn; }
                else if (pend_kind[i] == 2) { moe_ms += dt; ++n_moe; }
            }
            if (i > 0) {
                float g = 0.0f;
                if (hipEventElapsedTime(&g, pev_e[i - 1], pev_s[i]) == hipSuccess && g > 0.0f) {
                    if (pend_kind[i] == 1) gap_attn_ms += g;
                    else if (pend_kind[i] == 2) gap_moe_ms += g;
                }
            }
        }
        float total_ms = 0.0f;
        (void)hipEventElapsedTime(&total_ms, pev_s[0], pev_e[pend_n - 1]);
        std::fprintf(stderr, "[verify-prof] beat=%d rows=%d n_attn=%d n_moe=%d attn_ar_ms=%.3f moe_ar_ms=%.3f gap_attn_ms=%.3f gap_moe_ms=%.3f total_ms=%.3f\n",
                     beat, pend_rows, n_attn, n_moe, attn_ms, moe_ms, gap_attn_ms, gap_moe_ms, total_ms);
        std::fflush(stderr);
        ++beat;
        pend_n = 0; (void)hipGetLastError();
    }
    void commit_cur_if_ready() noexcept {
        if (cur_slot < 10) { cur_slot = 0; return; }
        if (pend_n > 0) { try_drain_pending(); }
        if (pend_n > 0) { cur_slot = 0; return; }
        for (int i = 0; i < cur_slot; ++i) {
            std::swap(ev_s[i], pev_s[i]);
            std::swap(ev_e[i], pev_e[i]);
            pend_kind[i] = kind[i];
        }
        pend_n = cur_slot;
        pend_rows = cur_rows;
        cur_slot = 0;
        try_drain_pending();
    }
    void flush_if_full() noexcept {
        if (cur_slot < kSlots) return;
        commit_cur_if_ready();
    }
    int begin(int rank, int rows, int k, hipStream_t st) noexcept {
        if (!sym_tp3_verify_prof_enabled() || rank != 0 || rows < 1 || rows > kSymTp3MaxRows) return -1;
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(st, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) { (void)hipGetLastError(); return -1; }
        ensure_init();
        ensure_pinit();
        try_drain_pending();
        if (cur_slot > 0 && cur_rows != rows) {
            commit_cur_if_ready();
        }
        cur_rows = rows;
        int idx = cur_slot;
        kind[idx] = k;
        (void)hipEventRecord(ev_s[idx], st);
        return idx;
    }
    void end(int idx, hipStream_t st) noexcept {
        if (idx < 0) return;
        (void)hipEventRecord(ev_e[idx], st);
        cur_slot = idx + 1;
        if (cur_slot >= kSlots) flush_if_full();
    }
};
static SymTp3VerifyProf& sym_tp3_vprof() noexcept {
    static SymTp3VerifyProf g;
    return g;
}
static int sym_tp3_vprof_begin(int rank, int rows, int k, hipStream_t st) noexcept {
    return sym_tp3_vprof().begin(rank, rows, k, st);
}
static void sym_tp3_vprof_end(int idx, hipStream_t st) noexcept {
    sym_tp3_vprof().end(idx, st);
}


bool sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm(int rank,
                                                 float* r_io,
                                                 const float* fo_inout,
                                                 const float* d_buf,
                                                 const int32_t* ids,
                                                 const float* wts,
                                                 int n_used,
                                                 const float* prev_inject,
                                                 const float* w_norm,
                                                 float* gr_xn,
                                                 int rows, int dim, int hc,
                                                 float eps, void* stream,
                                                 uint32_t* x_u32_out,
                                                 float* x_scales,
                                                 uint32_t* x_sums, int layer) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!r_io || !fo_inout || !d_buf || !ids || !wts || !prev_inject || !w_norm || !gr_xn || !stream) return false;
    if (rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim || hc != 4 || n_used < 1) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_inout) |
          reinterpret_cast<uintptr_t>(d_buf) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    const bool want_qxn = (x_u32_out != nullptr && x_scales != nullptr && x_sums != nullptr);
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    constexpr unsigned pf_ctas = kSymTp3PrefillCtas;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (sym_tp3_kl_causal_probe_enabled()) {
        sym_tp3_kl_ar_local_probe(rank, layer, rt.p2p_active ? "bulk_gr_norm_p2p" : "bulk_gr_norm", fo_inout, d_buf, ids, wts, n_used, rows, dim, st);
    }
    if (!rt.p2p_active && sym_tp3_debug_ar_fp32_enabled()) {
        sym_tp3_debug_ar_fp32_probe(rank, fo_inout, d_buf, ids, wts, n_used, rows, dim, st);
    }
    if (rt.p2p_active) {
        auto call_p2p = [&](auto qx_tag) {
            constexpr bool QX = decltype(qx_tag)::value;
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_p2p_kernel<false, QX, false><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        };
        if (want_qxn) call_p2p(std::true_type{});
        else          call_p2p(std::false_type{});
        const hipError_t _kl_p2p_err = hipGetLastError();
        if (_kl_p2p_err == hipSuccess) sym_tp3_kl_ar_post_probe(rank, layer, "bulk_gr_norm_p2p", r_io, gr_xn, rows, dim, st);
        return _kl_p2p_err == hipSuccess;
    }
    auto call_k = [&](auto qx_tag) {
        constexpr bool QX = decltype(qx_tag)::value;
        sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel<false, QX, false, false, false><<<pf_ctas, 256u, 0, st>>>(
            rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
            rt.prefill_local_d[rank],
            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
            x_u32_out, x_scales, x_sums);
    };
    if (want_qxn) call_k(std::true_type{});
    else          call_k(std::false_type{});
    const hipError_t _kl_err = hipGetLastError();
    if (_kl_err == hipSuccess && sym_tp3_log_layer_hash_enabled()) sym_tp3_log_layer_vec(rank, gr_xn, rows, dim, st);
    if (_kl_err == hipSuccess) sym_tp3_kl_ar_post_probe(rank, layer, "bulk_gr_norm", r_io, gr_xn, rows, dim, st);
    return _kl_err == hipSuccess;
}

bool sym_tp3_allreduce_gr_prep(int rank,
                               float* r_io,
                               const float* block_out,
                               const float* prev_inj,
                               const float* w_norm,
                               float* gr_xn,
                               uint32_t* seg_u32,
                               float* seg_sc,
                               float* seg_gsum,
                               int32_t* seg_xsum,
                               int group_size,
                               int rows,
                               float eps,
                               void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!r_io || !block_out || !prev_inj || !w_norm || !gr_xn || !seg_u32 || !seg_sc || !seg_gsum || !seg_xsum ||
        !stream || rows < 1 || rows > kSymTp3MaxRows || (group_size != 64 && group_size != 128)) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int _vp_idx = sym_tp3_vprof().begin(rank, rows, 1, st);
    if (group_size == 64) {
        sym_tp3_allreduce_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
            rank, r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], rows, eps);
    } else {
        sym_tp3_allreduce_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
            rank, r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], rows, eps);
    }
    sym_tp3_vprof().end(_vp_idx, st);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_moe_combine_allreduce_gr_write(int rank,
                                            bool run_shared,
                                            float* r_io,
                                            const float* fo_partial,
                                            const float* sg,
                                            const float* d_buf,
                                            const float* wts,
                                            const int32_t* ids,
                                            const float* inject,
                                            float* tap_out,
                                            int64_t tap_stride,
                                            int n_embd,
                                            int n_used,
                                            int hc,
                                            int rows,
                                            void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!r_io || !d_buf || !wts || !ids || !inject || !stream ||
        n_embd != kSymTp3MaxDim || n_used < 1 || hc < 1 || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    if (run_shared && (!fo_partial || !sg)) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int _vp_idx = sym_tp3_vprof().begin(rank, rows, 2, st);
    sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
        rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
        rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
        rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
        rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
        rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
        rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
        rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, hc, rows);
    sym_tp3_vprof().end(_vp_idx, st);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_moe_combine_allreduce_gr_prep(int rank,
                                           bool run_shared,
                                           float* r_io,
                                           const float* fo_partial,
                                           const float* sg,
                                           const float* d_buf,
                                           const float* wts,
                                           const int32_t* ids,
                                           const float* inject,
                                           const float* w_norm,
                                           float* gr_xn,
                                           uint32_t* seg_u32,
                                           float* seg_sc,
                                           float* seg_gsum,
                                           int32_t* seg_xsum,
                                           int group_size,
                                           int n_used,
                                           int rows,
                                           float eps,
                                           void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!r_io || !d_buf || !wts || !ids || !inject || !w_norm || !gr_xn || !seg_u32 || !seg_sc ||
        !seg_gsum || !seg_xsum || !stream || n_used < 1 || rows < 1 || rows > kSymTp3MaxRows ||
        (group_size != 64 && group_size != 128)) {
        return false;
    }
    if (run_shared && (!fo_partial || !sg)) return false;
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int _vp_idx = sym_tp3_vprof().begin(rank, rows, 2, st);
    if (group_size == 64) {
        sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
            rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject,
            w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, rows, eps);
    } else {
        sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
            rank, run_shared ? 1 : 0, r_io, fo_partial, sg, d_buf, wts, ids, inject,
            w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.sync_buf_d[rank][rank][0], rt.sync_buf_d[rank][rank][1],
            rt.sync_buf_d[rank][pa][0], rt.sync_buf_d[rank][pa][1],
            rt.sync_buf_d[rank][pb][0], rt.sync_buf_d[rank][pb][1],
            rt.sync_flag_d[rank][rank][0], rt.sync_flag_d[rank][rank][1],
            rt.sync_flag_d[rank][pa][0], rt.sync_flag_d[rank][pa][1],
            rt.sync_flag_d[rank][pb][0], rt.sync_flag_d[rank][pb][1],
            rt.sync_seq_d[rank], rt.sync_done_d[rank], n_used, rows, eps);
    }
    sym_tp3_vprof().end(_vp_idx, st);
    return hipGetLastError() == hipSuccess;
}

