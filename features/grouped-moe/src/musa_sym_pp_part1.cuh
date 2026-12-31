// ============================================================================
// 4. Public Host API Implementations
// ============================================================================

void sym_pp_cleanup_all() noexcept {
    sym_cleanup_all();
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_pp_parse_rocm_env_value(const char* v) noexcept {
    return ::herd::parse_strict_01_env("herd-sym-pp", "HERD_ROCM_SYM_PP", v, false);
}

bool sym_pp_enabled_by_env() noexcept {
    static const bool on = sym_pp_parse_rocm_env_value(::herd::env_str("HERD_ROCM_SYM_PP"));
    return on;
}

bool sym_ep2_enabled_by_env() noexcept { return false; }
bool sym_split_lmhead_enabled_by_env() noexcept { return false; }
bool sym_pp_gpu0_draft_enabled_by_env() noexcept { return false; }
#else
bool sym_pp_enabled_by_env() noexcept { return true; }
bool sym_ep2_enabled_by_env() noexcept { return false; }
bool sym_split_lmhead_enabled_by_env() noexcept { return true; }
bool sym_pp_gpu0_draft_enabled_by_env() noexcept { return false; }
#endif

int sym_tiktok_burst() noexcept {
    return ::herd::env_int("HERD_MUSA_SYM_TIKTOK_BURST", 64, 0, 1000000);
}

bool sym_pp_is_ready() noexcept {
    return sym_rt().ready.load(std::memory_order_acquire);
}

bool sym_ep2_is_ready() noexcept {
    return sym_rt().ep2_ready.load(std::memory_order_acquire);
}

bool sym_pp_init_runtime(bool with_ep2) noexcept {
    auto& rt = sym_rt();
    if (rt.ready.load(std::memory_order_acquire)) {
#if defined(__MUSA_BUILD__)
        if (with_ep2 && !rt.ep2_ready.load(std::memory_order_acquire)) {
            return allocate_ep2_resources(rt);
        }
#else
        (void)with_ep2;
#endif
        return true;
    }
    if (rt.init_attempted.exchange(true, std::memory_order_acq_rel)) {
#if defined(__MUSA_BUILD__)
        if (with_ep2 && rt.ready.load(std::memory_order_acquire)) return allocate_ep2_resources(rt);
#else
        (void)with_ep2;
#endif
        return rt.ready.load(std::memory_order_acquire);
    }
    if (!sym_pp_enabled_by_env()) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        (void)cudaGetLastError();
        return false;
    }

#if defined(__MUSA_BUILD__)
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) {
        std::fprintf(stderr, "[herd-sym-pp] BAR2 P2P unavailable (0->1=%d, 1->0=%d)\n", can01, can10);
        cudaSetDevice(prev_dev);
        return false;
    }

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        cudaFree(nullptr);
        cudaError_t err = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            err = cudaSuccess;
        }
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[herd-sym-pp] EnablePeerAccess dev=%d failed: %s\n", d, cudaGetErrorString(err));
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
    }
#else
    (void)with_ep2;
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        cudaFree(nullptr);
    }
#endif

    rt.pp_inbox_bytes = size_t(kSymPpMaxRows) * 4u * 2048u * sizeof(float); // 1 MiB/slot
    rt.pp_tap_inbox_bytes = size_t(8) * 8u * 2048u * sizeof(float); // 512 KiB/slot (up to 8 rows x 8 GPU0 taps)
    rt.pp_hn_inbox_bytes = size_t(8) * 4u * 2048u * sizeof(float); // 256 KiB/slot (up to 8 rows)

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // canPeer=0 RX 6800: allocate 2-slot forward/reverse payload & 64B-strided flag mailboxes in
    // Coherent-Host memory (Portable | Mapped | Coherent) visible to both GPUs without P2P BAR2.
    cudaSetDevice(0);
    const size_t flag_bytes = size_t(kSymPpSlots) * size_t(kSymPpFlagStride) * sizeof(uint32_t);
    auto fail_hip_init = [&]() noexcept -> bool {
        rt.ready.store(true, std::memory_order_release);
        sym_cleanup_all();
        cudaSetDevice(prev_dev);
        return false;
    };
    for (int s = 0; s < kSymPpSlots; ++s) {
        void* d_in1 = nullptr;
        void* d_hn0 = nullptr;
        if (!sym_pp_alloc_coherent_host(&rt.pp_inbox1_h[s], &d_in1, rt.pp_inbox_bytes) ||
            !sym_pp_alloc_coherent_host(&rt.pp_hn_inbox0_h[s], &d_hn0, rt.pp_hn_inbox_bytes)) {
            return fail_hip_init();
        }
        rt.pp_inbox1[s] = static_cast<uint8_t*>(d_in1);
        rt.pp_hn_inbox0[s] = static_cast<uint8_t*>(d_hn0);
    }
    void* d_f1 = nullptr;
    void* d_f0 = nullptr;
    if (!sym_pp_alloc_coherent_host(&rt.pp_flag1_h, &d_f1, flag_bytes) ||
        !sym_pp_alloc_coherent_host(&rt.pp_hn_flag0_h, &d_f0, flag_bytes)) {
        return fail_hip_init();
    }
    rt.pp_flag1 = static_cast<uint32_t*>(d_f1);
    rt.pp_hn_flag0 = static_cast<uint32_t*>(d_f0);
#endif

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (cudaStreamCreateWithFlags(&rt.dma_st[d], cudaStreamNonBlocking) != cudaSuccess) {
            (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return fail_hip_init();
#else
            cudaSetDevice(prev_dev); return false;
#endif
        }
        for (int s = 0; s < kSymPpSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ev_ready[d][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&rt.ev_dma_done[d][s], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
        }
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
        }
        if (d == 0) {
            if (cudaMalloc(&rt.pp_seq_tx0, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&rt.pp_hn_seq_rx0, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
            cudaMemset(rt.pp_seq_tx0, 0, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_hn_seq_rx0, 0, kSymPpSlots * sizeof(uint32_t));
#if defined(__MUSA_BUILD__)
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (cudaMalloc(&rt.pp_hn_inbox0[s], rt.pp_hn_inbox_bytes) != cudaSuccess) {
                    (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
                }
            }
            if (cudaMalloc(&rt.pp_hn_flag0, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
            cudaMemset(rt.pp_hn_flag0, 0, kSymPpSlots * sizeof(uint32_t));
#endif
        } else {
            if (cudaMalloc(&rt.pp_seq_rx1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&rt.pp_hn_seq_tx1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                return fail_hip_init();
#else
                cudaSetDevice(prev_dev); return false;
#endif
            }
            cudaMemset(rt.pp_seq_rx1, 0, kSymPpSlots * sizeof(uint32_t));
            cudaMemset(rt.pp_hn_seq_tx1, 0, kSymPpSlots * sizeof(uint32_t));
#if defined(__MUSA_BUILD__)
            for (int s = 0; s < kSymPpSlots; ++s) {
                if (cudaMalloc(&rt.pp_inbox1[s], rt.pp_inbox_bytes) != cudaSuccess ||
                    cudaMalloc(&rt.pp_tap_inbox1[s], rt.pp_tap_inbox_bytes) != cudaSuccess) {
                    (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
                }
            }
            if (cudaMalloc(&rt.pp_flag1, kSymPpSlots * sizeof(uint32_t)) != cudaSuccess) {
                (void)cudaGetLastError(); cudaSetDevice(prev_dev); return false;
            }
            cudaMemset(rt.pp_flag1, 0, kSymPpSlots * sizeof(uint32_t));
#endif
            // Wave M4-E1: Pre-allocate dedicated 8-slot GPU1 draft picks outside stream capture!
            if (!rt.dr_picks_d || !rt.dr_picks_h) {
                constexpr int kDrCap = 8;
                constexpr size_t kDrBytes = size_t(kDrCap) * 16u;
                void* d_buf = nullptr;
                void* h_buf = nullptr;
                if (cudaMalloc(&d_buf, kDrBytes) == cudaSuccess && d_buf &&
                    cudaHostAlloc(&h_buf, kDrBytes, cudaHostAllocDefault) == cudaSuccess && h_buf) {
                    rt.dr_picks_d = d_buf;
                    rt.dr_picks_h = h_buf;
                    rt.dr_picks_cap = kDrCap;
                } else {
                    (void)cudaGetLastError();
                    if (h_buf) (void)cudaFreeHost(h_buf);
                    if (d_buf) (void)cudaFree(d_buf);
                }
            }
        }
    }

    cudaSetDevice(prev_dev);

    sym_ensure_cleanup_registered();

    rt.ready.store(true, std::memory_order_release);
#if defined(__MUSA_BUILD__)
    if (with_ep2) {
        if (!allocate_ep2_resources(rt)) {
            std::fprintf(stderr, "[herd-sym-pp] EP=2 resource init failed; continuing with pure PP Tik-Tok\n");
        }
    }
    std::fprintf(stderr,
                 "[herd-sym-pp] ACTIVE on 2x MTT S80: 2-Engine Direct DMA D2D + 2-slot Tik-Tok mailboxes "
                 "(burst=%d, sym_ep2=%s)\n",
                 sym_tiktok_burst(), rt.ep2_ready.load() ? "ON" : "OFF");
#else
    std::fprintf(stderr,
                 "[herd-sym-pp] ACTIVE on ROCm (canPeer=0 Coherent-Host 2-slot Tik-Tok mailboxes, burst=%d)\n",
                 sym_tiktok_burst());
#endif
    return true;
}

float* sym_pp_host_r(int slot, size_t min_floats) noexcept {
    auto& rt = sym_rt();
    slot &= 1;
    if (rt.h_r0[slot] && rt.h_r0_floats >= min_floats) return rt.h_r0[slot];
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);
    const size_t want = std::max(min_floats, size_t(kSymPpMaxRows) * 4u * 2048u);
    for (int s = 0; s < kSymPpSlots; ++s) {
        if (rt.h_r0[s]) { cudaFreeHost(rt.h_r0[s]); rt.h_r0[s] = nullptr; }
        if (cudaMallocHost(&rt.h_r0[s], want * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != 0) cudaSetDevice(prev);
            return nullptr;
        }
    }
    rt.h_r0_floats = want;
    if (prev != 0) cudaSetDevice(prev);
    return rt.h_r0[slot];
}

long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept {
    auto& rt = sym_rt();
    dev = (dev != 0) ? 1 : 0;
    slot &= (kSymPpHostAtSlots - 1);
    if (rt.h_at[dev][slot] && rt.h_at_items[dev] >= min_items) return rt.h_at[dev][slot];
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    const size_t want = std::max(min_items, size_t(kSymPpMaxRows) * 2u);
    for (int s = 0; s < kSymPpHostAtSlots; ++s) {
        if (rt.h_at[dev][s]) { cudaFreeHost(rt.h_at[dev][s]); rt.h_at[dev][s] = nullptr; }
        if (cudaMallocHost(&rt.h_at[dev][s], want * sizeof(long long)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != dev) cudaSetDevice(prev);
            return nullptr;
        }
    }
    rt.h_at_items[dev] = want;
    if (prev != dev) cudaSetDevice(prev);
    return rt.h_at[dev][slot];
}

void sym_pp_wait_h2d_done(int dev, int slot) noexcept {
    auto& rt = sym_rt();
    dev = (dev != 0) ? 1 : 0;
    slot &= (kSymPpHostAtSlots - 1);
    if (!rt.h2d_armed[dev][slot]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    (void)cudaEventSynchronize(rt.ev_h2d_done[dev][slot]);
    (void)cudaGetLastError();
    rt.h2d_armed[dev][slot] = false;
    if (prev != dev) cudaSetDevice(prev);
}

void sym_pp_mark_h2d_done(int dev, int slot, void* st) noexcept {
    auto& rt = sym_rt();
    dev = (dev != 0) ? 1 : 0;
    slot &= (kSymPpHostAtSlots - 1);
    if (!rt.ev_h2d_done[dev][slot] || !st) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    if (cudaEventRecord(rt.ev_h2d_done[dev][slot], static_cast<cudaStream_t>(st)) == cudaSuccess) {
        rt.h2d_armed[dev][slot] = true;
    } else {
        (void)cudaGetLastError();
    }
    if (prev != dev) cudaSetDevice(prev);
}

bool sym_pp_protect_r0(int prev_slot, void* st0) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !st0) return false;
    prev_slot &= 1;
    if (!rt.dma_armed[0][prev_slot]) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);
    const auto err = cudaStreamWaitEvent(static_cast<cudaStream_t>(st0), rt.ev_dma_done[0][prev_slot], 0);
    if (err != cudaSuccess) (void)cudaGetLastError();
    rt.dma_armed[0][prev_slot] = false;
    if (prev != 0) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_send_r_async(int slot, const float* r0, size_t bytes, void* st0,
                         float* host_pass_dst,
                         const float* extra_src0,
                         size_t extra_bytes) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r0 || !st0 || bytes == 0 || bytes > rt.pp_inbox_bytes)
        return false;
    slot &= 1;
    if (extra_bytes > 0 && (!extra_src0 || extra_bytes > rt.pp_tap_inbox_bytes || !rt.pp_tap_inbox1[slot]))
        return false;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);

    cudaStream_t cs0 = static_cast<cudaStream_t>(st0);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // canPeer=0 RX 6800: push payload + release 64B-strided coherent-host flag directly on cs0
    // (0 cross-GPU DeviceToDevice memcpy, 0 event fork stall).
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(r0) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_inbox1[slot]) & 15u) == 0u) {
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs0>>>(
            reinterpret_cast<const float4*>(r0),
            reinterpret_cast<float4*>(rt.pp_inbox1[slot]),
            rt.pp_flag1,
            rt.pp_seq_tx0,
            slot,
            bytes >> 4);
    } else {
        if (cudaMemcpyAsync(rt.pp_inbox1_h[slot], r0, bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != 0) cudaSetDevice(prev);
            return false;
        }
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs0>>>(
            reinterpret_cast<const float4*>(r0),
            reinterpret_cast<float4*>(rt.pp_inbox1[slot]),
            rt.pp_flag1,
            rt.pp_seq_tx0,
            slot,
            0u);
    }
    if (cudaGetLastError() != cudaSuccess) {
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }
    if (host_pass_dst &&
        cudaMemcpyAsync(host_pass_dst, r0, bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }
    if (cudaEventRecord(rt.ev_dma_done[0][slot], cs0) == cudaSuccess) {
        rt.dma_armed[0][slot] = true;
    } else {
        (void)cudaGetLastError();
    }
    if (prev != 0) cudaSetDevice(prev);
    return true;
#else
    cudaStream_t ds0 = rt.dma_st[0];

    // 1. Bump GPU-resident monotonic sequence number on GPU0 compute stream & fork event
    sym_bump_seq_kernel<<<1, 32, 0, cs0>>>(rt.pp_seq_tx0, slot);
    if (cudaEventRecord(rt.ev_ready[0][slot], cs0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }

    // 2. Dedicated Copy Engine (dma_st[0]): wait same-device event -> Direct DMA D2D payload + optional
    //    cross-card DFlash-2 GPU0 tap staging (STRICTLY BEFORE 4B pp_flag1!) + 4B flag!
    //    If host_pass_dst is provided (unsnapshotted window t >= 5 for Engine::keep() replay),
    //    queue the async D2H AFTER waking GPU1 so it hides 100% behind GPU1 compute (0 us critical path!).
    if (cudaStreamWaitEvent(ds0, rt.ev_ready[0][slot], 0) != cudaSuccess ||
        cudaMemcpyAsync(rt.pp_inbox1[slot], r0, bytes, cudaMemcpyDeviceToDevice, ds0) != cudaSuccess ||
        (extra_src0 && extra_bytes > 0 &&
         cudaMemcpyAsync(rt.pp_tap_inbox1[slot], extra_src0, extra_bytes, cudaMemcpyDeviceToDevice, ds0) != cudaSuccess) ||
        cudaMemcpyAsync(rt.pp_flag1 + slot, rt.pp_seq_tx0 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds0) != cudaSuccess ||
        (host_pass_dst && cudaMemcpyAsync(host_pass_dst, r0, bytes, cudaMemcpyDeviceToHost, ds0) != cudaSuccess) ||
        cudaEventRecord(rt.ev_dma_done[0][slot], ds0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 0) cudaSetDevice(prev);
        return false;
    }
    rt.dma_armed[0][slot] = true;
    if (prev != 0) cudaSetDevice(prev);
    return true;
#endif
}

void sym_pp_wait_dma_done(int slot) noexcept {
    auto& rt = sym_rt();
    slot &= 1;
    if (!rt.dma_armed[0][slot]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);
    (void)cudaEventSynchronize(rt.ev_dma_done[0][slot]);
    (void)cudaGetLastError();
    rt.dma_armed[0][slot] = false;
    if (prev != 0) cudaSetDevice(prev);
}

bool sym_pp_recv_r_async(int slot, float* r1, size_t bytes, void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r1 || !st1 || bytes == 0 || bytes > rt.pp_inbox_bytes)
        return false;
    slot &= 1;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);

    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
    cudaError_t err = cudaSuccess;
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(r1) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_inbox1[slot]) & 15u) == 0u) {
        sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs1>>>(
            rt.pp_flag1, rt.pp_seq_rx1, slot,
            reinterpret_cast<const float4*>(rt.pp_inbox1[slot]),
            reinterpret_cast<float4*>(r1),
            bytes >> 4);
        err = cudaGetLastError();
    } else {
        sym_wait_flag_backoff_kernel<<<1, 32, 0, cs1>>>(rt.pp_flag1, rt.pp_seq_rx1, slot);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        err = cudaMemcpyAsync(r1, rt.pp_inbox1_h[slot], bytes, cudaMemcpyHostToDevice, cs1);
#else
        err = cudaMemcpyAsync(r1, rt.pp_inbox1[slot], bytes, cudaMemcpyDeviceToDevice, cs1);
#endif
        if (err != cudaSuccess) (void)cudaGetLastError();
    }
    if (prev != 1) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_scatter_g0_taps_async(int slot, float* landing, int out_row_off, int rows,
                                  int n_taps, int g0_n_taps, const int* g0_slot_ids,
                                  int n_embd, void* st1) noexcept {
    if (g0_n_taps <= 0 || rows <= 0) return true;
    auto& rt = sym_rt();
    slot &= 1;
    if (!rt.ready.load(std::memory_order_acquire) || !landing || !g0_slot_ids || !st1 ||
        out_row_off < 0 || n_taps <= 0 || n_embd <= 0 || !rt.pp_tap_inbox1[slot]) {
        return false;
    }
    const size_t total_bytes = size_t(rows) * size_t(g0_n_taps) * size_t(n_embd) * sizeof(float);
    if (total_bytes > rt.pp_tap_inbox_bytes) return false;
    for (int k = 0; k < g0_n_taps; ++k) {
        if (g0_slot_ids[k] < 0 || g0_slot_ids[k] >= n_taps) return false;
    }

    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);

    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t spitch = size_t(g0_n_taps) * row_bytes;
    const size_t dpitch = size_t(n_taps) * row_bytes;
    cudaError_t err = cudaSuccess;
    for (int k = 0; k < g0_n_taps; ++k) {
        const float* src = rt.pp_tap_inbox1[slot] + size_t(k) * size_t(n_embd);
        float* dst = landing + (size_t(out_row_off) * size_t(n_taps) + size_t(g0_slot_ids[k])) * size_t(n_embd);
        err = cudaMemcpy2DAsync(dst, dpitch, src, spitch, row_bytes, size_t(rows),
                                cudaMemcpyDeviceToDevice, cs1);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            break;
        }
    }
    if (prev != 1) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_protect_hn1(int prev_slot, void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !st1) return false;
    prev_slot &= 1;
    if (!rt.dma_armed[1][prev_slot]) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);
    const auto err = cudaStreamWaitEvent(static_cast<cudaStream_t>(st1), rt.ev_dma_done[1][prev_slot], 0);
    if (err != cudaSuccess) (void)cudaGetLastError();
    rt.dma_armed[1][prev_slot] = false;
    if (prev != 1) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_send_hn_to_gpu0_async(int slot, const float* hn1, size_t bytes, void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !hn1 || !st1 || bytes == 0 || bytes > rt.pp_hn_inbox_bytes)
        return false;
    slot &= 1;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);

    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(hn1) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_hn_inbox0[slot]) & 15u) == 0u) {
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs1>>>(
            reinterpret_cast<const float4*>(hn1),
            reinterpret_cast<float4*>(rt.pp_hn_inbox0[slot]),
            rt.pp_hn_flag0,
            rt.pp_hn_seq_tx1,
            slot,
            bytes >> 4);
    } else {
        if (cudaMemcpyAsync(rt.pp_hn_inbox0_h[slot], hn1, bytes, cudaMemcpyDeviceToHost, cs1) != cudaSuccess) {
            (void)cudaGetLastError();
            if (prev != 1) cudaSetDevice(prev);
            return false;
        }
        sym_pp_push_r_coherent_kernel<<<1, 256, 0, cs1>>>(
            reinterpret_cast<const float4*>(hn1),
            reinterpret_cast<float4*>(rt.pp_hn_inbox0[slot]),
            rt.pp_hn_flag0,
            rt.pp_hn_seq_tx1,
            slot,
            0u);
    }
    if (cudaGetLastError() != cudaSuccess) {
        if (prev != 1) cudaSetDevice(prev);
        return false;
    }
    if (cudaEventRecord(rt.ev_dma_done[1][slot], cs1) == cudaSuccess) {
        rt.dma_armed[1][slot] = true;
    } else {
        (void)cudaGetLastError();
    }
    if (prev != 1) cudaSetDevice(prev);
    return true;
#else
    cudaStream_t ds1 = rt.dma_st[1];

    // 1. Bump GPU1 monotonic sequence number & record same-device fork event
    sym_bump_seq_kernel<<<1, 32, 0, cs1>>>(rt.pp_hn_seq_tx1, slot);
    if (cudaEventRecord(rt.ev_ready[1][slot], cs1) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 1) cudaSetDevice(prev);
        return false;
    }

    // 2. Dedicated GPU1 Copy Engine (dma_st[1]): Direct DMA D2D payload -> GPU0 inbox + 4B flag!
    if (cudaStreamWaitEvent(ds1, rt.ev_ready[1][slot], 0) != cudaSuccess ||
        cudaMemcpyAsync(rt.pp_hn_inbox0[slot], hn1, bytes, cudaMemcpyDeviceToDevice, ds1) != cudaSuccess ||
        cudaMemcpyAsync(rt.pp_hn_flag0 + slot, rt.pp_hn_seq_tx1 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds1) != cudaSuccess ||
        cudaEventRecord(rt.ev_dma_done[1][slot], ds1) != cudaSuccess) {
        (void)cudaGetLastError();
        if (prev != 1) cudaSetDevice(prev);
        return false;
    }
    rt.dma_armed[1][slot] = true;
    if (prev != 1) cudaSetDevice(prev);
    return true;
#endif
}

void sym_pp_wait_hn_dma_done(int slot) noexcept {
    auto& rt = sym_rt();
    slot &= 1;
    if (!rt.dma_armed[1][slot]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 1) cudaSetDevice(1);
    (void)cudaEventSynchronize(rt.ev_dma_done[1][slot]);
    (void)cudaGetLastError();
    rt.dma_armed[1][slot] = false;
    if (prev != 1) cudaSetDevice(prev);
}

bool sym_pp_recv_hn_on_gpu0_async(int slot, float* hn0, size_t bytes, void* st0) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !hn0 || !st0 || bytes == 0 || bytes > rt.pp_hn_inbox_bytes)
        return false;
    slot &= 1;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != 0) cudaSetDevice(0);

    cudaStream_t cs0 = static_cast<cudaStream_t>(st0);
    cudaError_t err = cudaSuccess;
    if ((bytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(hn0) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rt.pp_hn_inbox0[slot]) & 15u) == 0u) {
        sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs0>>>(
            rt.pp_hn_flag0, rt.pp_hn_seq_rx0, slot,
            reinterpret_cast<const float4*>(rt.pp_hn_inbox0[slot]),
            reinterpret_cast<float4*>(hn0),
            bytes >> 4);
        err = cudaGetLastError();
    } else {
        sym_wait_flag_backoff_kernel<<<1, 32, 0, cs0>>>(rt.pp_hn_flag0, rt.pp_hn_seq_rx0, slot);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        err = cudaMemcpyAsync(hn0, rt.pp_hn_inbox0_h[slot], bytes, cudaMemcpyHostToDevice, cs0);
#else
        err = cudaMemcpyAsync(hn0, rt.pp_hn_inbox0[slot], bytes, cudaMemcpyDeviceToDevice, cs0);
#endif
        if (err != cudaSuccess) (void)cudaGetLastError();
    }
    if (prev != 0) cudaSetDevice(prev);
    return err == cudaSuccess;
}

bool sym_pp_copy_r_direct_d2d(const float* r0, void* st0, float* r1, void* st1, size_t bytes) noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.load(std::memory_order_acquire) || !r0 || !r1 || !st0 || !st1 || bytes == 0) return false;
    int prev = 0;
    cudaGetDevice(&prev);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // canPeer=0 RX 6800: bounce through pinned/coherent host staging (zero cross-GPU DeviceToDevice memcpy!).
    if (!rt.pp_direct_stage_h || rt.pp_direct_stage_bytes < bytes) {
        if (rt.pp_direct_stage_h) {
            (void)hipHostFree(rt.pp_direct_stage_h);
            rt.pp_direct_stage_h = nullptr;
            rt.pp_direct_stage_bytes = 0;
        }
        void* h_buf = nullptr;
        if (hipHostMalloc(&h_buf, bytes, hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess || !h_buf) {
            (void)hipGetLastError();
            cudaSetDevice(prev);
            return false;
        }
        rt.pp_direct_stage_h = h_buf;
        rt.pp_direct_stage_bytes = bytes;
    }
    cudaSetDevice(0);
    if (cudaMemcpyAsync(rt.pp_direct_stage_h, r0, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st0)) != cudaSuccess ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(st0)) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(1);
    const auto err1 = cudaMemcpyAsync(r1, rt.pp_direct_stage_h, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(st1));
    if (err1 != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(prev);
    return true;
#else
    cudaSetDevice(0);
    // Single-stream / prefill handoff: Direct DMA D2D from GPU0 r0 -> GPU1 r1 (bypasses host pinned staging!)
    const auto err = cudaMemcpyAsync(r1, r0, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(st0));
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev);
        return false;
    }
    const auto serr = cudaStreamSynchronize(static_cast<cudaStream_t>(st0));
    if (serr != cudaSuccess) (void)cudaGetLastError();
    cudaSetDevice(prev);
    return serr == cudaSuccess;
#endif
}

