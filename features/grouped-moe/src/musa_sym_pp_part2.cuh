#if defined(__MUSA_BUILD__)
bool sym_ep2_register(const SymEp2Context& ctx_in,
                      const void* const* h_slots0, size_t entries0,
                      const void* const* h_slots1, size_t entries1) noexcept {
    if (!sym_pp_init_runtime(/*with_ep2=*/true) || !sym_ep2_is_ready()) return false;
    if (!ctx_in.engine0 || !ctx_in.engine1 || !h_slots0 || !h_slots1 || entries0 == 0 || entries1 == 0) return false;

    int prev = 0;
    cudaGetDevice(&prev);
    void** d_s0 = nullptr;
    void** d_s1 = nullptr;

    cudaSetDevice(0);
    if (cudaMalloc(&d_s0, entries0 * sizeof(void*)) != cudaSuccess ||
        MusaWeightUpload::copy_pinned(d_s0, h_slots0, entries0 * sizeof(void*)) != cudaSuccess) {
        (void)cudaGetLastError();
        if (d_s0) cudaFree(d_s0);
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(1);
    if (cudaMalloc(&d_s1, entries1 * sizeof(void*)) != cudaSuccess ||
        MusaWeightUpload::copy_pinned(d_s1, h_slots1, entries1 * sizeof(void*)) != cudaSuccess) {
        (void)cudaGetLastError();
        if (d_s1) cudaFree(d_s1);
        cudaSetDevice(0);
        cudaFree(d_s0);
        cudaSetDevice(prev);
        return false;
    }
    cudaSetDevice(prev);

    SymEp2Context ctx = ctx_in;
    ctx.d_slots[0] = d_s0;
    ctx.d_slots[1] = d_s1;

    auto& reg = sym_ep2_reg();
    reg.acq();
    const int n = reg.count.load(std::memory_order_relaxed);
    if (n < SymEp2Registry::kMax) {
        reg.entries[n] = ctx;
        reg.count.store(n + 1, std::memory_order_release);
    }
    reg.rel();
    return true;
}

const SymEp2Context* sym_ep2_lookup(const void* engine_key, int il, int* out_owner_dev) noexcept {
    if (!sym_ep2_is_ready()) return nullptr;
    return sym_ep2_reg().find(engine_key, il, out_owner_dev);
}

void sym_ep2_sync_peer(int peer_dev) noexcept {
    auto& rt = sym_rt();
    if (!rt.ep2_ready.load(std::memory_order_acquire)) return;
    peer_dev = (peer_dev != 0) ? 1 : 0;
    if (!rt.ep_peer_st[peer_dev]) return;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != peer_dev) cudaSetDevice(peer_dev);
    (void)cudaStreamSynchronize(rt.ep_peer_st[peer_dev]);
    (void)cudaGetLastError();
    if (prev != peer_dev) cudaSetDevice(prev);
}

bool sym_ep2_moe_decode(const SymEp2Context& ctx, int owner_dev, int layer_idx,
                        const float* rl_owner, const float* xn_owner,
                        float* h_owner, float* d_owner, float* fo_owner,
                        void* x_scratch_owner, size_t x_scratch_bytes,
                        void* h_scratch_owner, size_t h_scratch_bytes,
                        int rows, int n_used_total, float clamp_limit,
                        void* st_owner) noexcept {
    auto& rt = sym_rt();
    if (!rt.ep2_ready.load(std::memory_order_acquire) || (owner_dev != 0 && owner_dev != 1)) return false;
    if (!rl_owner || !xn_owner || !h_owner || !d_owner || !fo_owner || !st_owner) return false;
    if (rows < 1 || rows > 31 || (n_used_total & 1) != 0 || n_used_total > 2 * kSymEpMaxUsedHalf) return false;

    const int peer_dev = 1 - owner_dev;
    const int k_half = n_used_total / 2;
    const ImmaU4ExpertLayer info_own = make_sym_layer_info(ctx, owner_dev == 0 ? ctx.engine0 : ctx.engine1);
    const ImmaU4ExpertLayer info_peer = make_sym_layer_info(ctx, peer_dev == 0 ? ctx.engine0 : ctx.engine1);
    const void* const* slots_own = ctx.d_slots[owner_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);
    const void* const* slots_peer = ctx.d_slots[peer_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);

    cudaStream_t st_own = static_cast<cudaStream_t>(st_owner);
    cudaStream_t st_peer = rt.ep_peer_st[peer_dev];
    const size_t wrb = sym_int8_wire_row_bytes(ctx.n_embd);

    int prev_dev = owner_dev;
    cudaGetDevice(&prev_dev);

    // Single-token (G1) or small decode: BAR2 1-CTA Per64-INT8 Posted Write (6.4 us one-way!)
    // + Compute-First overlap (owner computes local 4 experts while peer computes remote 4 experts!)
    // + Late-WaitFlag with clock64() 8-cycle backoff -> zero single-stream idle!
    const int slot = 0;
    cudaSetDevice(owner_dev);
    sym_ep2_route_kernel<<<rows, 256, 0, st_own>>>(
        rl_owner, rt.ep_loc_ids[owner_dev], rt.ep_loc_wts[owner_dev],
        rt.ep_in_ids[peer_dev][slot], rt.ep_in_wts[peer_dev][slot],
        rows, ctx.n_expert_total, ctx.n_expert_half, owner_dev, k_half);
    sym_bar2_push_int8_kernel<<<rows, 256, 0, st_own>>>(
        xn_owner, rt.ep_in_buf[peer_dev][slot], rt.ep_cta_cnt[owner_dev],
        rt.ep_seq_tx[owner_dev], rt.ep_flag[peer_dev], rows, ctx.n_embd, wrb, slot);

    // Peer GPU runs its 4 experts concurrently and BAR2-pushes compressed partial sum back to owner!
    cudaSetDevice(peer_dev);
    sym_wait_flag_backoff_kernel<<<1, 32, 0, st_peer>>>(rt.ep_flag[peer_dev], rt.ep_seq_rx[peer_dev], slot);
    sym_unpack_int8_kernel<false><<<rows, 256, 0, st_peer>>>(
        rt.ep_in_buf[peer_dev][slot], rt.ep_x_fp32[peer_dev], rows, ctx.n_embd, wrb);
    imma_u4_moe_decode(info_peer, slots_peer, rt.ep_in_ids[peer_dev][slot], rt.ep_x_fp32[peer_dev],
                       rt.ep_h_buf[peer_dev], rt.ep_d_buf[peer_dev],
                       rt.ep_sc_a[peer_dev], size_t(12) << 20, rt.ep_sc_b[peer_dev], size_t(12) << 20,
                       rows, k_half, clamp_limit, st_peer);
    sym_ep2_weighted_sum_kernel<false><<<dim3((ctx.n_embd + 255) / 256, rows), 256, 0, st_peer>>>(
        rt.ep_d_buf[peer_dev], rt.ep_in_wts[peer_dev][slot], rt.ep_y_fp32[peer_dev], ctx.n_embd, k_half, rows);
    sym_bar2_push_int8_kernel<<<rows, 256, 0, st_peer>>>(
        rt.ep_y_fp32[peer_dev], rt.ep_in_buf[owner_dev][slot], rt.ep_cta_cnt[peer_dev],
        rt.ep_seq_tx[peer_dev], rt.ep_flag[owner_dev], rows, ctx.n_embd, wrb, slot);

    // Owner GPU computes its 4 local experts concurrently, then Late-Waits peer partial sum!
    cudaSetDevice(owner_dev);
    imma_u4_moe_decode(info_own, slots_own, rt.ep_loc_ids[owner_dev], xn_owner, h_owner, d_owner,
                       x_scratch_owner, x_scratch_bytes, h_scratch_owner, h_scratch_bytes,
                       rows, k_half, clamp_limit, st_own);
    sym_ep2_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, rows), 256, 0, st_own>>>(
        d_owner, rt.ep_loc_wts[owner_dev], fo_owner, ctx.n_embd, k_half, rows);
    sym_wait_flag_backoff_kernel<<<1, 32, 0, st_own>>>(rt.ep_flag[owner_dev], rt.ep_seq_rx[owner_dev], slot);
    sym_unpack_int8_kernel<true><<<rows, 256, 0, st_own>>>(
        rt.ep_in_buf[owner_dev][slot], fo_owner, rows, ctx.n_embd, wrb);

    if (prev_dev != owner_dev) cudaSetDevice(prev_dev);
    return true;
}

bool sym_ep2_moe_prefill(const SymEp2Context& ctx, int owner_dev, int layer_idx,
                         const float* rl_owner, const float* xn_owner,
                         float* hx_owner, float* dx_owner, float* fo_owner,
                         void* mq_owner, size_t mq_bytes,
                         void* mq2_owner, size_t mq2_bytes,
                         int32_t* tab_owner, size_t tab_ints,
                         int rows, int n_used_total, float clamp_limit,
                         void* st_owner) noexcept {
    auto& rt = sym_rt();
    if (!rt.ep2_ready.load(std::memory_order_acquire) || (owner_dev != 0 && owner_dev != 1)) return false;
    if (!rl_owner || !xn_owner || !hx_owner || !dx_owner || !fo_owner || !st_owner) return false;
    if (rows < 1 || rows > kSymEpMaxRows || (n_used_total & 1) != 0 || n_used_total > 2 * kSymEpMaxUsedHalf)
        return false;

    const int peer_dev = 1 - owner_dev;
    const int k_half = n_used_total / 2;
    const ImmaU4ExpertLayer info_own = make_sym_layer_info(ctx, owner_dev == 0 ? ctx.engine0 : ctx.engine1);
    const ImmaU4ExpertLayer info_peer = make_sym_layer_info(ctx, peer_dev == 0 ? ctx.engine0 : ctx.engine1);
    const void* const* slots_own = ctx.d_slots[owner_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);
    const void* const* slots_peer = ctx.d_slots[peer_dev] + size_t(layer_idx) * size_t(ctx.n_expert_half);

    cudaStream_t st_own = static_cast<cudaStream_t>(st_owner);
    cudaStream_t st_peer = rt.ep_peer_st[peer_dev];
    cudaStream_t ds_own = rt.dma_st[owner_dev];
    cudaStream_t ds_peer = rt.dma_st[peer_dev];
    const size_t wrb = sym_int8_wire_row_bytes(ctx.n_embd);

    int prev_dev = owner_dev;
    cudaGetDevice(&prev_dev);

    // Split large prefill (rows >= 64) into Tik & Tok micro-batches using 2-Engine Direct DMA D2D
    // for 87.8% concurrent overlap between Copy Engine transfer and SM IMMA compute!
    const int n_chunks = (rows >= 64) ? 2 : 1;
    const int m0 = (n_chunks == 2) ? (rows / 2) : rows;
    const int m1 = rows - m0;
    const int r_off[2] = {0, m0};
    const int r_cnt[2] = {m0, m1};

    // Route & push Tik via Direct DMA D2D (or BAR2 if tiny)
    auto push_chunk_from_owner = [&](int s) {
        const int mc = r_cnt[s];
        const int ro = r_off[s];
        const size_t id_off = size_t(ro) * size_t(k_half);
        cudaSetDevice(owner_dev);
        sym_ep2_route_kernel<<<mc, 256, 0, st_own>>>(
            rl_owner + size_t(ro) * size_t(ctx.n_expert_total),
            rt.ep_loc_ids[owner_dev] + id_off, rt.ep_loc_wts[owner_dev] + id_off,
            rt.ep_in_ids[peer_dev][s], rt.ep_in_wts[peer_dev][s],
            mc, ctx.n_expert_total, ctx.n_expert_half, owner_dev, k_half);
        const size_t raw_bytes = size_t(mc) * size_t(ctx.n_embd) * sizeof(float);
        if (raw_bytes >= 16384u && raw_bytes <= rt.ep_mailbox_bytes) {
            // 2-Engine Direct DMA D2D Tell-Not-Ask (zero SM contention!)
            sym_bump_seq_kernel<<<1, 32, 0, st_own>>>(rt.ep_seq_tx[owner_dev], s);
            cudaEventRecord(rt.ep_ev_send[owner_dev][s], st_own);
            cudaStreamWaitEvent(ds_own, rt.ep_ev_send[owner_dev][s], 0);
            cudaMemcpyAsync(rt.ep_in_buf[peer_dev][s], xn_owner + size_t(ro) * size_t(ctx.n_embd),
                            raw_bytes, cudaMemcpyDeviceToDevice, ds_own);
            cudaMemcpyAsync(rt.ep_flag[peer_dev] + s, rt.ep_seq_tx[owner_dev] + s,
                            sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds_own);
        } else {
            sym_bar2_push_int8_kernel<<<mc, 256, 0, st_own>>>(
                xn_owner + size_t(ro) * size_t(ctx.n_embd), rt.ep_in_buf[peer_dev][s],
                rt.ep_cta_cnt[owner_dev], rt.ep_seq_tx[owner_dev], rt.ep_flag[peer_dev],
                mc, ctx.n_embd, wrb, s);
        }
    };

    push_chunk_from_owner(0);

    // Queue peer GPU for all chunks (Compute-First + Direct DMA D2D return!)
    cudaSetDevice(peer_dev);
    for (int s = 0; s < n_chunks; ++s) {
        const int mc = r_cnt[s];
        const size_t raw_bytes = size_t(mc) * size_t(ctx.n_embd) * sizeof(float);
        const bool use_dma = (raw_bytes >= 16384u && raw_bytes <= rt.ep_mailbox_bytes);
        sym_wait_flag_backoff_kernel<<<1, 32, 0, st_peer>>>(rt.ep_flag[peer_dev], rt.ep_seq_rx[peer_dev], s);
        const float* x_in_peer = nullptr;
        if (use_dma) {
            x_in_peer = reinterpret_cast<const float*>(rt.ep_in_buf[peer_dev][s]);
        } else {
            sym_unpack_int8_kernel<false><<<mc, 256, 0, st_peer>>>(
                rt.ep_in_buf[peer_dev][s], rt.ep_x_fp32[peer_dev], mc, ctx.n_embd, wrb);
            x_in_peer = rt.ep_x_fp32[peer_dev];
        }
        imma_u4_moe_prefill(info_peer, slots_peer, rt.ep_in_ids[peer_dev][s], x_in_peer,
                            rt.ep_h_buf[peer_dev], rt.ep_d_buf[peer_dev],
                            rt.ep_sc_a[peer_dev], size_t(12) << 20, rt.ep_sc_b[peer_dev], size_t(12) << 20,
                            rt.ep_tab[peer_dev], rt.ep_tab_ints, mc, k_half, clamp_limit, st_peer);
        float* y_peer_slot = rt.ep_y_fp32[peer_dev] + size_t(s) * size_t(kSymEpMaxRows) * 2048u;
        sym_ep2_weighted_sum_kernel<false><<<dim3((ctx.n_embd + 255) / 256, mc), 256, 0, st_peer>>>(
            rt.ep_d_buf[peer_dev], rt.ep_in_wts[peer_dev][s], y_peer_slot, ctx.n_embd, k_half, mc);
        if (use_dma) {
            sym_bump_seq_kernel<<<1, 32, 0, st_peer>>>(rt.ep_seq_tx[peer_dev], s);
            cudaEventRecord(rt.ep_ev_send[peer_dev][s], st_peer);
            cudaStreamWaitEvent(ds_peer, rt.ep_ev_send[peer_dev][s], 0);
            cudaMemcpyAsync(rt.ep_in_buf[owner_dev][s], y_peer_slot,
                            raw_bytes, cudaMemcpyDeviceToDevice, ds_peer);
            cudaMemcpyAsync(rt.ep_flag[owner_dev] + s, rt.ep_seq_tx[peer_dev] + s,
                            sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds_peer);
        } else {
            sym_bar2_push_int8_kernel<<<mc, 256, 0, st_peer>>>(
                y_peer_slot, rt.ep_in_buf[owner_dev][s], rt.ep_cta_cnt[peer_dev],
                rt.ep_seq_tx[peer_dev], rt.ep_flag[owner_dev], mc, ctx.n_embd, wrb, s);
        }
    }

    // Owner GPU computes Tik -> pushes Tok -> computes Tok -> Late-Waits both!
    cudaSetDevice(owner_dev);
    imma_u4_moe_prefill(info_own, slots_own, rt.ep_loc_ids[owner_dev], xn_owner, hx_owner, dx_owner,
                        mq_owner, mq_bytes, mq2_owner, mq2_bytes, tab_owner, tab_ints,
                        m0, k_half, clamp_limit, st_own);
    sym_ep2_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m0), 256, 0, st_own>>>(
        dx_owner, rt.ep_loc_wts[owner_dev], fo_owner, ctx.n_embd, k_half, m0);

    if (n_chunks == 2) {
        push_chunk_from_owner(1);
        const size_t id_off = size_t(m0) * size_t(k_half);
        imma_u4_moe_prefill(info_own, slots_own, rt.ep_loc_ids[owner_dev] + id_off,
                            xn_owner + size_t(m0) * size_t(ctx.n_embd), hx_owner, dx_owner,
                            mq_owner, mq_bytes, mq2_owner, mq2_bytes, tab_owner, tab_ints,
                            m1, k_half, clamp_limit, st_own);
        sym_ep2_weighted_sum_kernel<true><<<dim3((ctx.n_embd + 255) / 256, m1), 256, 0, st_own>>>(
            dx_owner, rt.ep_loc_wts[owner_dev] + id_off, fo_owner + size_t(m0) * size_t(ctx.n_embd),
            ctx.n_embd, k_half, m1);
    }

    for (int s = 0; s < n_chunks; ++s) {
        const int mc = r_cnt[s];
        const int ro = r_off[s];
        const size_t raw_bytes = size_t(mc) * size_t(ctx.n_embd) * sizeof(float);
        const bool use_dma = (raw_bytes >= 16384u && raw_bytes <= rt.ep_mailbox_bytes);
        sym_wait_flag_backoff_kernel<<<1, 32, 0, st_own>>>(rt.ep_flag[owner_dev], rt.ep_seq_rx[owner_dev], s);
        if (use_dma) {
            const float* src_p = reinterpret_cast<const float*>(rt.ep_in_buf[owner_dev][s]);
            float* dst_p = fo_owner + size_t(ro) * size_t(ctx.n_embd);
            const size_t nf = size_t(mc) * size_t(ctx.n_embd);
            const unsigned n_blk = unsigned(((nf >> 2) + 255u) / 256u);
            sym_add_fp32_kernel<<<n_blk, 256, 0, st_own>>>(src_p, dst_p, nf);
        } else {
            sym_unpack_int8_kernel<true><<<mc, 256, 0, st_own>>>(
                rt.ep_in_buf[owner_dev][s], fo_owner + size_t(ro) * size_t(ctx.n_embd), mc, ctx.n_embd, wrb);
        }
    }

    if (prev_dev != owner_dev) cudaSetDevice(prev_dev);
    return true;
}

// ============================================================================
// Wave M1B (O-22): Single-Stream Dual-S80 Split U3 lm_head Implementation
// ============================================================================

bool sym_lmhead_split_ensure(const ImmaU4DenseMeta& w_gpu1) noexcept {
    if (!sym_split_lmhead_enabled_by_env() || !sym_pp_is_ready() || sym_ep2_is_ready()) return false;
    if (!w_gpu1.base || !w_gpu1.is_u3 || w_gpu1.n_in != 2048) return false;
    const int n_pad = (w_gpu1.n_out_padded > 0) ? w_gpu1.n_out_padded : w_gpu1.n_out;
    if (!imma_u3_eligible_shape(w_gpu1.n_in, n_pad) || n_pad < 128) return false;
    const int total_blocks = n_pad / 64;
    if (total_blocks < 2 || (total_blocks & 1) != 0) return false;

    auto& rt = sym_rt();
    if (rt.lm_ready && rt.lm_w1_key == w_gpu1.base && rt.lm_half_blocks == total_blocks / 2) {
        return true;
    }

    const int half_blocks = total_blocks / 2;
    const size_t w0_u4_bytes = size_t(half_blocks) * 12u * 256u * sizeof(uint4);
    const size_t w0_meta_bytes = size_t(half_blocks) * 256u * sizeof(uint2);
    const size_t w0_meta_off = imma_u4_align16(w0_u4_bytes);
    const size_t w0_total_bytes = imma_u4_align16(w0_meta_off + w0_meta_bytes);
    const size_t scratch0_need = imma_u4_align16(size_t(8) * size_t(half_blocks) * 12u + 4096u);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // Allocate GPU0 half mirror + mailbox/scratch buffers (freed on GPU0 in sym_cleanup_all)
    cudaSetDevice(0);
    if (rt.lm_w0_buf) {
        cudaFree(rt.lm_w0_buf);
        rt.lm_w0_buf = nullptr;
    }
    if (cudaMalloc(&rt.lm_w0_buf, w0_total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        return false;
    }
    if (!rt.lm_cx_u32_0) {
        if (cudaMalloc(&rt.lm_cx_u32_0, 8u * 512u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_cx_scales_0, 8u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&rt.lm_flag0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_rx0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_tx0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_partial0, 8u * sizeof(U3SplitPartial)) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
        cudaMemset(rt.lm_flag0, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_rx0, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_tx0, 0, sizeof(uint32_t));
    }
    if (!rt.lm_scratch0 || rt.lm_scratch0_bytes < scratch0_need) {
        if (rt.lm_scratch0) {
            cudaFree(rt.lm_scratch0);
            rt.lm_scratch0 = nullptr;
            rt.lm_scratch0_bytes = 0;
        }
        if (cudaMalloc(&rt.lm_scratch0, scratch0_need) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
        rt.lm_scratch0_bytes = scratch0_need;
    }

    // Allocate GPU1 partial inbox & flags (freed on GPU1 in sym_cleanup_all)
    cudaSetDevice(1);
    if (!rt.lm_flag1) {
        if (cudaMalloc(&rt.lm_flag1, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_rx1, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_seq_tx1, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rt.lm_partial1, 8u * sizeof(U3SplitPartial)) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaSetDevice(prev_dev);
            return false;
        }
        cudaMemset(rt.lm_flag1, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_rx1, 0, sizeof(uint32_t));
        cudaMemset(rt.lm_seq_tx1, 0, sizeof(uint32_t));
    }

    // Copy blocks [0, half_blocks) from GPU1 full U3 output.weight to GPU0 mirror via unified P2P D2D
    // (must use cudaMemcpyDeviceToDevice, NOT cudaMemcpyPeer, which maps to broken musaMemcpyPeer on MUSA 4.3!).
    // GPU1 retains its full 199 MiB weight untouched for multi-stream Tik-Tok / blk.40 draft / non-greedy!
    cudaSetDevice(0);
    const auto* src_base = static_cast<const uint8_t*>(w_gpu1.base);
    if (cudaMemcpy(rt.lm_w0_buf, src_base, w0_u4_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess ||
        cudaMemcpy(rt.lm_w0_buf + w0_meta_off, src_base + w_gpu1.scales_off, w0_meta_bytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        return false;
    }

    ImmaU4DenseMeta m0 = w_gpu1;
    m0.base = rt.lm_w0_buf;
    m0.n_out_padded = half_blocks * 64;
    m0.n_out = std::min(w_gpu1.n_out, m0.n_out_padded);
    m0.scales_off = w0_meta_off;
    m0.total_bytes = w0_total_bytes;
    rt.lm_w0_meta = m0;
    rt.lm_w1_key = w_gpu1.base;
    rt.lm_half_blocks = half_blocks;
    rt.lm_ready = true;

    cudaSetDevice(prev_dev);
    if (::herd::debug_trace_enabled()) {
        std::fprintf(stderr, "[herd-sym-pp] O-22 split U3 lm_head armed: GPU0 half=%d blocks (%.1f MiB), GPU1 full=%d blocks\n",
                     half_blocks, double(w0_total_bytes) / (1024.0 * 1024.0), total_blocks);
    }
    return true;
}

bool sym_lmhead_launch_gpu0(int rows, int logical_n_out, float out_scale, void* st0,
                            int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    // Pre-validate every precondition of imma_u3_lmhead_argmax_half_prequant BEFORE launching
    // sym_wait_flag_backoff_kernel so GPU0 can NEVER be left with an orphan wait kernel!
    if (!rt.lm_ready || !st0 || rows < 1 || rows > 8 || rt.lm_half_blocks < 1 || logical_n_out < 1 ||
        split_blocks_override < 0) return false;
    if (!rt.lm_w0_meta.base || !rt.lm_w0_meta.is_u3 || rt.lm_w0_meta.n_in != 2048 ||
        !rt.lm_cx_u32_0 || !rt.lm_cx_scales_0 || !rt.lm_partial0 || !rt.lm_partial1 ||
        !rt.lm_seq_tx0 || !rt.lm_flag1 || !rt.lm_scratch0) return false;
    const int use_half = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    const int total_use = (logical_n_out + 63) / 64;
    if (use_half < 1 || use_half > rt.lm_half_blocks || total_use <= use_half) return false;
    const int n_pad0 = (rt.lm_w0_meta.n_out_padded > 0) ? rt.lm_w0_meta.n_out_padded : rt.lm_w0_meta.n_out;
    if (use_half * 64 > n_pad0) return false;
    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(use_half) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(use_half) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(use_half) * sizeof(float));
    if (b_m + b_i + b_s > rt.lm_scratch0_bytes) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(0);
    cudaStream_t s0 = static_cast<cudaStream_t>(st0);

    sym_wait_flag_backoff_kernel<<<1u, 32u, 0, s0>>>(rt.lm_flag0, rt.lm_seq_rx0, 0);
    ImmaCompactX cx0{};
    cx0.x_u32 = rt.lm_cx_u32_0;
    cx0.x_scales = rt.lm_cx_scales_0;
    cx0.n_in = 2048;
    cx0.rows = rows;
    // Wave M3 (O-22c): Fused GPU0 partial argmax reduction + BAR2 push (cuts 1 kernel + 1 CsFence!)
    const bool ok = imma_u3_lmhead_argmax_half_prequant(
        rt.lm_w0_meta, cx0, rows, /*block_start=*/0, use_half, logical_n_out,
        rt.lm_partial0, rt.lm_scratch0, rt.lm_scratch0_bytes, st0, out_scale,
        rt.lm_partial1, rt.lm_seq_tx0, rt.lm_flag1);
    if (prev_dev != 0) cudaSetDevice(prev_dev);
    return ok;
}

bool sym_lmhead_run_gpu1(const ImmaU4DenseMeta& w_gpu1, const float* x_gpu1, int rows,
                         int logical_n_out, float out_scale, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* st1,
                         int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || rt.lm_w1_key != w_gpu1.base || !x_gpu1 || !out_likeliest || !scratch || !st1) return false;
    if (rows < 1 || rows > 8 || rt.lm_half_blocks < 1 || logical_n_out < 1 || w_gpu1.n_in != 2048 ||
        split_blocks_override < 0) return false;
    const int n_pad = (w_gpu1.n_out_padded > 0) ? w_gpu1.n_out_padded : w_gpu1.n_out;
    const int total_blocks = n_pad / 64;
    const int use_half = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    const int total_use = (split_blocks_override > 0) ? std::min(total_blocks, (logical_n_out + 63) / 64) : total_blocks;
    const int hi_blocks = total_use - use_half;
    if (use_half < 1 || use_half > rt.lm_half_blocks || hi_blocks < 1) return false;

    const size_t x_need = imma_compact_x_bytes(w_gpu1.n_in, rows);
    if (x_need == 0 || x_need >= scratch_bytes) return false;

    const size_t codes_b = imma_u4_align16(size_t(rows) * size_t(w_gpu1.n_in));
    auto* base = static_cast<uint8_t*>(scratch);
    auto* local_u32 = reinterpret_cast<uint32_t*>(base);
    auto* local_scales = reinterpret_cast<float*>(base + codes_b);
    ImmaCompactX cx{};
    cx.x_u32 = local_u32;
    cx.x_scales = local_scales;
    cx.x_sums = nullptr;
    cx.n_in = w_gpu1.n_in;
    cx.rows = rows;

    // Wave M3 (O-22c): Fused GPU1 Compact-U8 quantizer + coalesced 16B BAR2 push -> GPU0 (0 atomicAdd!)
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    if (rows == 1) {
        sym_quant_and_bar2_push_compact_x_kernel<false><<<1u, 256u, 0, s1>>>(
            x_gpu1, local_u32, local_scales, rt.lm_cx_u32_0, rt.lm_cx_scales_0, rt.lm_seq_tx1, rt.lm_flag0, 1);
    } else {
        sym_quant_and_bar2_push_compact_x_kernel<true><<<1u, 256u, 0, s1>>>(
            x_gpu1, local_u32, local_scales, rt.lm_cx_u32_0, rt.lm_cx_scales_0, rt.lm_seq_tx1, rt.lm_flag0, rows);
    }

    auto* rem_scratch = base + x_need;
    const size_t rem_bytes = scratch_bytes - x_need;
    return imma_u3_lmhead_argmax_half_merge_peer(
        w_gpu1, cx, rows, /*block_start=*/use_half, hi_blocks, logical_n_out,
        rt.lm_flag1, rt.lm_seq_rx1, rt.lm_partial1, out_likeliest,
        rem_scratch, rem_bytes, st1, out_scale);
}

void sym_lmhead_abort_gpu0_wait(void* st1) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || !st1) return;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    sym_bar2_abort_flag_kernel<<<1u, 32u, 0, s1>>>(rt.lm_seq_tx1, rt.lm_flag0);
    sym_wait_flag_backoff_kernel<<<1u, 32u, 0, s1>>>(rt.lm_flag1, rt.lm_seq_rx1, 0);
    (void)cudaStreamSynchronize(s1);
    if (prev_dev != 1) cudaSetDevice(prev_dev);
}
#endif // defined(__MUSA_BUILD__)

// Wave M4-E1: Zero-atomic, 0-LMEM multi-seq MTP eh_concat reading non-contiguous seq hn_ pointers.
__device__ __forceinline__ float sym_mtp_block_sum_256(float v, float* part) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = 0.0f;
    if (warp == 0) {
        s = (lane < 8) ? part[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    return part[0];
}

__global__ void __launch_bounds__(256)
sym_mtp_eh_concat_ptrs_kernel(const float* __restrict__ e, SymMtpHPtrs4 h_ptrs,
                              const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                              float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const float* er = e + size_t(t) * size_t(n_embd);
    const float* hr = h_ptrs.p[t] + size_t(c) * size_t(n_embd);
    const float* wh = w_hnorm + size_t(c) * size_t(n_embd);
    float* dst = eh_in + (size_t(t) * size_t(hc) + size_t(c)) * size_t(2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float sum_e = sym_mtp_block_sum_256(sse, part);
    __syncthreads(); // WAR barrier before reusing part[8] for ssh!
    const float sum_h = sym_mtp_block_sum_256(ssh, part);
    const float inv_e = rsqrtf(sum_e / float(n_embd) + eps);
    const float inv_h = rsqrtf(sum_h / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

bool sym_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs4 h_ptrs,
                            const float* w_enorm, const float* w_hnorm,
                            float* eh_in, int n_embd, int hc, int m, float eps,
                            void* stream) noexcept {
    if (!e || !w_enorm || !w_hnorm || !eh_in || n_embd <= 0 || hc <= 0 || m < 1 || m > 4) return false;
    for (int k = 0; k < m; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    sym_mtp_eh_concat_ptrs_kernel<<<unsigned(m * hc), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        e, h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return true;
}

__global__ void __launch_bounds__(256)
sym_mtp_eh_concat_dptrs_kernel(const float* __restrict__ e, const float* const* __restrict__ d_h_ptrs,
                               const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                               float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const float* er = e + size_t(t) * size_t(n_embd);
    const float* hr = d_h_ptrs[t] + size_t(c) * size_t(n_embd);
    const float* wh = w_hnorm + size_t(c) * size_t(n_embd);
    float* dst = eh_in + (size_t(t) * size_t(hc) + size_t(c)) * size_t(2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float sum_e = sym_mtp_block_sum_256(sse, part);
    __syncthreads(); // WAR barrier before reusing part[8] for ssh!
    const float sum_h = sym_mtp_block_sum_256(ssh, part);
    const float inv_e = rsqrtf(sum_e / float(n_embd) + eps);
    const float inv_h = rsqrtf(sum_h / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

// Called only by staging, after the actual stream passes the capture check.
static bool sym_pp_drbt_hptrs_buf(int sb, const float*** out_d, const float*** out_h) noexcept {
    auto& rt = sym_rt();
    if (!rt.d_drbt_hptrs[sb] || !rt.h_drbt_hptrs[sb] || !rt.ev_drbt_hptrs[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        const float** dp = nullptr;
        const float** hp = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&dp, 4u * sizeof(const float*)) != cudaSuccess || !dp ||
            cudaHostAlloc(&hp, 4u * sizeof(const float*), cudaHostAllocDefault) != cudaSuccess || !hp ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            if (ev) (void)cudaEventDestroy(ev);
            if (hp) (void)cudaFreeHost(hp);
            if (dp) (void)cudaFree(dp);
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.d_drbt_hptrs[sb] = dp;
        rt.h_drbt_hptrs[sb] = hp;
        rt.ev_drbt_hptrs[sb] = ev;
        rt.ev_drbt_hptrs_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    *out_d = rt.d_drbt_hptrs[sb];
    *out_h = rt.h_drbt_hptrs[sb];
    return true;
}

bool sym_pp_stage_drbt_hptrs(int slot, const SymMtpHPtrs4& h_ptrs, void* st1,
                             const float* const** out_d_ptrs) noexcept {
    if (!st1 || !out_d_ptrs || !sym_pp_is_ready()) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drbt_hptrs_unusable[sb]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drbt_hptrs_buf(sb, &dp, &hp)) return false;
    const auto event = rt.ev_drbt_hptrs[sb];
    if (rt.ev_drbt_hptrs_armed[sb]) {
        if (cudaEventSynchronize(event) != cudaSuccess) return false;
        rt.ev_drbt_hptrs_armed[sb] = false;
    }
    for (int k = 0; k < 4; ++k) hp[k] = h_ptrs.p[k];
    if (cudaMemcpyAsync(dp, hp, 4u * sizeof(const float*), cudaMemcpyHostToDevice, s1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(event, s1) != cudaSuccess) {
        // The copy can still read hp. Do not reuse this slot before teardown.
        rt.drbt_hptrs_unusable[sb] = true;
        return false;
    }
    rt.ev_drbt_hptrs_armed[sb] = true;
    *out_d_ptrs = dp;
    return true;
}

// Wave X9-B + Wave X21-C: 2-slot ping-pong 16-pointer device table staging for DRW2B / DRW2B_R16.
static bool sym_pp_drw2b_hptrs_buf(int sb, const float*** out_d, const float*** out_h) noexcept {
    auto& rt = sym_rt();
    if (!rt.d_drw2b_hptrs[sb] || !rt.h_drw2b_hptrs[sb] || !rt.ev_drw2b_hptrs[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        const float** dp = nullptr;
        const float** hp = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&dp, 16u * sizeof(const float*)) != cudaSuccess || !dp ||
            cudaHostAlloc(&hp, 16u * sizeof(const float*), cudaHostAllocDefault) != cudaSuccess || !hp ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            if (ev) (void)cudaEventDestroy(ev);
            if (hp) (void)cudaFreeHost(hp);
            if (dp) (void)cudaFree(dp);
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.d_drw2b_hptrs[sb] = dp;
        rt.h_drw2b_hptrs[sb] = hp;
        rt.ev_drw2b_hptrs[sb] = ev;
        rt.ev_drw2b_hptrs_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    *out_d = rt.d_drw2b_hptrs[sb];
    *out_h = rt.h_drw2b_hptrs[sb];
    return true;
}

static bool sym_pp_stage_drw2b_hptrs_impl(int slot, const float* const* src_ptrs, int count, int max_cap,
                                          void* st1, const float* const** out_d_ptrs) noexcept {
    if (!st1 || !src_ptrs || !out_d_ptrs || count < 1 || count > max_cap || !sym_pp_is_ready()) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_hptrs_unusable[sb]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drw2b_hptrs_buf(sb, &dp, &hp)) return false;
    const auto event = rt.ev_drw2b_hptrs[sb];
    if (rt.ev_drw2b_hptrs_armed[sb]) {
        if (cudaEventSynchronize(event) != cudaSuccess) return false;
        rt.ev_drw2b_hptrs_armed[sb] = false;
    }
    for (int k = 0; k < count; ++k) hp[k] = src_ptrs[k];
    for (int k = count; k < 16; ++k) hp[k] = nullptr;
    if (cudaMemcpyAsync(dp, hp, size_t(count) * sizeof(const float*), cudaMemcpyHostToDevice, s1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(event, s1) != cudaSuccess) {
        rt.drw2b_hptrs_unusable[sb] = true;
        return false;
    }
    rt.ev_drw2b_hptrs_armed[sb] = true;
    *out_d_ptrs = dp;
    return true;
}

bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& h_ptrs, int count, void* st1,
                              const float* const** out_d_ptrs) noexcept {
    return sym_pp_stage_drw2b_hptrs_impl(slot, h_ptrs.p, count, 8, st1, out_d_ptrs);
}

bool sym_pp_stage_drw2b_hptrs16(int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st1,
                                const float* const** out_d_ptrs) noexcept {
    return sym_pp_stage_drw2b_hptrs_impl(slot, h_ptrs.p, count, 16, st1, out_d_ptrs);
}

// Wave X35-B: Single contiguous 131456 B H2D staging (emb 131072B @ 0, at 256B @ 131072, hptrs16 128B @ 131328).
// Eliminates 2x MUSA DMA launch latency walls (~0.25-0.30 ms/beat) with strict 0-ULP and 16B alignment.
static constexpr size_t kDrw2bComboEmbOff   = 0u;
static constexpr size_t kDrw2bComboAtOff    = 16u * 2048u * sizeof(float);       // 131072 B
static constexpr size_t kDrw2bComboHptrsOff = kDrw2bComboAtOff + 16u * 2u * 8u;  // 131328 B
static constexpr size_t kDrw2bComboBytes    = kDrw2bComboHptrsOff + 16u * 8u;    // 131456 B

static bool sym_pp_drw2b_combo_ensure(int sb) noexcept {
    auto& rt = sym_rt();
    if (!rt.d_drw2b_combo[sb] || !rt.h_drw2b_combo[sb] || !rt.ev_drw2b_combo[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        uint8_t* dp = nullptr;
        uint8_t* hp = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&dp, kDrw2bComboBytes) != cudaSuccess || !dp ||
            cudaHostAlloc(&hp, kDrw2bComboBytes, cudaHostAllocDefault) != cudaSuccess || !hp ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            if (ev) (void)cudaEventDestroy(ev);
            if (hp) (void)cudaFreeHost(hp);
            if (dp) (void)cudaFree(dp);
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.d_drw2b_combo[sb] = dp;
        rt.h_drw2b_combo[sb] = hp;
        rt.ev_drw2b_combo[sb] = ev;
        rt.ev_drw2b_combo_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    return true;
}

float* sym_pp_drw2b_combo_begin(int slot) noexcept {
    if (!sym_pp_is_ready()) return nullptr;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_combo_unusable[sb]) return nullptr;
    if (!sym_pp_drw2b_combo_ensure(sb)) return nullptr;
    if (rt.ev_drw2b_combo_armed[sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_combo[sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        rt.ev_drw2b_combo_armed[sb] = false;
    }
    return reinterpret_cast<float*>(rt.h_drw2b_combo[sb] + kDrw2bComboEmbOff);
}

bool sym_pp_drw2b_combo_stage16(int slot, const SymMtpHPtrs16& h_ptrs, int count,
                                const int64_t* all_pos, const int64_t* all_turn, void* st1,
                                float** out_cur, long long** out_at,
                                const float* const** out_hptrs) noexcept {
    if (!st1 || !all_pos || !all_turn || !out_cur || !out_at || !out_hptrs ||
        count < 1 || count > 16 || !sym_pp_is_ready()) {
        return false;
    }
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (rt.drw2b_combo_unusable[sb]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (!rt.d_drw2b_combo[sb] || !rt.h_drw2b_combo[sb] || !rt.ev_drw2b_combo[sb]) return false;
    if (rt.ev_drw2b_combo_armed[sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_combo[sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        rt.ev_drw2b_combo_armed[sb] = false;
    }
    uint8_t* h_base = rt.h_drw2b_combo[sb];
    uint8_t* d_base = rt.d_drw2b_combo[sb];
    auto* h_at = reinterpret_cast<long long*>(h_base + kDrw2bComboAtOff);
    for (int i = 0; i < count; ++i) {
        h_at[2 * i] = static_cast<long long>(all_pos[i]);
        h_at[2 * i + 1] = static_cast<long long>(all_turn[i]);
    }
    auto* hp = reinterpret_cast<const float**>(h_base + kDrw2bComboHptrsOff);
    for (int k = 0; k < count; ++k) hp[k] = h_ptrs.p[k];
    for (int k = count; k < 16; ++k) hp[k] = nullptr;

    if (cudaMemcpyAsync(d_base, h_base, kDrw2bComboBytes, cudaMemcpyHostToDevice, s1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaEventRecord(rt.ev_drw2b_combo[sb], s1) != cudaSuccess) {
        (void)cudaGetLastError();
        rt.drw2b_combo_unusable[sb] = true;
        return false;
    }
    rt.ev_drw2b_combo_armed[sb] = true;
    *out_cur = reinterpret_cast<float*>(d_base + kDrw2bComboEmbOff);
    *out_at = reinterpret_cast<long long*>(d_base + kDrw2bComboAtOff);
    *out_hptrs = reinterpret_cast<const float* const*>(d_base + kDrw2bComboHptrsOff);
    return true;
}

bool sym_pp_drw2b_d2h_async(int slot, void* h_dst, const void* d_dst, size_t bytes, void* st1) noexcept {
    if (!st1 || !h_dst || !d_dst || bytes == 0u || !sym_pp_is_ready()) return false;
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (!rt.dma_st[1]) return false;
    cudaStream_t s1 = static_cast<cudaStream_t>(st1);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s1, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (!rt.ev_drw2b_d2h_ready[sb] || !rt.ev_drw2b_d2h_done[sb]) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(1);
        cudaEvent_t er = rt.ev_drw2b_d2h_ready[sb];
        cudaEvent_t ed = rt.ev_drw2b_d2h_done[sb];
        bool ok = true;
        if (!er && cudaEventCreateWithFlags(&er, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (ok && !ed && cudaEventCreateWithFlags(&ed, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!ok || !er || !ed) {
            (void)cudaGetLastError();
            if (er && !rt.ev_drw2b_d2h_ready[sb]) (void)cudaEventDestroy(er);
            if (ed && !rt.ev_drw2b_d2h_done[sb]) (void)cudaEventDestroy(ed);
            if (prev_dev != 1) cudaSetDevice(prev_dev);
            return false;
        }
        rt.ev_drw2b_d2h_ready[sb] = er;
        rt.ev_drw2b_d2h_done[sb] = ed;
        rt.ev_drw2b_d2h_armed[sb] = false;
        if (prev_dev != 1) cudaSetDevice(prev_dev);
    }
    if (rt.ev_drw2b_d2h_armed[sb]) {
        if (cudaEventSynchronize(rt.ev_drw2b_d2h_done[sb]) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        rt.ev_drw2b_d2h_armed[sb] = false;
    }
    if (cudaEventRecord(rt.ev_drw2b_d2h_ready[sb], s1) != cudaSuccess ||
        cudaStreamWaitEvent(rt.dma_st[1], rt.ev_drw2b_d2h_ready[sb], 0) != cudaSuccess ||
        cudaMemcpyAsync(h_dst, d_dst, bytes, cudaMemcpyDeviceToHost, rt.dma_st[1]) != cudaSuccess ||
        cudaEventRecord(rt.ev_drw2b_d2h_done[sb], rt.dma_st[1]) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    rt.ev_drw2b_d2h_armed[sb] = true;
    return true;
}

bool sym_pp_drw2b_d2h_wait(int slot) noexcept {
    const int sb = slot & 1;
    auto& rt = sym_rt();
    if (!rt.ev_drw2b_d2h_armed[sb]) return true;
    if (!rt.ev_drw2b_d2h_done[sb]) {
        rt.ev_drw2b_d2h_armed[sb] = false;
        return false;
    }
    const cudaError_t err = cudaEventSynchronize(rt.ev_drw2b_d2h_done[sb]);
    rt.ev_drw2b_d2h_armed[sb] = false;
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

