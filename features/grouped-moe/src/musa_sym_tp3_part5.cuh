// ============================================================================
// 8. 2-Bank Split-Phase Ping-Pong Host Wrappers
// ============================================================================

static inline void sym_tp3_select_src3(const SymTp3Runtime& rt, int rank, int bank,
                                       const uint32_t*& s0_0, const uint32_t*& s0_1,
                                       const uint32_t*& s1_0, const uint32_t*& s1_1,
                                       const uint32_t*& s2_0, const uint32_t*& s2_1) noexcept {
    s0_0 = (rank == 0) ? rt.local_buf_d[0][bank][0] : rt.tx_buf_d[rank][0][bank][0];
    s0_1 = (rank == 0) ? rt.local_buf_d[0][bank][1] : rt.tx_buf_d[rank][0][bank][1];
    s1_0 = (rank == 1) ? rt.local_buf_d[1][bank][0] : rt.tx_buf_d[rank][1][bank][0];
    s1_1 = (rank == 1) ? rt.local_buf_d[1][bank][1] : rt.tx_buf_d[rank][1][bank][1];
    s2_0 = (rank == 2) ? rt.local_buf_d[2][bank][0] : rt.tx_buf_d[rank][2][bank][0];
    s2_1 = (rank == 2) ? rt.local_buf_d[2][bank][1] : rt.tx_buf_d[rank][2][bank][1];
}

bool sym_tp3_push_attn_ar(int rank, int bank, const float* block_out, int rows, void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !block_out || !stream || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    sym_tp3_push_attn_ar_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        block_out,
        rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
        rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
        rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
        rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], rows);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_attn_inplace(int rank, int bank, float* buf, int rows, void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !buf || !stream || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const uint32_t *s0_0, *s0_1, *s1_0, *s1_1, *s2_0, *s2_1;
    sym_tp3_select_src3(rt, rank, bank, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1);
    hipStream_t st = static_cast<hipStream_t>(stream);
    sym_tp3_wait_reduce_inplace_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        buf, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
        rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
        rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
        rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows);
    return hipGetLastError() == hipSuccess;
}

static bool sym_tp3_wait_reduce_gr_prep_common(int rank, int bank,
                                               float* r_io,
                                               const float* inject,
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
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !r_io || !inject || !w_norm || !gr_xn || !seg_u32 ||
        !seg_sc || !seg_gsum || !seg_xsum || !stream || rows < 1 || rows > kSymTp3MaxRows ||
        (group_size != 64 && group_size != 128)) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const uint32_t *s0_0, *s0_1, *s1_0, *s1_1, *s2_0, *s2_1;
    sym_tp3_select_src3(rt, rank, bank, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (group_size == 64) {
        sym_tp3_wait_reduce_gr_prep_fp16_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
            r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
            rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
            rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
            rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows, eps);
    } else {
        sym_tp3_wait_reduce_gr_prep_fp16_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
            r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
            rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
            rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
            rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], rows, eps);
    }
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_attn_gr_prep(int rank, int bank,
                                      float* r_io,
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
    return sym_tp3_wait_reduce_gr_prep_common(
        rank, bank, r_io, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        group_size, rows, eps, stream);
}

bool sym_tp3_push_moe_combine_ar(int rank, int bank, bool run_shared,
                                 const float* fo_partial,
                                 const float* sg,
                                 const float* d_buf,
                                 const float* wts,
                                 const int32_t* ids,
                                 int n_used,
                                 int rows,
                                 void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !d_buf || !wts || !ids || !stream ||
        n_used < 1 || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    if (run_shared && (!fo_partial || !sg)) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    sym_tp3_push_moe_combine_ar_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        run_shared ? 1 : 0, fo_partial, sg, d_buf, wts, ids,
        rt.tx_buf_d[rank][rank][bank][0], rt.tx_buf_d[rank][rank][bank][1],
        rt.local_buf_d[rank][bank][0], rt.local_buf_d[rank][bank][1],
        rt.tx_flag_d[rank][rank][bank][0], rt.tx_flag_d[rank][rank][bank][1],
        rt.push_seq_d[rank][bank], rt.push_done_d[rank][bank], n_used, rows);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_moe_gr_write(int rank, int bank,
                                      float* r_io,
                                      const float* inject,
                                      float* tap_out,
                                      int64_t tap_stride,
                                      int hc,
                                      int rows,
                                      void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        bank < 0 || bank >= kSymTp3Banks || !r_io || !inject || !stream ||
        hc < 1 || rows < 1 || rows > kSymTp3MaxRows) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const uint32_t *s0_0, *s0_1, *s1_0, *s1_1, *s2_0, *s2_1;
    sym_tp3_select_src3(rt, rank, bank, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1);
    hipStream_t st = static_cast<hipStream_t>(stream);
    sym_tp3_wait_reduce_gr_write_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
        r_io, inject, tap_out, tap_stride, s0_0, s0_1, s1_0, s1_1, s2_0, s2_1,
        rt.tx_flag_d[rank][pa][bank][0], rt.tx_flag_d[rank][pa][bank][1],
        rt.tx_flag_d[rank][pb][bank][0], rt.tx_flag_d[rank][pb][bank][1],
        rt.wait_seq_d[rank][bank], rt.wait_done_d[rank][bank], hc, rows);
    return hipGetLastError() == hipSuccess;
}

bool sym_tp3_wait_reduce_moe_gr_prep(int rank, int bank,
                                     float* r_io,
                                     const float* inject,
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
    return sym_tp3_wait_reduce_gr_prep_common(
        rank, bank, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        group_size, rows, eps, stream);
}

bool sym_tp3_lmhead_reduce_merge(int rank,
                                 const float* d_bmax,
                                 const int32_t* d_bidx,
                                 const float* d_bsum,
                                 int num_blocks,
                                 int rows,
                                 const SymTp3VocabLayout& vocab,
                                 void* out_likeliest,
                                 void* stream) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (!d_bmax || !d_bidx || !d_bsum || !stream || num_blocks < 1 ||
        rows < 1 || rows > kSymTp3LmMaxRows || !vocab.valid()) {
        return false;
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    sym_tp3_lmhead_reduce_merge_perrow_kernel<<<unsigned(rows), 256u, 0, st>>>(
        d_bmax, d_bidx, d_bsum, num_blocks, rows, rank,
        vocab.local_draft[rank], vocab.draft_start[rank], vocab.tail_start[rank],
        rt.lm_buf_d[rank][rank][0], rt.lm_buf_d[rank][rank][1],
        rt.lm_buf_d[rank][0][0], rt.lm_buf_d[rank][0][1],
        rt.lm_buf_d[rank][1][0], rt.lm_buf_d[rank][1][1],
        rt.lm_buf_d[rank][2][0], rt.lm_buf_d[rank][2][1],
        rt.lm_flag_d[rank][rank][0], rt.lm_flag_d[rank][rank][1],
        rt.lm_flag_d[rank][pa][0], rt.lm_flag_d[rank][pa][1],
        rt.lm_flag_d[rank][pb][0], rt.lm_flag_d[rank][pb][1],
        rt.lm_seq_d[rank], rt.lm_done_d[rank],
        static_cast<U3LikeliestOut*>(out_likeliest));
    return hipGetLastError() == hipSuccess;
}

__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_sum_local_skip_neg_kernel(const float* __restrict__ d_buf,
                                      const int32_t* __restrict__ ids,
                                      const float* __restrict__ wts,
                                      float* __restrict__ fo_inout,
                                      int n_embd, int n_used, int rows) {
    const int row = int(blockIdx.y);
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (row >= rows || j >= n_embd) return;
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    float acc = fo_inout[size_t(row) * size_t(n_embd) + size_t(j)];
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            acc += row_wts[k] * d_buf[size_t(row * n_used + k) * size_t(n_embd) + size_t(j)];
        }
    }
    fo_inout[size_t(row) * size_t(n_embd) + size_t(j)] = acc;
}

// Full-CU pre-reduction kernel for n_embd == kSymTp3MaxDim (2048 = 512 float4/row).
// 1 block per row, 256 threads, 2 float4/thread; uses size_t indexing and skips eid < 0.

bool sym_tp3_moe_sum_allreduce_f32(int rank,
                                   const float* d_buf, const int32_t* ids, const float* wts,
                                   float* fo_inout, int n_embd, int n_used, int rows,
                                   void* stream, int layer) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World ||
        !d_buf || !ids || !wts || !fo_inout || !stream) return false;
    if (n_embd != kSymTp3MaxDim || n_used < 1 || rows < 1) return false;
    if (!rt.p2p_active && fo_inout && d_buf && ids && wts && stream) {
        sym_tp3_kl_ar_local_probe(rank, layer, "plain_f32", fo_inout, d_buf, ids, wts, n_used, rows, n_embd, static_cast<hipStream_t>(stream));
    }
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    const bool use_pf_tiktok = rt.p2p_active;
    for (int at = 0; at < rows; at += pf_max_rows) {
        if (use_pf_tiktok && (rows - at > pf_max_rows)) {
            const int m0 = pf_max_rows;
            const int rem1 = rows - (at + pf_max_rows);
            const int m1 = (rem1 < pf_max_rows) ? rem1 : pf_max_rows;
            if (m1 > kSymTp3MaxRows) {
                const float* d0 = d_buf + size_t(at) * size_t(n_used) * size_t(n_embd);
                const int32_t* id0 = ids + size_t(at) * size_t(n_used);
                const float* wt0 = wts + size_t(at) * size_t(n_used);
                float* fo0 = fo_inout + size_t(at) * size_t(n_embd);
                const int at1 = at + m0;
                const float* d1 = d_buf + size_t(at1) * size_t(n_used) * size_t(n_embd);
                const int32_t* id1 = ids + size_t(at1) * size_t(n_used);
                const float* wt1 = wts + size_t(at1) * size_t(n_used);
                float* fo1 = fo_inout + size_t(at1) * size_t(n_embd);
                if (!sym_tp3_push_bulk_fp16(rank, fo0, m0, n_embd, 0u, stream, d0, id0, wt0, n_used)) return false;
                if (!sym_tp3_push_bulk_fp16(rank, fo1, m1, n_embd, 1u, stream, d1, id1, wt1, n_used)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo0, m0, n_embd, 0u, 0u, stream)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo1, m1, n_embd, 1u, 2u, stream)) return false;
                at += pf_max_rows;
                continue;
            }
        }
        const int m = (rows - at < pf_max_rows) ? (rows - at) : pf_max_rows;
        const float* d_chunk = d_buf + size_t(at) * size_t(n_used) * size_t(n_embd);
        const int32_t* ids_chunk = ids + size_t(at) * size_t(n_used);
        const float* wts_chunk = wts + size_t(at) * size_t(n_used);
        float* fo_chunk = fo_inout + size_t(at) * size_t(n_embd);
        if (m > kSymTp3MaxRows) {
            if (use_pf_tiktok && m >= 256) {
                const int m0 = m / 2;
                const int m1 = m - m0;
                const float* d1 = d_chunk + size_t(m0) * size_t(n_used) * size_t(n_embd);
                const int32_t* id1 = ids_chunk + size_t(m0) * size_t(n_used);
                const float* wt1 = wts_chunk + size_t(m0) * size_t(n_used);
                float* fo1 = fo_chunk + size_t(m0) * size_t(n_embd);
                if (!sym_tp3_push_bulk_fp16(rank, fo_chunk, m0, n_embd, 0u, stream, d_chunk, ids_chunk, wts_chunk, n_used)) return false;
                if (!sym_tp3_push_bulk_fp16(rank, fo1, m1, n_embd, 1u, stream, d1, id1, wt1, n_used)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo_chunk, m0, n_embd, 0u, 0u, stream)) return false;
                if (!sym_tp3_wait_reduce_bulk_fp16(rank, fo1, m1, n_embd, 1u, 2u, stream)) return false;
                continue;
            }
            constexpr unsigned pf_ctas = kSymTp3PrefillCtas;
            const int n_vec8 = m * (n_embd >> 3);
            launch_sym_tp3_bulk_fp16<true>(pf_ctas, st,
                rank, fo_chunk, rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                d_chunk, ids_chunk, wts_chunk, n_used);
            if (hipGetLastError() != hipSuccess) return false;
        } else {
            const dim3 g(unsigned((n_embd + 255) / 256), unsigned(m));
            sym_tp3_moe_sum_local_skip_neg_kernel<<<g, 256u, 0, st>>>(
                d_chunk, ids_chunk, wts_chunk, fo_chunk, n_embd, n_used, m);
            if (hipGetLastError() != hipSuccess) return false;
            if (!sym_tp3_allreduce_inplace_impl(rank, fo_chunk, m, n_embd, stream, 2)) return false;
        }
    }
    return true;
}

bool sym_tp3_filter_experts_mod3(int32_t* ids, float* wts, int total, int target_rem, void* stream) noexcept {
    if (!ids || !wts || !stream || total <= 0 || target_rem < 0 || target_rem >= kSymTp3World) return false;
    const unsigned blocks = unsigned((total + 255) / 256);
    sym_tp3_filter_experts_mod3_kernel<<<blocks, 256u, 0, static_cast<hipStream_t>(stream)>>>(
        ids, wts, total, target_rem);
    return hipGetLastError() == hipSuccess;
}


// ============================================================================
// Wave A: 0-ULP Split-Column GDN Step Sigmoid for Prefill (COLS=8)
// Replicated verbatim from third_party/upstream/engine/src/poly/kernels.cu:
//   :33, :48-64, :83, :2940-2942, :3105-3127, :3195-3261, :3284-3294, :5517-5555
// Only changes the number of warp-columns per CTA (COLS in {4, 8, 16}) so every
// (h, j, lane) executes the exact same IEEE FP32 __fmaf_rn/__fmul_rn/__fsub_rn order.
// ============================================================================

namespace {

constexpr int kGdnWarp = 32;


__device__ __forceinline__ float gdn_warp_sum(float x) {
#pragma unroll
    for (int o = kGdnWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, kGdnWarp);
    return x;
}

__device__ __forceinline__ float gdn_block_sum(float x, float* part) {
    x = gdn_warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / kGdnWarp; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float* gdn_snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    return row < 32 && (snaps >> row & 1u) ? snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride : nullptr;
}

