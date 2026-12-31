template <int G>
__global__ void __launch_bounds__(256, 12)
sym_tp3_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel(int rank,
                                                           int run_shared,
                                                           float* __restrict__ r_io,
                                                           const float* __restrict__ fo_partial,
                                                           const float* __restrict__ sg,
                                                           const float* __restrict__ d_buf,
                                                           const float* __restrict__ wts,
                                                           const int32_t* __restrict__ ids,
                                                           const float* __restrict__ inject,
                                                           const float* __restrict__ w_norm,
                                                           float* __restrict__ gr_xn,
                                                           uint32_t* __restrict__ seg_u32,
                                                           float* __restrict__ seg_sc,
                                                           float* __restrict__ seg_gsum,
                                                           int32_t* __restrict__ seg_xsum,
                                                           uint32_t* __restrict__ my_tx0,
                                                           uint32_t* __restrict__ my_tx1,
                                                           const uint32_t* __restrict__ peer_a_tx0,
                                                           const uint32_t* __restrict__ peer_a_tx1,
                                                           const uint32_t* __restrict__ peer_b_tx0,
                                                           const uint32_t* __restrict__ peer_b_tx1,
                                                           volatile uint32_t* my_flag0,
                                                           volatile uint32_t* my_flag1,
                                                           volatile uint32_t* peer_a_flag0,
                                                           volatile uint32_t* peer_a_flag1,
                                                           volatile uint32_t* peer_b_flag0,
                                                           volatile uint32_t* peer_b_flag1,
                                                           uint32_t* __restrict__ local_seq,
                                                           uint32_t* __restrict__ local_done_cnt,
                                                           int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 my_pk = sym_tp3_pack_f4x2_to_h8(out0, out1);
    dst_my[idx8] = my_pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
    __syncthreads();

    float4 m0, m1, a0, a1, b0, b1;
    sym_tp3_unpack_h8_to_f4x2(my_pk, m0, m1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + idx8), a0, a1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + idx8), b0, b1);

    float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
    sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
    sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// ============================================================================
// 5. 2-Bank Split-Phase Ping-Pong Kernels (Non-blocking Push + WaitReduce)
//    Zero deadlock by construction; Bank 0 and Bank 1 carry fully disjoint
//    mailboxes, flags, push_seq, and wait_seq counters (100% hipGraph safe).
// ============================================================================

// 5A-FP16: Non-blocking Push Attn AR (0 spin, returns immediately after releasing per-row flag).
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_attn_ar_fp16_kernel(const float* __restrict__ block_out,
                                 uint32_t* __restrict__ my_tx0,
                                 uint32_t* __restrict__ my_tx1,
                                 uint32_t* __restrict__ my_local0,
                                 uint32_t* __restrict__ my_local1,
                                 volatile uint32_t* my_flag0,
                                 volatile uint32_t* my_flag1,
                                 uint32_t* __restrict__ push_seq,
                                 uint32_t* __restrict__ push_done_cnt,
                                 int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*push_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_tx = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ dst_loc = reinterpret_cast<uint4*>(slot ? my_local1 : my_local0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 pk = sym_tp3_pack_f4x2_to_h8(bo4[idx8 * 2u], bo4[idx8 * 2u + 1u]);
    dst_tx[idx8] = pk;
    if (dst_loc) dst_loc[idx8] = pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + size_t(row) * size_t(kSymTp3FlagStride), seq);
        sym_tp3_advance_seq_last_cta(push_seq, push_done_cnt, seq, uint32_t(rows));
    }
}

// 5B-FP16: Non-blocking Push MoE Combine AR (skips ids<0 and !run_shared).
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_moe_combine_ar_fp16_kernel(int run_shared,
                                        const float* __restrict__ fo_partial,
                                        const float* __restrict__ sg,
                                        const float* __restrict__ d_buf,
                                        const float* __restrict__ wts,
                                        const int32_t* __restrict__ ids,
                                        uint32_t* __restrict__ my_tx0,
                                        uint32_t* __restrict__ my_tx1,
                                        uint32_t* __restrict__ my_local0,
                                        uint32_t* __restrict__ my_local1,
                                        volatile uint32_t* my_flag0,
                                        volatile uint32_t* my_flag1,
                                        uint32_t* __restrict__ push_seq,
                                        uint32_t* __restrict__ push_done_cnt,
                                        int n_used, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*push_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_tx = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ dst_loc = reinterpret_cast<uint4*>(slot ? my_local1 : my_local0);

    float4 out0, out1;
    sym_tp3_moe_combine_local_f4x2(row, tid, run_shared, fo_partial, sg, d_buf, wts, ids, n_used, out0, out1);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 pk = sym_tp3_pack_f4x2_to_h8(out0, out1);
    dst_tx[idx8] = pk;
    if (dst_loc) dst_loc[idx8] = pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + size_t(row) * size_t(kSymTp3FlagStride), seq);
        sym_tp3_advance_seq_last_cta(push_seq, push_done_cnt, seq, uint32_t(rows));
    }
}

// 5C-FP16: Split-Phase WaitReduce -> Inplace buf (strict (v0+v1)+v2).
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_inplace_fp16_kernel(float* __restrict__ buf,
                                        const uint32_t* __restrict__ src0_s0,
                                        const uint32_t* __restrict__ src0_s1,
                                        const uint32_t* __restrict__ src1_s0,
                                        const uint32_t* __restrict__ src1_s1,
                                        const uint32_t* __restrict__ src2_s0,
                                        const uint32_t* __restrict__ src2_s1,
                                        volatile uint32_t* pflag_a0,
                                        volatile uint32_t* pflag_a1,
                                        volatile uint32_t* pflag_b0,
                                        volatile uint32_t* pflag_b1,
                                        uint32_t* __restrict__ wait_seq,
                                        uint32_t* __restrict__ wait_done_cnt,
                                        int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(slot ? src0_s1 : src0_s0);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(slot ? src1_s1 : src1_s0);
    const uint4* __restrict__ s2 = reinterpret_cast<const uint4*>(slot ? src2_s1 : src2_s0);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s0 + idx8), v0_0, v0_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s1 + idx8), v1_0, v1_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s2 + idx8), v2_0, v2_1);

    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    io[idx8 * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    io[idx8 * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// 5D-FP16: Split-Phase WaitReduce -> GR Residual Write [+ tap_out].
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_gr_write_fp16_kernel(float* __restrict__ r_io,
                                         const float* __restrict__ inject,
                                         float* __restrict__ tap_out,
                                         int64_t tap_stride,
                                         const uint32_t* __restrict__ src0_s0,
                                         const uint32_t* __restrict__ src0_s1,
                                         const uint32_t* __restrict__ src1_s0,
                                         const uint32_t* __restrict__ src1_s1,
                                         const uint32_t* __restrict__ src2_s0,
                                         const uint32_t* __restrict__ src2_s1,
                                         volatile uint32_t* pflag_a0,
                                         volatile uint32_t* pflag_a1,
                                         volatile uint32_t* pflag_b0,
                                         volatile uint32_t* pflag_b1,
                                         uint32_t* __restrict__ wait_seq,
                                         uint32_t* __restrict__ wait_done_cnt,
                                         int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(slot ? src0_s1 : src0_s0);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(slot ? src1_s1 : src1_s0);
    const uint4* __restrict__ s2 = reinterpret_cast<const uint4*>(slot ? src2_s1 : src2_s0);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s0 + idx8), v0_0, v0_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s1 + idx8), v1_0, v1_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s2 + idx8), v2_0, v2_1);

    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_write_only(tot0, tot1, r_io, inject, tap_out, tap_stride, hc, row, tid);
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// 5E-FP16: Split-Phase WaitReduce -> GR Residual Update + 4-Stream GR-Prep (shared by Attn & MoE).
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_gr_prep_fp16_kernel(float* __restrict__ r_io,
                                        const float* __restrict__ inject,
                                        const float* __restrict__ w_norm,
                                        float* __restrict__ gr_xn,
                                        uint32_t* __restrict__ seg_u32,
                                        float* __restrict__ seg_sc,
                                        float* __restrict__ seg_gsum,
                                        int32_t* __restrict__ seg_xsum,
                                        const uint32_t* __restrict__ src0_s0,
                                        const uint32_t* __restrict__ src0_s1,
                                        const uint32_t* __restrict__ src1_s0,
                                        const uint32_t* __restrict__ src1_s1,
                                        const uint32_t* __restrict__ src2_s0,
                                        const uint32_t* __restrict__ src2_s1,
                                        volatile uint32_t* pflag_a0,
                                        volatile uint32_t* pflag_a1,
                                        volatile uint32_t* pflag_b0,
                                        volatile uint32_t* pflag_b1,
                                        uint32_t* __restrict__ wait_seq,
                                        uint32_t* __restrict__ wait_done_cnt,
                                        int rows, float eps) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ float s_gw[4];

    const uint32_t seq = (*wait_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp3FlagStride);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);
    }
    __syncthreads();

    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(slot ? src0_s1 : src0_s0);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(slot ? src1_s1 : src1_s0);
    const uint4* __restrict__ s2 = reinterpret_cast<const uint4*>(slot ? src2_s1 : src2_s0);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);

    float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1;
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s0 + idx8), v0_0, v0_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s1 + idx8), v1_0, v1_1);
    sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(s2 + idx8), v2_0, v2_1);

    const float4 tot0 = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
    const float4 tot1 = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);

    sym_tp3_apply_gr_residual_and_prep<G>(
        tot0, tot1, r_io, inject, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(wait_seq, wait_done_cnt, seq, uint32_t(rows));
}

// ============================================================================
// 6. 3-Way LM-Head Partial Argmax Merge (tie -> smallest global_tok) & Mod-3 Filter
// ============================================================================

__device__ __forceinline__ void sym_tp3_load_lm_partial(
    const SymTp3LmPartial* ptr, float& out_max, int32_t& out_tok, float& out_sum) {
    const uint4 u = sym_tp3_ld_vol_u4(ptr);
    __builtin_memcpy(&out_max, &u.x, sizeof(out_max));
    __builtin_memcpy(&out_tok, &u.y, sizeof(out_tok));
    __builtin_memcpy(&out_sum, &u.z, sizeof(out_sum));
}

__global__ void __launch_bounds__(256, 4)
sym_tp3_lmhead_reduce_merge_perrow_kernel(const float* __restrict__ d_bmax,
                                          const int32_t* __restrict__ d_bidx,
                                          const float* __restrict__ d_bsum,
                                          int num_blocks,
                                          int rows,
                                          int rank,
                                          int local_draft,
                                          int draft_start,
                                          int tail_start,
                                          SymTp3LmPartial* __restrict__ my_tx0,
                                          SymTp3LmPartial* __restrict__ my_tx1,
                                          const SymTp3LmPartial* __restrict__ src0_s0,
                                          const SymTp3LmPartial* __restrict__ src0_s1,
                                          const SymTp3LmPartial* __restrict__ src1_s0,
                                          const SymTp3LmPartial* __restrict__ src1_s1,
                                          const SymTp3LmPartial* __restrict__ src2_s0,
                                          const SymTp3LmPartial* __restrict__ src2_s1,
                                          volatile uint32_t* my_flag0,
                                          volatile uint32_t* my_flag1,
                                          volatile uint32_t* pflag_a0,
                                          volatile uint32_t* pflag_a1,
                                          volatile uint32_t* pflag_b0,
                                          volatile uint32_t* pflag_b1,
                                          uint32_t* __restrict__ local_seq,
                                          uint32_t* __restrict__ local_done_cnt,
                                          U3LikeliestOut* __restrict__ out_likeliest) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;

    __shared__ float s_m[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_s[8];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;

    const float* bm = d_bmax + size_t(r) * size_t(num_blocks);
    const int32_t* bi = d_bidx + size_t(r) * size_t(num_blocks);
    const float* bs = d_bsum + size_t(r) * size_t(num_blocks);

    float m = -3.402823466e+38f;
    int32_t idx = 0x7fffffff;
    float s = 0.0f;
    for (int b = tid; b < num_blocks; b += 256) {
        const float mb = bm[b];
        const float sb = bs[b];
        if (sb > 0.0f || mb > -3.0e+38f) {
            const int32_t lb = bi[b];
            const int32_t gb = (lb < local_draft) ? (draft_start + lb) : (tail_start + (lb - local_draft));
            const float mx = fmaxf(m, mb);
            const float ns = (s > 0.0f ? s * __expf(m - mx) : 0.0f) +
                             (sb > 0.0f ? sb * __expf(mb - mx) : 0.0f);
            if (mb > m || (mb == m && gb < idx)) {
                idx = gb;
            }
            m = mx;
            s = ns;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float mp = __shfl_xor(m, off, 32);
        const int32_t ip = __shfl_xor(idx, off, 32);
        const float sp = __shfl_xor(s, off, 32);
        const float mx = fmaxf(m, mp);
        const float ns = (s > 0.0f ? s * __expf(m - mx) : 0.0f) +
                         (sp > 0.0f ? sp * __expf(mp - mx) : 0.0f);
        if (mp > m || (mp == m && ip < idx)) {
            idx = ip;
        }
        m = mx;
        s = ns;
    }
    if (lane == 0) {
        s_m[wid] = m;
        s_i[wid] = idx;
        s_s[wid] = s;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = s_m[0];
        int32_t fi = s_i[0];
        float fs = s_s[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float mw = s_m[w];
            const int32_t iw = s_i[w];
            const float sw = s_s[w];
            const float mx = fmaxf(fm, mw);
            const float ns = (fs > 0.0f ? fs * __expf(fm - mx) : 0.0f) +
                             (sw > 0.0f ? sw * __expf(mw - mx) : 0.0f);
            if (mw > fm || (mw == fm && iw < fi)) {
                fi = iw;
            }
            fm = mx;
            fs = ns;
        }
        const SymTp3LmPartial mine{fm, fi, fs, 0u};
        SymTp3LmPartial* __restrict__ dst_my = slot ? my_tx1 : my_tx0;
        dst_my[r] = mine;
        __threadfence_system();
        const size_t f_off = size_t(r) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_a1 : pflag_a0) + f_off, seq);
        sym_tp3_wait_flag_backoff((slot ? pflag_b1 : pflag_b0) + f_off, seq);

        if (out_likeliest) {
            const SymTp3LmPartial* p0_ptr = (slot ? src0_s1 : src0_s0) + r;
            const SymTp3LmPartial* p1_ptr = (slot ? src1_s1 : src1_s0) + r;
            const SymTp3LmPartial* p2_ptr = (slot ? src2_s1 : src2_s0) + r;
            float m0, s0, m1, s1, m2, s2;
            int32_t i0, i1, i2;
            if (rank == 0) {
                m0 = mine.max_val; i0 = mine.global_tok; s0 = mine.sum_exp;
                sym_tp3_load_lm_partial(p1_ptr, m1, i1, s1);
                sym_tp3_load_lm_partial(p2_ptr, m2, i2, s2);
            } else if (rank == 1) {
                sym_tp3_load_lm_partial(p0_ptr, m0, i0, s0);
                m1 = mine.max_val; i1 = mine.global_tok; s1 = mine.sum_exp;
                sym_tp3_load_lm_partial(p2_ptr, m2, i2, s2);
            } else {
                sym_tp3_load_lm_partial(p0_ptr, m0, i0, s0);
                sym_tp3_load_lm_partial(p1_ptr, m1, i1, s1);
                m2 = mine.max_val; i2 = mine.global_tok; s2 = mine.sum_exp;
            }
            const float mx = fmaxf(fmaxf(m0, m1), m2);
            const float e0 = (s0 > 0.0f) ? (s0 * __expf(m0 - mx)) : 0.0f;
            const float e1 = (s1 > 0.0f) ? (s1 * __expf(m1 - mx)) : 0.0f;
            const float e2 = (s2 > 0.0f) ? (s2 * __expf(m2 - mx)) : 0.0f;
            const float s_tot = sym_tp3_sum3_exact(e0, e1, e2);

            float bm_f = m0;
            int32_t bi_f = i0;
            if (m1 > bm_f || (m1 == bm_f && i1 < bi_f)) { bm_f = m1; bi_f = i1; }
            if (m2 > bm_f || (m2 == bm_f && i2 < bi_f)) { bm_f = m2; bi_f = i2; }
            out_likeliest[r].token = bi_f;
            out_likeliest[r].prob = (s_tot > 0.0f) ? (1.0f / s_tot) : 0.0f;
        }
        sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
    }
}

__global__ void __launch_bounds__(256, 4)
sym_tp3_filter_experts_mod3_kernel(int32_t* __restrict__ ids,
                                   float* __restrict__ wts,
                                   int total,
                                   int target_rem) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total) return;
    const int32_t eid = ids[i];
    if (eid < 0 || (eid % 3) != target_rem) {
        ids[i] = -1;
        wts[i] = 0.0f;
    }
}

} // namespace

