template <bool NOFENCE = false, bool NO_LOCAL = false, bool QUANT_XN = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_bulk_fp16_gr_norm_p2p_kernel(int rank,
                                           float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inject,
                                           const float* __restrict__ w_norm,
                                           float* __restrict__ gr_xn,
                                           uint32_t* __restrict__ my_local,
                                           uint32_t* __restrict__ peer_a_rx0,
                                           uint32_t* __restrict__ peer_a_rx1,
                                           uint32_t* __restrict__ peer_b_rx0,
                                           uint32_t* __restrict__ peer_b_rx1,
                                           const uint32_t* __restrict__ my_rx_from_a0,
                                           const uint32_t* __restrict__ my_rx_from_a1,
                                           const uint32_t* __restrict__ my_rx_from_b0,
                                           const uint32_t* __restrict__ my_rx_from_b1,
                                           volatile uint32_t* peer_a_flag0,
                                           volatile uint32_t* peer_a_flag1,
                                           volatile uint32_t* peer_b_flag0,
                                           volatile uint32_t* peer_b_flag1,
                                           volatile uint32_t* my_flag_from_a0,
                                           volatile uint32_t* my_flag_from_a1,
                                           volatile uint32_t* my_flag_from_b0,
                                           volatile uint32_t* my_flag_from_b1,
                                           volatile uint32_t* my_ack_from_a0,
                                           volatile uint32_t* my_ack_from_a1,
                                           volatile uint32_t* my_ack_from_b0,
                                           volatile uint32_t* my_ack_from_b1,
                                           volatile uint32_t* peer_a_ack0,
                                           volatile uint32_t* peer_a_ack1,
                                           volatile uint32_t* peer_b_ack0,
                                           volatile uint32_t* peer_b_ack1,
                                           uint32_t* __restrict__ local_seq,
                                           uint32_t* __restrict__ local_done_cnt,
                                           int rows,
                                           float eps,
                                           uint32_t* __restrict__ x_u32_out,
                                           float* __restrict__ x_scales,
                                           uint32_t* __restrict__ x_sums) {
    __shared__ float s_tot[2048];
    __shared__ float s_a[256];
    __shared__ float s_inv;
    __shared__ float s_gw[4];
    __shared__ float s_qmax[8];
    __shared__ uint32_t s_qsum[8];

    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t wait_seq = (seq > 2u) ? (seq - 2u) : 0u;
    if (wait_seq > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_a1 : my_ack_from_a0) + f_off, wait_seq);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_b1 : my_ack_from_b0) + f_off, wait_seq);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_pa = reinterpret_cast<uint4*>(slot ? peer_a_rx1 : peer_a_rx0);
    uint4* __restrict__ dst_pb = reinterpret_cast<uint4*>(slot ? peer_b_rx1 : peer_b_rx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? my_rx_from_a1 : my_rx_from_a0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? my_rx_from_b1 : my_rx_from_b0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const int rows_per_cta = (rows + n_ctas - 1) / n_ctas;
    const int row_beg = cta * rows_per_cta;
    const int row_end = min(rows, row_beg + rows_per_cta);

    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        const float4 a0 = bo4[size_t(i) * 2u];
        const float4 a1 = bo4[size_t(i) * 2u + 1u];
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        dst_pa[i] = pk;
        dst_pb[i] = pk;
        if constexpr (!NO_LOCAL) {
            loc_my[i] = pk;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
        }
    }
    __syncthreads();

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        if constexpr (NO_LOCAL) {
            const float4 la0 = bo4[size_t(i) * 2u];
            const float4 la1 = bo4[size_t(i) * 2u + 1u];
            const uint4 pk_m = sym_tp3_pack_f4x2_to_h8(la0, la1);
            sym_tp3_unpack_h8_to_f4x2(pk_m, m0, m1);
        } else {
            sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        }
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        s_tot4[tid * 2]     = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        s_tot4[tid * 2 + 1] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        if (tid < 4) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inject[size_t(row) * 4u + size_t(tid)] / 4.0f))));
        }
        __syncthreads();

        const float4 t0 = s_tot4[tid];
        const float4 t1 = s_tot4[256 + tid];
        float4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = s_gw[c];
            const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
            const size_t wn_off = size_t(c) * 512u;
            float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
            float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
            const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;

            float4 c0 = r4[tid];
            float4 c1 = r4[256 + tid];
            c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
            c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
            c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
            c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
            r4[tid] = c0;
            r4[256 + tid] = c1;

            float ss = 0.0f;
            ss = fmaf(c0.x, c0.x, ss);
            ss = fmaf(c0.y, c0.y, ss);
            ss = fmaf(c0.z, c0.z, ss);
            ss = fmaf(c0.w, c0.w, ss);
            ss = fmaf(c1.x, c1.x, ss);
            ss = fmaf(c1.y, c1.y, ss);
            ss = fmaf(c1.z, c1.z, ss);
            ss = fmaf(c1.w, c1.w, ss);
            s_a[tid] = ss;
            __syncthreads();
            if (tid < 16) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) acc += s_a[tid + (k << 4)];
                s_a[tid] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                const float s0 = ((s_a[0] + s_a[1]) + (s_a[2] + s_a[3])) + ((s_a[4] + s_a[5]) + (s_a[6] + s_a[7]));
                const float s1 = ((s_a[8] + s_a[9]) + (s_a[10] + s_a[11])) + ((s_a[12] + s_a[13]) + (s_a[14] + s_a[15]));
                s_inv = rsqrtf((s0 + s1) / 2048.0f + eps);
            }
            __syncthreads();
            const float inv = s_inv;
            const float4 w0 = wn4[tid];
            const float4 w1 = wn4[256 + tid];
            float4 x0, x1;
            x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
            x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
            xn4[tid] = x0;
            xn4[256 + tid] = x1;
            if constexpr (QUANT_XN) {
                if (c == 0) { qv0 = x0; qv1 = x1; }
                else if (c == 1) { qv2 = x0; qv3 = x1; }
                else if (c == 2) { qv4 = x0; qv5 = x1; }
                else { qv6 = x0; qv7 = x1; }
            }
            if constexpr (NO_LOCAL) {
                if (c < 3) __syncthreads();
            } else {
                __syncthreads();
            }
        }
        if constexpr (QUANT_XN) {
            float amax = fmaxf(fmaxf(fabsf(qv0.x), fabsf(qv0.y)), fmaxf(fabsf(qv0.z), fabsf(qv0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv1.x), fabsf(qv1.y)), fmaxf(fabsf(qv1.z), fabsf(qv1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv2.x), fabsf(qv2.y)), fmaxf(fabsf(qv2.z), fabsf(qv2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv3.x), fabsf(qv3.y)), fmaxf(fabsf(qv3.z), fabsf(qv3.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv4.x), fabsf(qv4.y)), fmaxf(fabsf(qv4.z), fabsf(qv4.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv5.x), fabsf(qv5.y)), fmaxf(fabsf(qv5.z), fabsf(qv5.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv6.x), fabsf(qv6.y)), fmaxf(fabsf(qv6.z), fabsf(qv6.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv7.x), fabsf(qv7.y)), fmaxf(fabsf(qv7.z), fabsf(qv7.w))));
            const float row_amax = sym_tp3_block_max_256_shfl(amax, s_qmax);
            const float qscale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t* qdst = x_u32_out + size_t(row) * 2048u;
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                qdst[tid]        = sym_tp3_pack4_u8_from_f4(qv0, qinv, lsum);
                qdst[tid + 256]  = sym_tp3_pack4_u8_from_f4(qv1, qinv, lsum);
                qdst[tid + 512]  = sym_tp3_pack4_u8_from_f4(qv2, qinv, lsum);
                qdst[tid + 768]  = sym_tp3_pack4_u8_from_f4(qv3, qinv, lsum);
                qdst[tid + 1024] = sym_tp3_pack4_u8_from_f4(qv4, qinv, lsum);
                qdst[tid + 1280] = sym_tp3_pack4_u8_from_f4(qv5, qinv, lsum);
                qdst[tid + 1536] = sym_tp3_pack4_u8_from_f4(qv6, qinv, lsum);
                qdst[tid + 1792] = sym_tp3_pack4_u8_from_f4(qv7, qinv, lsum);
            } else {
                qdst[tid] = 0x80808080u; qdst[tid + 256] = 0x80808080u;
                qdst[tid + 512] = 0x80808080u; qdst[tid + 768] = 0x80808080u;
                qdst[tid + 1024] = 0x80808080u; qdst[tid + 1280] = 0x80808080u;
                qdst[tid + 1536] = 0x80808080u; qdst[tid + 1792] = 0x80808080u;
                lsum = 32u * 128u;
            }
            const uint32_t qsum = sym_tp3_block_sum_u_256_shfl(lsum, s_qsum);
            if (tid == 0) {
                x_scales[row] = qscale;
                x_sums[row] = qsum;
            }
            __syncthreads();
        }
    }
    __syncthreads();
        if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_ack1 : peer_a_ack0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_ack1 : peer_b_ack0) + f_off, seq);
        sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
    }
}

template <bool NOFENCE = false, bool QUANT_XN = false, bool SHFL_RMS = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_p2p_kernel(int rank,
                                                   float* __restrict__ r_io,
                                                   const float* __restrict__ fo_in,
                                                   const float* __restrict__ d_buf,
                                                   const int32_t* __restrict__ ids,
                                                   const float* __restrict__ wts,
                                                   int n_used,
                                                   const float* __restrict__ prev_inject,
                                                   const float* __restrict__ w_norm,
                                                   float* __restrict__ gr_xn,
                                                   uint32_t* __restrict__ my_local,
                                                   uint32_t* __restrict__ peer_a_rx0,
                                                   uint32_t* __restrict__ peer_a_rx1,
                                                   uint32_t* __restrict__ peer_b_rx0,
                                                   uint32_t* __restrict__ peer_b_rx1,
                                                   const uint32_t* __restrict__ my_rx_from_a0,
                                                   const uint32_t* __restrict__ my_rx_from_a1,
                                                   const uint32_t* __restrict__ my_rx_from_b0,
                                                   const uint32_t* __restrict__ my_rx_from_b1,
                                                   volatile uint32_t* peer_a_flag0,
                                                   volatile uint32_t* peer_a_flag1,
                                                   volatile uint32_t* peer_b_flag0,
                                                   volatile uint32_t* peer_b_flag1,
                                                   volatile uint32_t* my_flag_from_a0,
                                                   volatile uint32_t* my_flag_from_a1,
                                                   volatile uint32_t* my_flag_from_b0,
                                                   volatile uint32_t* my_flag_from_b1,
                                                   volatile uint32_t* my_ack_from_a0,
                                                   volatile uint32_t* my_ack_from_a1,
                                                   volatile uint32_t* my_ack_from_b0,
                                                   volatile uint32_t* my_ack_from_b1,
                                                   volatile uint32_t* peer_a_ack0,
                                                   volatile uint32_t* peer_a_ack1,
                                                   volatile uint32_t* peer_b_ack0,
                                                   volatile uint32_t* peer_b_ack1,
                                                   uint32_t* __restrict__ local_seq,
                                                   uint32_t* __restrict__ local_done_cnt,
                                                   int rows,
                                                   float eps,
                                                   uint32_t* __restrict__ x_u32_out,
                                                   float* __restrict__ x_scales,
                                                   uint32_t* __restrict__ x_sums) {
    __shared__ float s_tot[2048];
    __shared__ float s_a[256];
    __shared__ float s_inv;
    __shared__ float s_gw[4];
    __shared__ float s_qmax[8];
    __shared__ uint32_t s_qsum[8];

    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t wait_seq = (seq > 2u) ? (seq - 2u) : 0u;
    if (wait_seq > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_a1 : my_ack_from_a0) + f_off, wait_seq);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_b1 : my_ack_from_b0) + f_off, wait_seq);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_pa = reinterpret_cast<uint4*>(slot ? peer_a_rx1 : peer_a_rx0);
    uint4* __restrict__ dst_pb = reinterpret_cast<uint4*>(slot ? peer_b_rx1 : peer_b_rx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? my_rx_from_a1 : my_rx_from_a0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? my_rx_from_b1 : my_rx_from_b0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_in);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    const int rows_per_cta = (rows + n_ctas - 1) / n_ctas;
    const int row_beg = cta * rows_per_cta;
    const int row_end = min(rows, row_beg + rows_per_cta);
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;

    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 a0 = fo4[size_t(i) * 2u];
        float4 a1 = fo4[size_t(i) * 2u + 1u];
        const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
        const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            if (row_ids[k] >= 0) {
                const float w = row_wts[k];
                const size_t base = size_t(row * n_used + k) * 512u;
                const float4 dv0 = d4[base + j4_0];
                const float4 dv1 = d4[base + j4_1];
                a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
            }
        }
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        loc_my[i] = pk;
        dst_pa[i] = pk;
        dst_pb[i] = pk;
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
        }
    }
    __syncthreads();

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        s_tot4[tid * 2]     = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        s_tot4[tid * 2 + 1] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        if (tid < 4) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inject[size_t(row) * 4u + size_t(tid)] / 4.0f))));
        }
        __syncthreads();

        const float4 t0 = s_tot4[tid];
        const float4 t1 = s_tot4[256 + tid];
        float4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = s_gw[c];
            const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
            const size_t wn_off = size_t(c) * 512u;
            float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
            float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
            const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;

            float4 c0 = r4[tid];
            float4 c1 = r4[256 + tid];
            c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
            c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
            c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
            c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
            r4[tid] = c0;
            r4[256 + tid] = c1;

            float ss = 0.0f;
            ss = fmaf(c0.x, c0.x, ss);
            ss = fmaf(c0.y, c0.y, ss);
            ss = fmaf(c0.z, c0.z, ss);
            ss = fmaf(c0.w, c0.w, ss);
            ss = fmaf(c1.x, c1.x, ss);
            ss = fmaf(c1.y, c1.y, ss);
            ss = fmaf(c1.z, c1.z, ss);
            ss = fmaf(c1.w, c1.w, ss);
            float inv;
            if constexpr (SHFL_RMS) {
                const float sum_ss = sym_tp3_block_sum_f_256_shfl(ss, s_a + (c << 3));
                inv = rsqrtf(sum_ss / 2048.0f + eps);
            } else {
                s_a[tid] = ss;
                __syncthreads();
                if (tid < 16) {
                    float acc = 0.0f;
#pragma unroll
                    for (int k = 0; k < 16; ++k) acc += s_a[tid + (k << 4)];
                    s_a[tid] = acc;
                }
                __syncthreads();
                if (tid == 0) {
                    const float s0 = ((s_a[0] + s_a[1]) + (s_a[2] + s_a[3])) + ((s_a[4] + s_a[5]) + (s_a[6] + s_a[7]));
                    const float s1 = ((s_a[8] + s_a[9]) + (s_a[10] + s_a[11])) + ((s_a[12] + s_a[13]) + (s_a[14] + s_a[15]));
                    s_inv = rsqrtf((s0 + s1) / 2048.0f + eps);
                }
                __syncthreads();
                inv = s_inv;
            }
            const float4 w0 = wn4[tid];
            const float4 w1 = wn4[256 + tid];
            float4 x0, x1;
            x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
            x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
            xn4[tid] = x0;
            xn4[256 + tid] = x1;
            if constexpr (QUANT_XN) {
                if (c == 0) { qv0 = x0; qv1 = x1; }
                else if (c == 1) { qv2 = x0; qv3 = x1; }
                else if (c == 2) { qv4 = x0; qv5 = x1; }
                else { qv6 = x0; qv7 = x1; }
            }
            if constexpr (!SHFL_RMS) {
                __syncthreads();
            }
        }
        if constexpr (QUANT_XN) {
            float amax = fmaxf(fmaxf(fabsf(qv0.x), fabsf(qv0.y)), fmaxf(fabsf(qv0.z), fabsf(qv0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv1.x), fabsf(qv1.y)), fmaxf(fabsf(qv1.z), fabsf(qv1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv2.x), fabsf(qv2.y)), fmaxf(fabsf(qv2.z), fabsf(qv2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv3.x), fabsf(qv3.y)), fmaxf(fabsf(qv3.z), fabsf(qv3.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv4.x), fabsf(qv4.y)), fmaxf(fabsf(qv4.z), fabsf(qv4.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv5.x), fabsf(qv5.y)), fmaxf(fabsf(qv5.z), fabsf(qv5.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv6.x), fabsf(qv6.y)), fmaxf(fabsf(qv6.z), fabsf(qv6.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qv7.x), fabsf(qv7.y)), fmaxf(fabsf(qv7.z), fabsf(qv7.w))));
            const float row_amax = sym_tp3_block_max_256_shfl(amax, s_qmax);
            const float qscale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t* qdst = x_u32_out + size_t(row) * 2048u;
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                qdst[tid]        = sym_tp3_pack4_u8_from_f4(qv0, qinv, lsum);
                qdst[tid + 256]  = sym_tp3_pack4_u8_from_f4(qv1, qinv, lsum);
                qdst[tid + 512]  = sym_tp3_pack4_u8_from_f4(qv2, qinv, lsum);
                qdst[tid + 768]  = sym_tp3_pack4_u8_from_f4(qv3, qinv, lsum);
                qdst[tid + 1024] = sym_tp3_pack4_u8_from_f4(qv4, qinv, lsum);
                qdst[tid + 1280] = sym_tp3_pack4_u8_from_f4(qv5, qinv, lsum);
                qdst[tid + 1536] = sym_tp3_pack4_u8_from_f4(qv6, qinv, lsum);
                qdst[tid + 1792] = sym_tp3_pack4_u8_from_f4(qv7, qinv, lsum);
            } else {
                qdst[tid] = 0x80808080u; qdst[tid + 256] = 0x80808080u;
                qdst[tid + 512] = 0x80808080u; qdst[tid + 768] = 0x80808080u;
                qdst[tid + 1024] = 0x80808080u; qdst[tid + 1280] = 0x80808080u;
                qdst[tid + 1536] = 0x80808080u; qdst[tid + 1792] = 0x80808080u;
                lsum = 32u * 128u;
            }
            const uint32_t qsum = sym_tp3_block_sum_u_256_shfl(lsum, s_qsum);
            if (tid == 0) {
                x_scales[row] = qscale;
                x_sums[row] = qsum;
            }
            __syncthreads();
        }
    }
    __syncthreads();
        if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_ack1 : peer_a_ack0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_ack1 : peer_b_ack0) + f_off, seq);
        sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
    }
}

template <bool FUSE_MOE>
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_bulk_fp16_kernel(int rank,
                              const float* __restrict__ buf,
                              uint32_t* __restrict__ my_local,
                              size_t local_slot_u4,
                              uint32_t* __restrict__ my_tx0,
                              uint32_t* __restrict__ my_tx1,
                              volatile uint32_t* my_flag0,
                              volatile uint32_t* my_flag1,
                              volatile uint32_t* peer_a_ack0,
                              volatile uint32_t* peer_a_ack1,
                              volatile uint32_t* peer_b_ack0,
                              volatile uint32_t* peer_b_ack1,
                              const uint32_t* __restrict__ tt_epoch,
                              const uint32_t* __restrict__ local_seq,
                              uint32_t seq_off,
                              int n_vec8,
                              const float* __restrict__ d_buf,
                              const int32_t* __restrict__ ids,
                              const float* __restrict__ wts,
                              int n_used) {
    (void)rank;
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t prev_epoch = *tt_epoch;
    if (prev_epoch > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? peer_a_ack1 : peer_a_ack0) + f_off, prev_epoch);
            sym_tp3_wait_flag_backoff((slot ? peer_b_ack1 : peer_b_ack0) + f_off, prev_epoch);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const float4* __restrict__ io = reinterpret_cast<const float4*>(buf);

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 a0 = io[size_t(i) * 2u];
        float4 a1 = io[size_t(i) * 2u + 1u];
        if constexpr (FUSE_MOE) {
            const int row = i >> 8;
            const int col8 = i & 255;
            const size_t j4_0 = size_t(col8) * 2u;
            const size_t j4_1 = j4_0 + 1u;
            const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
            const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
            const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
            for (int k = 0; k < n_used; ++k) {
                if (row_ids[k] >= 0) {
                    const float w = row_wts[k];
                    const size_t base = size_t(row * n_used + k) * 512u;
                    const float4 dv0 = d4[base + j4_0];
                    const float4 dv1 = d4[base + j4_1];
                    a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                    a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
                }
            }
        }
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        dst_my[i] = pk;
        loc_my[i] = pk;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
    }
}

template <bool NOFENCE = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_bulk_fp16_kernel(int rank,
                                     float* __restrict__ buf,
                                     const uint32_t* __restrict__ my_local,
                                     size_t local_slot_u4,
                                     const uint32_t* __restrict__ peer_a_tx0,
                                     const uint32_t* __restrict__ peer_a_tx1,
                                     const uint32_t* __restrict__ peer_b_tx0,
                                     const uint32_t* __restrict__ peer_b_tx1,
                                     volatile uint32_t* peer_a_flag0,
                                     volatile uint32_t* peer_a_flag1,
                                     volatile uint32_t* peer_b_flag0,
                                     volatile uint32_t* peer_b_flag1,
                                     volatile uint32_t* my_ack0,
                                     volatile uint32_t* my_ack1,
                                     uint32_t* __restrict__ tt_epoch,
                                     uint32_t* __restrict__ tt_done_cnt,
                                     uint32_t* __restrict__ local_seq,
                                     uint32_t* __restrict__ local_done_cnt,
                                     uint32_t seq_off,
                                     uint32_t advance_n,
                                     int n_vec8) {
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t base_seq = *local_seq;
    const uint32_t seq = base_seq + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t cur_epoch = (*tt_epoch) + 1u;
    const uint4* __restrict__ loc_my = reinterpret_cast<const uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
        }
    }
    __syncthreads();

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 m0, m1, a0, a1, b0, b1;
        sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
    }
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_ack1 : my_ack0) + f_off, cur_epoch);
        if (advance_n > 0u) {
            sym_tp3_advance_seq_last_cta(tt_epoch, tt_done_cnt, cur_epoch, uint32_t(n_ctas));
            sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, base_seq + advance_n, uint32_t(n_ctas));
        }
    }
}

// BAR2 P2P Direct-VRAM Mutual Push kernel:
// Writes packed FP16x8 payloads directly into peer_a & peer_b VRAM via PCIe posted writes
// (zero Host-RAM bounce, zero cross-PCIe reads). Waits for local VRAM ACKs before slot reuse.
template <bool FUSE_MOE>
__global__ void __launch_bounds__(256, 4)
sym_tp3_push_bulk_fp16_p2p_kernel(int rank,
                                  const float* __restrict__ buf,
                                  uint32_t* __restrict__ my_local,
                                  size_t local_slot_u4,
                                  uint32_t* __restrict__ peer_a_rx0,
                                  uint32_t* __restrict__ peer_a_rx1,
                                  uint32_t* __restrict__ peer_b_rx0,
                                  uint32_t* __restrict__ peer_b_rx1,
                                  volatile uint32_t* peer_a_flag0,
                                  volatile uint32_t* peer_a_flag1,
                                  volatile uint32_t* peer_b_flag0,
                                  volatile uint32_t* peer_b_flag1,
                                  volatile uint32_t* my_ack_from_a0,
                                  volatile uint32_t* my_ack_from_a1,
                                  volatile uint32_t* my_ack_from_b0,
                                  volatile uint32_t* my_ack_from_b1,
                                  const uint32_t* __restrict__ tt_epoch,
                                  const uint32_t* __restrict__ local_seq,
                                  uint32_t seq_off,
                                  int n_vec8,
                                  const float* __restrict__ d_buf,
                                  const int32_t* __restrict__ ids,
                                  const float* __restrict__ wts,
                                  int n_used) {
    (void)rank;
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    (void)tt_epoch;
    const uint32_t wait_seq = (seq > 2u) ? (seq - 2u) : 0u;
    if (wait_seq > 0u) {
        if (tid == 0) {
            const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_a1 : my_ack_from_a0) + f_off, wait_seq);
            sym_tp3_wait_flag_backoff((slot ? my_ack_from_b1 : my_ack_from_b0) + f_off, wait_seq);
        }
        __syncthreads();
    }
    uint4* __restrict__ dst_pa = reinterpret_cast<uint4*>(slot ? peer_a_rx1 : peer_a_rx0);
    uint4* __restrict__ dst_pb = reinterpret_cast<uint4*>(slot ? peer_b_rx1 : peer_b_rx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const float4* __restrict__ io = reinterpret_cast<const float4*>(buf);

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 a0 = io[size_t(i) * 2u];
        float4 a1 = io[size_t(i) * 2u + 1u];
        if constexpr (FUSE_MOE) {
            const int row = i >> 8;
            const int col8 = i & 255;
            const size_t j4_0 = size_t(col8) * 2u;
            const size_t j4_1 = j4_0 + 1u;
            const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
            const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
            const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
            for (int k = 0; k < n_used; ++k) {
                if (row_ids[k] >= 0) {
                    const float w = row_wts[k];
                    const size_t base = size_t(row * n_used + k) * 512u;
                    const float4 dv0 = d4[base + j4_0];
                    const float4 dv1 = d4[base + j4_1];
                    a0.x += w * dv0.x; a0.y += w * dv0.y; a0.z += w * dv0.z; a0.w += w * dv0.w;
                    a1.x += w * dv1.x; a1.y += w * dv1.y; a1.z += w * dv1.z; a1.w += w * dv1.w;
                }
            }
        }
        const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
        loc_my[i] = pk;
        dst_pa[i] = pk;
        dst_pb[i] = pk;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_flag1 : peer_a_flag0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_flag1 : peer_b_flag0) + f_off, seq);
    }
}

// BAR2 P2P Wait-Reduce kernel:
// Spins strictly on local VRAM flags, reads strictly local VRAM rx buffers, reduces (v0+v1)+v2,
// and posts ACKs back to peer_a & peer_b VRAM via posted writes.
template <bool NOFENCE = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_wait_reduce_bulk_fp16_p2p_kernel(int rank,
                                         float* __restrict__ buf,
                                         const uint32_t* __restrict__ my_local,
                                         size_t local_slot_u4,
                                         const uint32_t* __restrict__ my_rx_from_a0,
                                         const uint32_t* __restrict__ my_rx_from_a1,
                                         const uint32_t* __restrict__ my_rx_from_b0,
                                         const uint32_t* __restrict__ my_rx_from_b1,
                                         volatile uint32_t* my_flag_from_a0,
                                         volatile uint32_t* my_flag_from_a1,
                                         volatile uint32_t* my_flag_from_b0,
                                         volatile uint32_t* my_flag_from_b1,
                                         volatile uint32_t* peer_a_ack0,
                                         volatile uint32_t* peer_a_ack1,
                                         volatile uint32_t* peer_b_ack0,
                                         volatile uint32_t* peer_b_ack1,
                                         uint32_t* __restrict__ tt_epoch,
                                         uint32_t* __restrict__ tt_done_cnt,
                                         uint32_t* __restrict__ local_seq,
                                         uint32_t* __restrict__ local_done_cnt,
                                         uint32_t seq_off,
                                         uint32_t advance_n,
                                         int n_vec8) {
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t base_seq = *local_seq;
    const uint32_t seq = base_seq + 1u + seq_off;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint32_t cur_epoch = (*tt_epoch) + 1u;
    const uint4* __restrict__ loc_my = reinterpret_cast<const uint4*>(my_local) + (slot ? local_slot_u4 : 0u);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? my_rx_from_a1 : my_rx_from_a0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? my_rx_from_b1 : my_rx_from_b0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        if constexpr (NOFENCE) {
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff_nofence((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
            __threadfence_system();
        } else {
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_a1 : my_flag_from_a0) + f_off, seq);
            sym_tp3_wait_flag_backoff((slot ? my_flag_from_b1 : my_flag_from_b0) + f_off, seq);
        }
    }
    __syncthreads();

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    for (int i = beg + tid; i < end; i += 256) {
        float4 m0, m1, a0, a1, b0, b1;
        sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
        sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
        sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
        sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
        io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
        io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
    }
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? peer_a_ack1 : peer_a_ack0) + f_off, seq);
        sym_tp3_store_flag_rel((slot ? peer_b_ack1 : peer_b_ack0) + f_off, seq);
        if (advance_n > 0u) {
            sym_tp3_advance_seq_last_cta(tt_epoch, tt_done_cnt, cur_epoch, uint32_t(n_ctas));
            sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, base_seq + advance_n, uint32_t(n_ctas));
        }
    }
}

// 4C-FP16: Per-Row Attn AR + GR Residual Update + 4-Stream GR-Prep (0-ULP (v0+v1)+v2).
template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_perrow_fp16_gr_prep_kernel(int rank,
                                             float* __restrict__ r_io,
                                             const float* __restrict__ block_out,
                                             const float* __restrict__ prev_inj,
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

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const uint4 my_pk = sym_tp3_pack_f4x2_to_h8(bo4[idx8 * 2u], bo4[idx8 * 2u + 1u]);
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
        tot0, tot1, r_io, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
        s_red_f, s_wrms, s_wmax, s_wsum, s_gw, row, rows, tid, eps);

    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4D-FP16: Per-Row MoE Combine + FP16 AR + GR Residual Write [+ tap_out].
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel(int rank,
                                                   int run_shared,
                                                   float* __restrict__ r_io,
                                                   const float* __restrict__ fo_partial,
                                                   const float* __restrict__ sg,
                                                   const float* __restrict__ d_buf,
                                                   const float* __restrict__ wts,
                                                   const int32_t* __restrict__ ids,
                                                   const float* __restrict__ inject,
                                                   float* __restrict__ tap_out,
                                                   int64_t tap_stride,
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
                                                   int n_used, int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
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

    sym_tp3_apply_gr_write_only(tot0, tot1, r_io, inject, tap_out, tap_stride, hc, row, tid);
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(rows));
}

// 4E-FP16: Per-Row MoE Combine + FP16 AR + GR Residual Write + 4-Stream GR-Prep.
// HIP __launch_bounds__(256, 12) requests >=12 waves/EU on gfx1030 wave32, capping VGPR at 63 (0 spills).
