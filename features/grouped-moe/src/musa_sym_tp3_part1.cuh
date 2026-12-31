__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_bulk_fp16_kernel(int rank,
                                   float* __restrict__ buf,
                                   uint32_t* __restrict__ my_local,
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
                                   int n_vec8,
                                   const float* __restrict__ d_buf,
                                   const int32_t* __restrict__ ids,
                                   const float* __restrict__ wts,
                                   int n_used) {
    const int cta = int(blockIdx.x);
    const int n_ctas = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    const int chunk = (n_vec8 + n_ctas - 1) / n_ctas;
    const int beg = cta * chunk;
    const int end = min(n_vec8, beg + chunk);

    uint4 pk_reg[(REG_CAP > 0) ? REG_CAP : 1];
    if constexpr (REG_CAP > 0) {
        int k_idx = 0;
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
            if (k_idx < REG_CAP) {
#pragma unroll
                for (int r = 0; r < REG_CAP; ++r) {
                    if (r == k_idx) pk_reg[r] = pk;
                }
            } else {
                loc_my[i] = pk;
            }
            ++k_idx;
        }
    } else {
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
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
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

    uint4* __restrict__ scratch_a = loc_my + size_t(n_vec8);
    if constexpr (RING_STAGGER) {
        for (int i = beg + tid; i < end; i += 256) {
            scratch_a[i] = sym_tp3_ld_vol_u4(src_a + i);
        }
        __syncthreads();
        if (tid == 0) {
            const size_t f_off1 = size_t(cta) * size_t(kSymTp3FlagStride) + 1u;
            sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off1, seq);
            if constexpr (NOFENCE) {
                sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
                __threadfence_system();
            } else {
                sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
            }
        }
        __syncthreads();
    }

    if constexpr (REG_CAP > 0) {
        int k_idx = 0;
        for (int i = beg + tid; i < end; i += 256) {
            float4 m0, m1, a0, a1, b0, b1;
            uint4 pk_m;
            if (k_idx < REG_CAP) {
                pk_m = pk_reg[0];
#pragma unroll
                for (int r = 1; r < REG_CAP; ++r) {
                    if (r == k_idx) pk_m = pk_reg[r];
                }
            } else {
                pk_m = loc_my[i];
            }
            sym_tp3_unpack_h8_to_f4x2(pk_m, m0, m1);
            if constexpr (RING_STAGGER) {
                sym_tp3_unpack_h8_to_f4x2(scratch_a[i], a0, a1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
            float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
            sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
            sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
            io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
            io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
            ++k_idx;
        }
    } else {
        for (int i = beg + tid; i < end; i += 256) {
            float4 m0, m1, a0, a1, b0, b1;
            sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
            if constexpr (RING_STAGGER) {
                sym_tp3_unpack_h8_to_f4x2(scratch_a[i], a0, a1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
            float4 v0_0, v1_0, v2_0, v0_1, v1_1, v2_1;
            sym_tp3_order3_f4(rank, m0, a0, b0, v0_0, v1_0, v2_0);
            sym_tp3_order3_f4(rank, m1, a1, b1, v0_1, v1_1, v2_1);
            io[size_t(i) * 2u]      = sym_tp3_sum3_f4_exact(v0_0, v1_0, v2_0);
            io[size_t(i) * 2u + 1u] = sym_tp3_sum3_f4_exact(v0_1, v1_1, v2_1);
        }
    }
    __syncthreads();
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
}

// Rank 2(b) Plan A: Row-aligned Bulk FP16 AllReduce + GR residual + RMSNorm -> r_io, gr_xn.
// Fixed dim=2048, hc=4. Uses 8 KiB SMEM s_tot[2048] to transpose from idx8 to stride=256 float4
// so RMSNorm reduction order matches q4_gr_norm_musa_kernel bit-for-bit (0-ULP).
// Empty-range CTAs (row_beg >= row_end) MUST still execute flag handshake and advance seq.
__device__ __forceinline__ float sym_tp3_block_max_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                 fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
}

__device__ __forceinline__ uint32_t sym_tp3_block_sum_u_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

__device__ __forceinline__ float sym_tp3_block_sum_f_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

__device__ __forceinline__ uint32_t sym_tp3_pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ float4 sym_tp3_ld_vol_f4(const float4* p) {
    const uint4 u = sym_tp3_ld_vol_u4(reinterpret_cast<const uint4*>(p));
    float4 f; f.x = __uint_as_float(u.x); f.y = __uint_as_float(u.y); f.z = __uint_as_float(u.z); f.w = __uint_as_float(u.w); return f;
}

template <bool NOFENCE = false, bool NO_LOCAL = false, bool QUANT_XN = false, bool RING_STAGGER = false, bool BATCH4_RMS = false, bool FP32_CAUSAL = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_allreduce_bulk_fp16_gr_norm_kernel(int rank,
                                           float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inject,
                                           const float* __restrict__ w_norm,
                                           float* __restrict__ gr_xn,
                                           uint32_t* __restrict__ my_local,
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
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const int rows_per_cta = (rows + n_ctas - 1) / n_ctas;
    const int row_beg = cta * rows_per_cta;
    const int row_end = min(rows, row_beg + rows_per_cta);

    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        const float4 a0 = bo4[size_t(i) * 2u];
        const float4 a1 = bo4[size_t(i) * 2u + 1u];
        if constexpr (FP32_CAUSAL) {
            float4* __restrict__ df = reinterpret_cast<float4*>(dst_my);
            df[size_t(i) * 2u] = a0;
            df[size_t(i) * 2u + 1u] = a1;
            if constexpr (!NO_LOCAL) {
                float4* __restrict__ lf = reinterpret_cast<float4*>(loc_my);
                lf[size_t(i) * 2u] = a0;
                lf[size_t(i) * 2u + 1u] = a1;
            }
        } else {
            const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
            dst_my[i] = pk;
            if constexpr (!NO_LOCAL) {
                loc_my[i] = pk;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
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

    uint4* __restrict__ scratch_a = loc_my + size_t(rows) * 256u;
    if constexpr (RING_STAGGER) {
        for (int row = row_beg; row < row_end; ++row) {
            const int i = row * 256 + tid;
            scratch_a[i] = sym_tp3_ld_vol_u4(src_a + i);
        }
        __syncthreads();
        if (tid == 0) {
            const size_t f_off1 = size_t(cta) * size_t(kSymTp3FlagStride) + 1u;
            sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off1, seq);
            if constexpr (NOFENCE) {
                sym_tp3_wait_flag_backoff_nofence((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
                __threadfence_system();
            } else {
                sym_tp3_wait_flag_backoff((slot ? peer_a_flag1 : peer_a_flag0) + f_off1, seq);
            }
        }
        __syncthreads();
    }

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        if constexpr (FP32_CAUSAL) {
            if constexpr (NO_LOCAL) {
                m0 = bo4[size_t(i) * 2u];
                m1 = bo4[size_t(i) * 2u + 1u];
            } else {
                const float4* __restrict__ lf = reinterpret_cast<const float4*>(loc_my);
                m0 = lf[size_t(i) * 2u];
                m1 = lf[size_t(i) * 2u + 1u];
            }
            const float4* __restrict__ saf = reinterpret_cast<const float4*>(src_a);
            const float4* __restrict__ sbf = reinterpret_cast<const float4*>(src_b);
            a0 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u);
            a1 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u + 1u);
            b0 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u);
            b1 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u + 1u);
        } else {
            if constexpr (NO_LOCAL) {
                const float4 la0 = bo4[size_t(i) * 2u];
                const float4 la1 = bo4[size_t(i) * 2u + 1u];
                const uint4 pk_m = sym_tp3_pack_f4x2_to_h8(la0, la1);
                sym_tp3_unpack_h8_to_f4x2(pk_m, m0, m1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
            }
            if constexpr (RING_STAGGER) {
                sym_tp3_unpack_h8_to_f4x2(scratch_a[i], a0, a1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        }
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

        if constexpr (BATCH4_RMS) {
            float ss_arr[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float gw = s_gw[c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
                float4 c0 = r4[tid];
                float4 c1 = r4[256 + tid];
                c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
                c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
                c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
                c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
                r4[tid] = c0;
                r4[256 + tid] = c1;
                if (c == 0) { qv0 = c0; qv1 = c1; }
                else if (c == 1) { qv2 = c0; qv3 = c1; }
                else if (c == 2) { qv4 = c0; qv5 = c1; }
                else { qv6 = c0; qv7 = c1; }
                float ss = 0.0f;
                ss = fmaf(c0.x, c0.x, ss);
                ss = fmaf(c0.y, c0.y, ss);
                ss = fmaf(c0.z, c0.z, ss);
                ss = fmaf(c0.w, c0.w, ss);
                ss = fmaf(c1.x, c1.x, ss);
                ss = fmaf(c1.y, c1.y, ss);
                ss = fmaf(c1.z, c1.z, ss);
                ss = fmaf(c1.w, c1.w, ss);
                ss_arr[c] = ss;
            }
            // 无竞态复用: t0/t1 已读完，每线程只写自己的 s_tot4[tid]
            s_tot4[tid] = make_float4(ss_arr[0], ss_arr[1], ss_arr[2], ss_arr[3]);
            __syncthreads();
            if (tid < 16) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float4 v = s_tot4[tid + (k << 4)];
                    acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
                }
                s_a[tid]      = acc0;
                s_a[16 + tid] = acc1;
                s_a[32 + tid] = acc2;
                s_a[48 + tid] = acc3;
            }
            __syncthreads();
            if (tid < 4) {
                const float* a = s_a + (tid << 4);
                const float s0 = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
                const float s1 = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));
                s_a[64 + tid] = rsqrtf((s0 + s1) / 2048.0f + eps);
            }
            __syncthreads();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float inv = s_a[64 + c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                const size_t wn_off = size_t(c) * 512u;
                float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
                const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;
                const float4 c0 = (c == 0) ? qv0 : ((c == 1) ? qv2 : ((c == 2) ? qv4 : qv6));
                const float4 c1 = (c == 0) ? qv1 : ((c == 1) ? qv3 : ((c == 2) ? qv5 : qv7));
                const float4 w0 = wn4[tid];
                const float4 w1 = wn4[256 + tid];
                float4 x0, x1;
                x0.x = (c0.x * inv) * w0.x; x0.y = (c0.y * inv) * w0.y; x0.z = (c0.z * inv) * w0.z; x0.w = (c0.w * inv) * w0.w;
                x1.x = (c1.x * inv) * w1.x; x1.y = (c1.y * inv) * w1.y; x1.z = (c1.z * inv) * w1.z; x1.w = (c1.w * inv) * w1.w;
                xn4[tid] = x0;
                xn4[256 + tid] = x1;
                if constexpr (QUANT_XN) {
                    if (c == 0) { qv0 = x0; qv1 = x1; }
                    else if (c == 1) { qv2 = x0; qv3 = x1; }
                    else if (c == 2) { qv4 = x0; qv5 = x1; }
                    else { qv6 = x0; qv7 = x1; }
                }
            }
            if constexpr (!QUANT_XN) {
                __syncthreads();
            }
        } else {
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
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
}

template <bool NOFENCE = false, bool QUANT_XN = false, bool NO_LOCAL = false, bool SHFL_RMS = false, bool BATCH4_RMS = false, bool FP32_CAUSAL = false>
__global__ void __launch_bounds__(256, 4)
sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel(int rank,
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
    uint4* __restrict__ dst_my = reinterpret_cast<uint4*>(slot ? my_tx1 : my_tx0);
    uint4* __restrict__ loc_my = reinterpret_cast<uint4*>(my_local);
    const uint4* __restrict__ src_a = reinterpret_cast<const uint4*>(slot ? peer_a_tx1 : peer_a_tx0);
    const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(slot ? peer_b_tx1 : peer_b_tx0);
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
        if constexpr (FP32_CAUSAL) {
            float4* __restrict__ df = reinterpret_cast<float4*>(dst_my);
            df[size_t(i) * 2u] = a0;
            df[size_t(i) * 2u + 1u] = a1;
            if constexpr (!NO_LOCAL) {
                float4* __restrict__ lf = reinterpret_cast<float4*>(loc_my);
                lf[size_t(i) * 2u] = a0;
                lf[size_t(i) * 2u + 1u] = a1;
            }
        } else {
            const uint4 pk = sym_tp3_pack_f4x2_to_h8(a0, a1);
            dst_my[i] = pk;
            if constexpr (!NO_LOCAL) {
                loc_my[i] = pk;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(cta) * size_t(kSymTp3FlagStride);
        sym_tp3_store_flag_rel((slot ? my_flag1 : my_flag0) + f_off, seq);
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

    float4* __restrict__ s_tot4 = reinterpret_cast<float4*>(s_tot);
    for (int row = row_beg; row < row_end; ++row) {
        const int i = row * 256 + tid;
        float4 m0, m1, a0, a1, b0, b1;
        if constexpr (FP32_CAUSAL) {
            const float4* __restrict__ mf = reinterpret_cast<const float4*>(NO_LOCAL ? dst_my : loc_my);
            const float4* __restrict__ saf = reinterpret_cast<const float4*>(src_a);
            const float4* __restrict__ sbf = reinterpret_cast<const float4*>(src_b);
            m0 = mf[size_t(i) * 2u];
            m1 = mf[size_t(i) * 2u + 1u];
            a0 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u);
            a1 = sym_tp3_ld_vol_f4(saf + size_t(i) * 2u + 1u);
            b0 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u);
            b1 = sym_tp3_ld_vol_f4(sbf + size_t(i) * 2u + 1u);
        } else {
            if constexpr (NO_LOCAL) {
                sym_tp3_unpack_h8_to_f4x2(dst_my[i], m0, m1);
            } else {
                sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
            }
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
        }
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

        if constexpr (BATCH4_RMS) {
            float ss_arr[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float gw = s_gw[c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io) + rc_off;
                float4 c0 = r4[tid];
                float4 c1 = r4[256 + tid];
                c0.x = fmaf(t0.x, gw, c0.x); c0.y = fmaf(t0.y, gw, c0.y);
                c0.z = fmaf(t0.z, gw, c0.z); c0.w = fmaf(t0.w, gw, c0.w);
                c1.x = fmaf(t1.x, gw, c1.x); c1.y = fmaf(t1.y, gw, c1.y);
                c1.z = fmaf(t1.z, gw, c1.z); c1.w = fmaf(t1.w, gw, c1.w);
                r4[tid] = c0;
                r4[256 + tid] = c1;
                if (c == 0) { qv0 = c0; qv1 = c1; }
                else if (c == 1) { qv2 = c0; qv3 = c1; }
                else if (c == 2) { qv4 = c0; qv5 = c1; }
                else { qv6 = c0; qv7 = c1; }
                float ss = 0.0f;
                ss = fmaf(c0.x, c0.x, ss);
                ss = fmaf(c0.y, c0.y, ss);
                ss = fmaf(c0.z, c0.z, ss);
                ss = fmaf(c0.w, c0.w, ss);
                ss = fmaf(c1.x, c1.x, ss);
                ss = fmaf(c1.y, c1.y, ss);
                ss = fmaf(c1.z, c1.z, ss);
                ss = fmaf(c1.w, c1.w, ss);
                ss_arr[c] = ss;
            }
            // 无竞态复用: t0/t1 已读完，每线程只写自己的 s_tot4[tid]
            s_tot4[tid] = make_float4(ss_arr[0], ss_arr[1], ss_arr[2], ss_arr[3]);
            __syncthreads();
            if (tid < 16) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float4 v = s_tot4[tid + (k << 4)];
                    acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
                }
                s_a[tid]      = acc0;
                s_a[16 + tid] = acc1;
                s_a[32 + tid] = acc2;
                s_a[48 + tid] = acc3;
            }
            __syncthreads();
            if (tid < 4) {
                const float* a = s_a + (tid << 4);
                const float s0 = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
                const float s1 = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));
                s_a[64 + tid] = rsqrtf((s0 + s1) / 2048.0f + eps);
            }
            __syncthreads();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float inv = s_a[64 + c];
                const size_t rc_off = (size_t(row) * 4u + size_t(c)) * 512u;
                const size_t wn_off = size_t(c) * 512u;
                float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn) + rc_off;
                const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm) + wn_off;
                const float4 c0 = (c == 0) ? qv0 : ((c == 1) ? qv2 : ((c == 2) ? qv4 : qv6));
                const float4 c1 = (c == 0) ? qv1 : ((c == 1) ? qv3 : ((c == 2) ? qv5 : qv7));
                const float4 w0 = wn4[tid];
                const float4 w1 = wn4[256 + tid];
                float4 x0, x1;
                x0.x = (c0.x * inv) * w0.x; x0.y = (c0.y * inv) * w0.y; x0.z = (c0.z * inv) * w0.z; x0.w = (c0.w * inv) * w0.w;
                x1.x = (c1.x * inv) * w1.x; x1.y = (c1.y * inv) * w1.y; x1.z = (c1.z * inv) * w1.z; x1.w = (c1.w * inv) * w1.w;
                xn4[tid] = x0;
                xn4[256 + tid] = x1;
                if constexpr (QUANT_XN) {
                    if (c == 0) { qv0 = x0; qv1 = x1; }
                    else if (c == 1) { qv2 = x0; qv3 = x1; }
                    else if (c == 2) { qv4 = x0; qv5 = x1; }
                    else { qv6 = x0; qv7 = x1; }
                }
            }
            if constexpr (!QUANT_XN) {
                __syncthreads();
            }
        } else {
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
    if (tid == 0) sym_tp3_advance_seq_last_cta(local_seq, local_done_cnt, seq, uint32_t(n_ctas));
}

