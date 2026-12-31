template <bool Selected, bool DirectSplit1, bool SiblingTree = false>
__device__ __forceinline__ void ov_fp16_scan_core(
    Fp16ScanSmem& sm,
    const float* __restrict__ q_row,
    const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc,
    float* __restrict__ rec,
    float* __restrict__ out_row,
    int heads,
    int kv_heads,
    int kh,
    int split,
    int splits,
    int stride,
    int n_keys,
    float scale,
    const int32_t* __restrict__ sel_ids,
    const float* __restrict__ qg_gate_base,
    void* __restrict__ ph128_out,
    int ph128_total_rows,
    int ph128_row_idx,
    int sibling_base_slot = -1,
    int sibling_self_slot = -1) {
#if !defined(__HIP_PLATFORM_AMD__)
    {
        const int tid0 = int(threadIdx.x);
        if (tid0 == 0) {
            sm.s_args.kv_heads = kv_heads;
            sm.s_args.heads = heads;
            sm.s_args.kh = kh;
            sm.s_args.stride = stride;
            sm.s_args.split = split;
            sm.s_args.ph128_total_rows = ph128_total_rows;
            sm.s_args.ph128_row_idx = ph128_row_idx;
            sm.s_args.scale = scale;
        }
        if (tid0 < 8) {
            sm.s_ts[tid0] = make_float2(-INFINITY, 0.0f);
            sm.shrink[tid0] = 0.0f;
        }
    }

    const int gqa0 = heads / kv_heads;
    const int hh0 = int(threadIdx.x) >> 4;
    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (hh0 < gqa0) {
        const float4* qp = reinterpret_cast<const float4*>(
            q_row + size_t(kh * gqa0 + hh0) * 256u + size_t((int(threadIdx.x) & 15) * 16));
        q0 = qp[0];
        q1 = qp[1];
        q2 = qp[2];
        q3 = qp[3];
    }

    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int clamped_keys = (n_keys > 0) ? n_keys : 0;
    const int chunk = (clamped_keys > 0) ? ((clamped_keys + splits - 1) / splits) : 0;
    const int beg = split * chunk;
    const int end = (beg < clamped_keys) ? min(clamped_keys, beg + chunk) : beg;

    __syncthreads();

#pragma unroll 1
    for (int t0 = beg; t0 < end; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, end - t0);
        {
            const int tid = fp16_fresh_tid();
            if (tid < kTileKeys) {
                if (tid < n_tile) {
                    if constexpr (Selected) {
                        const int32_t kid = sel_ids[t0 + tid];
                        if constexpr (SiblingTree) {
                            sm.s_ids[tid] = (kid >= 0 && (kid <= sibling_base_slot || kid == sibling_self_slot)) ? kid : -1;
                        } else {
                            sm.s_ids[tid] = (kid >= 0) ? kid : -1;
                        }
                    } else if constexpr (SiblingTree) {
                        const int32_t kid = t0 + tid;
                        sm.s_ids[tid] = (kid <= sibling_base_slot || kid == sibling_self_slot) ? kid : -1;
                    } else {
                        sm.s_ids[tid] = t0 + tid;
                    }
                } else {
                    sm.s_ids[tid] = -1;
                }
            }
        }
        __syncthreads();

        // K phase: 4 keys/step, 128 threads x LDG.128 full coalescing + 32T full-warp parallel reduce.
        {
            const int n_quads = (n_tile + 3) >> 2;
#pragma unroll 1
            for (int q = 0; q < n_quads; ++q) {
                {
                    const int ltid = fp16_fresh_tid();
                    const int kslot = ltid >> 5;
                    const int k_pos = 4 * q + kslot;
                    const int32_t kid = (k_pos < n_tile) ? sm.s_ids[k_pos] : -1;
                    if (kid >= 0) {
                        const uint4* krow = reinterpret_cast<const uint4*>(
                            kc + (size_t(kid) * size_t(sm.s_args.kv_heads) + size_t(sm.s_args.kh)) * 256u);
                        sm.stage.k_load.kbuf[kslot][ltid & 31] = krow[ltid & 31];
                    } else {
                        sm.stage.k_load.kbuf[kslot][ltid & 31] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                float d0, d1, d2, d3;
                {
                    const int dtid = fp16_fresh_tid();
                    const int l16_2 = (dtid & 15) * 2;
                    d0 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[0][l16_2]);
                    d1 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[1][l16_2]);
                    d2 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[2][l16_2]);
                    d3 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[3][l16_2]);
                }
                __syncthreads();

                {
                    const int stid = fp16_fresh_tid();
                    sm.stage.k_phase.red[0][stid] = d0;
                    sm.stage.k_phase.red[1][stid] = d1;
                    sm.stage.k_phase.red[2][stid] = d2;
                    sm.stage.k_phase.red[3][stid] = d3;
                }
                __syncthreads();

                {
                    const int rtid = fp16_fresh_tid();
                    if (rtid < 32) {
                        const int u = rtid >> 3;
                        const int rh = rtid & 7;
                        const int kp = 4 * q + u;
                        if (kp < n_tile) {
                            const float sc = sm.s_args.scale;
                            const float sv = fp16_reduce16_sum_f4(&sm.stage.k_phase.red[u][rh * 16]) * sc;
                            sm.weights[kp][rh] = (sm.s_ids[kp] >= 0) ? sv : -INFINITY;
                        }
                    }
                }
                __syncthreads();
            }
        }

        // 128T parallel online softmax (0-shfl on MUSA).
        {
            const int tid = fp16_fresh_tid();
            if (tid < 8) {
                const float tmax = fp16_reduce16_max_strided<8>(&sm.weights[0][tid], n_tile, -INFINITY);
                const float old_top = sm.s_ts[tid].x;
                const float old_sum = sm.s_ts[tid].y;
                const float new_top = fmaxf(old_top, tmax);
                const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
                sm.shrink[tid] = sh;
                sm.s_ts[tid].x = new_top;
            }
            __syncthreads();

            {
                const int ks = tid >> 3;
                const int hs = tid & 7;
                float w = 0.0f;
                if (ks < n_tile && sm.s_ids[ks] >= 0) {
                    const float top_h = sm.s_ts[hs].x;
                    const float sc_val = sm.weights[ks][hs];
                    if (isfinite(top_h) && isfinite(sc_val)) {
                        w = fp16_expf(sc_val - top_h);
                    }
                }
                sm.weights[ks][hs] = w;
            }
            {
                const float sh = sm.shrink[tid >> 4];
                a0.x *= sh; a0.y *= sh; a0.z *= sh; a0.w *= sh;
                a1.x *= sh; a1.y *= sh; a1.z *= sh; a1.w *= sh;
                a2.x *= sh; a2.y *= sh; a2.z *= sh; a2.w *= sh;
                a3.x *= sh; a3.y *= sh; a3.z *= sh; a3.w *= sh;
            }
            __syncthreads();

            if (tid < 8) {
                const float tsum = fp16_reduce16_sum_strided<8>(&sm.weights[0][tid], n_tile);
                sm.s_ts[tid].y = sm.s_ts[tid].y * sm.shrink[tid] + tsum;
            }
            // Wave X41-A: Isolate Warp 0 sm.weights read / s_ts.y update from Warps 1..3 V-phase.
            __syncthreads();
        }

        // V phase: 4 keys/step, 128 threads x 1 LDG.128 full coalescing (0.5 barrier/key).
        {
            const int n_quads = (n_tile + 3) >> 2;
#pragma unroll 1
            for (int q = 0; q < n_quads; ++q) {
                {
                    const int ltid = fp16_fresh_tid();
                    const int vslot = ltid >> 5;
                    const int vk = 4 * q + vslot;
                    const int32_t kid = (vk < n_tile) ? sm.s_ids[vk] : -1;
                    if (kid >= 0) {
                        const uint4* vrow = reinterpret_cast<const uint4*>(
                            vc + (size_t(kid) * size_t(sm.s_args.kv_heads) + size_t(sm.s_args.kh)) * 256u);
                        sm.stage.v_phase.vbuf[vslot][ltid & 31] = vrow[ltid & 31];
                    } else {
                        sm.stage.v_phase.vbuf[vslot][ltid & 31] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                {
                    const int ftid = fp16_fresh_tid();
                    const int hh = ftid >> 4;
                    const int l16_2 = (ftid & 15) * 2;
#pragma unroll 1
                    for (int u = 0; u < 4; ++u) {
#if defined(__MUSA_ARCH__)
                        asm volatile("" : "+R"(u) :: "memory");
#endif
                        const float w = sm.weights[4 * q + u][hh];
                        fp16_fma16_ptr(a0, a1, a2, a3, w, &sm.stage.v_phase.vbuf[u][l16_2]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int gqa = sm.s_args.heads / sm.s_args.kv_heads;
    const int tid = fp16_fresh_tid();
    const int hh = tid >> 4;
    const int l16 = tid & 15;
    const bool active_h = (hh < gqa);
    const int head_idx = sm.s_args.kh * gqa + hh;

    if constexpr (!DirectSplit1) {
        if (active_h) {
            float* r_dst = rec + size_t(head_idx) * size_t(sm.s_args.stride) +
                           size_t(sm.s_args.split) * size_t(kFp16RecordFloats);
            if (l16 == 0) {
                r_dst[0] = sm.s_ts[hh].x;
                r_dst[1] = sm.s_ts[hh].y;
            }
            // Guard against mp_21 mcc 4.3.0 ST_B512 coalescing on 8-byte-aligned r_dst+2:
            // kFp16RecordFloats=258 (1032B) and +2 is +8B, so r_dst+2 is only 8-byte aligned;
            // unaligned ST_B512 silently truncates address on mp_21 and clobbers r_dst[0..1].
            float2* dst2 = reinterpret_cast<float2*>(r_dst + 2 + l16 * 16);
            auto st64 = [](float2* p, float x, float y) {
                *p = make_float2(x, y);
#if defined(__MUSA_ARCH__)
                asm volatile("" ::: "memory");
#endif
            };
            st64(dst2 + 0, a0.x, a0.y); st64(dst2 + 1, a0.z, a0.w);
            st64(dst2 + 2, a1.x, a1.y); st64(dst2 + 3, a1.z, a1.w);
            st64(dst2 + 4, a2.x, a2.y); st64(dst2 + 5, a2.z, a2.w);
            st64(dst2 + 6, a3.x, a3.y); st64(dst2 + 7, a3.z, a3.w);
        }
        return;
    } else {
        const float sum_h = sm.s_ts[hh].y;
        const float inv = (sum_h > 0.0f) ? fp16_rcpf(sum_h) : 0.0f;
        a0.x *= inv; a0.y *= inv; a0.z *= inv; a0.w *= inv;
        a1.x *= inv; a1.y *= inv; a1.z *= inv; a1.w *= inv;
        a2.x *= inv; a2.y *= inv; a2.z *= inv; a2.w *= inv;
        a3.x *= inv; a3.y *= inv; a3.z *= inv; a3.w *= inv;

        // Wave X8-D: Defer qg_gate row-offset calculation & ph128 guard to epilogue using raw
        // kernel params (0 SMEM pointer stash, 0 inttoptr, cuts 6 cross-K/V-loop VGPRs: 67V -> <=60V).
        // All 128 threads enter this branch so the 3 __syncthreads() remain barrier-convergent for gqa < 8.
        if (ph128_out != nullptr && qg_gate_base != nullptr && sm.s_args.ph128_total_rows > 0) {
            const int ptid = fp16_fresh_tid();
            const int phh = ptid >> 4;
            const int pl16 = ptid & 15;
            const bool active_p = (phh < gqa);
            const int phead = sm.s_args.kh * gqa + phh;
            float lam = 0.0f;
            if (active_p) {
                // 0-shfl +0 B SMEM PerHead128 fused sigmoid + 2x128 compact U8 quantization.
                const float4* gp = reinterpret_cast<const float4*>(
                    qg_gate_base +
                    (size_t(sm.s_args.ph128_row_idx) * size_t(sm.s_args.heads) + size_t(phead)) * 512u +
                    256u + size_t(pl16 * 16));
                auto mul_sig4 = [](float4& v, float4 g) {
                    v.x *= fp16_sigmoidf(g.x);
                    v.y *= fp16_sigmoidf(g.y);
                    v.z *= fp16_sigmoidf(g.z);
                    v.w *= fp16_sigmoidf(g.w);
                };
                mul_sig4(a0, gp[0]);
                mul_sig4(a1, gp[1]);
                mul_sig4(a2, gp[2]);
                mul_sig4(a3, gp[3]);

                auto peak4 = [](float4 v) {
                    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                };
                lam = fmaxf(fmaxf(peak4(a0), peak4(a1)), fmaxf(peak4(a2), peak4(a3)));
            }
            float* s_red = &sm.stage.k_phase.red[0][0];
            s_red[ptid] = lam;
            __syncthreads();
            const int b8 = ptid & ~7;
            const float am = fmaxf(
                fmaxf(fmaxf(s_red[b8 + 0], s_red[b8 + 1]), fmaxf(s_red[b8 + 2], s_red[b8 + 3])),
                fmaxf(fmaxf(s_red[b8 + 4], s_red[b8 + 5]), fmaxf(s_red[b8 + 6], s_red[b8 + 7])));
            __syncthreads();

            const bool nz = (am > 0.0f);
            const float q_inv = nz ? (127.0f / am) : 0.0f;
            const float hsc = nz ? (am * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            const int h_total = sm.s_args.heads;
            const size_t n_in_ph = size_t(h_total) * 256u;
            uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
            if (active_p) {
                uint4 packed;
                packed.x = fp16_pack4_u8(a0, q_inv, nz, lsum);
                packed.y = fp16_pack4_u8(a1, q_inv, nz, lsum);
                packed.z = fp16_pack4_u8(a2, q_inv, nz, lsum);
                packed.w = fp16_pack4_u8(a3, q_inv, nz, lsum);
                uint8_t* dst_u8 = base_u8 + size_t(sm.s_args.ph128_row_idx) * n_in_ph +
                                  size_t(phead) * 256u + size_t(pl16 * 16);
                *reinterpret_cast<uint4*>(dst_u8) = packed;
            }

            uint32_t* s_u = reinterpret_cast<uint32_t*>(s_red);
            s_u[ptid] = active_p ? lsum : 0u;
            __syncthreads();
            if (active_p && (pl16 & 7) == 0) {
                const uint32_t tot_u =
                    ((s_u[b8 + 0] + s_u[b8 + 1]) + (s_u[b8 + 2] + s_u[b8 + 3])) +
                    ((s_u[b8 + 4] + s_u[b8 + 5]) + (s_u[b8 + 6] + s_u[b8 + 7]));
                const int grp = pl16 >> 3;
                const size_t n_heads_ph = size_t(h_total) * 2u;
                float* h_scale = reinterpret_cast<float*>(
                    base_u8 + size_t(sm.s_args.ph128_total_rows) * n_in_ph);
                int32_t* h_bias = reinterpret_cast<int32_t*>(
                    base_u8 + size_t(sm.s_args.ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
                const size_t slot = size_t(sm.s_args.ph128_row_idx) * n_heads_ph + size_t(phead * 2 + grp);
                h_scale[slot] = hsc;
                h_bias[slot] = int32_t(131072u - (tot_u << 3));
            }
            return;
        }

        if (active_h) {
            float4* out4 = reinterpret_cast<float4*>(out_row + size_t(head_idx) * 256u + size_t(l16 * 16));
            auto st128 = [](float4* p, float4 v) {
                *p = v;
#if defined(__MUSA_ARCH__)
                asm volatile("" ::: "memory");
#endif
            };
            st128(out4 + 0, a0); st128(out4 + 1, a1); st128(out4 + 2, a2); st128(out4 + 3, a3);
        }
    }
#else
    const int gqa = heads / kv_heads;
    const int tid = int(threadIdx.x);
    const int hh = tid >> 4;
    const int l16 = tid & 15;
    const bool active_h = (hh < gqa);
    if (tid < 8) {
        sm.s_ts[tid] = make_float2(-INFINITY, 0.0f);
    }

    // Split-half lane mapping eliminates 4-way LDS bank conflicts (2-way hardware floor, 0 padding):
    //   q0,q1 / a0,a1 cover [l16*8 .. l16*8+7]        (kbuf/vbuf[u][l16],      grp 0 [0..127])
    //   q2,q3 / a2,a3 cover [128+l16*8 .. 128+l16*8+7] (kbuf/vbuf[u][l16 + 16], grp 1 [128..255])
    // Wave R21-B: Guard Q load with hh < gqa so non-8 GQA (e.g. TP3 6:1, 4:2) never reads OOB
    // while keeping all 128 threads participating in K/V cooperative loads and barriers.
    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active_h) {
        const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;
        const float4* qlo = reinterpret_cast<const float4*>(q_h + size_t(l16 * 8));
        const float4* qhi = reinterpret_cast<const float4*>(q_h + 128u + size_t(l16 * 8));
        q0 = qlo[0];
        q1 = qlo[1];
        q2 = qhi[0];
        q3 = qhi[1];
    }

    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int clamped_keys = (n_keys > 0) ? n_keys : 0;
    const int chunk = (clamped_keys > 0) ? ((clamped_keys + splits - 1) / splits) : 0;
    const int beg = split * chunk;
    const int end = (beg < clamped_keys) ? min(clamped_keys, beg + chunk) : beg;

    const size_t kv_row_u4 = size_t(kv_heads) * 32u;
    const uint4* kc_u4 = reinterpret_cast<const uint4*>(kc) + size_t(kh) * 32u;
    const uint4* vc_u4 = reinterpret_cast<const uint4*>(vc) + size_t(kh) * 32u;

    __syncthreads();

#pragma unroll 1
    for (int t0 = beg; t0 < end; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, end - t0);
        if constexpr (Selected || SiblingTree) {
            const int itid = int(threadIdx.x);
            if (itid < kTileKeys) {
                if (itid < n_tile) {
                    if constexpr (Selected) {
                        const int32_t kid = sel_ids[t0 + itid];
                        if constexpr (SiblingTree) {
                            sm.s_ids[itid] = (kid >= 0 && (kid <= sibling_base_slot || kid == sibling_self_slot)) ? kid : -1;
                        } else {
                            sm.s_ids[itid] = (kid >= 0) ? kid : -1;
                        }
                    } else {
                        const int32_t kid = t0 + itid;
                        sm.s_ids[itid] = (kid <= sibling_base_slot || kid == sibling_self_slot) ? kid : -1;
                    }
                } else {
                    sm.s_ids[itid] = -1;
                }
            }
            __syncthreads();
        }

        // K phase: 8 keys/step (2x global_load_dwordx4 MLP), 2x 4-key wave32 ds_swizzle reduce.
        {
            const int n_octs = (n_tile + 7) >> 3;
#pragma unroll 1
            for (int g = 0; g < n_octs; ++g) {
                const int k0 = g << 3;
                {
                    const int ltid = int(threadIdx.x);
                    const int kslot = ltid >> 5;
                    const int lane32 = ltid & 31;
                    const int k_pos0 = k0 + kslot;
                    const int k_pos1 = k0 + 4 + kslot;
                    int32_t kid0, kid1;
                    if constexpr (Selected || SiblingTree) {
                        kid0 = (k_pos0 < n_tile) ? sm.s_ids[k_pos0] : -1;
                        kid1 = (k_pos1 < n_tile) ? sm.s_ids[k_pos1] : -1;
                    } else {
                        kid0 = (k_pos0 < n_tile) ? (t0 + k_pos0) : -1;
                        kid1 = (k_pos1 < n_tile) ? (t0 + k_pos1) : -1;
                    }
                    uint4 ld0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 ld1 = make_uint4(0u, 0u, 0u, 0u);
                    if (kid0 >= 0) {
                        ld0 = kc_u4[size_t(kid0) * kv_row_u4 + size_t(lane32)];
                    }
                    if (kid1 >= 0) {
                        ld1 = kc_u4[size_t(kid1) * kv_row_u4 + size_t(lane32)];
                    }
                    sm.stage.k_load.kbuf[kslot][lane32] = ld0;
                    sm.stage.k_load.kbuf[kslot + 4][lane32] = ld1;
                }
                __syncthreads();

                auto store_k_weight = [&](int u, float dv) {
                    const int kp = k0 + u;
                    if (kp < n_tile) {
                        if constexpr (Selected || SiblingTree) {
                            sm.weights[kp][hh] = (sm.s_ids[kp] >= 0) ? (dv * scale) : -INFINITY;
                        } else {
                            sm.weights[kp][hh] = dv * scale;
                        }
                    } else if (kp < kTileKeys) {
                        sm.weights[kp][hh] = -INFINITY;
                    }
                };
#pragma unroll
                for (int p = 0; p < 8; p += 4) {
                    float d0 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 0], l16);
                    float d1 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 1], l16);
                    float d2 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 2], l16);
                    float d3 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 3], l16);
                    d0 = fp16_hip_sub16_sum(d0);
                    d1 = fp16_hip_sub16_sum(d1);
                    d2 = fp16_hip_sub16_sum(d2);
                    d3 = fp16_hip_sub16_sum(d3);
                    if (l16 == 0) {
                        store_k_weight(p + 0, d0);
                        store_k_weight(p + 1, d1);
                        store_k_weight(p + 2, d2);
                        store_k_weight(p + 3, d3);
                    }
                }
                __syncthreads();
            }
        }

        // 128T parallel online softmax (wave32 ds_swizzle, 0 barriers).
        {
            bool valid_k = (l16 < n_tile);
            if constexpr (Selected || SiblingTree) {
                valid_k = valid_k && (sm.s_ids[l16] >= 0);
            }
            const float sc_val = valid_k ? sm.weights[l16][hh] : -INFINITY;
            const float tmax = fp16_hip_sub16_max(sc_val);
            const float old_top = sm.s_ts[hh].x;
            const float old_sum = sm.s_ts[hh].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            const float w = (valid_k && isfinite(new_top) && isfinite(sc_val))
                ? fp16_expf(sc_val - new_top) : 0.0f;
            sm.weights[l16][hh] = w;
            const float tsum = fp16_hip_sub16_sum(w);
            if (l16 == 0) {
                sm.s_ts[hh].x = new_top;
                sm.s_ts[hh].y = old_sum * sh + tsum;
            }
            a0.x *= sh; a0.y *= sh; a0.z *= sh; a0.w *= sh;
            a1.x *= sh; a1.y *= sh; a1.z *= sh; a1.w *= sh;
            a2.x *= sh; a2.y *= sh; a2.z *= sh; a2.w *= sh;
            a3.x *= sh; a3.y *= sh; a3.z *= sh; a3.w *= sh;
        }

        // V phase: 8 keys/step (2x global_load_dwordx4 MLP), fully unrolled 8-key FMA.
        {
            const int n_octs = (n_tile + 7) >> 3;
#pragma unroll 1
            for (int g = 0; g < n_octs; ++g) {
                const int v0 = g << 3;
                {
                    const int ltid = int(threadIdx.x);
                    const int vslot = ltid >> 5;
                    const int lane32 = ltid & 31;
                    const int v_pos0 = v0 + vslot;
                    const int v_pos1 = v0 + 4 + vslot;
                    int32_t kid0, kid1;
                    if constexpr (Selected || SiblingTree) {
                        kid0 = (v_pos0 < n_tile) ? sm.s_ids[v_pos0] : -1;
                        kid1 = (v_pos1 < n_tile) ? sm.s_ids[v_pos1] : -1;
                    } else {
                        kid0 = (v_pos0 < n_tile) ? (t0 + v_pos0) : -1;
                        kid1 = (v_pos1 < n_tile) ? (t0 + v_pos1) : -1;
                    }
                    uint4 ld0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 ld1 = make_uint4(0u, 0u, 0u, 0u);
                    if (kid0 >= 0) {
                        ld0 = vc_u4[size_t(kid0) * kv_row_u4 + size_t(lane32)];
                    }
                    if (kid1 >= 0) {
                        ld1 = vc_u4[size_t(kid1) * kv_row_u4 + size_t(lane32)];
                    }
                    sm.stage.v_phase.vbuf[vslot][lane32] = ld0;
                    sm.stage.v_phase.vbuf[vslot + 4][lane32] = ld1;
                }
                __syncthreads();

#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float w = sm.weights[v0 + u][hh];
                    fp16_fma16_split(a0, a1, a2, a3, w, sm.stage.v_phase.vbuf[u], l16);
                }
                __syncthreads();
            }
        }
    }

    const int etid = fp16_fresh_tid();
    const int ehh = etid >> 4;
    const int el16 = etid & 15;
    if (ehh >= gqa) return;
    const int head_idx = kh * gqa + ehh;
    if constexpr (!DirectSplit1) {
        float* r_dst = rec + size_t(head_idx) * size_t(stride) +
                       size_t(split) * size_t(kFp16RecordFloats);
        if (el16 == 0) {
            r_dst[0] = sm.s_ts[ehh].x;
            r_dst[1] = sm.s_ts[ehh].y;
        }
        float2* dst_lo = reinterpret_cast<float2*>(r_dst + 2 + el16 * 8);
        dst_lo[0] = make_float2(a0.x, a0.y);
        dst_lo[1] = make_float2(a0.z, a0.w);
        dst_lo[2] = make_float2(a1.x, a1.y);
        dst_lo[3] = make_float2(a1.z, a1.w);
        float2* dst_hi = reinterpret_cast<float2*>(r_dst + 2 + 128 + el16 * 8);
        dst_hi[0] = make_float2(a2.x, a2.y);
        dst_hi[1] = make_float2(a2.z, a2.w);
        dst_hi[2] = make_float2(a3.x, a3.y);
        dst_hi[3] = make_float2(a3.z, a3.w);
        return;
    } else {
        const float sum_h = sm.s_ts[ehh].y;
        const float inv = (sum_h > 0.0f) ? fp16_rcpf(sum_h) : 0.0f;
        a0.x *= inv; a0.y *= inv; a0.z *= inv; a0.w *= inv;
        a1.x *= inv; a1.y *= inv; a1.z *= inv; a1.w *= inv;
        a2.x *= inv; a2.y *= inv; a2.z *= inv; a2.w *= inv;
        a3.x *= inv; a3.y *= inv; a3.z *= inv; a3.w *= inv;

        if (ph128_out != nullptr && qg_gate_base != nullptr && ph128_total_rows > 0) {
            const float* qg_h = qg_gate_base +
                (size_t(ph128_row_idx) * size_t(heads) + size_t(head_idx)) * 512u + 256u;
            const float4* glo = reinterpret_cast<const float4*>(qg_h + size_t(el16 * 8));
            const float4* ghi = reinterpret_cast<const float4*>(qg_h + 128u + size_t(el16 * 8));
            auto mul_sig4 = [](float4& v, float4 g) {
                v.x *= fp16_sigmoidf(g.x);
                v.y *= fp16_sigmoidf(g.y);
                v.z *= fp16_sigmoidf(g.z);
                v.w *= fp16_sigmoidf(g.w);
            };
            mul_sig4(a0, glo[0]);
            mul_sig4(a1, glo[1]);
            mul_sig4(a2, ghi[0]);
            mul_sig4(a3, ghi[1]);

            auto peak4 = [](float4 v) {
                return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            };
            // Split-half alignment: 16 lanes of a0,a1 form grp 0 [0..127]; 16 lanes of a2,a3 form grp 1 [128..255].
            const float am0 = fp16_hip_sub16_max(fmaxf(peak4(a0), peak4(a1)));
            const float am1 = fp16_hip_sub16_max(fmaxf(peak4(a2), peak4(a3)));

            const bool nz0 = (am0 > 0.0f);
            const float q_inv0 = nz0 ? (127.0f / am0) : 0.0f;
            uint32_t lsum0 = 0u;
            uint2 packed0;
            packed0.x = fp16_pack4_u8(a0, q_inv0, nz0, lsum0);
            packed0.y = fp16_pack4_u8(a1, q_inv0, nz0, lsum0);

            const bool nz1 = (am1 > 0.0f);
            const float q_inv1 = nz1 ? (127.0f / am1) : 0.0f;
            uint32_t lsum1 = 0u;
            uint2 packed1;
            packed1.x = fp16_pack4_u8(a2, q_inv1, nz1, lsum1);
            packed1.y = fp16_pack4_u8(a3, q_inv1, nz1, lsum1);

            const size_t n_in_ph = size_t(heads) * 256u;
            uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
            uint8_t* dst_head = base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u;
            *reinterpret_cast<uint2*>(dst_head + size_t(el16 * 8)) = packed0;
            *reinterpret_cast<uint2*>(dst_head + 128u + size_t(el16 * 8)) = packed1;

            const uint32_t tot_u0 = fp16_hip_sub16_sum_u32(lsum0);
            const uint32_t tot_u1 = fp16_hip_sub16_sum_u32(lsum1);
            if (el16 == 0) {
                const size_t n_heads_ph = size_t(heads) * 2u;
                float* h_scale = reinterpret_cast<float*>(
                    base_u8 + size_t(ph128_total_rows) * n_in_ph);
                int32_t* h_bias = reinterpret_cast<int32_t*>(
                    base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
                const size_t slot0 = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx * 2);
                h_scale[slot0 + 0u] = nz0 ? (am0 * (1.0f / 127.0f)) : 0.0f;
                h_bias[slot0 + 0u] = int32_t(131072u - (tot_u0 << 3));
                h_scale[slot0 + 1u] = nz1 ? (am1 * (1.0f / 127.0f)) : 0.0f;
                h_bias[slot0 + 1u] = int32_t(131072u - (tot_u1 << 3));
            }
            return;
        }

        float* out_h = out_row + size_t(head_idx) * 256u;
        float4* out_lo = reinterpret_cast<float4*>(out_h + size_t(el16 * 8));
        out_lo[0] = a0;
        out_lo[1] = a1;
        float4* out_hi = reinterpret_cast<float4*>(out_h + 128u + size_t(el16 * 8));
        out_hi[0] = a2;
        out_hi[1] = a3;
    }
#endif
}

struct Fp16MergeSmem {
    float s_top[kFp16MaxSplits];   //   256 B
    float s_w[kFp16MaxSplits];     //   256 B
    float s_buf[kHeadDim];         // 1,024 B
    float s_am[2];                 //     8 B
    uint32_t s_u8[8];              //    32 B
    float inv_sum;                 //     4 B
};
static_assert(sizeof(Fp16MergeSmem) <= 2048u, "Fp16MergeSmem must stay <= 2,048 B");

__device__ __forceinline__ void ov_fp16_merge_core(
    Fp16MergeSmem& sm,
    const float* __restrict__ rec_h,
    float* __restrict__ out_h,
    int splits,
    const float* __restrict__ qg_gate,
    void* __restrict__ ph128_out,
    int heads,
    int head_idx,
    int ph128_total_rows,
    int ph128_row_idx) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_PLATFORM_AMD__)
    // Wave32 parallel split-K normalization:
    //   splits <= 32 -> Wave0 single-pass in registers + 1 __syncthreads()
    //   32 < splits <= 64 -> Wave0 & Wave1 parallel + 2 __syncthreads()
    // Uses sm.s_am[0..1] for wmax and sm.s_buf[0..1] for wsum (disjoint -> 0 WAR race).
    if (splits <= 32) {
        if (tid < 32) {
            const bool active = (tid < splits);
            const float top_s = active ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float sum_s = active ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float cand_top = (sum_s > 0.0f) ? top_s : -INFINITY;
            const float top_max = fp16_hip_wave32_max(cand_top);
            const float sw = (sum_s > 0.0f && isfinite(top_max))
                ? fp16_expf(top_s - top_max)
                : 0.0f;
            if (active) sm.s_w[tid] = sw;
            const float tot = fp16_hip_wave32_sum(sum_s * sw);
            if (tid == 0) {
                sm.s_buf[0] = tot;
                sm.s_buf[1] = 0.0f;
            }
        }
    } else {
        float top_s = -INFINITY;
        float sum_s = 0.0f;
        if (tid < 64) {
            const bool active = (tid < splits);
            if (active) {
                top_s = rec_h[size_t(tid) * kFp16RecordFloats + 0u];
                sum_s = rec_h[size_t(tid) * kFp16RecordFloats + 1u];
            }
            const float cand_top = (sum_s > 0.0f) ? top_s : -INFINITY;
            const float wmax = fp16_hip_wave32_max(cand_top);
            if ((tid & 31) == 0) sm.s_am[tid >> 5] = wmax;
        }
        __syncthreads();
        if (tid < 64) {
            const float top_max = fmaxf(sm.s_am[0], sm.s_am[1]);
            const float sw = (sum_s > 0.0f && isfinite(top_max))
                ? fp16_expf(top_s - top_max)
                : 0.0f;
            if (tid < splits) sm.s_w[tid] = sw;
            const float wsum = fp16_hip_wave32_sum(sum_s * sw);
            if ((tid & 31) == 0) sm.s_buf[tid >> 5] = wsum;
        }
    }
    __syncthreads();
    const float tot_sum = sm.s_buf[0] + sm.s_buf[1];
    const float inv_sum = (tot_sum > 0.0f) ? fp16_rcpf(tot_sum) : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int s = 0;
#pragma unroll 1
    for (; s + 3 < splits; s += 4) {
        const float v0 = rec_h[size_t(s + 0) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v1 = rec_h[size_t(s + 1) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v2 = rec_h[size_t(s + 2) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v3 = rec_h[size_t(s + 3) * kFp16RecordFloats + 2u + size_t(tid)];
        acc0 = fmaf(v0, sm.s_w[s + 0], acc0);
        acc1 = fmaf(v1, sm.s_w[s + 1], acc1);
        acc2 = fmaf(v2, sm.s_w[s + 2], acc2);
        acc3 = fmaf(v3, sm.s_w[s + 3], acc3);
    }
    for (; s < splits; ++s) {
        acc0 = fmaf(rec_h[size_t(s) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s], acc0);
    }
    const float acc = (acc0 + acc1) + (acc2 + acc3);
    float val = acc * inv_sum;

    if (ph128_out == nullptr || qg_gate == nullptr) {
        out_h[tid] = val;
        return;
    }

    // PerHead128 fused sigmoid + 2x128 compact U8 quantization (2 barriers; sm.s_buf[8..15] disjoint from [0..1]).
    val *= fp16_sigmoidf(qg_gate[256 + tid]);
    {
        const float wmax = fp16_hip_wave32_max(fabsf(val));
        if ((tid & 31) == 0) sm.s_buf[8 + (tid >> 5)] = wmax;
    }
    __syncthreads();

    const int sub = tid >> 7;
    const float* p4 = &sm.s_buf[8 + sub * 4];
    const float am = fmaxf(fmaxf(p4[0], p4[1]), fmaxf(p4[2], p4[3]));
    const bool nz = (am > 0.0f);
    const float q_inv = nz ? (127.0f / am) : 0.0f;
    uint32_t q_code = 128u;
    if (nz) {
        int q = fp16_float2int_rn(val * q_inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        q_code = uint32_t(q + 128);
    }

    const size_t n_in_ph = size_t(heads) * 256u;
    uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
    base_u8[size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u + size_t(tid)] =
        static_cast<uint8_t>(q_code);

    {
        const uint32_t wsum = fp16_hip_wave32_sum_u32(q_code);
        if ((tid & 31) == 0) sm.s_u8[tid >> 5] = wsum;
    }
    __syncthreads();

    if (tid < 2) {
        const float* pm = &sm.s_buf[8 + tid * 4];
        const float am_sub = fmaxf(fmaxf(pm[0], pm[1]), fmaxf(pm[2], pm[3]));
        const float hsc_sub = (am_sub > 0.0f) ? (am_sub * (1.0f / 127.0f)) : 0.0f;
        const uint32_t tot_u = (sm.s_u8[tid * 4 + 0] + sm.s_u8[tid * 4 + 1]) +
                               (sm.s_u8[tid * 4 + 2] + sm.s_u8[tid * 4 + 3]);
        const size_t n_heads_ph = size_t(heads) * 2u;
        float* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
        int32_t* h_bias = reinterpret_cast<int32_t*>(
            base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
        const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx * 2 + tid);
        h_scale[slot] = hsc_sub;
        h_bias[slot] = int32_t(131072u - (tot_u << 3));
    }
#else
    if (tid < splits) {
        sm.s_top[tid] = rec_h[size_t(tid) * kFp16RecordFloats + 0u];
        sm.s_w[tid] = rec_h[size_t(tid) * kFp16RecordFloats + 1u];
    }
    __syncthreads();

    if (tid == 0) {
        float top_max = -INFINITY;
#pragma unroll 1
        for (int s = 0; s < splits; ++s) {
            if (sm.s_w[s] > 0.0f) top_max = fmaxf(top_max, sm.s_top[s]);
        }
        sm.s_am[0] = top_max;
    }
    __syncthreads();
    if (tid < splits) {
        const float top_max = sm.s_am[0];
        const float old_sum = sm.s_w[tid];
        const float sw = (old_sum > 0.0f && isfinite(top_max))
            ? fp16_expf(sm.s_top[tid] - top_max)
            : 0.0f;
        sm.s_buf[tid] = old_sum * sw;
        sm.s_w[tid] = sw;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll 1
        for (int s = 0; s < splits; ++s) {
            tot += sm.s_buf[s];
        }
        sm.inv_sum = (tot > 0.0f) ? fp16_rcpf(tot) : 0.0f;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    int s = 0;
#pragma unroll 1
    for (; s + 1 < splits; s += 2) {
        const float v0 = rec_h[size_t(s) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v1 = rec_h[size_t(s + 1) * kFp16RecordFloats + 2u + size_t(tid)];
        acc0 = fmaf(v0, sm.s_w[s], acc0);
        acc1 = fmaf(v1, sm.s_w[s + 1], acc1);
    }
    if (s < splits) {
        acc0 = fmaf(rec_h[size_t(s) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s], acc0);
    }
    const float acc = acc0 + acc1;
    float val = acc * sm.inv_sum;

    if (ph128_out == nullptr || qg_gate == nullptr) {
        out_h[tid] = val;
        return;
    }

    // 0-shfl PerHead128 fused sigmoid + 2x128 compact U8 quantization.
#if defined(__MUSA_BUILD__)
    val *= herd::musa_math::sigmoidf_fast(qg_gate[256 + tid]);
#else
    val *= fp16_sigmoidf(qg_gate[256 + tid]);
#endif
    sm.s_buf[tid] = fabsf(val);
    __syncthreads();
    if (tid < 8) {
        reinterpret_cast<float*>(sm.s_u8)[tid] = fp16_reduce32_max(&sm.s_buf[tid * 32]);
    }
    __syncthreads();
    if (tid < 2) {
        const float* p4 = reinterpret_cast<const float*>(sm.s_u8) + tid * 4;
        sm.s_am[tid] = fmaxf(fmaxf(p4[0], p4[1]), fmaxf(p4[2], p4[3]));
    }
    __syncthreads();

    const int sub = tid >> 7;
    const float am = sm.s_am[sub];
    const bool nz = (am > 0.0f);
    const float q_inv = nz ? (127.0f / am) : 0.0f;
    uint32_t q_code = 128u;
    if (nz) {
        int q = fp16_float2int_rn(val * q_inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        q_code = uint32_t(q + 128);
    }

    const size_t n_in_ph = size_t(heads) * 256u;
    uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
    base_u8[size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u + size_t(tid)] =
        static_cast<uint8_t>(q_code);

    reinterpret_cast<uint32_t*>(sm.s_buf)[tid] = q_code;
    __syncthreads();
    if (tid < 8) {
        sm.s_u8[tid] = fp16_reduce32_sum_u32(&reinterpret_cast<const uint32_t*>(sm.s_buf)[tid * 32]);
    }
    __syncthreads();
    if (tid < 2) {
        const float am_sub = sm.s_am[tid];
        const float hsc_sub = (am_sub > 0.0f) ? (am_sub * (1.0f / 127.0f)) : 0.0f;
        const uint32_t tot_u = (sm.s_u8[tid * 4 + 0] + sm.s_u8[tid * 4 + 1]) +
                               (sm.s_u8[tid * 4 + 2] + sm.s_u8[tid * 4 + 3]);
        const size_t n_heads_ph = size_t(heads) * 2u;
        float* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
        int32_t* h_bias = reinterpret_cast<int32_t*>(
            base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
        const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx * 2 + tid);
        h_scale[slot] = hsc_sub;
        h_bias[slot] = int32_t(131072u - (tot_u << 3));
    }
#endif
}

