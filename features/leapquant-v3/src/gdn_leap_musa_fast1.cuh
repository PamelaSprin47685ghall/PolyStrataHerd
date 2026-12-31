#if defined(__MUSA_BUILD__)
// Wave M10-Q3: Zero-atomic, zero-SLC-barrier 1-pass Split-V GDN Raw-FP16 state kernel.
// Wave CDM-14: SMEM `s_args` parking + `FIXED_ROWS=2` specialization drops Split-V VGPRs from
// ~100 -> <=64 (restoring full 2/4 CTA/MP occupancy on mp_21) while preserving 0 LMEM, 0 atomics,
// and static SMEM <= 1,712 B (V2) / 1,456 B (V4) (well below the 3,072 B 4-Cluster cliff).
// V2 (64x512T, 2 CTA/MP = 32 warps/MP, SMEM 1,712 B) and V4 (128x256T, 4 CTA/MP = 32 warps/MP, SMEM 1,456 B).
// 8 threads/row halves live FP16 state VGPRs (4 -> 2 uint4 = 8 VGPR, 0 LMEM) and applies exact
// multiplicative commutativity `o * o_norm * dev_output_gate(z)` once per head here (eliminating 64x
// redundant z/expf in wo), emitting 4x32-row partial sum-of-squares `ss_out[rows, v_heads, 4]` for wo inv_rms.
template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256),
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires (2, 512) or (4, 256)");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires FIXED_ROWS in {0, 2, 3, 4}");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_out[kRowsPerCta];
#if defined(__MUSA_BUILD__)
    __shared__ float s_red[128]; // 512 B 0-shfl scratch ([0..63] L2/pred/o, [64..71] warp sums; V4: 1,936 B, V2: 2,192 B <= 2,200 B!)
#else
    __shared__ float s_warp[8];
#endif
    __shared__ struct {
        uint64_t qkv;
        uint64_t decay;
        uint64_t share;
        uint64_t state_h;
        uint64_t out;
        uint64_t ss_out;
        uint64_t z_base;
        uint64_t o_norm;
        uint64_t snap_state_h;
        std::size_t snap_stride;
        uint32_t z_row_stride;
        uint32_t d_inner;
        uint32_t row_n;
        float eps;
        int k_heads;
        int v_heads;
        int rows;
        int h;
        int sub_v;
        unsigned snaps;
        uint16_t hk;
        uint16_t v0;
        uint8_t output_sigmoid;
    } s_args;

    if (tid == 0) {
        const int h_i = int(blockIdx.x);
        const int sub_v_i = int(blockIdx.y);
        const uint32_t d_inner_v = uint32_t(v_heads) * uint32_t(kHeadDim);
        const uint32_t row_n_v = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
        float* const state_h_p = state_fp16 + std::size_t(h_i) * kRawFp16HeadFloats;
        float* const snap_h_p = snap_state ? (snap_state + std::size_t(h_i) * kRawFp16HeadFloats) : nullptr;
        s_args.qkv = reinterpret_cast<uint64_t>(qkv);
        s_args.decay = reinterpret_cast<uint64_t>(decay);
        s_args.share = reinterpret_cast<uint64_t>(share);
        s_args.state_h = reinterpret_cast<uint64_t>(state_h_p);
        s_args.out = reinterpret_cast<uint64_t>(out);
        s_args.ss_out = reinterpret_cast<uint64_t>(ss_out);
        s_args.z_base = reinterpret_cast<uint64_t>(z_base);
        s_args.o_norm = reinterpret_cast<uint64_t>(o_norm);
        s_args.snap_state_h = reinterpret_cast<uint64_t>(snap_h_p);
        s_args.snap_stride = snap_stride;
        s_args.z_row_stride = uint32_t(z_row_stride);
        s_args.d_inner = d_inner_v;
        s_args.row_n = row_n_v;
        s_args.eps = eps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.rows = rows;
        s_args.h = h_i;
        s_args.sub_v = sub_v_i;
        s_args.snaps = snaps;
        s_args.hk = uint16_t(h_i % k_heads);
        s_args.v0 = uint16_t(sub_v_i * kRowsPerCta);
        s_args.output_sigmoid = output_sigmoid ? 1u : 0u;
    }
    __syncthreads();
    // On-chip __shared__ s_args read barrier blocks LLVM LICM from hoisting pointers into live VGPRs.
    const __volatile__ auto& sa = s_args;
#if defined(__MUSA_BUILD__)
    // Wave X71 static invariant audit: verify s_args stays bounded and V4 (4,256) static SMEM
    // stays safely <= 2,200 B (well below the 3,072 B 4-Cluster cliff on mp_21).
    static_assert(sizeof(s_args) <= 256u, "Split-V s_args exceeds 256 B budget");
    static_assert(!(V_SPLITS == 4 && BLOCK_T == 256) ||
                      (sizeof(s_q) + sizeof(s_k) + sizeof(s_v) + sizeof(s_out) + sizeof(s_red) + sizeof(s_args)) <= 2200u,
                  "Split-V V4 static SMEM exceeds 2,200 B budget");
#endif

    uint4 s0, s1;
    {
        const int row = int(sa.v0) + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        s0 = sp[g];
        s1 = sp[8 + g];
    }

    const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;
#pragma unroll 1
    for (int t = 0; t < n_rows; ++t) {
#if defined(__MUSA_BUILD__)
        // Wave X5-P0: Block MTGPU LLVM LICM from hoisting 16+ tid-derived SMEM index VGPRs
        // out of the row loop across the update8_dotq peak (drops V4 <4,256,*,*> <= 64 VGPR).
        int tid_iter = int(threadIdx.x);
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(tid_iter));
#endif
        const int tid = tid_iter;
        const int local_r = tid >> 3;
        const int g = tid & 7;
#endif
        {
            const int hk_l = sa.hk;
            const int kh_l = sa.k_heads;
            const int h_l = sa.h;
            const int v0_l = int(sa.v0);
            const float* qkv_t = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.qkv)) + uint32_t(t) * sa.row_n;
            float qk_val = 0.0f;
            if (tid < kHeadDim) {
                qk_val = qkv_t[hk_l * kHeadDim + tid];
            } else if (tid < 2 * kHeadDim) {
                qk_val = qkv_t[(hk_l + kh_l) * kHeadDim + (tid - kHeadDim)];
            }
            if constexpr (BLOCK_T == 512) {
                if (tid >= 2 * kHeadDim && tid < 2 * kHeadDim + kRowsPerCta) {
                    const int lv = tid - 2 * kHeadDim;
                    s_v[lv] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + lv];
                }
            } else {
                if (tid < kRowsPerCta) {
                    s_v[tid] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + tid];
                }
            }
#if defined(__MUSA_BUILD__)
            // Wave X3-B + X5-P0 (CF-06): 0-shfl 0-ULP SMEM L2 reduction with single shared rsqrtf_fast.
            if (tid < kHeadDim) {
                s_q[tid] = qk_val * qk_val;
            } else if (tid < 2 * kHeadDim) {
                s_k[tid - kHeadDim] = qk_val * qk_val;
            }
            __syncthreads();
            if (tid < 64) {
                const int w = tid >> 3;
                const int j = tid & 7;
                const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
                s_red[tid] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
            }
            __syncthreads();
            if (tid < 8) {
                const float* p = s_red + tid * 8;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float bj = p[j] + p[j + 4];
                    if (j == 0)      b0 = bj;
                    else if (j == 1) b1 = bj;
                    else if (j == 2) b2 = bj;
                    else             b3 = bj;
                }
                s_red[64 + tid] = (b0 + b2) + (b1 + b3);
            }
            __syncthreads();

            const float eps_l = sa.eps;
            if (tid < 2 * kHeadDim) {
                const bool is_q = (tid < kHeadDim);
                const int base_s = is_q ? 64 : 68;
                const float ss = (s_red[base_s + 0] + s_red[base_s + 1]) +
                                 (s_red[base_s + 2] + s_red[base_s + 3]);
                const float inv_n = herd::musa_math::rsqrtf_fast(ss + eps_l);
                if (is_q) {
                    s_q[tid] = qk_val * inv_n * 0.08838834764831845f;
                } else {
                    s_k[tid - kHeadDim] = qk_val * inv_n;
                }
            }
#else
            float sq = qk_val * qk_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0 && tid < 2 * kHeadDim) s_warp[tid >> 5] = sq;
            __syncthreads();

            const float eps_l = sa.eps;
            if (tid < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[tid] = qk_val * rsqrtf(ss + eps_l) * (1.0f / sqrtf(float(kHeadDim)));
            } else if (tid < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps_l);
            }
#endif
        }
        __syncthreads();

        const uint32_t th_idx = uint32_t(t) * uint32_t(sa.v_heads) + uint32_t(sa.h);
        const float dc = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.decay))[th_idx];

        const int k_off0 = g * 8;
        float p0 = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        float p1 = raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 64);
#if defined(__MUSA_BUILD__)
        // Wave X3-B + X5-P0 (CF-06): 0-shfl 0-ULP 8-lane pred reduction preserving exact ((p0+p0_hi)+p1)+p1_hi order.
        if constexpr (V_SPLITS == 4) {
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = p0;
            __syncthreads();
            float acc_p = 0.0f;
            if (g < 4) acc_p = (p0 + s_red[local_r * 4 + g]) + p1;
            __syncthreads();
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = p1;
            __syncthreads();
            if (g < 4) s_red[local_r * 4 + g] = acc_p + s_red[local_r * 4 + g];
            __syncthreads();
            if (g == 0) {
                const int b = local_r * 4;
                s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
            }
            __syncthreads();
        } else {
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const int r_in = local_r - pass * 32;
                const bool in_pass = (r_in >= 0 && r_in < 32);
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = p0;
                __syncthreads();
                float acc_p = 0.0f;
                if (in_pass && g < 4) acc_p = (p0 + s_red[r_in * 4 + g]) + p1;
                __syncthreads();
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = p1;
                __syncthreads();
                if (in_pass && g < 4) s_red[r_in * 4 + g] = acc_p + s_red[r_in * 4 + g];
                __syncthreads();
                if (in_pass && g == 0) {
                    const int b = r_in * 4;
                    s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
                }
                __syncthreads();
            }
        }
        const float pred = s_out[local_r];
#else
        float p0_hi = __shfl_xor_sync(0xffffffffu, p0, 4);
        float p1_hi = __shfl_xor_sync(0xffffffffu, p1, 4);
        float pred = ((p0 + p0_hi) + p1) + p1_hi;
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);
        pred = __shfl_sync(0xffffffffu, pred, (tid & ~7) | (g & 3));
#endif

        const float sh = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.share))[th_idx];
        const float delta = (s_v[local_r] - pred) * sh;
        float o0 = 0.0f;
        float o1 = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o0);
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o1);
#if defined(__MUSA_BUILD__)
        // Convergent WAR barrier: all lanes finish reading s_out[local_r] before o reduction reuses s_red/s_out!
        __syncthreads();
        if constexpr (V_SPLITS == 4) {
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = o0;
            __syncthreads();
            float acc_o = 0.0f;
            if (g < 4) acc_o = (o0 + s_red[local_r * 4 + g]) + o1;
            __syncthreads();
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = o1;
            __syncthreads();
            if (g < 4) s_red[local_r * 4 + g] = acc_o + s_red[local_r * 4 + g];
            __syncthreads();
            if (g == 0) {
                const int b = local_r * 4;
                s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
            }
            __syncthreads();
        } else {
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const int r_in = local_r - pass * 32;
                const bool in_pass = (r_in >= 0 && r_in < 32);
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = o0;
                __syncthreads();
                float acc_o = 0.0f;
                if (in_pass && g < 4) acc_o = (o0 + s_red[r_in * 4 + g]) + o1;
                __syncthreads();
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = o1;
                __syncthreads();
                if (in_pass && g < 4) s_red[r_in * 4 + g] = acc_o + s_red[r_in * 4 + g];
                __syncthreads();
                if (in_pass && g == 0) {
                    const int b = r_in * 4;
                    s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
                }
                __syncthreads();
            }
        }
#else
        float o0_hi = __shfl_xor_sync(0xffffffffu, o0, 4);
        float o1_hi = __shfl_xor_sync(0xffffffffu, o1, 4);
        float o = ((o0 + o0_hi) + o1) + o1_hi;
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);

        if (g == 0) s_out[local_r] = o;
        __syncthreads();
#endif

#if defined(__MUSA_BUILD__)
        if (tid < kRowsPerCta) {
            const float ov = s_out[tid];
            s_red[tid] = ov * ov;
        }
        __syncthreads();
        if (tid < kRowsPerCta) {
            {
                if ((tid & 31) == 0) {
                    const float* p = s_red + tid;
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        const float q0 = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                        const float q1 = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                        const float bj = q0 + q1;
                        if (j == 0)      b0 = bj;
                        else if (j == 1) b1 = bj;
                        else if (j == 2) b2 = bj;
                        else             b3 = bj;
                    }
                    const float o_sq = (b0 + b2) + (b1 + b3);
                    const int sub_v_o = sa.sub_v;
                    const int seg = (V_SPLITS == 2) ? (sub_v_o * 2 + (tid >> 5)) : sub_v_o;
                    auto* ss_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out));
                    ss_p[(uint32_t(t) * uint32_t(sa.v_heads) + uint32_t(sa.h)) * 4u + uint32_t(seg)] = o_sq;
                }
            }
            asm volatile("" ::: "memory");
            {
                float out_val;
                if constexpr (APPLY_GATE) {
                    const uint32_t z_idx = uint32_t(t) * sa.z_row_stride +
                                           uint32_t(sa.h) * uint32_t(kHeadDim) + uint32_t(sa.v0) + uint32_t(tid);
                    const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                    const float g_val = dev_output_gate(zb_p[z_idx], sa.output_sigmoid != 0u);
                    asm volatile("" ::: "memory");
                    const auto* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                    out_val = (s_out[tid] * on_p[uint32_t(sa.v0) + uint32_t(tid)]) * g_val;
                } else {
                    out_val = s_out[tid];
                }
                asm volatile("" ::: "memory");
                const uint32_t out_idx = uint32_t(t) * sa.d_inner +
                                         uint32_t(sa.h) * uint32_t(kHeadDim) + uint32_t(sa.v0) + uint32_t(tid);
                auto* out_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.out));
                out_p[out_idx] = out_val;
            }
        }
#else
        if (tid < kRowsPerCta) {
            const int h_o = sa.h;
            const int vh_o = sa.v_heads;
            const int v0_o = int(sa.v0);
            const int sub_v_o = int(sa.sub_v);
            const float o_val = s_out[tid];
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) {
                const int seg = (V_SPLITS == 2) ? (sub_v_o * 2 + (tid >> 5)) : sub_v_o;
                auto* ss_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out));
                ss_p[(std::size_t(t) * std::size_t(vh_o) + std::size_t(h_o)) * 4u + std::size_t(seg)] = o_sq;
            }
            const std::size_t out_idx = std::size_t(t) * std::size_t(sa.d_inner) + std::size_t(h_o) * kHeadDim + std::size_t(v0_o + tid);
            auto* out_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.out));
            if constexpr (APPLY_GATE) {
                const auto* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                out_p[out_idx] = o_val * on_p[v0_o + tid] *
                    dev_output_gate(zb_p[std::size_t(t) * std::size_t(sa.z_row_stride) + std::size_t(h_o) * kHeadDim + v0_o + tid],
                                    sa.output_sigmoid != 0u);
            } else {
                out_p[out_idx] = o_val;
            }
        }
#endif

        auto* snap_h_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.snap_state_h));
        if (float* dst_snap = leap_snap_of(snap_h_p, sa.snap_stride, sa.snaps, t)) {
            const int row = int(sa.v0) + local_r;
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[8 + g] = s1;
        }
#if defined(__MUSA_BUILD__)
        // Convergent cross-row WAR barrier before next row overwrites s_q/s_k/s_v/s_red.
        __syncthreads();
#endif
    }

    {
        const int row = int(sa.v0) + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        sp[g] = s0;
        sp[8 + g] = s1;
    }
}

#endif
