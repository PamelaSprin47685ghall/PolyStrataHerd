template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_musa_kernel(const float* __restrict__ qg,
                         const float* __restrict__ kraw,
                         const float* __restrict__ vraw,
                         const float* __restrict__ q_norm,
                         const float* __restrict__ k_norm,
                         float* __restrict__ q_out,
                         uint16_t* __restrict__ k_fp16,
                         uint16_t* __restrict__ v_fp16,
                         const float* __restrict__ idx_kraw,
                         const float* __restrict__ idx_k_norm,
                         float* __restrict__ idx_raw_ring,
                         float* __restrict__ idx_pool,
                         int idx_block,
                         int n_rot,
                         float theta_scale,
                         long long pos,
                         long long turn0,
                         float eps,
                         const long long* __restrict__ at,
                         const float* __restrict__ idx_qraw,
                         const float* __restrict__ idx_q_norm,
                         float* __restrict__ idx_q_out,
                         int idx_heads) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const long long p = at ? at[0] : pos;
    const long long trn = at ? at[1] : turn0;
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg, nullptr, nullptr, q_norm, nullptr, q_out, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw, vraw, nullptr, k_norm, nullptr, k_fp16, v_fp16,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        q4_prep_fp16_body<3, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            idx_kraw, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool,
            idx_block, n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            idx_qraw, idx_q_norm, idx_q_out, blk - idx_q_base);
    }
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_window_musa_kernel(const float* __restrict__ qg,
                                const float* __restrict__ kraw,
                                const float* __restrict__ vraw,
                                const float* __restrict__ q_norm,
                                const float* __restrict__ k_norm,
                                float* __restrict__ q_out,
                                uint16_t* __restrict__ k_fp16,
                                uint16_t* __restrict__ v_fp16,
                                const float* __restrict__ idx_kraw,
                                const float* __restrict__ idx_k_norm,
                                float* __restrict__ idx_raw_ring,
                                float* __restrict__ idx_pool,
                                int idx_block,
                                int n_rot,
                                float theta_scale,
                                long long pos,
                                long long turn0,
                                int rows,
                                float eps,
                                const long long* __restrict__ at,
                                const float* __restrict__ idx_qraw,
                                const float* __restrict__ idx_q_norm,
                                float* __restrict__ idx_q_out,
                                int idx_heads,
                                int idx_q_last_only) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    // Wave X7-B: Disjoint early-return split <1>/<2>/<3>/<4> eliminates <0>+<3> live-range union.
    if (blk < N_HEAD) {
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg + size_t(r) * kQgStride, nullptr, nullptr, q_norm, nullptr,
            q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
            nullptr, k_norm, nullptr, k_fp16, v_fp16,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        if (r != 0) return;
        // Wave X8-D: Park loop-carried scalar integers in idle sm.sv[128..143] (+0 B SMEM, 0 inttoptr)
        // via plain float element access to cut cross-sincosf VGPR live ranges (V=66 -> <=52 VGPR, 0 LMEM).
        auto u32_to_f = [](uint32_t u) -> float {
            float f;
            __builtin_memcpy(&f, &u, sizeof(float));
            return f;
        };
        auto f_to_u32 = [](float f) -> uint32_t {
            uint32_t u;
            __builtin_memcpy(&u, &f, sizeof(uint32_t));
            return u;
        };
        auto st_i64 = [&](int slot, long long v) {
            const uint64_t uv = static_cast<uint64_t>(v);
            sm.sv[128 + slot + 0] = u32_to_f(static_cast<uint32_t>(uv));
            sm.sv[128 + slot + 1] = u32_to_f(static_cast<uint32_t>(uv >> 32));
        };
        auto ld_i64 = [&](int slot) -> long long {
            const uint64_t lo = static_cast<uint64_t>(f_to_u32(sm.sv[128 + slot + 0]));
            const uint64_t hi = static_cast<uint64_t>(f_to_u32(sm.sv[128 + slot + 1]));
            return static_cast<long long>((hi << 32) | lo);
        };
        if (int(threadIdx.x) == 0) {
            st_i64(0, at ? at[0] : pos);
            st_i64(2, pos);
            st_i64(4, turn0);
            sm.sv[128 + 10] = u32_to_f(static_cast<uint32_t>(rows));
            sm.sv[128 + 11] = u32_to_f(static_cast<uint32_t>(idx_block));
            sm.sv[128 + 12] = u32_to_f(static_cast<uint32_t>(n_rot));
            sm.sv[128 + 13] = theta_scale;
            sm.sv[128 + 14] = eps;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < static_cast<int>(f_to_u32(sm.sv[128 + 10])); ++t) {
#if defined(__MUSA_ARCH__)
            asm volatile("" : "+R"(t) :: "memory");
#endif
            if (int(threadIdx.x) == 0) {
                st_i64(6, at ? at[2 * t] : (ld_i64(2) + t));
                st_i64(8, at ? at[2 * t + 1] : (ld_i64(4) + t));
            }
            __syncthreads();
            q4_prep_fp16_body<3, N_HEAD, N_KV>(
                sm,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr,
                idx_kraw + size_t(t) * kIdxDim, idx_kraw,
                idx_k_norm, idx_raw_ring, idx_pool,
                static_cast<int>(f_to_u32(sm.sv[128 + 11])),
                static_cast<int>(f_to_u32(sm.sv[128 + 12])),
                sm.sv[128 + 13],
                ld_i64(6), ld_i64(0), ld_i64(8),
                sm.sv[128 + 14]);
            if (t + 1 < static_cast<int>(f_to_u32(sm.sv[128 + 10]))) __syncthreads();
        }
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        if (idx_q_last_only && r != rows - 1) return;
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        const size_t iq_stride = size_t(idx_heads) * kIdxDim;
        const float* iq_src = idx_qraw + size_t(r) * iq_stride;
        float* iq_dst = idx_q_last_only ? idx_q_out : (idx_q_out + size_t(r) * iq_stride);
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            iq_src, idx_q_norm, iq_dst, blk - idx_q_base);
    }
}


template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_rows_host4_musa_kernel(const float* __restrict__ qg,
                                    const float* __restrict__ kraw,
                                    const float* __restrict__ vraw,
                                    const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    float* __restrict__ q_out,
                                    uint16_t* kc0, uint16_t* vc0,
                                    uint16_t* kc1, uint16_t* vc1,
                                    uint16_t* kc2, uint16_t* vc2,
                                    uint16_t* kc3, uint16_t* vc3,
                                    const float* __restrict__ idx_kraw,
                                    const float* __restrict__ idx_k_norm,
                                    float* rr0, float* pl0, float* rr1, float* pl1,
                                    float* rr2, float* pl2, float* rr3, float* pl3,
                                    int idx_block,
                                    int n_rot,
                                    float theta_scale,
                                    float eps,
                                    const long long* __restrict__ at,
                                    const float* __restrict__ idx_qraw,
                                    const float* __restrict__ idx_q_norm,
                                    float* __restrict__ idx_q_out,
                                    int idx_heads) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg + size_t(r) * kQgStride, nullptr, nullptr, q_norm, nullptr,
            q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        uint16_t* kc_r = kc0;
        uint16_t* vc_r = vc0;
        switch (r) {
            case 0: kc_r = kc0; vc_r = vc0; break;
            case 1: kc_r = kc1; vc_r = vc1; break;
            case 2: kc_r = kc2; vc_r = vc2; break;
            default: kc_r = kc3; vc_r = vc3; break;
        }
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
            nullptr, k_norm, nullptr, kc_r, vc_r,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        auto pick_rr = [&](int idx) -> float* {
            switch (idx) {
                case 0: return rr0; case 1: return rr1; case 2: return rr2; default: return rr3;
            }
        };
        auto pick_pl = [&](int idx) -> float* {
            switch (idx) {
                case 0: return pl0; case 1: return pl1; case 2: return pl2; default: return pl3;
            }
        };
        float* ring = pick_rr(r);
        float* pool = pick_pl(r);
        int prev_idx = -1;
        if (ring != nullptr) {
            for (int j = r - 1; j >= 0; --j) {
                if (pick_rr(j) == ring) {
                    prev_idx = j;
                    break;
                }
            }
        }
        const long long p_prev = (prev_idx >= 0) ? at[2 * prev_idx] : -1LL;
        const float* idx_prev = (prev_idx >= 0) ? (idx_kraw + size_t(prev_idx) * kIdxDim) : nullptr;
        q4_prep_fp16_body<3, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            idx_kraw + size_t(r) * kIdxDim, idx_kraw + size_t(r) * kIdxDim, idx_k_norm, ring, pool,
            idx_block, n_rot, theta_scale, p, p, trn, eps,
            nullptr, nullptr, nullptr, 0, idx_prev, p_prev);
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        const size_t iq_stride = size_t(idx_heads) * kIdxDim;
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            idx_qraw + size_t(r) * iq_stride, idx_q_norm,
            idx_q_out + size_t(r) * iq_stride, blk - idx_q_base);
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct Q4PrepFp16Rows16Args {
    const float* qg;
    const float* kraw;
    const float* vraw;
    const float* q_norm;
    const float* k_norm;
    float* q_out;
    const float* idx_kraw;
    const float* idx_k_norm;
    const long long* at;
    const float* idx_qraw;
    const float* idx_q_norm;
    float* idx_q_out;
    uint16_t* kc[16];
    uint16_t* vc[16];
    float* rr[16];
    float* pl[16];
    int idx_block;
    int n_rot;
    float theta_scale;
    float eps;
    int idx_heads;
    int rows;
};
static_assert(sizeof(Q4PrepFp16Rows16Args) <= 1024u, "Q4PrepFp16Rows16Args must stay <= 1024 B");

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_rows_host16_hip_kernel(Q4PrepFp16Rows16Args args) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    if (r >= args.rows) return;
    const long long p = args.at[2 * r];
    const long long trn = args.at[2 * r + 1];
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, args.qg + size_t(r) * kQgStride, nullptr, nullptr, args.q_norm, nullptr,
            args.q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            args.n_rot, args.theta_scale, p, p, trn, args.eps);
        return;
    }
    if (blk < kKvEnd) {
        uint16_t* kc_r = args.kc[r];
        uint16_t* vc_r = args.vc[r];
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, args.kraw + size_t(r) * kKvStride, args.vraw + size_t(r) * kKvStride,
            nullptr, args.k_norm, nullptr, kc_r, vc_r,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            args.n_rot, args.theta_scale, p, p, trn, args.eps);
        return;
    }
    const bool has_idx_k = (args.idx_kraw && args.idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        float* ring = args.rr[r];
        float* pool = args.pl[r];
        int prev_idx = -1;
        if (ring != nullptr) {
            for (int j = r - 1; j >= 0; --j) {
                if (args.rr[j] == ring) {
                    prev_idx = j;
                    break;
                }
            }
        }
        const long long p_prev = (prev_idx >= 0) ? args.at[2 * prev_idx] : -1LL;
        const float* idx_prev = (prev_idx >= 0) ? (args.idx_kraw + size_t(prev_idx) * kIdxDim) : nullptr;
        q4_prep_fp16_body<3, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            args.idx_kraw + size_t(r) * kIdxDim, args.idx_kraw + size_t(r) * kIdxDim,
            args.idx_k_norm, ring, pool, args.idx_block,
            args.n_rot, args.theta_scale, p, p, trn, args.eps,
            nullptr, nullptr, nullptr, 0, idx_prev, p_prev);
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (args.idx_qraw && args.idx_q_out && blk >= idx_q_base && blk < idx_q_base + args.idx_heads) {
        const size_t iq_stride = size_t(args.idx_heads) * kIdxDim;
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            args.n_rot, args.theta_scale, p, p, trn, args.eps,
            args.idx_qraw + size_t(r) * iq_stride, args.idx_q_norm,
            args.idx_q_out + size_t(r) * iq_stride, blk - idx_q_base);
    }
}
#endif

// ---------------------------------------------------------------------------
// 2. Unrotated FP32 -> FP16 KV Plane Store Kernels (0 SMEM, 0-shfl, 0-LMEM)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
store_fp16_musa_kernel(const float* __restrict__ k_in,
                       const float* __restrict__ v_in,
                       uint16_t* __restrict__ k_fp16,
                       uint16_t* __restrict__ v_fp16,
                       int width,
                       long long pos,
                       const long long* __restrict__ at) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < width) {
        const int r = int(blockIdx.y);
        const long long dst_pos = at ? at[2 * r] : (pos + r);
        if (dst_pos < 0) HERD_GPU_TRAP();
        const size_t src_off = size_t(r) * size_t(width) + size_t(idx);
        const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(idx);
        k_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(k_in[src_off])));
        v_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[src_off])));
    }
#if defined(__MUSA_ARCH__)
    // Wave X83: Emit .has_barrier=true in ELF note so mp_21 avoids ~29 us 0->1 barrier-mode flush into next kernel.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}


__global__ void __launch_bounds__(256, 4)
store_fp16_rows4_musa_kernel(const float* __restrict__ k_in,
                             const float* __restrict__ v_in,
                             uint16_t* kc0, uint16_t* vc0,
                             uint16_t* kc1, uint16_t* vc1,
                             uint16_t* kc2, uint16_t* vc2,
                             uint16_t* kc3, uint16_t* vc3,
                             int width,
                             const long long* __restrict__ at) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < width) {
        const int r = int(blockIdx.y);
        uint16_t* kd = kc0;
        uint16_t* vd = vc0;
        switch (r) {
            case 0: kd = kc0; vd = vc0; break;
            case 1: kd = kc1; vd = vc1; break;
            case 2: kd = kc2; vd = vc2; break;
            default: kd = kc3; vd = vc3; break;
        }
        const long long dst_pos = at[2 * r];
        if (dst_pos < 0) HERD_GPU_TRAP();
        const size_t src_off = size_t(r) * size_t(width) + size_t(idx);
        const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(idx);
        kd[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(k_in[src_off])));
        vd[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[src_off])));
    }
#if defined(__MUSA_ARCH__)
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct StoreFp16Rows16Args {
    const float* k_in;
    const float* v_in;
    const long long* at;
    uint16_t* kc[16];
    uint16_t* vc[16];
    int width;
    int rows;
};
static_assert(sizeof(StoreFp16Rows16Args) <= 512u, "StoreFp16Rows16Args must stay <= 512 B");

__global__ void __launch_bounds__(256, 4)
store_fp16_rows16_hip_kernel(StoreFp16Rows16Args args) {
    // Precondition enforced by store_fp16_rows_musa: even width and 4B-aligned kc/vc (0 global_store_short).
    const int idx2 = (int(blockIdx.x) * 256 + int(threadIdx.x)) * 2;
    if (idx2 + 1 >= args.width) return;
    const int r = int(blockIdx.y);
    if (r >= args.rows) return;
    uint16_t* kd = args.kc[r];
    uint16_t* vd = args.vc[r];
    const long long dst_pos = args.at[2 * r];
    if (dst_pos < 0) HERD_GPU_TRAP();
    const size_t src_off = size_t(r) * size_t(args.width) + size_t(idx2);
    const size_t dst_off2 = (size_t(dst_pos) * size_t(args.width) + size_t(idx2)) >> 1;
    const __half2 kh2 = __floats2half2_rn(args.k_in[src_off + 0u], args.k_in[src_off + 1u]);
    const __half2 vh2 = __floats2half2_rn(args.v_in[src_off + 0u], args.v_in[src_off + 1u]);
    uint32_t kpack = 0u, vpack = 0u;
    __builtin_memcpy(&kpack, &kh2, sizeof(kpack));
    __builtin_memcpy(&vpack, &vh2, sizeof(vpack));
    reinterpret_cast<uint32_t*>(kd)[dst_off2] = kpack;
    reinterpret_cast<uint32_t*>(vd)[dst_off2] = vpack;
}
#endif

// ---------------------------------------------------------------------------
// 3. 4-Cluster 0-shfl Unrotated FP16 FlashDecoding Scan + Merge + PerHead128
// ---------------------------------------------------------------------------

struct Fp16ScanSmem {
    union {
        struct {
#if defined(__HIP_PLATFORM_AMD__)
            alignas(16) uint4 kbuf[8][32];  // 4,096 B (8 rows x 256 FP16, 2x MLP)
#else
            alignas(16) uint4 kbuf[4][32];  // 2,048 B (4 rows x 256 FP16)
#endif
        } k_load;
        struct {
            alignas(16) float red[4][128];  // 2,048 B (4 rows x 128 threads)
        } k_phase;
        struct {
#if defined(__HIP_PLATFORM_AMD__)
            alignas(16) uint4 vbuf[8][32];  // 4,096 B (8 rows x 256 FP16, 2x MLP)
#else
            alignas(16) uint4 vbuf[4][32];  // 2,048 B (4 rows x 256 FP16)
#endif
        } v_phase;
    } stage;                                // 4,096 B (HIP) / 2,048 B (MUSA)
    alignas(16) float weights[kTileKeys][8]; //  512 B
    float2 s_ts[8];                         //    64 B (x=top, y=sum)
    float shrink[8];                        //    32 B
    int32_t s_ids[kTileKeys];               //    64 B
#if !defined(__HIP_PLATFORM_AMD__)
    // Scalar-only args (NEVER stash global pointers via uint64_t/inttoptr in SMEM:
    // mcc 4.3.0 loses addrspace(1) and emits 3-way generic-ptr branches + scalar LD_B32).
    struct {
        int kv_heads;
        int heads;
        int kh;
        int stride;
        int split;
        int ph128_total_rows;
        int ph128_row_idx;
        float scale;
    } s_args;                               //    32 B
#endif
};
#if defined(__HIP_PLATFORM_AMD__)
static_assert(sizeof(Fp16ScanSmem) <= 5120u, "Fp16ScanSmem must stay <= 5,120 B on HIP for 8 CTAs/CU");
#else
static_assert(sizeof(Fp16ScanSmem) <= 2960u, "Fp16ScanSmem must stay <= 2,960 B for mp_21 4-Cluster");
#endif

__device__ __forceinline__ float2 fp16_unpack_h2(uint32_t w) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float fp16_dot16_split(float4 q0, float4 q1, float4 q2, float4 q3,
                                                  const uint4* kv_row, int l16) {
    float s = 0.0f;
    {
        const uint4 vlo = kv_row[l16];
        const float2 a = fp16_unpack_h2(vlo.x);
        s = fmaf(q0.x, a.x, s); s = fmaf(q0.y, a.y, s);
        const float2 b = fp16_unpack_h2(vlo.y);
        s = fmaf(q0.z, b.x, s); s = fmaf(q0.w, b.y, s);
        const float2 c = fp16_unpack_h2(vlo.z);
        s = fmaf(q1.x, c.x, s); s = fmaf(q1.y, c.y, s);
        const float2 d = fp16_unpack_h2(vlo.w);
        s = fmaf(q1.z, d.x, s); s = fmaf(q1.w, d.y, s);
    }
    {
        const uint4 vhi = kv_row[l16 + 16];
        const float2 a = fp16_unpack_h2(vhi.x);
        s = fmaf(q2.x, a.x, s); s = fmaf(q2.y, a.y, s);
        const float2 b = fp16_unpack_h2(vhi.y);
        s = fmaf(q2.z, b.x, s); s = fmaf(q2.w, b.y, s);
        const float2 c = fp16_unpack_h2(vhi.z);
        s = fmaf(q3.x, c.x, s); s = fmaf(q3.y, c.y, s);
        const float2 d = fp16_unpack_h2(vhi.w);
        s = fmaf(q3.z, d.x, s); s = fmaf(q3.w, d.y, s);
    }
    return s;
}

__device__ __forceinline__ void fp16_fma16_split(float4& a0, float4& a1, float4& a2, float4& a3,
                                                 float w, const uint4* kv_row, int l16) {
    {
        const uint4 vlo = kv_row[l16];
        const float2 p = fp16_unpack_h2(vlo.x);
        a0.x = fmaf(w, p.x, a0.x); a0.y = fmaf(w, p.y, a0.y);
        const float2 q = fp16_unpack_h2(vlo.y);
        a0.z = fmaf(w, q.x, a0.z); a0.w = fmaf(w, q.y, a0.w);
        const float2 r = fp16_unpack_h2(vlo.z);
        a1.x = fmaf(w, r.x, a1.x); a1.y = fmaf(w, r.y, a1.y);
        const float2 t = fp16_unpack_h2(vlo.w);
        a1.z = fmaf(w, t.x, a1.z); a1.w = fmaf(w, t.y, a1.w);
    }
    {
        const uint4 vhi = kv_row[l16 + 16];
        const float2 p = fp16_unpack_h2(vhi.x);
        a2.x = fmaf(w, p.x, a2.x); a2.y = fmaf(w, p.y, a2.y);
        const float2 q = fp16_unpack_h2(vhi.y);
        a2.z = fmaf(w, q.x, a2.z); a2.w = fmaf(w, q.y, a2.w);
        const float2 r = fp16_unpack_h2(vhi.z);
        a3.x = fmaf(w, r.x, a3.x); a3.y = fmaf(w, r.y, a3.y);
        const float2 t = fp16_unpack_h2(vhi.w);
        a3.z = fmaf(w, t.x, a3.z); a3.w = fmaf(w, t.y, a3.w);
    }
}
#else
// Note (mp_21 mcc 4.3.0 erratum): NEVER put two "+R" tied operands in one
// inline asm statement (triggers hardware hang on mp_21). Keep one "+R" per asm.
__device__ __forceinline__ float fp16_dot16_ptr(float4 q0, float4 q1, float4 q2, float4 q3,
                                                const uint4* kv2) {
    float s = 0.0f;
    {
        const uint4 vlo = kv2[0];
        const float2 a = fp16_unpack_h2(vlo.x);
        s = fmaf(q0.x, a.x, s); s = fmaf(q0.y, a.y, s);
        const float2 b = fp16_unpack_h2(vlo.y);
        s = fmaf(q0.z, b.x, s); s = fmaf(q0.w, b.y, s);
        const float2 c = fp16_unpack_h2(vlo.z);
        s = fmaf(q1.x, c.x, s); s = fmaf(q1.y, c.y, s);
        const float2 d = fp16_unpack_h2(vlo.w);
        s = fmaf(q1.z, d.x, s); s = fmaf(q1.w, d.y, s);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(s) :: "memory");
#endif
    {
        const uint4 vhi = kv2[1];
        const float2 a = fp16_unpack_h2(vhi.x);
        s = fmaf(q2.x, a.x, s); s = fmaf(q2.y, a.y, s);
        const float2 b = fp16_unpack_h2(vhi.y);
        s = fmaf(q2.z, b.x, s); s = fmaf(q2.w, b.y, s);
        const float2 c = fp16_unpack_h2(vhi.z);
        s = fmaf(q3.x, c.x, s); s = fmaf(q3.y, c.y, s);
        const float2 d = fp16_unpack_h2(vhi.w);
        s = fmaf(q3.z, d.x, s); s = fmaf(q3.w, d.y, s);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(s) :: "memory");
#endif
    return s;
}

__device__ __forceinline__ void fp16_fma16_ptr(float4& a0, float4& a1, float4& a2, float4& a3,
                                               float w, const uint4* kv2) {
    {
        const uint4 vlo = kv2[0];
        const float2 p = fp16_unpack_h2(vlo.x);
        a0.x = fmaf(w, p.x, a0.x); a0.y = fmaf(w, p.y, a0.y);
        const float2 q = fp16_unpack_h2(vlo.y);
        a0.z = fmaf(w, q.x, a0.z); a0.w = fmaf(w, q.y, a0.w);
        const float2 r = fp16_unpack_h2(vlo.z);
        a1.x = fmaf(w, r.x, a1.x); a1.y = fmaf(w, r.y, a1.y);
        const float2 t = fp16_unpack_h2(vlo.w);
        a1.z = fmaf(w, t.x, a1.z); a1.w = fmaf(w, t.y, a1.w);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    {
        const uint4 vhi = kv2[1];
        const float2 p = fp16_unpack_h2(vhi.x);
        a2.x = fmaf(w, p.x, a2.x); a2.y = fmaf(w, p.y, a2.y);
        const float2 q = fp16_unpack_h2(vhi.y);
        a2.z = fmaf(w, q.x, a2.z); a2.w = fmaf(w, q.y, a2.w);
        const float2 r = fp16_unpack_h2(vhi.z);
        a3.x = fmaf(w, r.x, a3.x); a3.y = fmaf(w, r.y, a3.y);
        const float2 t = fp16_unpack_h2(vhi.w);
        a3.z = fmaf(w, t.x, a3.z); a3.w = fmaf(w, t.y, a3.w);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
}
#endif

__device__ __forceinline__ uint32_t fp16_pack4_u8(float4 v, float inv, bool nz, uint32_t& lsum) {
    if (!nz) {
        lsum += 4u * 128u;
        return 0x80808080u;
    }
    auto q1 = [&](float x) -> uint32_t {
        int q = fp16_float2int_rn(x * inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        const uint32_t u = uint32_t(q + 128);
        lsum += u;
        return u;
    };
    const uint32_t b0 = q1(v.x);
    const uint32_t b1 = q1(v.y);
    const uint32_t b2 = q1(v.z);
    const uint32_t b3 = q1(v.w);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

