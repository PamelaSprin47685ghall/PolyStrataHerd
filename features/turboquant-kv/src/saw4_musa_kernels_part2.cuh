                                  int idx_heads, int idx_dim, int idx_block, long long pos,
                                  const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    const bool valid = in_bounds && (b < nv);

    const uint8_t* kb = valid ? (idx_pool + size_t(b) * kBlkBytes) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const float4 k4 = valid
        ? herd::idx_pool_quant::decode_lane4(kb, lane, kFmt)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float d = 0.0f;
        if (valid) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
            d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        s_red[warp][lane] = d;
        __syncthreads();
        if (lane == 0 && valid) {
            const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
            total += (r > 0.0f ? r : 0.0f);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_prefill_tiled_score_quant_musa_kernel(const float* __restrict__ idx_q,
                                             const uint8_t* __restrict__ idx_pool,
                                             float* __restrict__ score, int score_stride,
                                             int max_blocks, int idx_block, long long pos,
                                             int rows) {
    alignas(16) __shared__ float sQ[64][4]; // 1,024 B
    alignas(16) __shared__ float sK[64][4]; // 1,024 B (total 2,048 B)
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int tid = int(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int q_base = int(blockIdx.y) * 16;
    const int b_base = int(blockIdx.x) * 64;
    const int last_t = (q_base + 15 < rows) ? (q_base + 15) : (rows - 1);
    const long long nv_max = (last_t >= q_base) ? ((pos + last_t + 1) / idx_block) : 0;

    const int t = q_base + ty;
    const int b0 = b_base + tx;
    const int b1 = b0 + 16;
    const int b2 = b0 + 32;
    const int b3 = b0 + 48;

    if (b_base >= nv_max) {
        if (t < rows) {
            float* sc_row = score + size_t(t) * size_t(score_stride);
            if (b0 < max_blocks) sc_row[b0] = -INFINITY;
            if (b1 < max_blocks) sc_row[b1] = -INFINITY;
            if (b2 < max_blocks) sc_row[b2] = -INFINITY;
            if (b3 < max_blocks) sc_row[b3] = -INFINITY;
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    const int load_r = tid >> 2;
    const int load_k = tid & 3;
    const int q_t = q_base + (load_r >> 2);
    const int q_h = load_r & 3;
    const bool q_in = (q_t < rows);
    const int k_b = b_base + load_r;
    const bool k_in = (k_b < max_blocks && k_b < nv_max);
    const float* q_ptr = q_in ? (idx_q + (size_t(q_t) * 4u + size_t(q_h)) * 128u) : nullptr;
    const uint8_t* k_blk = k_in ? (idx_pool + size_t(k_b) * kBlkBytes) : nullptr;
    const int q_row_base = ty * 4;

#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 4) {
        sQ[load_r][load_k] = q_in ? q_ptr[k0 + load_k] : 0.0f;
        sK[load_r][load_k] = k_in ? herd::idx_pool_quant::decode_elem(k_blk, k0 + load_k, kFmt) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float q0 = sQ[q_row_base + 0][kk];
            const float q1 = sQ[q_row_base + 1][kk];
            const float q2 = sQ[q_row_base + 2][kk];
            const float q3 = sQ[q_row_base + 3][kk];
            const float k0v = sK[tx +  0][kk];
            const float k1v = sK[tx + 16][kk];
            const float k2v = sK[tx + 32][kk];
            const float k3v = sK[tx + 48][kk];
            a00 = fmaf(q0, k0v, a00); a01 = fmaf(q0, k1v, a01); a02 = fmaf(q0, k2v, a02); a03 = fmaf(q0, k3v, a03);
            a10 = fmaf(q1, k0v, a10); a11 = fmaf(q1, k1v, a11); a12 = fmaf(q1, k2v, a12); a13 = fmaf(q1, k3v, a13);
            a20 = fmaf(q2, k0v, a20); a21 = fmaf(q2, k1v, a21); a22 = fmaf(q2, k2v, a22); a23 = fmaf(q2, k3v, a23);
            a30 = fmaf(q3, k0v, a30); a31 = fmaf(q3, k1v, a31); a32 = fmaf(q3, k2v, a32); a33 = fmaf(q3, k3v, a33);
        }
        if (k0 + 4 < 128) __syncthreads();
    }

    if (t < rows) {
        const long long nv = (pos + t + 1) / idx_block;
        constexpr float inv_sqrt_d = 0.08838834764831845f;
        float* sc_row = score + size_t(t) * size_t(score_stride);
        auto emit = [&](int b, float x0, float x1, float x2, float x3) {
            if (b < max_blocks) {
                const float s0 = x0 > 0.0f ? x0 : 0.0f;
                const float s1 = x1 > 0.0f ? x1 : 0.0f;
                const float s2 = x2 > 0.0f ? x2 : 0.0f;
                const float s3 = x3 > 0.0f ? x3 : 0.0f;
                sc_row[b] = (b < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
            }
        };
        emit(b0, a00, a10, a20, a30);
        emit(b1, a01, a11, a21, a31);
        emit(b2, a02, a12, a22, a32);
        emit(b3, a03, a13, a23, a33);
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_sibling_tree_quant_musa_kernel(const float* __restrict__ idx_q,
                                            const uint8_t* __restrict__ idx_pool,
                                            float* __restrict__ score, int score_stride,
                                            int max_blocks, int idx_heads, int idx_dim,
                                            int idx_block, long long base_pos,
                                            const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p_root = at ? at[0] : base_pos;
    const long long nv = (p_root >= 0) ? ((p_root + 1) / idx_block) : 0;
    const bool valid = in_bounds && (b < nv);

    const uint8_t* kb = valid ? (idx_pool + size_t(b) * kBlkBytes) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const float4 k4 = valid
        ? herd::idx_pool_quant::decode_lane4(kb, lane, kFmt)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float d = 0.0f;
        if (valid) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
            d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        s_red[warp][lane] = d;
        __syncthreads();
        if (lane == 0 && valid) {
            const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
            total += (r > 0.0f ? r : 0.0f);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}


// ============================================================================
// RC-1 + RC-7: Persistent Grid-Stride 4-Thread-Per-Block QSA Score Kernels (MUSA mp_21)
// - 128 threads = 1 exact MTT S80 hardware warp (warpSize=128), 32 blocks/CTA/iter (4 threads/block)
// - Each thread owns 1 complete 32-element group (1 uint4 = 16 B aligned Q4G32 load, 2 uint4 Q8G16, 8 float4 FP32)
// - Zero local arrays + #pragma unroll 1 on word loop -> low VGPR (~48-64), strictly PRIV=0, high occupancy
// - Factored Q4 dot: fmaf(dot_nibble, s, mn * q_sum) reuses nibble->float 8x across 2 rows x 4 heads
// - Grid capped <= 256 CTAs; reads device at_d once for exact n_blocks (0.00 ms room(n) overscan)
// - 0-shfl, 0-ballot, 0-atomic, 0 LMEM, static SMEM = 2,048 B (<= 3,072 B 4-Cluster cliff)
// ============================================================================
__device__ __forceinline__ void q4_qsa_dot4_h4(
    const float* __restrict__ qt, size_t off,
    float f0, float f1, float f2, float f3,
    float& a0, float& a1, float& a2, float& a3) {
    const float4 q0 = *reinterpret_cast<const float4*>(qt + 0u   + off);
    a0 = fmaf(q0.x, f0, fmaf(q0.y, f1, fmaf(q0.z, f2, fmaf(q0.w, f3, a0))));
    const float4 q1 = *reinterpret_cast<const float4*>(qt + 128u + off);
    a1 = fmaf(q1.x, f0, fmaf(q1.y, f1, fmaf(q1.z, f2, fmaf(q1.w, f3, a1))));
    const float4 q2 = *reinterpret_cast<const float4*>(qt + 256u + off);
    a2 = fmaf(q2.x, f0, fmaf(q2.y, f1, fmaf(q2.z, f2, fmaf(q2.w, f3, a2))));
    const float4 q3 = *reinterpret_cast<const float4*>(qt + 384u + off);
    a3 = fmaf(q3.x, f0, fmaf(q3.y, f1, fmaf(q3.z, f2, fmaf(q3.w, f3, a3))));
}

template <int Fmt, bool TwoRow>
__device__ __forceinline__ void q4_qsa_score_g4_block_dot(
    const uint8_t* __restrict__ blk, int grp,
    const float* __restrict__ qt0, const float* __restrict__ qt1,
    float qs0_0, float qs0_1, float qs0_2, float qs0_3,
    float qs1_0, float qs1_1, float qs1_2, float qs1_3,
    bool v0, bool v1,
    float& d0_0, float& d0_1, float& d0_2, float& d0_3,
    float& d1_0, float& d1_1, float& d1_2, float& d1_3) {
    const int base_d = grp * 32;
    if constexpr (Fmt == 1) {
        // Q4G32 (80 B = 5 x uint4): 1 aligned uint4 load = 32 packed 4-bit nibbles for group grp
        const uint4 pk = *reinterpret_cast<const uint4*>(blk + size_t(grp) * 16u);
        const float s = herd::idx_pool_quant::f16_to_float(reinterpret_cast<const uint16_t*>(blk + 64)[grp]);
        const float mn = herd::idx_pool_quant::f16_to_float(reinterpret_cast<const uint16_t*>(blk + 72)[grp]);
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
#pragma unroll 1
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t w = (wi == 0) ? pk.x : ((wi == 1) ? pk.y : ((wi == 2) ? pk.z : pk.w));
            const size_t off0 = size_t(base_d + wi * 8);
            {
                const float f0 = float(w & 0xFu);
                const float f1 = float((w >> 4) & 0xFu);
                const float f2 = float((w >> 8) & 0xFu);
                const float f3 = float((w >> 12) & 0xFu);
                if (v0) q4_qsa_dot4_h4(qt0, off0, f0, f1, f2, f3, a0_0, a0_1, a0_2, a0_3);
                if constexpr (TwoRow) {
                    if (v1) q4_qsa_dot4_h4(qt1, off0, f0, f1, f2, f3, a1_0, a1_1, a1_2, a1_3);
                }
            }
            {
                const float f4 = float((w >> 16) & 0xFu);
                const float f5 = float((w >> 20) & 0xFu);
                const float f6 = float((w >> 24) & 0xFu);
                const float f7 = float(w >> 28);
                if (v0) q4_qsa_dot4_h4(qt0, off0 + 4u, f4, f5, f6, f7, a0_0, a0_1, a0_2, a0_3);
                if constexpr (TwoRow) {
                    if (v1) q4_qsa_dot4_h4(qt1, off0 + 4u, f4, f5, f6, f7, a1_0, a1_1, a1_2, a1_3);
                }
            }
        }
        d0_0 = v0 ? fmaf(a0_0, s, mn * qs0_0) : 0.0f;
        d0_1 = v0 ? fmaf(a0_1, s, mn * qs0_1) : 0.0f;
        d0_2 = v0 ? fmaf(a0_2, s, mn * qs0_2) : 0.0f;
        d0_3 = v0 ? fmaf(a0_3, s, mn * qs0_3) : 0.0f;
        if constexpr (TwoRow) {
            d1_0 = v1 ? fmaf(a1_0, s, mn * qs1_0) : 0.0f;
            d1_1 = v1 ? fmaf(a1_1, s, mn * qs1_1) : 0.0f;
            d1_2 = v1 ? fmaf(a1_2, s, mn * qs1_2) : 0.0f;
            d1_3 = v1 ? fmaf(a1_3, s, mn * qs1_3) : 0.0f;
        }
    } else if constexpr (Fmt == 2) {
        // Q8G16 (144 B = 9 x uint4): 2 Q8 groups of 16 int8s = 2 aligned uint4 loads
        d0_0 = d0_1 = d0_2 = d0_3 = 0.0f;
        if constexpr (TwoRow) d1_0 = d1_1 = d1_2 = d1_3 = 0.0f;
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int g8 = grp * 2 + sub;
            const uint4 pk = *reinterpret_cast<const uint4*>(blk + size_t(g8) * 16u);
            const float s = herd::idx_pool_quant::f16_to_float(reinterpret_cast<const uint16_t*>(blk + 128)[g8]);
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
#pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t w = (wi == 0) ? pk.x : ((wi == 1) ? pk.y : ((wi == 2) ? pk.z : pk.w));
                const float f0 = float(static_cast<int8_t>(w & 0xFFu));
                const float f1 = float(static_cast<int8_t>((w >> 8) & 0xFFu));
                const float f2 = float(static_cast<int8_t>((w >> 16) & 0xFFu));
                const float f3 = float(static_cast<int8_t>(w >> 24));
                const size_t off = size_t(g8 * 16 + wi * 4);
                if (v0) q4_qsa_dot4_h4(qt0, off, f0, f1, f2, f3, a0_0, a0_1, a0_2, a0_3);
                if constexpr (TwoRow) {
                    if (v1) q4_qsa_dot4_h4(qt1, off, f0, f1, f2, f3, a1_0, a1_1, a1_2, a1_3);
                }
            }
            if (v0) {
                d0_0 = fmaf(a0_0, s, d0_0); d0_1 = fmaf(a0_1, s, d0_1);
                d0_2 = fmaf(a0_2, s, d0_2); d0_3 = fmaf(a0_3, s, d0_3);
            }
            if constexpr (TwoRow) {
                if (v1) {
                    d1_0 = fmaf(a1_0, s, d1_0); d1_1 = fmaf(a1_1, s, d1_1);
                    d1_2 = fmaf(a1_2, s, d1_2); d1_3 = fmaf(a1_3, s, d1_3);
                }
            }
        }
    } else {
        // FP32 (512 B): 8 aligned float4 loads
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        const float4* k4p = reinterpret_cast<const float4*>(blk) + grp * 8;
#pragma unroll 1
        for (int vi = 0; vi < 8; ++vi) {
            const float4 k4 = k4p[vi];
            const size_t off = size_t(base_d + vi * 4);
            if (v0) q4_qsa_dot4_h4(qt0, off, k4.x, k4.y, k4.z, k4.w, a0_0, a0_1, a0_2, a0_3);
            if constexpr (TwoRow) {
                if (v1) q4_qsa_dot4_h4(qt1, off, k4.x, k4.y, k4.z, k4.w, a1_0, a1_1, a1_2, a1_3);
            }
        }
        d0_0 = a0_0; d0_1 = a0_1; d0_2 = a0_2; d0_3 = a0_3;
        if constexpr (TwoRow) { d1_0 = a1_0; d1_1 = a1_1; d1_2 = a1_2; d1_3 = a1_3; }
    }
}

__device__ __forceinline__ float q4_qsa_group_qsum(const float* __restrict__ qt_h, int grp) {
    const float4* p = reinterpret_cast<const float4*>(qt_h + size_t(grp) * 32u);
    float s = 0.0f;
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const float4 v = p[i];
        s += (v.x + v.y) + (v.z + v.w);
    }
    return s;
}

template <int Fmt, bool TwoRow>
__global__ void __launch_bounds__(128, 8)
q4_qsa_score_persist256_musa_kernel(const float* __restrict__ idx_q,
                                    const uint8_t* __restrict__ idx_pool,
                                    float* __restrict__ score, int score_stride,
                                    int max_blocks, int idx_block, long long pos,
                                    int rows, const long long* __restrict__ at) {
    // 32 blocks x 4 heads x 4 groups = 2,048 B SMEM (<= 3,072 B 4-Cluster cliff!)
    alignas(16) __shared__ float s_red[32][4][4];
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const int tid = int(threadIdx.x);
    const int blk_l = tid >> 2; // 0..31 (32 blocks/CTA/iter)
    const int grp = tid & 3;    // 0..3  (4 groups of 32 dims)

    const int t0 = TwoRow ? (int(blockIdx.y) * 2) : int(blockIdx.y);
    const int t1 = t0 + 1;
    const bool has_t1 = TwoRow && (t1 < rows);
    const long long p_base = at ? at[0] : pos;
    long long nv0 = (p_base + t0 + 1) / idx_block;
    if (nv0 < 0) nv0 = 0;
    if (nv0 > max_blocks) nv0 = max_blocks;
    long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
    if (nv1 < 0) nv1 = 0;
    if (nv1 > max_blocks) nv1 = max_blocks;
    const int n_blocks = int((nv1 > nv0) ? nv1 : nv0);

    const int cta_start = int(blockIdx.x) * 32;
    if (cta_start >= n_blocks) return;

    const float* qt0 = idx_q + size_t(t0) * 512u;
    const float* qt1 = has_t1 ? (idx_q + size_t(t1) * 512u) : nullptr;

    float qs0_0 = 0.0f, qs0_1 = 0.0f, qs0_2 = 0.0f, qs0_3 = 0.0f;
    float qs1_0 = 0.0f, qs1_1 = 0.0f, qs1_2 = 0.0f, qs1_3 = 0.0f;
    if constexpr (Fmt == 1) {
        qs0_0 = q4_qsa_group_qsum(qt0 + 0u,   grp);
        qs0_1 = q4_qsa_group_qsum(qt0 + 128u, grp);
        qs0_2 = q4_qsa_group_qsum(qt0 + 256u, grp);
        qs0_3 = q4_qsa_group_qsum(qt0 + 384u, grp);
        if constexpr (TwoRow) {
            if (has_t1) {
                qs1_0 = q4_qsa_group_qsum(qt1 + 0u,   grp);
                qs1_1 = q4_qsa_group_qsum(qt1 + 128u, grp);
                qs1_2 = q4_qsa_group_qsum(qt1 + 256u, grp);
                qs1_3 = q4_qsa_group_qsum(qt1 + 384u, grp);
            }
        }
    }

    const int stride_b = int(gridDim.x) * 32;
#pragma unroll 1
    for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
        const int b = b_cta + blk_l;
        const bool v0 = (b < int(nv0));
        const bool v1 = has_t1 && (b < int(nv1));
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        if (v0 || v1) {
            q4_qsa_score_g4_block_dot<Fmt, TwoRow>(
                idx_pool + size_t(b) * kBlkBytes, grp, qt0, qt1,
                qs0_0, qs0_1, qs0_2, qs0_3, qs1_0, qs1_1, qs1_2, qs1_3,
                v0, v1,
                d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }

        s_red[blk_l][0][grp] = d0_0;
        s_red[blk_l][1][grp] = d0_1;
        s_red[blk_l][2][grp] = d0_2;
        s_red[blk_l][3][grp] = d0_3;
        __syncthreads();
        if (grp == 0 && b < n_blocks) {
            float tot = 0.0f;
            if (v0) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                    (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                    tot += (r > 0.0f ? r : 0.0f);
                }
            }
            score[size_t(t0) * size_t(score_stride) + size_t(b)] = v0 ? (tot * inv_sqrt_d) : -INFINITY;
        }
        if constexpr (TwoRow) {
            __syncthreads();
            s_red[blk_l][0][grp] = d1_0;
            s_red[blk_l][1][grp] = d1_1;
            s_red[blk_l][2][grp] = d1_2;
            s_red[blk_l][3][grp] = d1_3;
            __syncthreads();
            if (grp == 0 && has_t1 && b < n_blocks) {
                float tot = 0.0f;
                if (v1) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                        (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                        tot += (r > 0.0f ? r : 0.0f);
                    }
                }
                score[size_t(t1) * size_t(score_stride) + size_t(b)] = v1 ? (tot * inv_sqrt_d) : -INFINITY;
            }
        }
        __syncthreads();
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_persist256_gen_musa_kernel(const float* __restrict__ idx_q,
                                        const uint8_t* __restrict__ idx_pool,
                                        float* __restrict__ score, int score_stride,
                                        int max_blocks, int idx_heads, int idx_dim,
                                        int idx_block, long long pos,
                                        const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B (<= 3,072 B cliff)
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);

    const int sw = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int t = int(blockIdx.y);
    const long long p = (at ? at[0] : pos) + t;
    long long nv = (p + 1) / idx_block;
    if (nv < 0) nv = 0;
    if (nv > max_blocks) nv = max_blocks;
    const int n_blocks = int(nv);

    const int cta_start = int(blockIdx.x) * 8;
    if (cta_start >= n_blocks) return;

    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
#if defined(__MUSA_ARCH__)
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : __musa_rsqrt_rn_f(float(idx_dim));
#else
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : rsqrtf(float(idx_dim));
#endif

    const int stride_b = int(gridDim.x) * 8;
#pragma unroll 1
    for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
        const int b = b_cta + sw;
        const bool valid = (b < n_blocks);
        float total = 0.0f;
        if (idx_dim == 128) {
            const float4 k4 = valid
                ? ((Fmt == 0)
                       ? *reinterpret_cast<const float4*>(idx_pool + size_t(b) * 512u + size_t(lane) * 16u)
                       : herd::idx_pool_quant::decode_lane4(idx_pool + size_t(b) * kBlkBytes, lane, kFmt))
                : float4{0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < idx_heads; ++h) {
                float d = 0.0f;
                if (valid) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
                    d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                }
                s_red[sw][lane] = d;
                __syncthreads();
                if (lane == 0 && valid) {
                    const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[sw]);
                    total += (r > 0.0f ? r : 0.0f);
                }
                __syncthreads();
            }
        } else {
            const float* kb = valid ? (reinterpret_cast<const float*>(idx_pool) + size_t(b) * size_t(idx_dim)) : nullptr;
            for (int h = 0; h < idx_heads; ++h) {
                float d = 0.0f;
                if (valid) {
                    const float* qh = qt + size_t(h) * size_t(idx_dim);
                    for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qh[i], d);
                }
                s_red[sw][lane] = d;
                __syncthreads();
                if (lane == 0 && valid) {
                    const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[sw]);
                    total += (r > 0.0f ? r : 0.0f);
                }
                __syncthreads();
            }
        }
        if (valid && lane == 0) {
            score[size_t(t) * size_t(score_stride) + size_t(b)] = total * inv_sqrt_d;
        }
    }
}

template <int Fmt>
__global__ void __launch_bounds__(128, 8)
q4_qsa_score_seqs_musa_kernel(Q4QsaScoreSeqs seqs, int idx_heads, int idx_dim, int idx_block) {
    alignas(16) __shared__ float s_red[32][4][4]; // 2,048 B (<= 3,072 B 4-Cluster cliff!)
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const int slot = int(blockIdx.y);
    if (slot >= seqs.n) return;
    const auto& sr = seqs.row[slot];
    if (sr.rows <= 0 || sr.max_blocks <= 0) return;

    const int tid = int(threadIdx.x);
    const int blk_l = tid >> 2;
    const int grp = tid & 3;
    const uint8_t* pool_u8 = reinterpret_cast<const uint8_t*>(sr.idx_pool);
    const long long p_base = sr.at ? sr.at[0] : sr.pos;

    if (idx_dim == 128 && idx_heads == 4) {
        const int cta_start = int(blockIdx.x) * 32;
        const int stride_b = int(gridDim.x) * 32;
#pragma unroll 1
        for (int t0 = 0; t0 < sr.rows; t0 += 2) {
            const int t1 = t0 + 1;
            const bool has_t1 = (t1 < sr.rows);
            long long nv0 = (p_base + t0 + 1) / idx_block;
            if (nv0 < 0) nv0 = 0;
            if (nv0 > sr.max_blocks) nv0 = sr.max_blocks;
            long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
            if (nv1 < 0) nv1 = 0;
            if (nv1 > sr.max_blocks) nv1 = sr.max_blocks;
            const int n_blocks = int((nv1 > nv0) ? nv1 : nv0);
            if (cta_start >= n_blocks) continue;

            const float* qt0 = sr.idx_q + size_t(t0) * 512u;
            const float* qt1 = has_t1 ? (sr.idx_q + size_t(t1) * 512u) : nullptr;
            float qs0_0 = 0.0f, qs0_1 = 0.0f, qs0_2 = 0.0f, qs0_3 = 0.0f;
            float qs1_0 = 0.0f, qs1_1 = 0.0f, qs1_2 = 0.0f, qs1_3 = 0.0f;
            if constexpr (Fmt == 1) {
                qs0_0 = q4_qsa_group_qsum(qt0 + 0u,   grp);
                qs0_1 = q4_qsa_group_qsum(qt0 + 128u, grp);
                qs0_2 = q4_qsa_group_qsum(qt0 + 256u, grp);
                qs0_3 = q4_qsa_group_qsum(qt0 + 384u, grp);
                if (has_t1) {
                    qs1_0 = q4_qsa_group_qsum(qt1 + 0u,   grp);
                    qs1_1 = q4_qsa_group_qsum(qt1 + 128u, grp);
                    qs1_2 = q4_qsa_group_qsum(qt1 + 256u, grp);
                    qs1_3 = q4_qsa_group_qsum(qt1 + 384u, grp);
                }
            }

#pragma unroll 1
            for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
                const int b = b_cta + blk_l;
                const bool v0 = (b < int(nv0));
                const bool v1 = has_t1 && (b < int(nv1));
                float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
                float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
                if (v0 || v1) {
                    q4_qsa_score_g4_block_dot<Fmt, true>(
                        pool_u8 + size_t(b) * kBlkBytes, grp, qt0, qt1,
                        qs0_0, qs0_1, qs0_2, qs0_3, qs1_0, qs1_1, qs1_2, qs1_3,
                        v0, v1,
                        d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
                }

                s_red[blk_l][0][grp] = d0_0;
                s_red[blk_l][1][grp] = d0_1;
                s_red[blk_l][2][grp] = d0_2;
                s_red[blk_l][3][grp] = d0_3;
                __syncthreads();
                if (grp == 0 && b < n_blocks) {
                    float tot = 0.0f;
                    if (v0) {
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                            (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                            tot += (r > 0.0f ? r : 0.0f);
                        }
                    }
                    sr.score[size_t(t0) * size_t(sr.score_stride) + size_t(b)] = v0 ? (tot * inv_sqrt_d) : -INFINITY;
                }
                __syncthreads();
                if (has_t1) {
                    s_red[blk_l][0][grp] = d1_0;
                    s_red[blk_l][1][grp] = d1_1;
                    s_red[blk_l][2][grp] = d1_2;
                    s_red[blk_l][3][grp] = d1_3;
                    __syncthreads();
                    if (grp == 0 && b < n_blocks) {
                        float tot = 0.0f;
                        if (v1) {
#pragma unroll
                            for (int h = 0; h < 4; ++h) {
                                const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                                (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                                tot += (r > 0.0f ? r : 0.0f);
                            }
                        }
                        sr.score[size_t(t1) * size_t(sr.score_stride) + size_t(b)] = v1 ? (tot * inv_sqrt_d) : -INFINITY;
                    }
                    __syncthreads();
                }
            }
        }
        return;
    }

    // General idx_heads / idx_dim fallback (4 sub-warps of 32 lanes = 4 blocks/iter)
    const int sw = tid >> 5;
    const int lane = tid & 31;
    float* s_flat = &s_red[0][0][0];
    const int cta_start = int(blockIdx.x) * 4;
    const int stride_b = int(gridDim.x) * 4;
#if defined(__MUSA_ARCH__)
    const float inv_gen = (idx_dim == 128) ? inv_sqrt_d : __musa_rsqrt_rn_f(float(idx_dim));
#else
    const float inv_gen = (idx_dim == 128) ? inv_sqrt_d : rsqrtf(float(idx_dim));
#endif
    for (int t = 0; t < sr.rows; ++t) {
        long long nv = (p_base + t + 1) / idx_block;
        if (nv < 0) nv = 0;
        if (nv > sr.max_blocks) nv = sr.max_blocks;
        const int n_blocks = int(nv);
        if (cta_start >= n_blocks) continue;
        const float* qt = sr.idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
        for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
            const int b = b_cta + sw;
            const bool valid = (b < n_blocks);
            float total = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                float d = 0.0f;
                if (valid) {
                    if (idx_dim == 128) {
                        const float4 k4 = (Fmt == 0)
                            ? *reinterpret_cast<const float4*>(pool_u8 + size_t(b) * 512u + size_t(lane) * 16u)
                            : herd::idx_pool_quant::decode_lane4(pool_u8 + size_t(b) * kBlkBytes, lane, kFmt);
                        const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
                        d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    } else {
                        const float* kb = reinterpret_cast<const float*>(pool_u8) + size_t(b) * size_t(idx_dim);
                        const float* qh = qt + size_t(h) * size_t(idx_dim);
                        for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qh[i], d);
                    }
                }
                s_flat[sw * 32 + lane] = d;
                __syncthreads();
                if (lane == 0 && valid) {
                    const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_flat + sw * 32);
                    total += (r > 0.0f ? r : 0.0f);
                }
                __syncthreads();
            }
            if (valid && lane == 0) {
                sr.score[size_t(t) * size_t(sr.score_stride) + size_t(b)] = total * inv_gen;
            }
        }
    }
}

// ============================================================================
// RC-2: Multi-CTA Zero-Atomic Parallel 7-Bit Radix Top-K (MUSA mp_21)
// - kQsaTopkParts = 64 CTAs/row, blockDim = 128 (1 full S80 warp)
// - Bank-conflict-free zero-atomic SMEM histogram: uint8_t s_hist[128][128] (16,384 B)
//   + uint32_t s_acc[128] (512 B) = 16,896 B (<= 28,672 B)
// - float4 loads, device-side state[row].done early-exit (100% MUSA-Graph safe)
// - Exact 0-ULP match to q4_qsa_topk_wide_musa_kernel on all edge cases
// ============================================================================
constexpr int kQsaTopkParts = 64;
constexpr int kQsaTopkBins = 128;
constexpr int kQsaTopkMaxRows = 32;
constexpr int kQsaTopkMaxDevs = 16;

struct alignas(32) QsaTopkRowState {
    uint32_t prefix;
    int32_t above;
    int32_t done;     // 0=radix active, 1=radix done (run scatter), 2=trivial done (skip scatter)
    int32_t exact_ge;
    int32_t nv;
    int32_t n_tail;
    int32_t n_kv;
    int32_t _pad;
};

struct QsaTopkFlatRow {
    const float* score;
    int32_t* sel_ids;
    int32_t* sel_count;
    const long long* at;
    int64_t pos;
    int row_in_seq;
    int score_stride;
    int sel_cap;
};

struct QsaTopkFlatBatch {
    int n_rows;
    QsaTopkFlatRow row[kQsaTopkMaxRows];
};

struct QsaTopkWs {
    void* base = nullptr;
    uint32_t* hist = nullptr;
    uint32_t* part_gt = nullptr;
    uint32_t* part_eq = nullptr;
    QsaTopkRowState* state = nullptr;
    bool ready = false;
};

static QsaTopkWs g_qsa_topk_ws[kQsaTopkMaxDevs];

static QsaTopkWs* qsa_topk_get_or_alloc_ws(int dev, bool allow_alloc) noexcept {
    if (dev < 0 || dev >= kQsaTopkMaxDevs) return nullptr;
    auto& ws = g_qsa_topk_ws[dev];
    if (ws.ready) return &ws;
    if (!allow_alloc) return nullptr;
    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
#if defined(__HIP_PLATFORM_AMD__)
    if (prev_dev != dev && hipSetDevice(dev) != hipSuccess) return nullptr;
#else
    if (prev_dev != dev && cudaSetDevice(dev) != cudaSuccess) return nullptr;
#endif
    const size_t hist_bytes = size_t(kQsaTopkMaxRows) * size_t(kQsaTopkParts) * size_t(kQsaTopkBins) * sizeof(uint32_t);
    const size_t part_bytes = size_t(kQsaTopkMaxRows) * size_t(kQsaTopkParts) * sizeof(uint32_t);
    const size_t state_bytes = size_t(kQsaTopkMaxRows) * sizeof(QsaTopkRowState);
    const size_t total_bytes = hist_bytes + 2u * part_bytes + state_bytes + 256u;
    void* ptr = nullptr;
    if (hipMalloc(&ptr, total_bytes) == hipSuccess && ptr != nullptr) {
        uint8_t* p = static_cast<uint8_t*>(ptr);
        ws.base = ptr;
        ws.hist = reinterpret_cast<uint32_t*>(p);
        p += hist_bytes;
        ws.part_gt = reinterpret_cast<uint32_t*>(p);
        p += part_bytes;
        ws.part_eq = reinterpret_cast<uint32_t*>(p);
        p += part_bytes;
        ws.state = reinterpret_cast<QsaTopkRowState*>(p);
        ws.ready = true;
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (prev_dev >= 0 && prev_dev != dev) (void)hipSetDevice(prev_dev);
#else
    if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
#endif
    return ws.ready ? &ws : nullptr;
}

template <int Pass, int Shift, int Nbins>
__global__ void __launch_bounds__(128, 2)
q4_qsa_topk_radix_count_musa_kernel(QsaTopkFlatBatch batch, int top_blocks, int idx_block,
                                    uint32_t* __restrict__ hist_all,
                                    const QsaTopkRowState* __restrict__ states) {
    alignas(16) __shared__ uint8_t s_hist[128][128]; // 16,384 B
    alignas(16) __shared__ uint32_t s_acc[128];      //    512 B (total = 16,896 B <= 28,672 B)

    const int part = int(blockIdx.x);
    const int qi = int(blockIdx.y);
    if (qi >= batch.n_rows) return;

    int nv = 0;
    uint32_t prefix = 0u;
    if constexpr (Pass == 0) {
        const auto& fr = batch.row[qi];
        const long long p = (fr.at ? fr.at[0] : fr.pos) + fr.row_in_seq;
        const int n_kv = int(p + 1);
        nv = n_kv / idx_block;
        if (nv < 0) nv = 0;
        if (nv > fr.score_stride) nv = fr.score_stride;
        if (top_blocks <= 0 || nv <= top_blocks) return;
    } else {
        const QsaTopkRowState st = states[qi];
        if (st.done != 0) return;
        nv = st.nv;
        prefix = st.prefix;
    }

    const int tid = int(threadIdx.x);
    {
        uint32_t* h32 = reinterpret_cast<uint32_t*>(s_hist);
        constexpr int kZeroWords = Nbins * 32;
#pragma unroll 8
        for (int i = tid; i < kZeroWords; i += 128) h32[i] = 0u;
    }
    s_acc[tid] = 0u;
    __syncthreads();

    const auto& fr = batch.row[qi];
    const float* sc = fr.score;
    const int chunk = (nv + kQsaTopkParts - 1) / kQsaTopkParts;
    const int begin = part * chunk;
    const int end = (begin + chunk < nv) ? (begin + chunk) : nv;

    constexpr uint32_t bin_mask = uint32_t(Nbins - 1);
    constexpr int kHiShift = (Pass == 0) ? 0 : (Shift + (Pass == 4 ? 4 : 7));
    constexpr uint32_t hi_mask = (Pass == 0) ? 0u : (0xFFFFFFFFu << kHiShift);

    auto flush_smem = [&]() {
        __syncthreads();
        if (tid < Nbins) {
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(s_hist[tid]);
            uint32_t sum = s_acc[tid];
#pragma unroll 8
            for (int w = 0; w < 32; ++w) {
                const uint32_t v = row_u32[w];
                sum += (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + (v >> 24);
            }
            s_acc[tid] = sum;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_hist[tid]);
#pragma unroll 8
            for (int w = 0; w < 32; ++w) dst_u32[w] = 0u;
        }
        __syncthreads();
    };

    auto tally = [&](float val) {
        const uint32_t k = q4_qsa_order_key_musa(val);
        if constexpr (Pass == 0) {
            const uint32_t bin = (k >> Shift) & bin_mask;
            s_hist[bin][tid] = uint8_t(s_hist[bin][tid] + 1u);
        } else {
            if ((k & hi_mask) == prefix) {
                const uint32_t bin = (k >> Shift) & bin_mask;
                s_hist[bin][tid] = uint8_t(s_hist[bin][tid] + 1u);
            }
        }
    };

    if (begin < end) {
        // Align to 16-byte float4 boundary when sc is 16-byte aligned.
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u);
        int b4_start = aligned16 ? ((begin + 3) & ~3) : end;
        if (b4_start > end) b4_start = end;
        const int b4_end = aligned16 ? (end & ~3) : b4_start;

        int local_cnt = 0;
        // Scalar head [begin, b4_start) — uniform loop with flush_smem so unaligned sc never overflows uint8_t s_hist
#pragma unroll 1
        for (int b_base = begin; b_base < b4_start; b_base += 128) {
            const int b = b_base + tid;
            if (b < b4_start) tally(sc[b]);
            local_cnt += 1;
            if (local_cnt >= 252) {
                flush_smem();
                local_cnt = 0;
            }
        }

        // Vectorized float4 interior [b4_start, b4_end)
        const int n_vec4 = (b4_end > b4_start) ? ((b4_end - b4_start) >> 2) : 0;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + b4_start);
#pragma unroll 1
        for (int v_base = 0; v_base < n_vec4; v_base += 128) {
            const int vi = v_base + tid;
            if (vi < n_vec4) {
                const float4 fv = sc4[vi];
                tally(fv.x);
                tally(fv.y);
                tally(fv.z);
                tally(fv.w);
            }
            local_cnt += 4;
            if (local_cnt >= 252) {
                flush_smem();
                local_cnt = 0;
            }
        }

        // Scalar tail [b4_end, end) (<= 3 elements)
        for (int b = b4_end + tid; b < end; b += 128) {
            tally(sc[b]);
        }
    }

    __syncthreads();
    if (tid < Nbins) {
        const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(s_hist[tid]);
        uint32_t sum = s_acc[tid];
#pragma unroll 8
        for (int w = 0; w < 32; ++w) {
            const uint32_t v = row_u32[w];
            sum += (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + (v >> 24);
        }
        hist_all[(size_t(qi) * size_t(kQsaTopkParts) + size_t(part)) * size_t(kQsaTopkBins) + size_t(tid)] = sum;
    }
}

template <int Pass, int Shift, int Nbins>
__global__ void __launch_bounds__(128, 4)
q4_qsa_topk_radix_prefix_musa_kernel(QsaTopkFlatBatch batch, int top_blocks, int idx_block,
                                     const uint32_t* __restrict__ hist_all,
                                     QsaTopkRowState* __restrict__ states) {
    alignas(16) __shared__ uint32_t s_bin[128]; // 512 B

    const int qi = int(blockIdx.x);
    if (qi >= batch.n_rows) return;
    const int tid = int(threadIdx.x);
    const auto& fr = batch.row[qi];

    if constexpr (Pass == 0) {
        const long long p = (fr.at ? fr.at[0] : fr.pos) + fr.row_in_seq;
        const int n_kv = int(p + 1);
        int nv = n_kv / idx_block;
        if (nv < 0) nv = 0;
        if (nv > fr.score_stride) nv = fr.score_stride;
        const int n_tail = (n_kv > nv * idx_block) ? (n_kv - nv * idx_block) : 0;
        if (top_blocks <= 0) {
            const int emit_tail = (n_tail < fr.sel_cap) ? n_tail : fr.sel_cap;
            for (int idx = tid; idx < emit_tail; idx += 128) {
                fr.sel_ids[idx] = nv * idx_block + idx;
            }
            if (tid == 0) {
                fr.sel_count[0] = emit_tail;
                states[qi] = QsaTopkRowState{0u, 0, 2, 0, nv, n_tail, n_kv, 0};
            }
            return;
        }
        if (nv <= top_blocks) {
            const int emit_kv = (n_kv < fr.sel_cap) ? n_kv : fr.sel_cap;
            for (int j = tid; j < emit_kv; j += 128) {
                fr.sel_ids[j] = j;
            }
            if (tid == 0) {
                fr.sel_count[0] = emit_kv;
                states[qi] = QsaTopkRowState{0u, 0, 2, 0, nv, n_tail, n_kv, 0};
            }
            return;
        }
        if (tid == 0) {
            states[qi] = QsaTopkRowState{0u, 0, 0, 0, nv, n_tail, n_kv, 0};
        }
        __syncthreads();
    } else {
        if (states[qi].done != 0) return;
    }

    if (tid < Nbins) {
        uint32_t sum = 0u;
        const size_t row_base = size_t(qi) * size_t(kQsaTopkParts) * size_t(kQsaTopkBins) + size_t(tid);
#pragma unroll 4
        for (int part = 0; part < kQsaTopkParts; ++part) {
            sum += hist_all[row_base + size_t(part) * size_t(kQsaTopkBins)];
        }
        s_bin[tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        QsaTopkRowState st = states[qi];
        int cum = st.above;
        int d = Nbins - 1;
        for (; d > 0; --d) {
            if (cum + int(s_bin[d]) >= top_blocks) break;
            cum += int(s_bin[d]);
        }
        const uint32_t next_prefix = st.prefix | (uint32_t(d) << Shift);
        if (cum + int(s_bin[d]) == top_blocks) {
            st.prefix = next_prefix;
            st.above = top_blocks;
            st.exact_ge = 1;
            st.done = 1;
        } else {
            st.prefix = next_prefix;
            st.above = cum;
            st.exact_ge = 0;
            st.done = (Shift == 0) ? 1 : 0;
        }
        states[qi] = st;
    }
}

__global__ void __launch_bounds__(128, 4)
q4_qsa_topk_radix_scatter_count_musa_kernel(QsaTopkFlatBatch batch,
                                            const QsaTopkRowState* __restrict__ states,
                                            uint32_t* __restrict__ part_gt,
                                            uint32_t* __restrict__ part_eq) {
    alignas(16) __shared__ uint32_t s_gt[128]; // 512 B
    alignas(16) __shared__ uint32_t s_eq[128]; // 512 B (total = 1,024 B)

    const int part = int(blockIdx.x);
    const int qi = int(blockIdx.y);
    if (qi >= batch.n_rows) return;
    const QsaTopkRowState st = states[qi];
    if (st.done == 2) return;

    const int tid = int(threadIdx.x);
    const int nv = st.nv;
    const uint32_t thr = st.prefix;
    const bool exact_ge = (st.exact_ge != 0);

    const float* sc = batch.row[qi].score;
    const int chunk = (nv + kQsaTopkParts - 1) / kQsaTopkParts;
    const int begin = part * chunk;
    const int end = (begin + chunk < nv) ? (begin + chunk) : nv;

    uint32_t gt = 0u, eq = 0u;
    auto check_val = [&](float val) {
        const uint32_t k = q4_qsa_order_key_musa(val);
        if (exact_ge) {
            if (k >= thr) ++gt;
        } else {
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    };

    if (begin < end) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u);
        int b4_start = aligned16 ? ((begin + 3) & ~3) : end;
        if (b4_start > end) b4_start = end;
        const int b4_end = aligned16 ? (end & ~3) : b4_start;
        for (int b = begin + tid; b < b4_start; b += 128) check_val(sc[b]);
        const int n_vec4 = (b4_end > b4_start) ? ((b4_end - b4_start) >> 2) : 0;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + b4_start);
        for (int vi = tid; vi < n_vec4; vi += 128) {
            const float4 fv = sc4[vi];
            check_val(fv.x);
            check_val(fv.y);
            check_val(fv.z);
            check_val(fv.w);
        }
        for (int b = b4_end + tid; b < end; b += 128) check_val(sc[b]);
    }

    s_gt[tid] = gt;
    s_eq[tid] = eq;
    __syncthreads();

    if (tid == 0) {
        uint32_t tot_gt = 0u, tot_eq = 0u;
#pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            tot_gt += s_gt[i];
            tot_eq += s_eq[i];
        }
        const size_t idx = size_t(qi) * size_t(kQsaTopkParts) + size_t(part);
        part_gt[idx] = tot_gt;
        part_eq[idx] = tot_eq;
    }
}

__global__ void __launch_bounds__(128, 4)
q4_qsa_topk_radix_scatter_emit_musa_kernel(QsaTopkFlatBatch batch, int top_blocks, int idx_block,
                                           const QsaTopkRowState* __restrict__ states,
                                           const uint32_t* __restrict__ part_gt,
                                           const uint32_t* __restrict__ part_eq) {
    alignas(16) __shared__ uint32_t s_flags[128]; // 512 B
    alignas(16) __shared__ uint32_t s_wsum[8];    //  32 B
    alignas(16) __shared__ int32_t s_meta[4];     //  16 B (total = 560 B)

    const int part = int(blockIdx.x);
    const int qi = int(blockIdx.y);
    if (qi >= batch.n_rows) return;
    const QsaTopkRowState st = states[qi];
    if (st.done == 2) return;

    const int tid = int(threadIdx.x);
    const auto& fr = batch.row[qi];
    int32_t* out = fr.sel_ids;
    const int sel_cap = fr.sel_cap;
    const int nv = st.nv;
    const int n_tail = st.n_tail;
    const uint32_t thr = st.prefix;
    const bool exact_ge = (st.exact_ge != 0);
    const int total_rem_eq = exact_ge ? 0 : (top_blocks - st.above);

    if (tid == 0) {
        const size_t row_off = size_t(qi) * size_t(kQsaTopkParts);
        int base_gt = 0, base_eq = 0;
        for (int p = 0; p < part; ++p) {
            base_gt += int(part_gt[row_off + size_t(p)]);
            base_eq += int(part_eq[row_off + size_t(p)]);
        }
        const int my_gt = int(part_gt[row_off + size_t(part)]);
        const int my_eq = int(part_eq[row_off + size_t(part)]);
        const int eq_before = (base_eq < total_rem_eq) ? base_eq : total_rem_eq;
        const int rem_eq = total_rem_eq - eq_before;
        const int my_take_eq = (my_eq < rem_eq) ? my_eq : rem_eq;
        s_meta[0] = base_gt + eq_before; // out_blk_start
        s_meta[1] = rem_eq;
        s_meta[2] = my_gt + my_take_eq;
    }
    __syncthreads();

    int out_blk_start = s_meta[0];
    int rem_eq = s_meta[1];
    const int my_total_take = s_meta[2];

    if (my_total_take > 0) {
        const float* sc = fr.score;
        const int chunk = (nv + kQsaTopkParts - 1) / kQsaTopkParts;
        const int begin = part * chunk;
        const int end = (begin + chunk < nv) ? (begin + chunk) : nv;
        const int sw = tid >> 5;
        const int lane = tid & 31;

#pragma unroll 1
        for (int c_base = begin; c_base < end; c_base += 128) {
            const int b = c_base + tid;
            uint32_t g = 0u, e = 0u;
            if (b < end) {
                const uint32_t k = q4_qsa_order_key_musa(sc[b]);
                const bool is_gt = exact_ge ? (k >= thr) : (k > thr);
                const bool is_eq = (!exact_ge) && (k == thr);
                g = is_gt ? 1u : 0u;
                e = (is_eq && rem_eq > 0) ? 1u : 0u;
            }
            s_flags[tid] = (g << 16) | e;
            __syncthreads();

            if (lane == 0) {
                uint32_t acc = 0u;
                const int base_i = sw << 5;
#pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const uint32_t v = s_flags[base_i + i];
                    s_flags[base_i + i] = acc;
                    acc += v;
                }
                s_wsum[sw] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = s_wsum[w];
                    s_wsum[w] = acc;
                    acc += v;
                }
                s_wsum[4] = acc;
            }
            __syncthreads();

            const uint32_t pref = s_flags[tid] + s_wsum[sw];
            const int gt_off = int(pref >> 16);
            const int eq_off = int(pref & 0xFFFFu);
            const bool take = (g != 0u) || (e != 0u && eq_off < rem_eq);
            if (take) {
                const int take_off = gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq);
                const int blk_slot = out_blk_start + take_off;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t tile_tot = s_wsum[4];
            const int tile_gt = int(tile_tot >> 16);
            const int tile_eq = int(tile_tot & 0xFFFFu);
            const int eq_used = (tile_eq < rem_eq) ? tile_eq : rem_eq;
            out_blk_start += tile_gt + eq_used;
            rem_eq -= eq_used;
            __syncthreads();
        }
    }

    if (part == kQsaTopkParts - 1) {
        const int base_sel = top_blocks * idx_block;
        for (int c = tid; c < n_tail; c += 128) {
            if (base_sel + c < sel_cap) {
                out[base_sel + c] = nv * idx_block + c;
            }
        }
        if (tid == 0) {
            const int tot = base_sel + n_tail;
            fr.sel_count[0] = (tot < sel_cap) ? tot : sel_cap;
        }
    }
}

static bool q4_qsa_topk_radix_launch_musa(const QsaTopkFlatBatch& batch,
                                          dim3 g_cnt, int top_blocks, int idx_block,
                                          hipStream_t st) {
    if (batch.n_rows <= 0) return true;
    int dev = 0;
    (void)hipGetDevice(&dev);
#if defined(__HIP_PLATFORM_AMD__)
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    const bool capturing = (hipStreamIsCapturing(st, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone);
#else
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
#endif
    QsaTopkWs* ws = qsa_topk_get_or_alloc_ws(dev, /*allow_alloc=*/!capturing);
    if (!ws) return false;

    const dim3 g_pfx(unsigned(batch.n_rows));
    const dim3 b128(128u);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<0, 25, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<0, 25, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<1, 18, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<1, 18, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<2, 11, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<2, 11, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<3,  4, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<3,  4, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<4,  0,  16>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<4,  0,  16>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL(q4_qsa_topk_radix_scatter_count_musa_kernel, g_cnt, b128, 0, st, batch, ws->state, ws->part_gt, ws->part_eq);
    hipLaunchKernelGGL(q4_qsa_topk_radix_scatter_emit_musa_kernel,  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->state, ws->part_gt, ws->part_eq);
    return true;
}

void prewarm_qsa_topk_ws(int dev) noexcept {
    (void)qsa_topk_get_or_alloc_ws(dev, /*allow_alloc=*/true);
}

void q4_qsa_score_musa(const float* idx_q, const float* idx_pool,
                       float* score, int score_stride, int max_blocks,
                       int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, const long long* at, void* stream,
                       int idx_pool_fmt) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (!idx_q || !idx_pool || !score || score_stride < max_blocks ||
        idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_score_musa arguments\n");
        std::abort();
    }
    const auto st = reinterpret_cast<hipStream_t>(stream);
    const auto* pool_u8 = reinterpret_cast<const uint8_t*>(idx_pool);
    const unsigned gx_needed_g4 = unsigned((max_blocks + 31) / 32);
    const unsigned gx_g4 = (gx_needed_g4 < 256u) ? gx_needed_g4 : 256u;
    const unsigned gx_needed = unsigned((max_blocks + 7) / 8);
    const unsigned gx = (gx_needed < 256u) ? gx_needed : 256u;

    auto launch_fmt = [&](auto tag_fmt) {
        constexpr int kF = decltype(tag_fmt)::value;
        if (!at && rows >= 4 && idx_dim == 128 && idx_heads == 4) {
            const unsigned gx_t = unsigned((max_blocks + 63) / 64);
            const unsigned gy_t = unsigned((rows + 15) / 16);
            if constexpr (kF == 0) {
                hipLaunchKernelGGL(q4_qsa_prefill_tiled_score_musa_kernel,
                                   dim3(gx_t, gy_t), dim3(256), 0, st,
                                   idx_q, idx_pool, score, score_stride, max_blocks,
                                   idx_block, static_cast<long long>(pos), rows);
            } else {
                hipLaunchKernelGGL((q4_qsa_prefill_tiled_score_quant_musa_kernel<kF>),
                                   dim3(gx_t, gy_t), dim3(256), 0, st,
                                   idx_q, pool_u8, score, score_stride, max_blocks,
                                   idx_block, static_cast<long long>(pos), rows);
            }
        } else if (rows >= 2 && idx_dim == 128 && idx_heads == 4) {
            const unsigned gy = unsigned((rows + 1) / 2);
            hipLaunchKernelGGL((q4_qsa_score_persist256_musa_kernel<kF, true>),
                               dim3(gx_g4, gy), dim3(128), 0, st,
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_block, static_cast<long long>(pos), rows, at);
        } else if (idx_dim == 128 && idx_heads == 4) {
            hipLaunchKernelGGL((q4_qsa_score_persist256_musa_kernel<kF, false>),
                               dim3(gx_g4, unsigned(rows)), dim3(128), 0, st,
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_block, static_cast<long long>(pos), rows, at);
        } else {
            hipLaunchKernelGGL((q4_qsa_score_persist256_gen_musa_kernel<kF>),
                               dim3(gx, unsigned(rows)), dim3(256), 0, st,
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_heads, idx_dim, idx_block, static_cast<long long>(pos), at);
        }
    };

    if (idx_pool_fmt == 1 && idx_dim == 128) launch_fmt(std::integral_constant<int, 1>{});
    else if (idx_pool_fmt == 2 && idx_dim == 128) launch_fmt(std::integral_constant<int, 2>{});
    else launch_fmt(std::integral_constant<int, 0>{});
    check_launch();
}

void q4_qsa_score_seqs_musa(const Q4QsaScoreSeqs& seqs,
                            int idx_heads, int idx_dim, int idx_block,
                            int idx_pool_fmt, void* stream) {
    if (seqs.n <= 0) return;
    if (seqs.n > Q4QsaScoreSeqs::kMax || idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_score_seqs_musa arguments\n");
        std::abort();
    }
    unsigned max_needed = 1u;
    const int b_per_cta = (idx_dim == 128 && idx_heads == 4) ? 32 : 4;
    for (int s = 0; s < seqs.n; ++s) {
        const unsigned need = unsigned((seqs.row[s].max_blocks + b_per_cta - 1) / b_per_cta);
        if (need > max_needed) max_needed = need;
    }
    const unsigned gx = (max_needed < 128u) ? max_needed : 128u;
    const auto st = reinterpret_cast<hipStream_t>(stream);
    if (idx_pool_fmt == 1 && idx_dim == 128) {
        hipLaunchKernelGGL((q4_qsa_score_seqs_musa_kernel<1>),
                           dim3(gx, unsigned(seqs.n)), dim3(128), 0, st,
                           seqs, idx_heads, idx_dim, idx_block);
    } else if (idx_pool_fmt == 2 && idx_dim == 128) {
        hipLaunchKernelGGL((q4_qsa_score_seqs_musa_kernel<2>),
                           dim3(gx, unsigned(seqs.n)), dim3(128), 0, st,
                           seqs, idx_heads, idx_dim, idx_block);
    } else {
        hipLaunchKernelGGL((q4_qsa_score_seqs_musa_kernel<0>),
                           dim3(gx, unsigned(seqs.n)), dim3(128), 0, st,
                           seqs, idx_heads, idx_dim, idx_block);
    }
    check_launch();
}

void q4_qsa_topk_musa(const float* score, int score_stride,
                      int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                      int top_blocks, int idx_block,
                      int64_t pos, int rows, const long long* at, void* stream) {
    if (rows <= 0) return;
    if (!score || !sel_ids || !sel_count || score_stride <= 0 || sel_cap <= 0 || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_topk_musa arguments\n");
        std::abort();
    }
    const auto st = reinterpret_cast<hipStream_t>(stream);
    if (score_stride > 1024 && rows <= kQsaTopkMaxRows) {
        // Decode / speculative verify (rows <= 16): multi-CTA parallel radix top-k saturates all 32 S80 MPs.
        QsaTopkFlatBatch batch{};
        batch.n_rows = rows;
        for (int i = 0; i < rows; ++i) {
            batch.row[i] = QsaTopkFlatRow{
                score + size_t(i) * size_t(score_stride),
                sel_ids + size_t(i) * size_t(sel_cap),
                sel_count + i,
                at,
                pos,
                i,
                score_stride,
                sel_cap,
            };
        }
        const unsigned parts_u = unsigned(kQsaTopkParts);
        const unsigned chunk_u = unsigned(rows);
        if (!q4_qsa_topk_radix_launch_musa(batch, dim3(parts_u, chunk_u), top_blocks, idx_block, st)) {
            hipLaunchKernelGGL(q4_qsa_topk_wide_musa_kernel,
                               dim3(unsigned(rows)), dim3(256), 0, st,
                               score, score_stride, sel_ids, sel_cap, sel_count,
                               top_blocks, idx_block, static_cast<long long>(pos), at);
        }
    } else if (score_stride > 1024) {
        // Prefill (rows > 16, e.g. 128..512): 1 CTA/row already fills all 32 MPs in one single launch (2,336 B SMEM).
        hipLaunchKernelGGL(q4_qsa_topk_wide_musa_kernel,
                           dim3(unsigned(rows)), dim3(256), 0, st,
                           score, score_stride, sel_ids, sel_cap, sel_count,
                           top_blocks, idx_block, static_cast<long long>(pos), at);
    } else {
        hipLaunchKernelGGL(q4_qsa_topk_musa_kernel,
                           dim3(unsigned(rows)), dim3(256), 0, st,
                           score, score_stride, sel_ids, sel_cap, sel_count,
                           top_blocks, idx_block, static_cast<long long>(pos), at);
    }
    check_launch();
}

