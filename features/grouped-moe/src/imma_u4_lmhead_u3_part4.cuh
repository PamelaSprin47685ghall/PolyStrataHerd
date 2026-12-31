__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kRowStride = 66; // [0..15]=g0, [16..31]=g1, [32]=pad, [33..48]=g2, [49..64]=g3, [65]=pad

    __shared__ union {
        uint32_t sx[8 * kRowStride]; // 2,112 B
        float sm[64];
    } u;
    __shared__ uint32_t sxs[8 * 4];  // 128 B (half-reused across g=0 and g=1) -> 2,240 B total raw SMEM!
#if defined(__MUSA_ARCH__)
    __shared__ union {
        uint32_t u[128];
        float f[128];
        int32_t i[128];
    } s_red; // 512 B -> 2,752 B total raw SMEM (<= 3,072 B)
#endif

    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    auto load_sub = [&](int g, int q) {
        const int load_row = tid >> 5;
        const int load_grp4 = (tid & 31) >> 3;
        const int load_l8 = tid & 7;
        uint32_t ls = 0u;
        if (load_row < rem) {
            const int load_dst = (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_l8 * 2;
            const uint32_t* xr = x_u32 + size_t(row_base + load_row) * 512u;
            const int x_idx = (g * 4 + load_grp4) * 64 + q * 16 + load_l8 * 2;
            const uint32_t lo0 = xr[x_idx + 0];
            const uint32_t lo1 = xr[x_idx + 1];
            u.sx[load_row * kRowStride + load_dst + 0] = lo0;
            u.sx[load_row * kRowStride + load_dst + 1] = lo1;
            ls = __dp4a(lo0, 0x01010101u, __dp4a(lo1, 0x01010101u, 0u));
#if !defined(__MUSA_ARCH__)
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if (load_l8 == 0) {
                const int sidx = load_row * 4 + load_grp4;
                if (q == 0) sxs[sidx] = ls;
                else sxs[sidx] += ls;
            }
#endif
        }
#if defined(__MUSA_ARCH__)
        if ((tid & 1) == 0) s_red.u[tid >> 1] = ls;
        __syncthreads();
        if ((tid & 1) == 1) s_red.u[tid >> 1] += ls;
        __syncthreads();
        if ((tid & 3) == 0) s_red.u[tid >> 1] += s_red.u[(tid >> 1) + 1];
        __syncthreads();
        if (load_l8 == 0 && load_row < rem) {
            const int sidx = load_row * 4 + load_grp4;
            const uint32_t sum8 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 2];
            if (q == 0) sxs[sidx] = sum8;
            else sxs[sidx] += sum8;
        }
#endif
        __syncthreads();
    };

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    // Wave M10-U2: 2-deep weight prefetch overlapping load_sub() SMEM staging & __syncthreads()!
    uint4 wa_cur = wp[0];

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        // Sub-pass 0: q = 2*c (words 0..15 of each of the 4 active groups)
        load_sub(g, c * 2);
        const uint4 wbv = wp[256u];
        u3_dp12_u4_r8<kRowStride>(wa_cur.x, wa_cur.y, wa_cur.z, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        asm volatile("" ::: "memory");
        u3_dp12_u4_r8<kRowStride>(wa_cur.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        const uint32_t wbv_z = wbv.z;
        const uint32_t wbv_w = wbv.w;
        const uint4 wcv = wp[512u];
        // Convergent WAR barrier before sub-pass 1 overwrites u.sx!
        __syncthreads();

        // Sub-pass 1: q = 2*c + 1 (words 16..31 of each of the 4 active groups)
        load_sub(g, c * 2 + 1);
        wp += 768u;
        u3_dp12_u4_r8<kRowStride>(wbv_z, wbv_w, wcv.x, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        if (step + 1 < 4) wa_cur = wp[0];
        asm volatile("" ::: "memory");
        u3_dp12_u4_r8<kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);

        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            if (1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            if (2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 4 + k4] * 7u + 256u * 896u)), sc, acc2);
            if (3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 4 + k4] * 7u + 256u * 896u)), sc, acc3);
            if (4 < rem) acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - sxs[4 * 4 + k4] * 7u + 256u * 896u)), sc, acc4);
            if (5 < rem) acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - sxs[5 * 4 + k4] * 7u + 256u * 896u)), sc, acc5);
            if (6 < rem) acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - sxs[6 * 4 + k4] * 7u + 256u * 896u)), sc, acc6);
            if (7 < rem) acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - sxs[7 * 4 + k4] * 7u + 256u * 896u)), sc, acc7);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            a4 = 0u; a5 = 0u; a6 = 0u; a7 = 0u;
        }
        // Convergent WAR barrier before next step overwrites u.sx (and sxs when advancing g=0 -> g=1)!
        if (step < 3) __syncthreads();
    }

#if defined(__MUSA_ARCH__)
    auto red4_f32 = [&](float& v) {
        if ((tid & 1) == 0) s_red.f[tid >> 1] = v;
        __syncthreads();
        if ((tid & 1) == 1) s_red.f[tid >> 1] += v;
        __syncthreads();
        if ((tid & 3) == 0) v = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
        __syncthreads();
    };
    red4_f32(acc0);
    if (1 < rem) red4_f32(acc1);
    if (2 < rem) red4_f32(acc2);
    if (3 < rem) red4_f32(acc3);
    if (4 < rem) red4_f32(acc4);
    if (5 < rem) red4_f32(acc5);
    if (6 < rem) red4_f32(acc6);
    if (7 < rem) red4_f32(acc7);
#else
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);
#endif

    // Convergent WAR barrier before union-aliased u.sm[64] reuse!
    __syncthreads();
    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {
        if (k4 == 0) {
            const int row = b64 * 64 + r;
            const float v = acc_v * (row_xsc * out_scale);
            u.sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
#if defined(__MUSA_ARCH__)
        float v0 = 0.0f, v1 = 0.0f;
        if (tid < 32) {
            v0 = u.sm[tid];
            v1 = u.sm[tid + 32];
            const int32_t i0 = (v0 > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1 > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            const bool take1 = (v1 > v0 || (v1 == v0 && i1 < i0));
            s_red.f[tid] = take1 ? v1 : v0;
            s_red.i[32 + tid] = take1 ? i1 : i0;
        }
        __syncthreads();
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            if (tid < off) {
                const float om = s_red.f[tid + off];
                const int32_t oi = s_red.i[32 + tid + off];
                const float cm = s_red.f[tid];
                const int32_t ci = s_red.i[32 + tid];
                if (om > cm || (om == cm && oi < ci)) {
                    s_red.f[tid] = om;
                    s_red.i[32 + tid] = oi;
                }
            }
            __syncthreads();
        }
        const float m = s_red.f[0];
        const int32_t idx = s_red.i[32];
        if (tid < 32) {
            float e = 0.0f;
            if (m > -INFINITY) {
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
            }
            s_red.f[64 + tid] = e;
        }
        __syncthreads();
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            if (tid < off) s_red.f[64 + tid] += s_red.f[64 + tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = s_red.f[64];
        }
#else
        if (tid < 32) {
            const float v0 = u.sm[tid];
            const float v1 = u.sm[tid + 32];
            const int32_t i0 = (v0 > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1 > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            float m = (v1 > v0) ? v1 : v0;
            int32_t idx = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = 0.0f;
            if (m > -INFINITY) {
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if (tid == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
                bmax[o] = m;
                bidx[o] = idx;
                bsum[o] = e;
            }
        }
#endif
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        float acc_v = acc0;
        if (ri == 1) acc_v = acc1;
        else if (ri == 2) acc_v = acc2;
        else if (ri == 3) acc_v = acc3;
        else if (ri == 4) acc_v = acc4;
        else if (ri == 5) acc_v = acc5;
        else if (ri == 6) acc_v = acc6;
        else if (ri == 7) acc_v = acc7;
        emit_row(ri, acc_v, x_scales[row_base + ri], ri + 1 < rem);
    }
}

// ============================================================================
// Wave M1B (O-22): Single-Stream Dual-S80 Split U3_g256 lm_head
//   GPU0 computes blocks [0, half_blocks) on its 99.5 MiB half mirror;
//   GPU1 computes blocks [half_blocks, total_blocks) in-place on its full 199 MiB weight,
//   then a SINGLE CTA (512T) merges both halves with strict smallest-id tie-break (0 race, 0 LMEM!).
// ============================================================================
// Wave O-1B + Wave X2: 0-shfl + native SFU + 0 B extra SMEM (reclaims 512 B implicit shfl SMEM!).
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r1_argmax_range_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int block_start, int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int local_b = int(blockIdx.x);
    const int glob_b64 = block_start + local_b;
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_ep[3]; // [0]=local_b, [1]=glob_b64, [2]=logical_n_out
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(s_ep) <= 2540u,
                  "U3 r1 range argmax must fit the mp_21 shared-memory budget");
    if (tid == 0) {
        s_ep[0] = local_b;
        s_ep[1] = glob_b64;
        s_ep[2] = logical_n_out;
    }

    // Wave X3.5: 256T parallel DP4A + 2-level tree (64T x 4 -> 8T x 8 = 12 steps, cuts 64-step serial DP4A!).
    const uint32_t x0 = x_u32[tid * 2 + 0];
    const uint32_t x1 = x_u32[tid * 2 + 1];
    u.sx[tid] = __dp4a(x0, 0x01010101u, __dp4a(x1, 0x01010101u, 0u));
    __syncthreads();
    if (tid < 64) {
        const int b = tid * 4;
        u.sx[256 + tid] = (u.sx[b] + u.sx[b + 1]) + (u.sx[b + 2] + u.sx[b + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = u.sx + 256 + tid * 8;
        sxs[tid] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
    __syncthreads();
    u.sx[tid * 2 + 0] = x0;
    u.sx[tid * 2 + 1] = x1;
    __syncthreads();

    int k_local_b = s_ep[0];
    HERD_KEEP_REG_1(k_local_b);
    const uint4* wp = w_u4 + size_t(k_local_b) * 12u * 256u + size_t(tid);
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        HERD_KEEP_REG_1(g);
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            HERD_KEEP_REG_1(seg);
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_local_b) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
    }

    // Convergent WAR barrier: all warps finish reading u.sx before writing union-aliased u.ep!
    __syncthreads();
    u.ep.sr[tid] = acc;
    __syncthreads();
    int e_local_b = s_ep[0];
    int e_glob_b64 = s_ep[1];
    int e_n_out = s_ep[2];
    HERD_KEEP_REG_3(e_local_b, e_glob_b64, e_n_out);
    if (k4 == 0) {
        const float a = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_glob_b64 * 64 + r;
        const float v = a * (x_scales[0] * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_glob_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_glob_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m;
        u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0];
        int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k];
            const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) {
            u.ep.m_all = m;
            u.ep.i_all = idx;
        }
        const float v0 = u.ep.sm[tid];
        const float v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float {
            return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        };
        const float e0 = g4(0) + g4(4);
        asm volatile("" ::: "memory");
        const float e1 = g4(2) + g4(6);
        const float even = e0 + e1;
        asm volatile("" ::: "memory");
        const float o0 = g4(1) + g4(5);
        asm volatile("" ::: "memory");
        const float o1 = g4(3) + g4(7);
        bmax[e_local_b] = u.ep.m_all;
        bidx[e_local_b] = u.ep.i_all;
        bsum[e_local_b] = even + (o0 + o1);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int block_start, int num_blocks,
                                          int logical_n_out, int total_rows, float out_scale) {
    static_assert(R == 2 || R == 3 || R == 4);
    const int tid = int(threadIdx.x);
    const int local_b = int(blockIdx.x);
    const int glob_b64 = block_start + local_b;
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;

    const int k4 = tid & 3;
    // Wave M10-A4 + Wave X2: 0-shfl + SFU + 0 B SMEM growth (reclaims 512 B implicit shfl SMEM!).
    constexpr int kRowStride = (R == 2) ? 260 : 132;
    constexpr bool kCheckRem = (R == 2);

    __shared__ union {
        uint32_t sx[(R == 2 ? R : 4) * kRowStride];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[(R == 2 ? R : 4) * 8];
    __shared__ int32_t s_ep[6]; // Wave X7-C: +24 B SMEM
    __shared__ uint64_t s_ptrs[2]; // Wave X8-B1: +16 B SMEM (R=2: 2184<=2208 B, R=4: 2280<=2304 B), parks x_u32/w_meta!
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    if (tid == 0) {
        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);
        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);
    }
    if constexpr (R == 2) {
        u3_load_prequant_r2_g0(x_u32, row_base, rem, u.sx, sxs, q_hi0, q_hi1);
    } else {
        u3_load_prequant_r4_tile(x_u32, row_base, rem, 0, u.sx, sxs);
    }
    if (tid == 0) {
        s_ep[0] = local_b;
        s_ep[1] = glob_b64;
        s_ep[2] = num_blocks;
        s_ep[3] = logical_n_out;
        s_ep[4] = row_base;
        s_ep[5] = rem;
    }

    int k_lb = local_b;
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_1(k_lb);
#endif
    const uint4* wp = w_u4 + size_t(k_lb) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Each step consumes three uint4 vectors per lane. Keep one triplet
    // decoder live and share the weights across all active rows.
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = (R == 2) ? (k4 * 65 + c * 32) : (k4 * 33);
        u3_stream128_u4_rN<R, kRowStride, kCheckRem>(wp, 256u, u.sx, xoff, kCheckRem ? rem : R, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);
            const uint2 wm = wm_p[size_t(k_lb) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            if constexpr (R >= 2) if (R == 4 || 1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            if constexpr (R >= 3) if (R == 4 || 2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            if constexpr (R >= 4) if (R == 4 || 3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads(); // Convergent WAR barrier before swapping g=1 into u.sx!
                    const int rh = tid >> 7;
                    const int lt = tid & 127;
                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                    if (rh < rem) {
                        u.sx[rh * 260 + dp + 0] = q_hi0;
                        u.sx[rh * 260 + dp + 1] = q_hi1;
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (R >= 3) {
            if (step + 1 < 4) {
                __syncthreads();
                u3_load_prequant_r4_tile(reinterpret_cast<decltype(x_u32)>(s_ptrs[0]),
                                         s_ep[4], s_ep[5], step + 1, u.sx, sxs);
            }
        }
    }
    // Convergent WAR barrier before reusing union-aliased u.ep! Also RAW barrier for s_ep[0..5].
    __syncthreads();
    int e_lb = s_ep[0];
    int e_gb64 = s_ep[1];
    int e_nblk = s_ep[2];
    int e_nout = s_ep[3];
    int e_rbase = s_ep[4];
    int e_rem = s_ep[5];
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_6(e_lb, e_gb64, e_nblk, e_nout, e_rbase, e_rem);
#endif
    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {
        const int etid = int(threadIdx.x);
        const int er = etid >> 2;
        const int ek4 = etid & 3;
        u.ep.sr[etid] = acc_v;
        __syncthreads();
        if (ek4 == 0) {
            const float a = (u.ep.sr[etid] + u.ep.sr[etid + 1]) + (u.ep.sr[etid + 2] + u.ep.sr[etid + 3]);
            const int row = e_gb64 * 64 + er;
            const float v = a * (x_scales[e_rbase + ri] * out_scale);
            u.ep.sm[er] = (row < e_nout && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int base8 = tid * 8;
            float m = u.ep.sm[base8];
            int32_t idx = (m > -INFINITY) ? (e_gb64 * 64 + base8) : e_nout;
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float ov = u.ep.sm[base8 + k];
                const int32_t oi = (ov > -INFINITY) ? (e_gb64 * 64 + base8 + k) : e_nout;
                if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
            }
            u.ep.m32[tid] = m;
            u.ep.i32[tid] = idx;
        }
        __syncthreads();
        if (tid < 32) {
            float m = u.ep.m32[0];
            int32_t idx = u.ep.i32[0];
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float om = u.ep.m32[k];
                const int32_t oi = u.ep.i32[k];
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            if (tid == 0) {
                u.ep.m_all = m;
                u.ep.i_all = idx;
            }
            const float v0 = u.ep.sm[tid];
            const float v1 = u.ep.sm[tid + 32];
            float e = 0.0f;
            if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
                if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
            }
            u.ep.e32[tid] = e;
        }
        __syncthreads();
        if (tid == 0) {
            const float* p = u.ep.e32;
            auto g4 = [p](int j) -> float {
                return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
            };
            const float e0 = g4(0) + g4(4);
            asm volatile("" ::: "memory");
            const float e1 = g4(2) + g4(6);
            const float even = e0 + e1;
            asm volatile("" ::: "memory");
            const float o0 = g4(1) + g4(5);
            asm volatile("" ::: "memory");
            const float o1 = g4(3) + g4(7);
            const size_t o = size_t(e_rbase + ri) * size_t(e_nblk) + size_t(e_lb);
            bmax[o] = u.ep.m_all;
            bidx[o] = u.ep.i_all;
            bsum[o] = even + (o0 + o1);
        }
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < e_rem; ++ri) {
        float acc_v = acc0;
        if constexpr (R >= 2) { if (ri == 1) acc_v = acc1; }
        if constexpr (R >= 3) { if (ri == 2) acc_v = acc2; }
        if constexpr (R >= 4) { if (ri == 3) acc_v = acc3; }
        emit_row(ri, acc_v, ri + 1 < e_rem);
    }
}

// O-06a (lm_head last-arriver) result type: defined locally so the finish
// helper below is self-contained for host-extraction witnesses; the
// dispatcher passes the same-layout rows of U3LikeliestOut storage.



// Wave X4-B (CF-06): DRY 0-shfl 512T -> 128-slot staged SMEM online-argmax reducer (1,536 B <= 2,500 B).
__device__ __forceinline__ void u3_reduce512_online_argmax_smem(
    float m, int32_t at, float s,
    float* sm, int32_t* si, float* ss, int tid) {
    if (tid < 128) { sm[tid] = m; si[tid] = at; ss[tid] = s; }
    __syncthreads();
    if (tid >= 128 && tid < 256) {
        const int i = tid - 128;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 256 && tid < 384) {
        const int i = tid - 256;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 384) {
        const int i = tid - 384;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
#pragma unroll
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            float m0 = sm[tid], s0 = ss[tid]; int32_t i0 = si[tid];
            u3_merge_online_argmax(m0, i0, s0, sm[tid + st], si[tid + st], ss[tid + st]);
            sm[tid] = m0; si[tid] = i0; ss[tid] = s0;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(512)
imma_u3_argmax_partial_kernel(const float* __restrict__ bmax,
                              const int32_t* __restrict__ bidx,
                              const float* __restrict__ bsum,
                              int num_blocks, int n_vocab,
                              U3SplitPartial* __restrict__ out_partial) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(row) * size_t(num_blocks);

    float m = -INFINITY;
    int32_t at = n_vocab;
    float s = 0.0f;
    for (int b = tid; b < num_blocks; b += 512) {
        u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
    }
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
    if (tid == 0) {
        out_partial[row] = U3SplitPartial{sm[0], si[0], ss[0], 0u};
    }
}

// Wave M3 (O-22c) + Wave X4-B: 0-shfl Single-CTA (grid=1, 512T, 0 atomicAdd, 0 B LMEM) fused GPU0 partial argmax + BAR2 push!
__global__ void __launch_bounds__(512)
imma_u3_argmax_partial_and_bar2_push_kernel(const float* __restrict__ bmax,
                                            const int32_t* __restrict__ bidx,
                                            const float* __restrict__ bsum,
                                            int num_blocks, int n_vocab, int rows,
                                            U3SplitPartial* __restrict__ out_partial,
                                            U3SplitPartial* __restrict__ peer_partial,
                                            uint32_t* __restrict__ local_seq_tx,
                                            volatile uint32_t* __restrict__ peer_flag) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];

    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * size_t(num_blocks);
        float m = -INFINITY;
        int32_t at = n_vocab;
        float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 512) {
            u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
        }
        u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
        if (tid == 0) {
            const U3SplitPartial res{sm[0], si[0], ss[0], 0u};
            out_partial[row] = res;
            peer_partial[row] = res;
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

// Single-CTA (grid=1, 512T) 0-shfl final reducer + peer merge for rows in [1..8] (1,664 B <= 2,500 B).
__global__ void __launch_bounds__(512)
imma_u3_argmax_final_merge_peer_kernel(const float* __restrict__ bmax,
                                       const int32_t* __restrict__ bidx,
                                       const float* __restrict__ bsum,
                                       int num_blocks, int n_vocab, int rows,
                                       volatile uint32_t* __restrict__ my_flag,
                                       uint32_t* __restrict__ local_seq_rx,
                                       const U3SplitPartial* __restrict__ peer_partial,
                                       U3LikeliestOut* __restrict__ out) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    __shared__ U3SplitPartial s_loc[8];

    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * size_t(num_blocks);
        float m = -INFINITY;
        int32_t at = n_vocab;
        float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 512) {
            u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
        }
        u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
        if (tid == 0) {
            s_loc[row] = U3SplitPartial{sm[0], si[0], ss[0], 0u};
        }
        __syncthreads();
    }

    if (tid == 0) {
        const uint32_t want = local_seq_rx[0] + 1u;
        uint32_t polls = 0u;
        while (my_flag[0] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break;
        }
        __threadfence_system();
        local_seq_rx[0] = want;

        for (int row = 0; row < rows; ++row) {
            float m = s_loc[row].max_val;
            int32_t at = s_loc[row].idx;
            float s = s_loc[row].sum_exp;
            const U3SplitPartial p = peer_partial[row];
            u3_merge_online_argmax(m, at, s, p.max_val, p.idx, p.sum_exp);
            out[row].token = (at < n_vocab) ? at : 0;
            out[row].prob = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
}

// Wave X4-B (CF-06): Pure per-lane U3 group scaling (0 __shfl); callers reduce 4 lanes via SMEM after h-loop.
__device__ __forceinline__ float u3_gu_half_sum(uint32_t acc, uint32_t meta, uint32_t xsum) {
    const uint16_t bits = uint16_t(meta);
    __half scale;
    static_assert(sizeof(scale) == sizeof(bits));
    __builtin_memcpy(&scale, &bits, sizeof(bits));
    return float(int32_t((acc << 1) - ((meta >> 16) << 8) - xsum * 7u + 256u * 896u)) * __half2float(scale);
}

// One half of the CTA computes Gate, the other Up. Both use the same staged input.
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off, size_t gu_meta_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x); // 0..15 (32 rows/CTA)
    const int a = int(blockIdx.y);   // 0..rr-1 routed U3, rr..rr+n-1 shared U4
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ union {
        struct {
            uint64_t sk[128];
            float s_tv[8];
            float s_e[8];
            int32_t s_ti[8];
        } rt;
        uint32_t sx[520];
        struct {
            unsigned int sp_u[32];
        } sp_u4;
        struct {
            float sfu[32];
        } sp_f;
    } sm;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_eid;

    int eid = 0;
    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            const float* lg = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = lg[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = lg[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sm.rt.sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 32]), mx2(sm.rt.sk[tid + 64], sm.rt.sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 8]),  mx2(sm.rt.sk[tid + 16], sm.rt.sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 2]),  mx2(sm.rt.sk[tid + 4],  sm.rt.sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sm.rt.sk[0], sm.rt.sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) sm.rt.s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { sm.rt.s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { sm.rt.s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (b32 == 0 && slot == 0) {
#if defined(__MUSA_ARCH__)
                if (tid < 8) sm.rt.s_e[tid] = herd::musa_math::expf_fast(sm.rt.s_tv[tid] - sm.rt.s_tv[0]);
#else
                if (tid < 8) sm.rt.s_e[tid] = __expf(sm.rt.s_tv[tid] - sm.rt.s_tv[0]);
#endif
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((sm.rt.s_e[0] + sm.rt.s_e[1]) + (sm.rt.s_e[2] + sm.rt.s_e[3])) +
                                      ((sm.rt.s_e[4] + sm.rt.s_e[5]) + (sm.rt.s_e[6] + sm.rt.s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[size_t(tok) * 8u + size_t(tid)] = sm.rt.s_ti[tid];
                    d_wts[size_t(tok) * 8u + size_t(tid)] = sm.rt.s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = sm.rt.s_ti[slot];
            // Convergent WAR barrier: all warps finish reading sm.rt before Phase 1 writes union-aliased sm.sx!
            __syncthreads();
            eid = s_eid;
        } else {
            eid = d_ids[a];
        }
    }

    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    const int w0 = tid * 2;
    const uint32_t p0 = x_row[w0 + 0];
    const uint32_t p1 = x_row[w0 + 1];
    const uint32_t ls = __dp4a(p0, 0x01010101u, __dp4a(p1, 0x01010101u, 0u));
    sm.sx[tid] = ls;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = sm.sx + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        sxs[tid] = sum;
    }
    __syncthreads();
    const int s_off = is_sh ? w0 : ((w0 >> 6) * 65 + (w0 & 63));
    sm.sx[s_off + 0] = p0;
    sm.sx[s_off + 1] = p1;
    __syncthreads();

    const int proj = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            // Wave CDM-15D + X4-B: SPLIT_PROJ (proj=0 Gate, proj=1 Up) + 0-shfl +0 B SMEM reduction.
            const int b64 = b32 >> 1;
            const int lane_off = (b32 & 1) * 128 + l128;
            const uint4* wp = reinterpret_cast<const uint4*>(proj ? sh_up_base : sh_gate_base) +
                              size_t(b64) * 16u * 256u + size_t(lane_off);
            unsigned int acc = 0u;
#pragma unroll 1
            for (int kt = 0; kt < 16; ++kt) {
                HERD_KEEP_REG_1(kt);
                const uint4 w = wp[size_t(kt) * 256u];
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                acc = __dp4a(w.x & 0x0F0F0F0Fu, xp[0],  acc);
                acc = __dp4a((w.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(w.y & 0x0F0F0F0Fu, xp[8],  acc);
                acc = __dp4a((w.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(w.z & 0x0F0F0F0Fu, xp[16], acc);
                acc = __dp4a((w.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(w.w & 0x0F0F0F0Fu, xp[24], acc);
                acc = __dp4a((w.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            }
            // Convergent WAR barrier: finish sm.sx reads before 0-shfl 4-lane reduction in sm.sx[0..255].
            __syncthreads();
            sm.sx[tid] = acc;
            __syncthreads();
            if (k4 == 0) acc = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
            __syncthreads();
            if (proj == 1 && k4 == 0) sm.sp_u4.sp_u[r] = acc;
            __syncthreads();
            if (proj == 0 && k4 == 0) {
                const int row = b32 * 32 + r;
                const uint32_t xsu = x_sums[tok];
                const float xs = x_scales[tok];
                const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
                const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
                float gv = float(int32_t(acc - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10))) * (wg_sc[row] * sh_g_scale * xs);
                float uv = float(int32_t(sm.sp_u4.sp_u[r] - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10))) * (wu_sc[row] * sh_u_scale * xs);
                if (sh_clamp > 0.0f) { gv = fminf(gv, sh_clamp); uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp); }
#if defined(__MUSA_ARCH__)
                sh_h_buf[size_t(tok) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                sh_h_buf[size_t(tok) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
            }
            return;
        }
    }

    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    const uint8_t* p_base = exp_base + (proj ? up_off : gate_off);
    const uint4* weight = reinterpret_cast<const uint4*>(p_base) + size_t(b32) * 12u * 128u + size_t(l128);
    const auto* meta = reinterpret_cast<const uint32_t*>(p_base + gu_meta_off) + size_t(b32) * 256u + size_t(l128);
    float f_h0 = 0.0f, f_h1 = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        HERD_KEEP_REG_1(h);
        const int group = h * 4 + k4;
        const uint32_t* xp = sm.sx + group * 65;
        const uint4* wp = weight + size_t(h) * 6u * 128u;
        uint32_t acc = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            HERD_KEEP_REG_1(seg);
            acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, xp + seg * 32, acc);
        }
        const float f = u3_gu_half_sum(acc, meta[h * 128], sxs[group]);
        if (h == 0) f_h0 = f; else f_h1 = f;
    }

    // Exact 0-ULP per-half binary32 4-lane reduction reusing retired sm.sx[0..511] (+0 B SMEM, 0-shfl).
    __syncthreads();
    float* sf = reinterpret_cast<float*>(sm.sx);
    sf[tid] = f_h0;
    sf[256 + tid] = f_h1;
    __syncthreads();
    float f_tot = 0.0f;
    if (k4 == 0) {
        const float h0 = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
        const float h1 = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
        f_tot = h0 + h1;
    }
    __syncthreads();
    if (proj == 1 && k4 == 0) sm.sp_f.sfu[r] = f_tot;
    __syncthreads();
    if (proj == 0 && k4 == 0) {
        const float xsc = x_scales[tok];
        float gv = f_tot * xsc;
        float uv = sm.sp_f.sfu[r] * xsc;
        if (clamp_limit > 0.0f) { gv = fminf(gv, clamp_limit); uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit); }
#if defined(__MUSA_ARCH__)
        h_buf[size_t(a) * 512u + size_t(b32 * 32 + r)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
        h_buf[size_t(a) * 512u + size_t(b32 * 32 + r)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
    }
}

// Wave I MoE_DOWN U3_g256 (8x(rr+n)x512T with inline q512 + optional U4 Shared Expert, 0 B LMEM!).
