template <bool MAX_ONLY>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r2_persist128_v2_argmax_kernel(const uint4* __restrict__ w_u4,
                                                  const uint2* __restrict__ w_meta,
                                                  const uint32_t* __restrict__ x_u32,
                                                  const float* __restrict__ x_scales,
                                                  float* __restrict__ bmax,
                                                  int32_t* __restrict__ bidx,
                                                  float* __restrict__ bsum,
                                                  int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[1024]; // 4,096 B
    __shared__ uint32_t sxs[16];  // 64 B
    __shared__ float sr0[256];    // 1,024 B -> total raw 5,184 B (ELF 5,204 B, strictly same wave as 541.88 us!)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    sx[512 + tid] = x_u32[512 + tid];
    sx[768 + tid] = x_u32[768 + tid];
    __syncthreads();
    if (tid < 16) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = sx + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    const float sc1 = x_scales[1] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<2, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 2, a0, a1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                a0 = 0u;
                a1 = 0u;
            }
        }
        sr0[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v0 = ((sr0[tid] + sr0[tid + 1]) + (sr0[tid + 2] + sr0[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v0)) {
                if constexpr (MAX_ONLY) {
                    if (v0 > bm0 || (v0 == bm0 && row < bi0)) { bm0 = v0; bi0 = row; }
                } else {
                    if (v0 > bm0 || (v0 == bm0 && row < bi0)) {
                        bs0 = (bm0 > -INFINITY && bm0 > v0 - 20.0f) ? (bs0 * u3_exp(bm0 - v0) + 1.0f) : 1.0f;
                        bm0 = v0; bi0 = row;
                    } else if (v0 > bm0 - 20.0f) {
                        bs0 += u3_exp(v0 - bm0);
                    }
                }
            }
        }
        __syncthreads();
        sr0[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v1 = ((sr0[tid] + sr0[tid + 1]) + (sr0[tid + 2] + sr0[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v1)) {
                if constexpr (MAX_ONLY) {
                    if (v1 > bm1 || (v1 == bm1 && row < bi1)) { bm1 = v1; bi1 = row; }
                } else {
                    if (v1 > bm1 || (v1 == bm1 && row < bi1)) {
                        bs1 = (bm1 > -INFINITY && bm1 > v1 - 20.0f) ? (bs1 * u3_exp(bm1 - v1) + 1.0f) : 1.0f;
                        bm1 = v1; bi1 = row;
                    } else if (v1 > bm1 - 20.0f) {
                        bs1 += u3_exp(v1 - bm1);
                    }
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 128);
    float* s_bs = reinterpret_cast<float*>(sx + 256);
    if (k4 == 0) {
        s_bm[r]      = bm0; s_bi[r]      = bi0; s_bs[r]      = MAX_ONLY ? 1.0f : bs0;
        s_bm[64 + r] = bm1; s_bi[64 + r] = bi1; s_bs[64 + r] = MAX_ONLY ? 1.0f : bs1;
    }
    __syncthreads();
    if (tid < 2) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            if constexpr (MAX_ONLY) {
                const float m1 = s_bm[base + j];
                const int32_t i1 = s_bi[base + j];
                if (m1 > m || (m1 == m && i1 < at)) { m = m1; at = i1; }
            } else {
                u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
            }
        }
        const size_t dst = size_t(tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = MAX_ONLY ? 1.0f : s;
    }
}

// Wave X87: Persistent 128-CTA x 256T U3_g256 r2 argmax (V~49, S~5204 B, 0-atomic, 0-shfl, has_bar=true).
// Strictly NO wa_pf (microbench proved wa_pf +13.6 us slower and 110V). Reuses dead sx[] for 64->1 online reduce.
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r2_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[1024]; // 4,096 B (2 rows x 512 u32)
    __shared__ uint32_t sxs[16];  // 64 B
    __shared__ float sr[256];     // 1,024 B (total raw ~5,184 B, 5 CTA/MP >= 4 on mp_21)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    sx[512 + tid] = x_u32[512 + tid];
    sx[768 + tid] = x_u32[768 + tid];
    __syncthreads();
    if (tid < 16) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = sx + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    const float sc1 = x_scales[1] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<2, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 2, a0, a1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                a0 = 0u;
                a1 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm1 || (v == bm1 && row < bi1)) {
                    bs1 = (bm1 > -INFINITY && bm1 > v - 20.0f) ? (bs1 * u3_exp(bm1 - v) + 1.0f) : 1.0f;
                    bm1 = v;
                    bi1 = row;
                } else if (v > bm1 - 20.0f) {
                    bs1 += u3_exp(v - bm1);
                }
            }
        }
        __syncthreads();
    }
    // Reuse dead sx[0..1023] for exact 64->1 online argmax reduction (0 extra SMEM!).
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 128);
    float* s_bs = reinterpret_cast<float*>(sx + 256);
    if (k4 == 0) {
        s_bm[r]      = bm0; s_bi[r]      = bi0; s_bs[r]      = bs0;
        s_bm[64 + r] = bm1; s_bi[64 + r] = bi1; s_bs[64 + r] = bs1;
    }
    __syncthreads();
    if (tid < 2) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
        }
        const size_t dst = size_t(tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = s;
    }
}

// Campaign 3: Standalone O-24 R=3/4 persistent 128-CTA x 256T U3_g256 argmax (grid=(128, 2)).
// blockIdx.y selects row-pair [2*y, 2*y+1] -> preserves 5,184 B SMEM and ~48-49V, 0-atomic, 0-shfl, priv=0.
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r34_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                                const uint2* __restrict__ w_meta,
                                                const uint32_t* __restrict__ x_u32,
                                                const float* __restrict__ x_scales,
                                                float* __restrict__ bmax,
                                                int32_t* __restrict__ bidx,
                                                float* __restrict__ bsum,
                                                int num_blocks, int n_out, int rows, float out_scale) {
    const int r_base = int(blockIdx.y) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[1024]; // 4,096 B (2 rows x 512 u32)
    __shared__ uint32_t sxs[16];  // 64 B
    __shared__ float sr[256];     // 1,024 B (total raw ~5,184 B)
    const uint32_t* x0 = x_u32 + size_t(r_base) * 512u;
    sx[tid]       = x0[tid];
    sx[256 + tid] = x0[256 + tid];
    if (has_r1) {
        const uint32_t* x1 = x_u32 + size_t(r_base + 1) * 512u;
        sx[512 + tid] = x1[tid];
        sx[768 + tid] = x1[256 + tid];
    } else {
        sx[512 + tid] = 0x80808080u;
        sx[768 + tid] = 0x80808080u;
    }
    __syncthreads();
    if (tid < 16) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = sx + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[r_base] * out_scale;
    const float sc1 = has_r1 ? (x_scales[r_base + 1] * out_scale) : 0.0f;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<2, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 2, a0, a1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                a0 = 0u;
                a1 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (has_r1 && row < n_out && !isnan(v)) {
                if (v > bm1 || (v == bm1 && row < bi1)) {
                    bs1 = (bm1 > -INFINITY && bm1 > v - 20.0f) ? (bs1 * u3_exp(bm1 - v) + 1.0f) : 1.0f;
                    bm1 = v;
                    bi1 = row;
                } else if (v > bm1 - 20.0f) {
                    bs1 += u3_exp(v - bm1);
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 128);
    float* s_bs = reinterpret_cast<float*>(sx + 256);
    if (k4 == 0) {
        s_bm[r]      = bm0; s_bi[r]      = bi0; s_bs[r]      = bs0;
        s_bm[64 + r] = bm1; s_bi[64 + r] = bi1; s_bs[64 + r] = bs1;
    }
    __syncthreads();
    if (tid < 2 && (r_base + tid) < rows) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
        }
        const size_t dst = size_t(r_base + tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = s;
    }
}

// Campaign 3 (T56): 1-pass R=3 persistent 128-CTA x 256T U3_g256 argmax (grid=(128, 1)).
// Stages 3 rows x 256 u32 per K-half in sx[768] (3,072 B) + sxs[24] (96 B) + sr[256] (1,024 B)
// = 4,192 B raw SMEM (ELF 4,212 B, strictly below 5,204 B cliff). Reads U3 weights ONCE.
__device__ __forceinline__ void u3_dp12_u4_r3_smem(uint32_t w0, uint32_t w1, uint32_t w2,
                                                   const uint32_t* __restrict__ sx, int xoff,
                                                   uint32_t& a0, uint32_t& a1, uint32_t& a2) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p = sx + xoff + off;
        a0 = __dp4a(ka, p[0], a0);
        a0 = __dp4a(kb, p[1], a0);
        a1 = __dp4a(ka, p[256], a1);
        a1 = __dp4a(kb, p[257], a1);
        a2 = __dp4a(ka, p[512], a2);
        a2 = __dp4a(kb, p[513], a2);
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w0));
#endif
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w1));
#endif
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w2));
#endif
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r3_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[768]; // 3,072 B (3 rows x 256 u32 per K-half)
    __shared__ uint32_t sxs[24]; //    96 B (3 rows x 8 group sums)
    __shared__ float sr[256];    // 1,024 B (total raw 4,192 B)
    if (tid < 24) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = x_u32 + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) {
#if defined(__MUSA_ARCH__)
            s = __dp4a(__ldg(p + j), 0x01010101u, s);
#else
            s = __dp4a(p[j], 0x01010101u, s);
#endif
        }
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    const float sc1 = x_scales[1] * out_scale;
    const float sc2 = x_scales[2] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;
    float bm2 = -INFINITY, bs2 = 0.0f;
    int32_t bi2 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
#pragma unroll 1
        for (int g = 0; g < 2; ++g) {
            const int koff = g * 256;
#if defined(__MUSA_ARCH__)
            sx[tid]       = __ldg(x_u32 + koff + tid);
            sx[256 + tid] = __ldg(x_u32 + 512 + koff + tid);
            sx[512 + tid] = __ldg(x_u32 + 1024 + koff + tid);
#else
            sx[tid]       = x_u32[koff + tid];
            sx[256 + tid] = x_u32[512 + koff + tid];
            sx[512 + tid] = x_u32[1024 + koff + tid];
#endif
            __syncthreads();
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                const int xoff = k4 * 64 + c * 32;
#if defined(__MUSA_ARCH__)
                uint4 a = __ldg(wp);
                uint4 b = __ldg(wp + 256u);
                u3_dp12_u4_r3_smem(a.x, a.y, a.z, sx, xoff + 0, a0, a1, a2);
                asm volatile("" ::: "memory");
                uint4 cv = __ldg(wp + 512u);
#else
                uint4 a = wp[0];
                uint4 b = wp[256u];
                u3_dp12_u4_r3_smem(a.x, a.y, a.z, sx, xoff + 0, a0, a1, a2);
                asm volatile("" ::: "memory");
                uint4 cv = wp[512u];
#endif
                u3_dp12_u4_r3_smem(a.w, b.x, b.y, sx, xoff + 8, a0, a1, a2);
                asm volatile("" ::: "memory");
                u3_dp12_u4_r3_smem(b.z, b.w, cv.x, sx, xoff + 16, a0, a1, a2);
                asm volatile("" ::: "memory");
                u3_dp12_u4_r3_smem(cv.y, cv.z, cv.w, sx, xoff + 24, a0, a1, a2);
                wp += 768u;
            }
            const int gidx = g * 4 + k4;
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[16 + gidx] * 7u + 256u * 896u)), sc, acc2);
            __syncthreads();
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm1 || (v == bm1 && row < bi1)) {
                    bs1 = (bm1 > -INFINITY && bm1 > v - 20.0f) ? (bs1 * u3_exp(bm1 - v) + 1.0f) : 1.0f;
                    bm1 = v;
                    bi1 = row;
                } else if (v > bm1 - 20.0f) {
                    bs1 += u3_exp(v - bm1);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc2;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc2;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm2 || (v == bm2 && row < bi2)) {
                    bs2 = (bm2 > -INFINITY && bm2 > v - 20.0f) ? (bs2 * u3_exp(bm2 - v) + 1.0f) : 1.0f;
                    bm2 = v;
                    bi2 = row;
                } else if (v > bm2 - 20.0f) {
                    bs2 += u3_exp(v - bm2);
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 192);
    float* s_bs = reinterpret_cast<float*>(sx + 384);
    if (k4 == 0) {
        s_bm[r]       = bm0; s_bi[r]       = bi0; s_bs[r]       = bs0;
        s_bm[64 + r]  = bm1; s_bi[64 + r]  = bi1; s_bs[64 + r]  = bs1;
        s_bm[128 + r] = bm2; s_bi[128 + r] = bi2; s_bs[128 + r] = bs2;
    }
    __syncthreads();
    if (tid < 3) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
        }
        const size_t dst = size_t(tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = s;
    }
}

// Wave X87: Persistent 128-CTA x 256T U3_g256 r1 argmax (for dr bi32k: 512 -> 128 CTAs, 3,104 B SMEM).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[512]; // 2,048 B
    __shared__ uint32_t sxs[8];  // 32 B
    __shared__ float sr[256];    // 1,024 B (total raw ~3,104 B)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    __syncthreads();
    if (tid < 8) {
        uint32_t s = 0u;
        const uint32_t* p = sx + tid * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f;
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<1, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 1, a0, d1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                a0 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 64);
    float* s_bs = reinterpret_cast<float*>(sx + 128);
    if (k4 == 0) {
        s_bm[r] = bm0;
        s_bi[r] = bi0;
        s_bs[r] = bs0;
    }
    __syncthreads();
    if (tid == 0) {
        float m = s_bm[0];
        int32_t at = s_bi[0];
        float s = s_bs[0];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[j], s_bi[j], s_bs[j]);
        }
        bmax[blockIdx.x] = m;
        bidx[blockIdx.x] = at;
        bsum[blockIdx.x] = s;
    }
}

// Wave X96 (Campaign 3): Pure-scalar Top-4 helpers (0 local arrays -> priv==0, deterministic small-id tie-break).
__device__ __forceinline__ bool u3_top4_is_better(float v, int32_t id,
                                                  float best_v, int32_t best_id) {
    return (v > best_v) || (v == best_v && id < best_id);
}

__device__ __forceinline__ void u3_top4_insert_scalar(
    float& v0, int32_t& i0,
    float& v1, int32_t& i1,
    float& v2, int32_t& i2,
    float& v3, int32_t& i3,
    float v, int32_t id) {
    if (u3_top4_is_better(v, id, v3, i3)) {
        if (u3_top4_is_better(v, id, v0, i0)) {
            v3 = v2; i3 = i2;
            v2 = v1; i2 = i1;
            v1 = v0; i1 = i0;
            v0 = v;  i0 = id;
        } else if (u3_top4_is_better(v, id, v1, i1)) {
            v3 = v2; i3 = i2;
            v2 = v1; i2 = i1;
            v1 = v;  i1 = id;
        } else if (u3_top4_is_better(v, id, v2, i2)) {
            v3 = v2; i3 = i2;
            v2 = v;  i2 = id;
        } else {
            v3 = v;  i3 = id;
        }
    }
}

// Wave X96 (Campaign 3): O-24 standalone single-pass persistent <=128-CTA x 256T U3_g256 r1 fused Argmax + Top-4
// (eliminates +1.2 ms second lm_head weight pass of imma_u3_lmhead_topk4_diag; 3,104 B SMEM, 0-shfl, 0-atomics, priv==0,
//  strict 0-ULP parity on top4[0] / out_likeliest->token vs imma_u3_g256_dense_r1_persist128_argmax_kernel).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_persist128_top4_kernel(const uint4* __restrict__ w_u4,
                                             const uint2* __restrict__ w_meta,
                                             const uint32_t* __restrict__ x_u32,
                                             const float* __restrict__ x_scales,
                                             float* __restrict__ bmax4,
                                             int32_t* __restrict__ bidx4,
                                             float* __restrict__ bsum,
                                             int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[512]; // 2,048 B
    __shared__ uint32_t sxs[8];  // 32 B
    __shared__ float sr[256];    // 1,024 B (total raw ~3,104 B, reused in epilogue for 0 extra SMEM)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    __syncthreads();
    if (tid < 8) {
        uint32_t s = 0u;
        const uint32_t* p = sx + tid * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
    int32_t ti0 = n_out, ti1 = n_out, ti2 = n_out, ti3 = n_out;
    float bs0 = 0.0f;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f;
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<1, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 1, a0, d1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                a0 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int32_t row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (u3_top4_is_better(v, row, tv0, ti0)) {
                    bs0 = (tv0 > -INFINITY && tv0 > v - 20.0f) ? (bs0 * u3_exp(tv0 - v) + 1.0f) : 1.0f;
                    tv3 = tv2; ti3 = ti2;
                    tv2 = tv1; ti2 = ti1;
                    tv1 = tv0; ti1 = ti0;
                    tv0 = v;   ti0 = row;
                } else {
                    if (v > tv0 - 20.0f) {
                        bs0 += u3_exp(v - tv0);
                    }
                    if (u3_top4_is_better(v, row, tv3, ti3)) {
                        if (u3_top4_is_better(v, row, tv1, ti1)) {
                            tv3 = tv2; ti3 = ti2;
                            tv2 = tv1; ti2 = ti1;
                            tv1 = v;   ti1 = row;
                        } else if (u3_top4_is_better(v, row, tv2, ti2)) {
                            tv3 = tv2; ti3 = ti2;
                            tv2 = v;   ti2 = row;
                        } else {
                            tv3 = v;   ti3 = row;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // 0-shfl epilogue reusing sx[512] (1,024 B floats + 1,024 B int32s) and sr[0..63] (256 B).
    float* s_tv = reinterpret_cast<float*>(sx);
    int32_t* s_ti = reinterpret_cast<int32_t*>(sx + 256);
    float* s_bs = sr;
    if (k4 == 0) {
        const int base4 = r * 4;
        s_tv[base4 + 0] = tv0; s_tv[base4 + 1] = tv1; s_tv[base4 + 2] = tv2; s_tv[base4 + 3] = tv3;
        s_ti[base4 + 0] = ti0; s_ti[base4 + 1] = ti1; s_ti[base4 + 2] = ti2; s_ti[base4 + 3] = ti3;
        s_bs[r] = bs0;
    }
    __syncthreads();
#pragma unroll 1
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int a4 = tid * 4;
            const int b4 = (tid + stride) * 4;
            float v0 = s_tv[a4 + 0], v1 = s_tv[a4 + 1], v2 = s_tv[a4 + 2], v3 = s_tv[a4 + 3];
            int32_t i0 = s_ti[a4 + 0], i1 = s_ti[a4 + 1], i2 = s_ti[a4 + 2], i3 = s_ti[a4 + 3];
            float m = v0;
            int32_t at = i0;
            float s = s_bs[tid];
            const float ov0 = s_tv[b4 + 0], ov1 = s_tv[b4 + 1], ov2 = s_tv[b4 + 2], ov3 = s_tv[b4 + 3];
            const int32_t oi0 = s_ti[b4 + 0], oi1 = s_ti[b4 + 1], oi2 = s_ti[b4 + 2], oi3 = s_ti[b4 + 3];
            u3_merge_online_argmax(m, at, s, ov0, oi0, s_bs[tid + stride]);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov0, oi0);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov1, oi1);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov2, oi2);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov3, oi3);
            s_tv[a4 + 0] = v0; s_tv[a4 + 1] = v1; s_tv[a4 + 2] = v2; s_tv[a4 + 3] = v3;
            s_ti[a4 + 0] = i0; s_ti[a4 + 1] = i1; s_ti[a4 + 2] = i2; s_ti[a4 + 3] = i3;
            s_bs[tid] = s;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int out4 = int(blockIdx.x) * 4;
        bmax4[out4 + 0] = s_tv[0]; bmax4[out4 + 1] = s_tv[1]; bmax4[out4 + 2] = s_tv[2]; bmax4[out4 + 3] = s_tv[3];
        bidx4[out4 + 0] = s_ti[0]; bidx4[out4 + 1] = s_ti[1]; bidx4[out4 + 2] = s_ti[2]; bidx4[out4 + 3] = s_ti[3];
        bsum[blockIdx.x] = s_bs[0];
    }
}

// Wave X96 (Campaign 3): O-24 standalone 64-thread 0-shfl final reduction across <=128 CTAs
// (2,304 B SMEM, priv==0, atom==0, .has_barrier==true; writes both U3LikeliestOut and out_top4[0..3]).
__global__ void __launch_bounds__(64, 1)
imma_u3_argmax_top4_final_kernel(const float* __restrict__ bmax4,
                                 const int32_t* __restrict__ bidx4,
                                 const float* __restrict__ bsum,
                                 int num_blocks, int n_vocab,
                                 U3LikeliestOut* __restrict__ out_likeliest,
                                 int32_t* __restrict__ out_top4,
                                 const int32_t* __restrict__ remap) {
    const int tid = int(threadIdx.x);
    __shared__ float s_tv[64 * 4];    // 1,024 B
    __shared__ int32_t s_ti[64 * 4];  // 1,024 B
    __shared__ float s_bs[64];        // 256 B (total 2,304 B)

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int32_t i0 = n_vocab, i1 = n_vocab, i2 = n_vocab, i3 = n_vocab;
    float m = -INFINITY, s = 0.0f;
    int32_t at = n_vocab;

#pragma unroll 1
    for (int b = tid; b < num_blocks; b += 64) {
        const int b4 = b * 4;
        const float cv0 = bmax4[b4 + 0], cv1 = bmax4[b4 + 1], cv2 = bmax4[b4 + 2], cv3 = bmax4[b4 + 3];
        const int32_t ci0 = bidx4[b4 + 0], ci1 = bidx4[b4 + 1], ci2 = bidx4[b4 + 2], ci3 = bidx4[b4 + 3];
        u3_merge_online_argmax(m, at, s, cv0, ci0, bsum[b]);
        if (!isnan(cv0)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv0, ci0);
        if (!isnan(cv1)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv1, ci1);
        if (!isnan(cv2)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv2, ci2);
        if (!isnan(cv3)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv3, ci3);
    }

    const int a4 = tid * 4;
    s_tv[a4 + 0] = v0; s_tv[a4 + 1] = v1; s_tv[a4 + 2] = v2; s_tv[a4 + 3] = v3;
    s_ti[a4 + 0] = i0; s_ti[a4 + 1] = i1; s_ti[a4 + 2] = i2; s_ti[a4 + 3] = i3;
    s_bs[tid] = s;
    __syncthreads();

#pragma unroll 1
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int b4 = (tid + stride) * 4;
            const float ov0 = s_tv[b4 + 0], ov1 = s_tv[b4 + 1], ov2 = s_tv[b4 + 2], ov3 = s_tv[b4 + 3];
            const int32_t oi0 = s_ti[b4 + 0], oi1 = s_ti[b4 + 1], oi2 = s_ti[b4 + 2], oi3 = s_ti[b4 + 3];
            u3_merge_online_argmax(m, at, s, ov0, oi0, s_bs[tid + stride]);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov0, oi0);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov1, oi1);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov2, oi2);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov3, oi3);
            s_tv[a4 + 0] = v0; s_tv[a4 + 1] = v1; s_tv[a4 + 2] = v2; s_tv[a4 + 3] = v3;
            s_ti[a4 + 0] = i0; s_ti[a4 + 1] = i1; s_ti[a4 + 2] = i2; s_ti[a4 + 3] = i3;
            s_bs[tid] = s;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int32_t r0 = (i0 >= 0 && i0 < n_vocab) ? i0 : 0;
        const int32_t r1 = (i1 >= 0 && i1 < n_vocab) ? i1 : 0;
        const int32_t r2 = (i2 >= 0 && i2 < n_vocab) ? i2 : 0;
        const int32_t r3 = (i3 >= 0 && i3 < n_vocab) ? i3 : 0;
        const int32_t t0 = (remap != nullptr) ? remap[r0] : r0;
        if (out_likeliest != nullptr) {
            out_likeliest->token = t0;
            out_likeliest->prob = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
        if (out_top4 != nullptr) {
            out_top4[0] = t0;
            out_top4[1] = (remap != nullptr) ? remap[r1] : r1;
            out_top4[2] = (remap != nullptr) ? remap[r2] : r2;
            out_top4[3] = (remap != nullptr) ? remap[r3] : r3;
        }
    }
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override,
                           const int32_t* draft_vocab_remap) {
    if (!w.base || !w.is_u3 || !x || !out_likeliest || !scratch || !stream) return false;
    // Wave X18-A + Wave R5-B: rows in [1..16]; rows in [9..16] use 2-pass r8_argmax (grid.y=2, 2x weights instead of 4x).
    if (rows < 1 || rows > 16 || w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    if (eff_n_out < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u3_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;

    const int blocks = (eff_n_out + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;
    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Wave L5: Inline FP32 -> U8 quantization inside U3 lm_head argmax for n_in <= 4096 && rows <= 4
    // (eliminates standalone imma_quant_compact_u8 kernel launch & CompactX DRAM roundtrip!).
    const bool use_inline_quant =
        imma_musa_u3_lmhead_inline_quant_enabled() && (w.n_in <= 4096) && (rows <= 4);

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;

    auto* lm_out = static_cast<U3LikeliestOut*>(out_likeliest);

    if (use_inline_quant) {
        if (b_m + b_i + b_s > scratch_bytes) return false;
        auto* base = static_cast<uint8_t*>(scratch);
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else if (rows == 3) {
            imma_u3_g256_dense_rN_argmax_kernel<3, true><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        }
    } else {
        const size_t x_need = imma_compact_x_bytes(w.n_in, rows);
        if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;

        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, x_need, stream, &cx)) return false;

        auto* base = static_cast<uint8_t*>(scratch) + x_need;
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        int final_blocks = blocks;
        const int persist128_v2 = imma_musa_u3_lmhead_persist128_v2_mode();
        if (rows == 1) {
            if (persist128_v2 == 0 && blocks >= 128 && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r1_persist128_argmax_kernel<<<128u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else {
                imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
            }
        } else if (rows == 2) {
            if (blocks >= 128 && persist128_v2 == 2) {
                final_blocks = 128;
                imma_u3_g256_dense_r2_persist128_v2_argmax_kernel<true><<<128u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else if (blocks >= 128 && persist128_v2 == 1) {
                final_blocks = 96;
                imma_u3_g256_dense_r2_persist128_v2_argmax_kernel<true><<<96u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else if (blocks >= 128 && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r2_persist128_argmax_kernel<<<128u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else {
                imma_u3_g256_dense_rN_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
            }
        } else {
            bool launched_r8_fast = false;
            if (rows == 3 && blocks >= 128 &&
                imma_u4_musa_trunk_r34_fast_enabled() && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r3_persist128_argmax_kernel<<<dim3(128u, 1u), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
                launched_r8_fast = true;
            } else if (rows == 4 && blocks >= 128 &&
                imma_u4_musa_trunk_r34_fast_enabled() && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r34_persist128_argmax_kernel<<<dim3(128u, 2u), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                launched_r8_fast = true;
            }
            if (rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_32row_enabled()) {
                const int blocks32 = (eff_n_out + 31) / 32;
                const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
                const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
                const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
                uint8_t* r8_sb = nullptr;
                if (x_need + bm32 + bi32 + bs32 <= scratch_bytes) {
                    r8_sb = static_cast<uint8_t*>(scratch) + x_need;
                } else {
                    int dev_lm = 0;
                    if (bm32 + bi32 + bs32 <= kU3R8_16RowScratchBytes &&
                        cudaGetDevice(&dev_lm) == cudaSuccess) {
                        r8_sb = imma_u3_r8_16row_scratch(dev_lm, st);
                    }
                }
                if (r8_sb) {
                    d_bmax = reinterpret_cast<float*>(r8_sb);
                    d_bidx = reinterpret_cast<int32_t*>(r8_sb + bm32);
                    d_bsum = reinterpret_cast<float*>(r8_sb + bm32 + bi32);
                    imma_u3_g256_dense_r8_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks32, eff_n_out, rows, out_scale);
                    final_blocks = blocks32;
                    launched_r8_fast = true;
                }
            }
            if (!launched_r8_fast && rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_16row_enabled()) {
                const int blocks16 = (eff_n_out + 15) / 16;
                const size_t bm16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(float));
                const size_t bi16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(int32_t));
                const size_t bs16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(float));
                int dev_lm = 0;
                uint8_t* r8_sb = (bm16 + bi16 + bs16 <= kU3R8_16RowScratchBytes &&
                                  cudaGetDevice(&dev_lm) == cudaSuccess)
                    ? imma_u3_r8_16row_scratch(dev_lm, st) : nullptr;
                if (r8_sb) {
                    d_bmax = reinterpret_cast<float*>(r8_sb);
                    d_bidx = reinterpret_cast<int32_t*>(r8_sb + bm16);
                    d_bsum = reinterpret_cast<float*>(r8_sb + bm16 + bi16);
                    imma_u3_g256_dense_r8_16row_argmax_kernel<<<dim3(unsigned(blocks16), 1u), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks16, eff_n_out, rows, out_scale);
                    final_blocks = blocks16;
                    launched_r8_fast = true;
                }
            }
            if (!launched_r8_fast && rows >= 8 && rows <= 16 && (rows & 7) == 0 &&
                imma_musa_u3_lmhead_r8_64col_enabled()) {
                if (imma_musa_u3_lmhead_slc_swizzle_enabled()) {
                    imma_u3_g256_dense_r8_64col_argmax_kernel<true><<<dim3(unsigned(rows / 8), unsigned(blocks)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                } else {
                    imma_u3_g256_dense_r8_64col_argmax_kernel<false><<<dim3(unsigned(blocks), unsigned(rows / 8)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                }
                final_blocks = blocks;
                launched_r8_fast = true;
            }
            if (!launched_r8_fast) {
                if (rows == 3) {
                    imma_u3_g256_dense_rN_argmax_kernel<3><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
                        w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                } else if (rows <= 4 || (rows <= 8 && imma_musa_u3_lmhead_r8_split4_enabled())) {
                    if (rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()) {
                        imma_u3_g256_dense_rN_argmax_kernel<4, false, true><<<dim3(unsigned((rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(
                            w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                            d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                    } else {
                        imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                            w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                            d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                    }
                } else {
                    imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                }
            }
        }
        imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, final_blocks, eff_n_out, lm_out, draft_vocab_remap);
        return true;
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, lm_out, draft_vocab_remap);
    return true;
}

bool imma_u3_lmhead_topk4_diag(const ImmaU4DenseMeta& w, const float* x, int32_t* out_top4_dev,
                               void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                               int logical_n_out_override,
                               const int32_t* draft_vocab_remap) {
    if (!w.base || !w.is_u3 || !x || !out_top4_dev || !scratch || !stream) return false;
    if (w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    if (eff_n_out < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u3_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;
    const int blocks = (eff_n_out + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;
    const size_t b_m = imma_u4_align16(size_t(blocks) * 4u * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(blocks) * 4u * sizeof(int32_t));
    if (b_m + b_i > scratch_bytes) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch);
    auto* d_bmax4 = reinterpret_cast<float*>(base);
    auto* d_bidx4 = reinterpret_cast<int32_t*>(base + b_m);
    imma_u3_g256_dense_r1_inline_f32_topk4_diag_kernel<<<unsigned(blocks), 256, 0, st>>>(
        w_u4, w_meta, x, d_bmax4, d_bidx4, eff_n_out, out_scale);
    imma_u3_topk4_final_diag_kernel<<<1u, 1u, 0, st>>>(
        d_bmax4, d_bidx4, blocks * 4, eff_n_out, out_top4_dev, draft_vocab_remap);
    return true;
}

bool imma_u3_lmhead_argmax_top4(const ImmaU4DenseMeta& w, const float* x,
                                void* out_likeliest, int32_t* out_top4_dev,
                                void* scratch, size_t scratch_bytes, void* stream,
                                float out_scale, int logical_n_out_override,
                                const int32_t* draft_vocab_remap) {
    if (!w.base || !w.is_u3 || !x || (!out_likeliest && !out_top4_dev) || !scratch || !stream) return false;
    if (w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    if (eff_n_out < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u3_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;
    const int blocks = (eff_n_out + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;

    const int final_blocks = (blocks < 128) ? blocks : 128;
    const size_t x_need = imma_compact_x_bytes(w.n_in, 1);
    const size_t b_m4 = imma_u4_align16(size_t(final_blocks) * 4u * sizeof(float));
    const size_t b_i4 = imma_u4_align16(size_t(final_blocks) * 4u * sizeof(int32_t));
    const size_t b_s  = imma_u4_align16(size_t(final_blocks) * sizeof(float));
    if (x_need == 0 || x_need + b_m4 + b_i4 + b_s > scratch_bytes) return false;

    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, nullptr, w.n_in, 1, scratch, x_need, stream, &cx)) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    auto* base = static_cast<uint8_t*>(scratch) + x_need;
    auto* d_bmax4 = reinterpret_cast<float*>(base);
    auto* d_bidx4 = reinterpret_cast<int32_t*>(base + b_m4);
    auto* d_bsum  = reinterpret_cast<float*>(base + b_m4 + b_i4);
    auto* lm_out = static_cast<U3LikeliestOut*>(out_likeliest);

    imma_u3_g256_dense_r1_persist128_top4_kernel<<<unsigned(final_blocks), 256, 0, st>>>(
        w_u4, w_meta, cx.x_u32, cx.x_scales,
        d_bmax4, d_bidx4, d_bsum, blocks, eff_n_out, out_scale);
    imma_u3_argmax_top4_final_kernel<<<1u, 64u, 0, st>>>(
        d_bmax4, d_bidx4, d_bsum, final_blocks, eff_n_out, lm_out, out_top4_dev, draft_vocab_remap);
    return true;
}

bool imma_u3_lmhead_argmax_half_prequant(const ImmaU4DenseMeta& w_half, const ImmaCompactX& cx, int rows,
                                         int block_start, int num_blocks, int logical_n_out,
                                         U3SplitPartial* out_partial, void* scratch, size_t scratch_bytes,
                                         void* stream, float out_scale,
                                         U3SplitPartial* peer_partial,
                                         uint32_t* local_seq_tx,
                                         volatile uint32_t* peer_flag) {
    if (!w_half.base || !w_half.is_u3 || !cx.x_u32 || !cx.x_scales || !out_partial || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w_half.n_in != 2048 || block_start < 0 || num_blocks < 1 || logical_n_out < 1) return false;
    const int n_pad = (w_half.n_out_padded > 0) ? w_half.n_out_padded : w_half.n_out;
    if (num_blocks * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    if (b_m + b_i + b_s > scratch_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch);
    float* d_bmax = reinterpret_cast<float*>(base);
    int32_t* d_bidx = reinterpret_cast<int32_t*>(base + b_m);
    float* d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

    const auto* wb = static_cast<const uint8_t*>(w_half.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_half.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_range_kernel<<<unsigned(num_blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, logical_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_argmax_range_kernel<2><<<dim3(unsigned(num_blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else if (rows == 3) {
        imma_u3_g256_dense_rN_argmax_range_kernel<3><<<dim3(unsigned(num_blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_range_kernel<4><<<dim3(unsigned(num_blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    }
    if (peer_partial && local_seq_tx && peer_flag) {
        imma_u3_argmax_partial_and_bar2_push_kernel<<<1u, 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, rows,
            out_partial, peer_partial, local_seq_tx, peer_flag);
    } else {
        imma_u3_argmax_partial_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, out_partial);
    }
    return true;
}

bool imma_u3_lmhead_argmax_half_merge_peer(const ImmaU4DenseMeta& w_full, const ImmaCompactX& cx, int rows,
                                           int block_start, int num_blocks, int logical_n_out,
                                           volatile uint32_t* my_flag, uint32_t* local_seq_rx,
                                           const U3SplitPartial* peer_partial, void* out_likeliest,
                                           void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    if (!w_full.base || !w_full.is_u3 || !cx.x_u32 || !cx.x_scales ||
        !my_flag || !local_seq_rx || !peer_partial || !out_likeliest || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w_full.n_in != 2048 || block_start < 0 || num_blocks < 1 || logical_n_out < 1) return false;
    const int n_pad = (w_full.n_out_padded > 0) ? w_full.n_out_padded : w_full.n_out;
    if ((block_start + num_blocks) * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    if (b_m + b_i + b_s > scratch_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch);
    float* d_bmax = reinterpret_cast<float*>(base);
    int32_t* d_bidx = reinterpret_cast<int32_t*>(base + b_m);
    float* d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

    const auto* wb = static_cast<const uint8_t*>(w_full.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb) + size_t(block_start) * 12u * 256u;
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_full.scales_off) + size_t(block_start) * 256u;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_range_kernel<<<unsigned(num_blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, logical_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_argmax_range_kernel<2><<<dim3(unsigned(num_blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else if (rows == 3) {
        imma_u3_g256_dense_rN_argmax_range_kernel<3><<<dim3(unsigned(num_blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_range_kernel<4><<<dim3(unsigned(num_blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    }
    imma_u3_argmax_final_merge_peer_kernel<<<1u, 512u, 0, st>>>(
        d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, rows,
        my_flag, local_seq_rx, peer_partial, static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}

bool imma_u3_lmhead_block_reduce_launch(const ImmaU4DenseMeta& w_local, const float* x_local,
                                        int rows, int local_eff, float out_scale,
                                        void* scratch, size_t scratch_bytes, void* stream,
                                        float** out_bmax, int32_t** out_bidx, float** out_bsum,
                                        int* out_blocks) noexcept {
    if (!w_local.base || !w_local.is_u3 || !x_local || !scratch || !stream ||
        !out_bmax || !out_bidx || !out_bsum || !out_blocks) {
        return false;
    }
    // Wave R5-B: support rows in [1..16] (Sym-TP2 B=8 --batch-mtp 16-row verify);
    // rows in [9..16] use 2-pass imma_u3_g256_dense_r8_argmax_kernel (grid.y=(rows+7)/8).
    if (rows < 1 || rows > 16 || w_local.n_in != 2048) return false;
    if (local_eff < 1 || local_eff > w_local.n_out) return false;
    const int n_pad = (w_local.n_out_padded > 0) ? w_local.n_out_padded : w_local.n_out;
    const int blocks = (local_eff + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const auto* wb = static_cast<const uint8_t*>(w_local.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_local.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const bool use_inline_quant =
        imma_musa_u3_lmhead_inline_quant_enabled() && (w_local.n_in <= 4096) && (rows <= 4);

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;
    int out_blk = blocks;

    if (use_inline_quant) {
        if (b_m + b_i + b_s > scratch_bytes) return false;
        auto* base = static_cast<uint8_t*>(scratch);
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256u, 0, st>>>(
                w_u4, w_meta, x_local, d_bmax, d_bidx, d_bsum, local_eff, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        } else if (rows == 3) {
            imma_u3_g256_dense_rN_argmax_kernel<3, true><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        }
    } else {
        const size_t x_need = imma_compact_x_bytes(w_local.n_in, rows);
        if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x_local, nullptr, w_local.n_in, rows, scratch, x_need, stream, &cx)) return false;
        auto* base = static_cast<uint8_t*>(scratch) + x_need;
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        bool launched_32row = false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows >= 5 && rows <= 16) {
            const int blocks32 = (local_eff + 31) / 32;
            const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
            const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
            const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
            if (rows <= 8) {
                if (blocks32 >= 1 && blocks32 * 32 <= n_pad &&
                    x_need + bm32 + bi32 + bs32 <= scratch_bytes) {
                    d_bmax = reinterpret_cast<float*>(base);
                    d_bidx = reinterpret_cast<int32_t*>(base + bm32);
                    d_bsum = reinterpret_cast<float*>(base + bm32 + bi32);
                    imma_u3_g256_dense_r8_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
                    out_blk = blocks32;
                    launched_32row = true;
                }
            } else {
                const size_t gsums_b = imma_u4_align16(size_t(rows) * 8u * sizeof(uint32_t));
                if (blocks32 >= 1 && blocks32 * 32 <= n_pad &&
                    x_need + gsums_b + bm32 + bi32 + bs32 <= scratch_bytes &&
                    ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
                    auto* d_xgsums = reinterpret_cast<uint32_t*>(base);
                    auto* b32_base = base + gsums_b;
                    d_bmax = reinterpret_cast<float*>(b32_base);
                    d_bidx = reinterpret_cast<int32_t*>(b32_base + bm32);
                    d_bsum = reinterpret_cast<float*>(b32_base + bm32 + bi32);
                    imma_u3_precompute_x_gsums_kernel<<<unsigned(rows), 256u, 0, st>>>(
                        cx.x_u32, d_xgsums, rows);
                    imma_u3_g256_dense_r16_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales, d_xgsums,
                        d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
                    out_blk = blocks32;
                    launched_32row = true;
                }
            }
        } else if (rows >= 2 && rows <= 4 && w_local.n_in == 2048) {
            launched_32row = imma_u3_try_launch_r4_32row_argmax(
                w_u4, w_meta, cx, base, x_need, scratch_bytes,
                local_eff, n_pad, rows, out_scale, st,
                d_bmax, d_bidx, d_bsum, out_blk);
        }
#endif
        if (!launched_32row) {
            if (rows == 1) {
                imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256u, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, local_eff, out_scale);
            } else if (rows == 2) {
                imma_u3_g256_dense_rN_argmax_kernel<2, false><<<dim3(unsigned(blocks), 1u), 256u, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            } else if (rows == 3) {
                imma_u3_g256_dense_rN_argmax_kernel<3, false><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256u, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            } else if (rows <= 8) {
                imma_u3_g256_dense_rN_argmax_kernel<4, false><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256u, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            } else {
                imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256u, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            }
        }
    }

    *out_bmax = d_bmax;
    *out_bidx = d_bidx;
    *out_bsum = d_bsum;
    *out_blocks = out_blk;
    return true;
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq, float out_scale) {
    if (!w.base || (!x && !xq) || !y || !stream || !x_scratch || rows < 1 || rows > 32) return false;
    if (w.asym_group != 0) {
        if (!x) return false;
        const ImmaGrAsymLayout lay = imma_gr_asym_layout(w.n_in, w.n_out, w.asym_group);
        const ImmaGrAsymDesc ad = imma_gr_asym_make_desc(w.base, lay, 1.0f);
        return imma_u4_asym_dense_decode(ad, x, y, rows, x_scratch, x_scratch_bytes, stream, out_scale);
    }
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad)) return false;

    const uint16_t* w_smooth =
        (w.smooth_off != 0u) ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w.base) + w.smooth_off)
                             : nullptr;

    if (w.is_u3) {
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx, w_smooth)) return false;
        return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
    }

    // Wave F2: Inline 2 KiB K=512 FP32 quant for rows==1 (sh_down 512->2048 -> 1 launch instead of 2!).
    if (rows == 1 && !xq && x && w.smooth_off == 0u && w.n_in == 512 && n_pad >= 2048 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_fw256_inline_q512_r1_kernel<<<n_pad / 64, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            x, y, w.n_out, out_scale);
        return true;
    }

    // Wave CDM-10B: 1-Launch 64-CTA x 128T Inline-Quant K=256 U4 Decode for half-width sh_down (rows in 1..4).
    if (rows >= 1 && rows <= 4 && !xq && x && w.smooth_off == 0u && w.n_in == 256 &&
        n_pad >= 1024 && (n_pad & 31) == 0 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        auto st = static_cast<cudaStream_t>(stream);
        const unsigned blocks32 = unsigned(n_pad >> 5);
        if (rows == 1) {
            imma_u4_c64_fw128_inline_q256_rN_kernel<1><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw128_inline_q256_rN_kernel<2><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw128_inline_q256_rN_kernel<4><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        }
        return true;
    }

    // Wave CDM-10A-1: 256-CTA 2-pass streaming inline FP32(K=4096) U4 decode for rows==2 (b.wo).
    // Opt-in default-OFF ("0"): S80 A/B showed 256x redundant quant broadcast (-4.91% b2_288 / -4.95% b2_1280 vs 2-CTA prequant).
    // Strictly fail-closed on invalid [collapsed-switch] values (only unset, "0", or "1" allowed).
    constexpr bool wo_256cta_inline = false;
    if (wo_256cta_inline && rows == 2 && !xq && x && w.smooth_off == 0u && w.n_in == 4096 &&
        n_pad >= 1024 && n_pad <= 4096 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_inline_quant_256cta_r2_kernel<false><<<unsigned(n_pad >> 3), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            x, nullptr, y, w.n_out, out_scale);
        return true;
    }

    static const int wo_preq_min_rows = herd::env_int("HERD_MUSA_WO_PREQ_MIN_ROWS", 2, 1, 5);
    // Wave H5/J1b: Inline FP32 (K=4096) 32x512T Split-K=2 U4 Decode for GDN ssm_out (rows in 1..4, 0 LMEM!).
    if (rows >= 1 && rows < wo_preq_min_rows && !xq && x && w.smooth_off == 0u && w.n_in == 4096 && n_pad >= 1024 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        auto st = static_cast<cudaStream_t>(stream);
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            if (!imma_launch_u4_f32_4096_r4_sk4(w_u4, w_sc, w_su, x, y, n_pad, w.n_out, rows, out_scale, st)) {
                imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
            }
        }
        return true;
    }

    // Wave X63 D2-3: Fail-closed opt-in toggle extending inline K=4096 Q8_1 -> SMEM sx[4*1024]
    // (imma_u4_c64_fw256_inline_q81_4096_rN_kernel<4>, 18,432 B SMEM, 0-shfl, 0-atomic, 64 CTA @ n_pad=4096)
    // to rows in {3, 4} for S80 A/B without touching the falsified r8_souter mode=2 path (X40-2c).
    constexpr bool wo4096_r34_fast = false;
    // Wave F3/F5.1/G3: Inline 4.5 KiB/row K=4096 Q8_1 -> SMEM sx[R*1024] for rows in {1, 2}
    // Wave G3 upgrades n_pad >= 1024 to 32x512T Split-K=2 (16,384 threads: 48.70 -> 36.98 us!).
    // (rows >= 3 uses 1x fast_quant + Native IMMA Tensor Core by default; opt-in [collapsed-switch]=1 uses R=4 inline Q8_1.)
    if (rows >= 1 && rows <= (wo4096_r34_fast ? 4 : 2) && xq && w.smooth_off == 0u && w.n_in == 4096 && n_pad >= 64 &&
        ((reinterpret_cast<uintptr_t>(xq) & 3u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        const auto* xb = static_cast<const block_q8_1*>(xq);
        auto st = static_cast<cudaStream_t>(stream);
        if (rows >= 3) {
            imma_u4_c64_fw256_inline_q81_4096_rN_kernel<4><<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
        } else if (n_pad >= 1024) {
            if (rows == 1) {
                imma_u4_c64_fw512_sk2_inline_q81_4096_r1_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, xb, y, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
            }
        } else if (rows == 1) {
            imma_u4_c64_fw256_inline_q81_4096_r1_kernel<<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, out_scale);
        } else {
            imma_u4_c64_fw256_inline_q81_4096_rN_kernel<2><<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
        }
        return true;
    }

#if defined(__MUSA_BUILD__)
    // Wave X99 (O-24): opt-in GDN-wo PerHead128 exact-R2 chain ([collapsed-switch]=1)
    // at this 4096 prequant site.
    // The is_u3/asym/inline branches above have already returned, so only FP32 rows>=preq-min
    // shapes arrive here; on any ineligibility the legacy imma_quant_compact_u8 path runs verbatim.
    if (imma_musa_gdn_wo_ph128_r2_enabled() && !xq && x && x_scratch && w.n_in == 4096 &&
        rows >= 1 && rows <= 2 && rows >= wo_preq_min_rows &&
        x_scratch_bytes >= size_t(rows) * imma_ph128_row_bytes(4096)) {
        if (imma_u4_dense_decode_from_ph128_r2(w, x, y, rows, stream, x_scratch, x_scratch_bytes, out_scale)) {
            return true;
        }
    }
#endif
#if defined(__MUSA_BUILD__)
    if (imma_musa_gdn_wo_ph128_r3_enabled() && rows == 3 && !xq && x && x_scratch &&
        w.n_in == 4096 && rows >= wo_preq_min_rows && x_scratch_bytes >= 13056u) {
        if (imma_u4_dense_decode_from_ph128_r3(w, x, y, rows, stream, x_scratch, x_scratch_bytes, out_scale)) {
            return true;
        }
    }
#endif
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx, w_smooth)) return false;
    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
}

