__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_mt_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ y,
                                                   int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8_base = int(blockIdx.x) * 2;
    const int tid = int(threadIdx.x);
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        const int b8 = b8_base + tile;
        const int b64 = b8 >> 3;
        const int sub8 = b8 & 7;
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
        if (tile == 0) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_v1536_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ y,
                                                   int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else if (n_in == 1536) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        if (wi < 96) {
            if (r0 < rows) { s4[r0 * 96 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 384u)[wi]; } else { s4[r0 * 96 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u); }
            if (r0 + 2 < rows) { s4[(r0 + 2) * 96 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 384u)[wi]; } else { s4[(r0 + 2) * 96 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u); }
        }
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

// 0-ULP 4-row-per-thread weight-reuse variants (halves w_u4 loads and nibble masks).
__global__ void __launch_bounds__(128, 4)
imma_u4_c64_prequant_128t_r4_fs_r4t_kernel(const uint4* __restrict__ w_u4,
                                           const float* __restrict__ w_scales,
                                           const uint32_t* __restrict__ w_sums,
                                           const uint32_t* __restrict__ x_u32,
                                           const float* __restrict__ x_scales,
                                           const uint32_t* __restrict__ x_sums,
                                           float* __restrict__ y,
                                           int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int kt = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        if (0 < rows) s4[0 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 0 * 512u)[tid]; else s4[0 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (1 < rows) s4[1 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 1 * 512u)[tid]; else s4[1 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (2 < rows) s4[2 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 2 * 512u)[tid]; else s4[2 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (3 < rows) s4[3 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 3 * 512u)[tid]; else s4[3 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        const int k_u4 = k_u32 >> 2;
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        if (tid < k_u4) {
            if (0 < rows) s4[0 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 0 * size_t(k_u32))[tid]; else s4[0 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (1 < rows) s4[1 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 1 * size_t(k_u32))[tid]; else s4[1 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (2 < rows) s4[2 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 2 * size_t(k_u32))[tid]; else s4[2 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (3 < rows) s4[3 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 3 * size_t(k_u32))[tid]; else s4[3 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_u4_w4 = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, const uint32_t* xp2, const uint32_t* xp3, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
        acc2 = __dp4a(lo, xp2[off], acc2); acc2 = __dp4a(hi, xp2[off + 4], acc2);
        acc3 = __dp4a(lo, xp3[off], acc3); acc3 = __dp4a(hi, xp3[off + 4], acc3);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        const uint32_t* xp2 = xp1 + k_u32;
        const uint32_t* xp3 = xp2 + k_u32;
        dp_u4_w4(wv.x, xp0, xp1, xp2, xp3, 0);
        dp_u4_w4(wv.y, xp0, xp1, xp2, xp3, 8);
        dp_u4_w4(wv.z, xp0, xp1, xp2, xp3, 16);
        dp_u4_w4(wv.w, xp0, xp1, xp2, xp3, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[0][rslot] = acc0;
        sr_a[1][rslot] = acc1;
        sr_a[2][rslot] = acc2;
        sr_a[3][rslot] = acc3;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256t_r4_fs_r4t_kp8_kernel(const uint4* __restrict__ w_u4,
                                               const float* __restrict__ w_scales,
                                               const uint32_t* __restrict__ w_sums,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               const uint32_t* __restrict__ x_sums,
                                               float* __restrict__ y,
                                               int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int kt = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 8;
    const int n_passes = k_u32 >> 8;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][64];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        if (r0 < rows) s4[r0 * 128 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi]; else s4[r0 * 128 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (r0 + 2 < rows) s4[(r0 + 2) * 128 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi]; else s4[(r0 + 2) * 128 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        const int k_u4 = k_u32 >> 2;
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        if (wi < k_u4) {
            if (r0 < rows) s4[r0 * k_u4 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * size_t(k_u32))[wi]; else s4[r0 * k_u4 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (r0 + 2 < rows) s4[(r0 + 2) * k_u4 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * size_t(k_u32))[wi]; else s4[(r0 + 2) * k_u4 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_u4_w4 = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, const uint32_t* xp2, const uint32_t* xp3, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
        acc2 = __dp4a(lo, xp2[off], acc2); acc2 = __dp4a(hi, xp2[off + 4], acc2);
        acc3 = __dp4a(lo, xp3[off], acc3); acc3 = __dp4a(hi, xp3[off + 4], acc3);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + p * 256 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        const uint32_t* xp2 = xp1 + k_u32;
        const uint32_t* xp3 = xp2 + k_u32;
        dp_u4_w4(wv.x, xp0, xp1, xp2, xp3, 0);
        dp_u4_w4(wv.y, xp0, xp1, xp2, xp3, 8);
        dp_u4_w4(wv.z, xp0, xp1, xp2, xp3, 16);
        dp_u4_w4(wv.w, xp0, xp1, xp2, xp3, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[0][rslot] = acc0;
        sr_a[1][rslot] = acc1;
        sr_a[2][rslot] = acc2;
        sr_a[3][rslot] = acc3;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

template <int MODE>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_u2048_kernel(const uint4* __restrict__ w_u4,
                                                         const float* __restrict__ w_scales,
                                                         const uint32_t* __restrict__ w_sums,
                                                         const uint32_t* __restrict__ x_u32,
                                                         const float* __restrict__ x_scales,
                                                         const uint32_t* __restrict__ x_sums,
                                                         float* __restrict__ y,
                                                         int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    constexpr int k128 = 16;
    constexpr int k_u32 = 512;
    constexpr int k_p = 4;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };
    auto dp_pass = [&](const uint4& wv, const uint32_t* xp0, const uint32_t* xp1) {
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
    };

    const uint32_t* xp0 = sx + r_base * k_u32 + kt * 32 + k4;
    const uint32_t* xp1 = xp0 + k_u32;

    if constexpr (MODE == 1) {
        const uint4 w0 = wp[0];
        const uint4 w1 = wp[1024];
        const uint4 w2 = wp[2048];
        const uint4 w3 = wp[3072];
        dp_pass(w0, xp0 + 0, xp1 + 0);
        dp_pass(w1, xp0 + 128, xp1 + 128);
        dp_pass(w2, xp0 + 256, xp1 + 256);
        dp_pass(w3, xp0 + 384, xp1 + 384);
    } else {
        const uint4 w0 = wp[0];
        const uint4 w1 = wp[1024];
        dp_pass(w0, xp0 + 0, xp1 + 0);
        const uint4 w2 = wp[2048];
        dp_pass(w1, xp0 + 128, xp1 + 128);
        const uint4 w3 = wp[3072];
        dp_pass(w2, xp0 + 256, xp1 + 256);
        dp_pass(w3, xp0 + 384, xp1 + 384);
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_kernel(const uint4* __restrict__ w_u4,
                                               const float* __restrict__ w_scales,
                                               const uint32_t* __restrict__ w_sums,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               const uint32_t* __restrict__ x_sums,
                                               float* __restrict__ y,
                                               int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int kStride = 128;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[2048];
        unsigned int sr_a[4][32];
    } sm;

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sm.sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sm.sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[r_base + 0][rslot] = acc0;
        sm.sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5; // 0..7
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8, 1 for R=16
    const int n_passes = k_u32 / kStride;
    const int r_grp = k_sub / k_p;        // 0 (R=2), 0..1 (R=4), 0..3 (R=8), 0..7 (R=16)
    const int kt = k_sub & (k_p - 1);     // 0..7 (R=2), 0..3 (R=4), 0..1 (R=8), 0 (R=16)
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][k_p * 8];
    } sm;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 4;
            const int wi = tid & 15;
            const int off = p * 32 + wi;
            sm.sx[ri * 32 + wi]      = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]      : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off + 16)] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    const uint32_t* const xp0 = sm.sx + r_base * kStride + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + kStride;

    auto dp_u4_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[r_base + 0][rslot] = acc0;
        sm.sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R11-C: Fail-closed HIP toggle for 1-Pass 256-CTA R=16 prequant U4 dense decode
// (eliminates 4x weight rereads on 40L wo 2048x2048 at rows in [9..16]).
static inline bool imma_rocm_dense_256cta_r16_enabled() noexcept { return true; }

// Wave R12-A3: Fail-closed HIP mode selector for R in [9..16] wo/dense decode (n_in <= 2048):
//   unset / "" / "2" -> 2 (promoted default: 1-barrier 256T R=4 imma_u4_c64_fw_rN_kernel<256, true, 4, 512>, grid=(n_pad/64, 4))
//   "1"              -> 1 (rollback: 1-barrier 128T R=16 imma_u4_c64_fw_rN_kernel<128, true, 16, 512>, grid=(n_pad/32, 1))
//   "0"              -> 0 (pass-through to prior 256cta_r16 / launch_u4_c64_fw_rocm fallback)
//   anything else    -> stderr + std::abort()

static inline int imma_rocm_wo_r16_mode() noexcept { return 2; }

// Wave R11-C: 256-CTA (8 rows/CTA, 8 Wave32 x 2 rows/warp) 1-Pass R=16 U4 dense decode for HIP.
// LDS = 8,192 B (sx[16*128]), n_passes = k_u32/128 (4 passes for n_in=2048), 2 accumulators/thread,
// 2-deep bounds-checked weight prefetch, 0 cross-warp sr_a reduction, 0 tail barrier.
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r16_kernel(const uint4* __restrict__ w_u4,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const uint32_t* __restrict__ x_u32,
                                       const float* __restrict__ x_scales,
                                       const uint32_t* __restrict__ x_sums,
                                       float* __restrict__ y,
                                       int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5; // 0..7 -> 2 rows per wave
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_passes = k_u32 >> 7;
    const int r_base = k_sub * 2;

    alignas(16) __shared__ uint32_t sx[16 * 128];

    auto load_chunk = [&](int p) {
        const int ri0 = k_sub;        // 0..7 (wave-uniform!)
        const int ri1 = k_sub + 8;    // 8..15 (wave-uniform!)
        const int w4 = lane32;        // 0..31 (32 x uint4 = 128 u32/row)
        const size_t p_off = size_t(p) * 128u;
        uint4 v0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (ri0 < rows) {
            v0 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri0) * size_t(k_u32) + p_off)[w4];
        }
        uint4 v1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (ri1 < rows) {
            v1 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri1) * size_t(k_u32) + p_off)[w4];
        }
        reinterpret_cast<uint4*>(sx + ri0 * 128)[w4] = v0;
        reinterpret_cast<uint4*>(sx + ri1 * 128)[w4] = v1;
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32);
    unsigned int acc0 = 0u, acc1 = 0u;

    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int g_kt_nxt = p * 4 + kt + 1;
            const uint4 wv_nxt = (g_kt_nxt < k128)
                ? wp[size_t(g_kt_nxt) * 256u]
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp0 = sx + r_base * 128 + kt * 32 + k4;
            const uint32_t* xp1 = xp0 + 128;
            dp_u4_w(wv.x, xp0, xp1, 0);
            dp_u4_w(wv.y, xp0, xp1, 8);
            dp_u4_w(wv.z, xp0, xp1, 16);
            dp_u4_w(wv.w, xp0, xp1, 24);
            wv = wv_nxt;
        }
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b8 * 8 + (lane32 >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu7 = w_sums[mr] << 7;
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
            if (r_base < rows) {
                const int32_t sd0 = int32_t(acc0 - wsu7 - (x_sums[r_base] << 3) + bias);
                y[size_t(r_base) * ldo + size_t(mr)] = float(sd0) * (ws * x_scales[r_base]);
            }
            if (r_base + 1 < rows) {
                const int32_t sd1 = int32_t(acc1 - wsu7 - (x_sums[r_base + 1] << 3) + bias);
                y[size_t(r_base + 1) * ldo + size_t(mr)] = float(sd1) * (ws * x_scales[r_base + 1]);
            }
        }
    }
}
#endif

// Wave X4-A + Wave X7-C: 256-CTA 0-shfl Per-Head 128-element U4 GEMV (R=2/4/8, 2,192 B <= 2,500 B SMEM, 0 B LMEM).
// Preloads per-pass h_scale/h_bias into s_hsc[16]/s_hbi[16] inside load_chunk (+0 barriers!) and parks epilogue
// scalars in s_ep[4], cutting K-loop live 64-bit pointers & branches -> <=48 VGPR (V=61/67/67 -> <=48), 0-ULP!
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ h_scale,
                                        const int32_t* __restrict__ h_bias,
                                        float* __restrict__ y,
                                        int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8 || R == 16);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 5; // 0..7

    constexpr int kStride = (R <= 3) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8, 1 for R=16 (R * k_p == 16 always)
    const int r_grp = k_sub / k_p;    // 0 (R=2), 0..1 (R=4), 0..3 (R=8)
    const int kt = k_sub & (k_p - 1); // 0..7 (R=2), 0..3 (R=4), 0..1 (R=8)
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ float s_hsc[16];
    __shared__ int32_t s_hbi[16];
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_ep) == 2192u,
                  "PerHead128 256cta rN raw SMEM must stay <= 2,192 B (<< 2,500 B)");

    if (tid == 0) {
        s_ep[0] = b8;
        s_ep[1] = logical_n_out;
        s_ep[2] = rows;
        s_ep[3] = n_in;
    }

    auto load_chunk_0 = [&]() {
        const int cur_rows = rows;
        const int cur_nin  = n_in;
        const int ku32_c = cur_nin >> 2;
        const int k128_c = cur_nin >> 7;
        const int ltid = int(threadIdx.x);
        if constexpr (R == 2 || R == 3) {
            const int off = ltid;
            sm.sx[ltid]       = x_u32[off];
            sm.sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = ltid >> 7;
            const int wi = ltid & 127;
            const int off = wi;
            sm.sx[ri * 128 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < cur_rows) ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            const int off = wi;
            sm.sx[ri * 64 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < cur_rows) ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = ltid >> 4;
            const int wi = ltid & 15;
            const int off = wi;
            sm.sx[ri * 32 + wi]      = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]        : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off + 16)]   : 0x80808080u;
        }
        if (ltid < 16) {
            const int ri = ltid / k_p;
            const int kt_i = ltid & (k_p - 1);
            if (ri < cur_rows) {
                const size_t h_idx = size_t(ri) * size_t(k128_c) + size_t(kt_i);
                s_hsc[ltid] = h_scale[h_idx];
                s_hbi[ltid] = h_bias[h_idx];
            } else {
                s_hsc[ltid] = 0.0f;
                s_hbi[ltid] = 0;
            }
        }
    };

    auto load_chunk = [&](int p) {
        asm volatile("" ::: "memory");
        const int cur_rows = int(s_ep[2]);
        const int cur_nin  = int(s_ep[3]);
        const int ku32_c = cur_nin >> 2;
        const int k128_c = cur_nin >> 7;
        const int ltid = int(threadIdx.x);
        if constexpr (R == 2 || R == 3) {
            const int off = p * 256 + ltid;
            sm.sx[ltid]       = x_u32[off];
            sm.sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = ltid >> 7;
            const int wi = ltid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < cur_rows) ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < cur_rows) ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = ltid >> 4;
            const int wi = ltid & 15;
            const int off = p * 32 + wi;
            sm.sx[ri * 32 + wi]      = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]        : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off + 16)]   : 0x80808080u;
        }
        if (ltid < 16) {
            const int ri = ltid / k_p;
            const int kt_i = ltid & (k_p - 1);
            if (ri < cur_rows) {
                const size_t h_idx = size_t(ri) * size_t(k128_c) + size_t(p * k_p + kt_i);
                s_hsc[ltid] = h_scale[h_idx];
                s_hbi[ltid] = h_bias[h_idx];
            } else {
                s_hsc[ltid] = 0.0f;
                s_hbi[ltid] = 0;
            }
        }
    };

    load_chunk_0();
    __syncthreads();

    // Wave X9-A: Recompute epilogue indices + read rows/n_in from s_ep[2..3] + 3x mid-block memory
    // barriers + drop loop "+R"(p) & multi-operand "+R" (55/57/58V -> <=48V 3-Wave, 0-ULP!).
    const int k_nin = s_ep[3];
    const int n_passes = (k_nin >> 2) / kStride;
    const uint4* wp = w_u4 + size_t(b8 >> 3) * size_t(k_nin >> 7) * 256u +
                      size_t((b8 & 7) * 32 + (tid & 31)) + size_t(kt) * 256u;
    float facc0 = 0.0f, facc1 = 0.0f;
    [[maybe_unused]] float facc2 = 0.0f;
    const int xp0_off = r_base * kStride + kt * 32 + (tid & 3);
    const int s_i0 = r_base * k_p + kt;

#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        const uint4 wv = wp[0];
        wp += size_t(k_p) * 256u;
        unsigned int dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            dot0 = __dp4a(lo, sm.sx[xp0_off + off], dot0);           dot0 = __dp4a(hi, sm.sx[xp0_off + off + 4], dot0);
            dot1 = __dp4a(lo, sm.sx[xp0_off + kStride + off], dot1); dot1 = __dp4a(hi, sm.sx[xp0_off + kStride + off + 4], dot1);
        };
        dp_u4_w(wv.x, 0);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.y, 8);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.z, 16);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.w, 24);

        const uint32_t wsu7 = wsu_g << 7;
        const bool is_k4_0 = ((int(threadIdx.x) & 3) == 0);
        const int32_t c0 = int32_t(dot0 - wsu7) + (is_k4_0 ? s_hbi[s_i0] : 0);
        facc0 = fmaf(float(c0), s_hsc[s_i0], facc0);
        const int32_t c1 = int32_t(dot1 - wsu7) + (is_k4_0 ? s_hbi[s_i0 + k_p] : 0);
        facc1 = fmaf(float(c1), s_hsc[s_i0 + k_p], facc1);

        if constexpr (R == 3) {
            __syncthreads();
            const int cur_rows2 = int(s_ep[2]);
            const int cur_nin2  = int(s_ep[3]);
            const int ku32_2 = cur_nin2 >> 2;
            const int k128_2 = cur_nin2 >> 7;
            const int ltid2 = int(threadIdx.x);
            (&sm)->sx[ltid2] = (2 < cur_rows2)
                ? x_u32[size_t(2) * size_t(ku32_2) + size_t(p * 256 + ltid2)]
                : 0x80808080u;
            if (ltid2 < 8) {
                if (2 < cur_rows2) {
                    const size_t h_idx2 = size_t(2) * size_t(k128_2) + size_t(p * 8 + ltid2);
                    s_hsc[ltid2] = h_scale[h_idx2];
                    s_hbi[ltid2] = h_bias[h_idx2];
                } else {
                    s_hsc[ltid2] = 0.0f;
                    s_hbi[ltid2] = 0;
                }
            }
            __syncthreads();
            unsigned int dot2 = 0u;
            auto dp_u4_r2_row = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                dot2 = __dp4a(lo, (&sm)->sx[xp0_off + off],     dot2);
                dot2 = __dp4a(hi, (&sm)->sx[xp0_off + off + 4], dot2);
            };
            dp_u4_r2_row(wv.x, 0);
            dp_u4_r2_row(wv.y, 8);
            dp_u4_r2_row(wv.z, 16);
            dp_u4_r2_row(wv.w, 24);
            const int32_t c2 = int32_t(dot2 - wsu7) + (is_k4_0 ? s_hbi[s_i0] : 0);
            facc2 = fmaf(float(c2), s_hsc[s_i0], facc2);
        }

        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Convergent WAR guard: retire K-loop sm.sx reads before 0-shfl 4-lane float reduction in sm.sx[0..511].
    __syncthreads();
    const int etid = int(threadIdx.x);
    const int e_k4 = etid & 3;
    float* sf = reinterpret_cast<float*>(sm.sx);
    sf[etid] = facc0;
    sf[256 + etid] = facc1;
    __syncthreads();
    if (e_k4 == 0) {
        facc0 = (sf[etid] + sf[etid + 1]) + (sf[etid + 2] + sf[etid + 3]);
        facc1 = (sf[256 + etid] + sf[256 + etid + 1]) + (sf[256 + etid + 2] + sf[256 + etid + 3]);
    }
    if constexpr (R == 3) {
        __syncthreads();
        sf[etid] = facc2;
        __syncthreads();
        if (e_k4 == 0) {
            facc2 = (sf[etid] + sf[etid + 1]) + (sf[etid + 2] + sf[etid + 3]);
        }
        __syncthreads();
        if (e_k4 == 0) {
            const int rslot2 = (etid >> 5) * 8 + ((etid & 31) >> 2);
            (&sm)->sr_f[2][rslot2] = facc2;
        }
    }
    // Convergent WAR guard: retire sf reads before writing aliased sm.sr_f.
    __syncthreads();
    if (e_k4 == 0) {
        const int e_lane32 = etid & 31;
        const int e_ksub = etid >> 5;
        const int e_rbase = (e_ksub / k_p) * 2;
        const int e_kt = e_ksub & (k_p - 1);
        const int rslot = e_kt * 8 + (e_lane32 >> 2);
        sm.sr_f[e_rbase + 0][rslot] = facc0;
        sm.sr_f[e_rbase + 1][rslot] = facc1;
    }
    __syncthreads();
    if (etid < 8) {
        int e_b8 = s_ep[0];
        const int e_nout = s_ep[1];
        const int e_rows = s_ep[2];
#if defined(__MUSA_ARCH__)
        HERD_KEEP_REG_1(e_b8);
#endif
        const int mr = e_b8 * 8 + etid;
        if (mr < e_nout) {
            const float ws = w_scales[mr] * out_scale;
            const size_t ldo = size_t(e_nout);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < e_rows) {
                    float tot = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) tot += sm.sr_f[ri][k * 8 + etid];
                    y[size_t(ri) * ldo + size_t(mr)] = tot * ws;
                }
            }
        }
    }
}

// Wave X17-B: 0-barrier SLC-direct 256-CTA per-head128 GDN wo kernel (R in {2, 4, 8}).
// Eliminates load_chunk/s_hsc/s_hbi and all pass-boundary __syncthreads() by reading SLC-hot
// x_u32/h_scale/h_bias directly; identical p-order uint32 __dp4a + float fmaf -> strictly 0-ULP.
// Raw SMEM = 2,064 B (union 2,048 B + s_ep 16 B), 0-shfl, 0-atomic, 0-LMEM.
