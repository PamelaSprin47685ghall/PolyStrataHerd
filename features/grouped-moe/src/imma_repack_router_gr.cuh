// ============================================================================
// 2e. Wave F2: 1-Launch Fused U8 Router (ffn_gate_inp) + BF16/F32 Shared Gate (sh_gate_inp, n_out=1)
//     Grid = (n_expert/32 + 1, rows), Block = 128. Eliminates 40x slow upstream gemv_kernel<bf16>!
// ============================================================================
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(128, 4)
imma_u8_router_shgate_kernel(const uint4* __restrict__ w64,
                             const float* __restrict__ w_scales,
                             const uint32_t* __restrict__ w_sums,
                             const uint32_t* __restrict__ x_u32,
                             const float* __restrict__ x_scales,
                             const uint32_t* __restrict__ x_sums,
                             const void* __restrict__ w_shgate,
                             const float* __restrict__ xn_f32,
                             float* __restrict__ rl_out,
                             float* __restrict__ sg_out,
                             float router_scale,
                             int n_expert, int k) {
    const int b32 = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int n_b32 = n_expert >> 5;

    if (b32 == n_b32) {
        // Dedicated 128-thread zero-shfl vectorized dot product for 1-row sh_gate_inp!
        const float* xr = xn_f32 + size_t(row) * size_t(k);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_shgate);
            const int n8 = k >> 3;
            for (int idx = tid; idx < n8; idx += 128) {
                const uint4 p = wr4[idx];
                const int i = idx << 3;
                const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
                const float4 x1 = *reinterpret_cast<const float4*>(xr + i + 4);
                acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), x0.x, acc);
                acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     x0.y, acc);
                acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), x0.z, acc);
                acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     x0.w, acc);
                acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), x1.x, acc);
                acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     x1.y, acc);
                acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), x1.z, acc);
                acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     x1.w, acc);
            }
        } else {
            const float4* wr4 = reinterpret_cast<const float4*>(w_shgate);
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            const int n4 = k >> 2;
            for (int idx = tid; idx < n4; idx += 128) {
                const float4 wv = wr4[idx];
                const float4 xv = xr4[idx];
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        }
        __shared__ float sf[128];
        sf[tid] = acc;
        __syncthreads();
        if (tid < 8) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s += sf[tid * 16 + i];
            sf[tid] = s;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) tot += sf[i];
            sg_out[row] = tot;
        }
        return;
    }

    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int k4 = tid & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);
    const uint32_t* x_row = x_u32 + size_t(row) * size_t(k_u32);

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = x_row + size_t(kt) * 16u + size_t(k4);
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
        w_cur = w_nxt;
    }

    __shared__ unsigned int sred[128];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 32) {
        const int mr = b32 * 32 + tid;
        if (mr < n_expert) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sums[row]) << 7) + bias_c);
            rl_out[size_t(row) * size_t(n_expert) + size_t(mr)] = float(d) * (w_scales[mr] * router_scale * x_scales[row]);
        }
    }
}

// ============================================================================
// 2f. Wave F2: 2-Launch Fused Hyper-Connection GR (U8 or U4)
//     (1) gr_down_k4_partial_kernel<IS_U4>: 80 CTAs (20x4), 256T, 0 atomic -> 13-22 us!
//     (2) gr_down_k4_finish_silu_quant_kernel<IS_U4>: 1 CTA/row -> 4-way reduce + (dot/hc)*sigmoid(dot/hc)
//         + split inject + inline SMEM CompactX(gr_lo_) -> ~4 us!
//     (3) gr_up_gate_mean_kernel<IS_U4>: 64 CTAs/row, 128T -> Contig64 hc_up + sigmoid(gate)*gr_xn + mean
//         -> ~14-20 us (eliminates slow 1-CTA __shfl q4_gr_gate_mean_kernel AND gr_gate_ global traffic)!
// ============================================================================
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_k4_partial_kernel(const uint4* __restrict__ w,
                               const uint32_t* __restrict__ x_u32,
                               uint32_t* __restrict__ partials,
                               int n_in, int n_out_padded) {
    // Grid: (n_out_padded / 16, 4, rows), Block: 256 (64 lanes x 4 K-strided workers)
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row = int(blockIdx.z);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int tid = int(threadIdx.x);
    const int lane64 = tid & 63; // (r16 << 2) | k4
    const int k_sub = tid >> 6;  // 0..3
    const int k4 = tid & 3;
    const int k_u32 = n_in >> 2;
    const uint32_t* x_row = x_u32 + size_t(row) * size_t(k_u32);

    unsigned int acc = 0u;
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int kt_beg = ks * (k128 >> 2);
        const int kt_end = kt_beg + (k128 >> 2);
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = kt_beg + k_sub; kt < kt_end; kt += 4) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const uint32_t* xp = x_row + size_t(kt) * 32u + size_t(k4);
            acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
            acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
            acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
            acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        }
    } else {
        const int k64 = n_in >> 6;
        const int kt_beg = ks * (k64 >> 2);
        const int kt_end = kt_beg + (k64 >> 2);
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = kt_beg + k_sub; kt < kt_end; kt += 4) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const uint32_t* xp = x_row + size_t(kt) * 16u + size_t(k4);
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
        }
    }

    __shared__ unsigned int sr[256];
    sr[tid] = acc;
    __syncthreads();
    if (tid < 16) {
        unsigned int s = 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int ks2 = j >> 2;
            const int kk = j & 3;
            s += sr[ks2 * 64 + tid * 4 + kk];
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] = s;
    }
}

static inline bool imma_rocm_gr_pf_skip_dead_gr_lo_enabled() noexcept {
    return false;
}

template <bool IS_U4, bool SK_MAJOR = false, int SK = 4>
__global__ void __launch_bounds__(256)
imma_gr_down_k4_finish_silu_quant_kernel(const uint32_t* __restrict__ partials,
                                         const float* __restrict__ w_scales,
                                         const uint32_t* __restrict__ w_sums,
                                         const float* __restrict__ x_scales,
                                         const uint32_t* __restrict__ x_sums,
                                         float* __restrict__ gr_lo,
                                         float* __restrict__ out_inj,
                                         uint32_t* __restrict__ lo_u32,
                                         float* __restrict__ lo_scales,
                                         uint32_t* __restrict__ lo_sums,
                                         float out_scale, int n_in, int n_out_padded,
                                         int hc_lr, int hc, bool fused_inj, int rows = 1) {
    // Grid: (rows), Block: 256 (requires hc_lr <= 256, hc_lr % 16 == 0)
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t sk_stride = SK_MAJOR ? (size_t(rows) * size_t(n_out_padded)) : size_t(n_out_padded);
    const uint32_t* pbase = SK_MAJOR
        ? (partials + size_t(row) * size_t(n_out_padded))
        : (partials + size_t(row) * 4u * size_t(n_out_padded));
    const float xs = x_scales[row] * out_scale;
    const uint32_t xsu = x_sums[row];
    const float inv_hc = 1.0f / float(hc);

    auto finish_dot = [&](int mr) -> float {
        uint32_t dot_u = pbase[0 * sk_stride + size_t(mr)];
        if constexpr (SK >= 2) dot_u += pbase[1 * sk_stride + size_t(mr)];
        if constexpr (SK >= 4) {
            dot_u += pbase[2 * sk_stride + size_t(mr)];
            dot_u += pbase[3 * sk_stride + size_t(mr)];
        }
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (w_sums[mr] << 7) - (xsu << 3) + (uint32_t(n_in) << 10));
        } else {
            sd = int32_t(dot_u - ((w_sums[mr] + xsu) << 7) + uint32_t(n_in) * 16384u);
        }
        return float(sd) * (w_scales[mr] * xs);
    };

    if (fused_inj && out_inj && tid < hc) {
        out_inj[size_t(row) * size_t(hc) + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float yv = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * inv_hc;
        yv = v * (1.0f / (1.0f + expf(-v)));
        if (gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = yv;
    }

    __shared__ float s_max[8];
    __shared__ uint32_t s_sum[8];
    const float row_amax = imma_block_max_256_shfl(fabsf(yv), s_max);

    const float lo_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t u = 0u;
    if (tid < hc_lr) {
        if (row_amax > 0.0f) {
            int q = __float2int_rn(yv * lo_inv);
            q = max(-127, min(127, q));
            u = uint32_t(q + 128);
        } else {
            u = 128u;
        }
    }
    // hc_lr is a multiple of 16. Inactive lanes still participate with zero.
    const uint32_t pair = u | (__shfl_xor_sync(0xffffffffu, u, 1) << 8);
    const uint32_t word = pair | (__shfl_xor_sync(0xffffffffu, pair, 2) << 16);
    if (tid < hc_lr && (tid & 3) == 0) {
        lo_u32[size_t(row) * size_t(hc_lr >> 2) + size_t(tid >> 2)] = word;
    }
    const uint32_t sum = imma_block_sum_u_256_shfl(u, s_sum);
    if (tid == 0) {
        lo_scales[row] = lo_sc;
        lo_sums[row] = sum;
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(128, 8)
imma_gr_up_gate_mean_kernel(const uint4* __restrict__ w_up,
                            const float* __restrict__ w_scales,
                            const uint32_t* __restrict__ w_sums,
                            const uint32_t* __restrict__ lo_u32,
                            const float* __restrict__ lo_scales,
                            const uint32_t* __restrict__ lo_sums,
                            const float* __restrict__ gr_xn,
                            float* __restrict__ out_mixed,
                            float out_scale, int hc_lr, int n_embd, int hc) {
    // Grid: (n_embd / 32, rows), Block: 128 (full-width 128-lane Contig64 reads!)
    const int b32 = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64_off = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;
    const int k_u32 = hc_lr >> 2;
    const int embd_b64 = n_embd >> 6;

    __shared__ uint32_t s_lo[128]; // supports hc_lr <= 512 (Qwen4: 256 -> 64 uint32s)
    const uint32_t* lo_row = lo_u32 + size_t(row) * size_t(k_u32);
    for (int i = tid; i < k_u32; i += 128) s_lo[i] = lo_row[i];
    __syncthreads();

    const float lo_sc = lo_scales[row] * out_scale;
    const uint32_t lo_su = lo_sums[row];
    const int d = b32 * 32 + tid;

    __shared__ unsigned int sred[128];
    float mix_acc = 0.0f;

    for (int c = 0; c < hc; ++c) {
        const int b64 = c * embd_b64 + b64_off;
        unsigned int acc = 0u;
        if constexpr (IS_U4) {
            const int k128 = hc_lr >> 7;
            const uint4* wp = w_up + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 32 + k4;
                acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            }
        } else {
            const int k64 = hc_lr >> 6;
            const uint4* wp = w_up + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc);
                acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc);
                acc = __dp4a(wv.w, xp[12], acc);
            }
        }
        sred[tid] = acc;
        __syncthreads();
        if (tid < 32) {
            const int mr = c * n_embd + d;
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            int32_t sd;
            if constexpr (IS_U4) {
                sd = int32_t(dot_u - (w_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot_u - ((w_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (w_scales[mr] * lo_sc);
            const float xv = gr_xn[(size_t(row) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(d)];
            mix_acc = fmaf(xv, 1.0f / (1.0f + expf(-gate)), mix_acc);
        }
        if (c + 1 < hc) __syncthreads();
    }

    if (tid < 32) {
        out_mixed[size_t(row) * size_t(n_embd) + size_t(d)] = mix_acc * (1.0f / float(hc));
    }
}

// ============================================================================
// 2g. Wave F3: 2-Launch Segmented GR (consumes ImmaSegCompactX directly from
//     q4_gr_norm_compact_musa and inlines k4_finish+SiLU+inject+lo_quant into
//     up_gate_mean -> cuts 5-launch GR down to 3-launch GR, -162 Graph nodes!)
// ============================================================================
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_k4_seg_partial_kernel(const uint4* __restrict__ w,
                                   const uint32_t* __restrict__ seg_u32,
                                   const float* __restrict__ seg_scales,
                                   const uint32_t* __restrict__ seg_sums,
                                   float* __restrict__ partials,
                                   int n_in, int n_out_padded) {
    // Grid: (n_out_padded / 16, 4, rows), Block: 256. Requires n_in == 8192 (seg_k == 2048).
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y); // 0..3 == stream index!
    const int row = int(blockIdx.z);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int tid = int(threadIdx.x);

    const int seg_k = n_in >> 2;         // 2048
    const int seg_u32_len = seg_k >> 2;  // 512
    const int seg_idx = row * 4 + ks;

    __shared__ uint32_t sx[512];
    const uint32_t* x_seg = seg_u32 + size_t(seg_idx) * size_t(seg_u32_len);
    sx[tid] = x_seg[tid];
    sx[256 + tid] = x_seg[256 + tid];
    __syncthreads();

    const int lane64 = tid & 63; // (r16 << 2) | k4
    const int k_sub = tid >> 6;  // 0..3
    const int k4 = tid & 3;

    unsigned int acc = 0u;
    unsigned int wsum = 0u;
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = k_sub; kt < k128_seg; kt += 4) {
            const uint4 wv = wp[size_t(kt_beg + kt) * 256u];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t l0 = wv.x & 0x0F0F0F0Fu, h0 = (wv.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = wv.y & 0x0F0F0F0Fu, h1 = (wv.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = wv.z & 0x0F0F0F0Fu, h2 = (wv.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = wv.w & 0x0F0F0F0Fu, h3 = (wv.w >> 4) & 0x0F0F0F0Fu;
            acc = __dp4a(l0, xp[0],  acc); acc = __dp4a(h0, xp[4],  acc);
            acc = __dp4a(l1, xp[8],  acc); acc = __dp4a(h1, xp[12], acc);
            acc = __dp4a(l2, xp[16], acc); acc = __dp4a(h2, xp[20], acc);
            acc = __dp4a(l3, xp[24], acc); acc = __dp4a(h3, xp[28], acc);
            wsum = __dp4a(l0, 0x01010101u, wsum); wsum = __dp4a(h0, 0x01010101u, wsum);
            wsum = __dp4a(l1, 0x01010101u, wsum); wsum = __dp4a(h1, 0x01010101u, wsum);
            wsum = __dp4a(l2, 0x01010101u, wsum); wsum = __dp4a(h2, 0x01010101u, wsum);
            wsum = __dp4a(l3, 0x01010101u, wsum); wsum = __dp4a(h3, 0x01010101u, wsum);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = k_sub; kt < k64_seg; kt += 4) {
            const uint4 wv = wp[size_t(kt_beg + kt) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
            wsum = __dp4a(wv.x, 0x01010101u, wsum);
            wsum = __dp4a(wv.y, 0x01010101u, wsum);
            wsum = __dp4a(wv.z, 0x01010101u, wsum);
            wsum = __dp4a(wv.w, 0x01010101u, wsum);
        }
    }

    __shared__ unsigned int sr_acc[256];
    __shared__ unsigned int sr_ws[256];
    sr_acc[tid] = acc;
    sr_ws[tid] = wsum;
    __syncthreads();
    if (tid < 16) {
        unsigned int dot_u = 0u, ws_u = 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = (j >> 2) * 64 + tid * 4 + (j & 3);
            dot_u += sr_acc[idx];
            ws_u += sr_ws[idx];
        }
        const uint32_t xsu = seg_sums[seg_idx];
        const float xsc = seg_scales[seg_idx];
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (ws_u << 7) - (xsu << 3) + (uint32_t(seg_k) << 10));
        } else {
            sd = int32_t(dot_u - ((ws_u + xsu) << 7) + uint32_t(seg_k) * 16384u);
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
            float(sd) * xsc;
    }
}

template <bool IS_U4_UP>
__global__ void __launch_bounds__(128, 8)
imma_gr_finish_up_gate_mean_kernel(const float* __restrict__ partials,
                                   const float* __restrict__ wd_scales,
                                   float down_out_scale, int down_n_pad,
                                   float* __restrict__ gr_lo,
                                   float* __restrict__ out_inj,
                                   bool fused_inj,
                                   const uint4* __restrict__ w_up,
                                   const float* __restrict__ wu_scales,
                                   const uint32_t* __restrict__ wu_sums,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ out_mixed,
                                   float up_out_scale, int hc_lr, int n_embd, int hc) {
    // Grid: (n_embd / 32, rows), Block: 128. Requires hc_lr <= 256, hc_lr % 16 == 0.
    const int b32 = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
    const float inv_hc = 1.0f / float(hc);

    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[3 * size_t(down_n_pad) + size_t(mr)];
        return sum4 * (wd_scales[mr] * down_out_scale);
    };

    if (b32 == 0 && fused_inj && out_inj && tid < hc) {
        out_inj[size_t(row) * size_t(hc) + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float y0 = 0.0f, y1 = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * inv_hc;
        y0 = v / (1.0f + __expf(-v));
        if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y0;
    }
    const int i1 = tid + 128;
    if (i1 < hc_lr) {
        const float v = finish_dot(i1) * inv_hc;
        y1 = v / (1.0f + __expf(-v));
        if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(i1)] = y1;
    }

    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ uint8_t s_lo_q[256];
    __shared__ uint32_t s_lo[64];
    __shared__ unsigned int sred[128];

    const float row_amax = imma_block_max_128_shfl(fmaxf(fabsf(y0), fabsf(y1)), s_wmax);
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t u0 = 0u, u1 = 0u;
    if (tid < hc_lr) {
        u0 = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y0 * lo_inv))) + 128) : 128u;
        s_lo_q[tid] = uint8_t(u0);
    }
    if (i1 < hc_lr) {
        u1 = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y1 * lo_inv))) + 128) : 128u;
        s_lo_q[i1] = uint8_t(u1);
    }
    const uint32_t lo_su = imma_block_sum_u_128_shfl(u0 + u1, s_wsum);
    if (tid < (hc_lr >> 2)) {
        s_lo[tid] = *reinterpret_cast<const uint32_t*>(&s_lo_q[tid * 4]);
    }
    __syncthreads();

    const int b64_off = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;
    const int embd_b64 = n_embd >> 6;
    const int d = b32 * 32 + tid;
    float mix_acc = 0.0f;

    if (hc == 4) {
        // Wave F4: Unrolled 4-stream accumulation reading s_lo ONCE and cutting 7 barriers -> 1 barrier!
        __shared__ unsigned int sred4[4][128];
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if constexpr (IS_U4_UP) {
            const int k128 = hc_lr >> 7;
            const size_t step_c = size_t(embd_b64) * size_t(k128) * 256u;
            const uint4* wp0 = w_up + size_t(b64_off) * size_t(k128) * 256u + size_t(lane_off);
            const uint4* wp1 = wp0 + step_c;
            const uint4* wp2 = wp1 + step_c;
            const uint4* wp3 = wp2 + step_c;
            for (int kt = 0; kt < k128; ++kt) {
                const size_t ko = size_t(kt) * 256u;
                const uint32_t* xp = s_lo + kt * 32 + k4;
                const uint32_t x0 = xp[0],  x1 = xp[4],  x2 = xp[8],  x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                auto mac4 = [&](uint4 wv, unsigned int& a) {
                    a = __dp4a(wv.x & 0x0F0F0F0Fu, x0, a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, x1, a);
                    a = __dp4a(wv.y & 0x0F0F0F0Fu, x2, a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, x3, a);
                    a = __dp4a(wv.z & 0x0F0F0F0Fu, x4, a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, x5, a);
                    a = __dp4a(wv.w & 0x0F0F0F0Fu, x6, a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, x7, a);
                };
                mac4(wp0[ko], a0); mac4(wp1[ko], a1); mac4(wp2[ko], a2); mac4(wp3[ko], a3);
            }
        } else {
            const int k64 = hc_lr >> 6;
            const size_t step_c = size_t(embd_b64) * size_t(k64) * 256u;
            const uint4* wp0 = w_up + size_t(b64_off) * size_t(k64) * 256u + size_t(lane_off);
            const uint4* wp1 = wp0 + step_c;
            const uint4* wp2 = wp1 + step_c;
            const uint4* wp3 = wp2 + step_c;
            for (int kt = 0; kt < k64; ++kt) {
                const size_t ko = size_t(kt) * 256u;
                const uint32_t* xp = s_lo + kt * 16 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint4 w0 = wp0[ko], w1 = wp1[ko], w2 = wp2[ko], w3 = wp3[ko];
                a0 = __dp4a(w0.x, x0, a0); a0 = __dp4a(w0.y, x1, a0); a0 = __dp4a(w0.z, x2, a0); a0 = __dp4a(w0.w, x3, a0);
                a1 = __dp4a(w1.x, x0, a1); a1 = __dp4a(w1.y, x1, a1); a1 = __dp4a(w1.z, x2, a1); a1 = __dp4a(w1.w, x3, a1);
                a2 = __dp4a(w2.x, x0, a2); a2 = __dp4a(w2.y, x1, a2); a2 = __dp4a(w2.z, x2, a2); a2 = __dp4a(w2.w, x3, a2);
                a3 = __dp4a(w3.x, x0, a3); a3 = __dp4a(w3.y, x1, a3); a3 = __dp4a(w3.z, x2, a3); a3 = __dp4a(w3.w, x3, a3);
            }
        }
        sred4[0][tid] = a0; sred4[1][tid] = a1; sred4[2][tid] = a2; sred4[3][tid] = a3;
        __syncthreads();
        if (tid < 32) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int mr = c * n_embd + d;
                const uint32_t dot_u = sred4[c][tid * 4 + 0] + sred4[c][tid * 4 + 1] +
                                       sred4[c][tid * 4 + 2] + sred4[c][tid * 4 + 3];
                int32_t sd;
                if constexpr (IS_U4_UP) {
                    sd = int32_t(dot_u - (wu_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                } else {
                    sd = int32_t(dot_u - ((wu_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                }
                const float gate = float(sd) * (wu_scales[mr] * lo_sc);
                const float xv = gr_xn[(size_t(row) * 4u + size_t(c)) * size_t(n_embd) + size_t(d)];
                mix_acc = fmaf(xv, 1.0f / (1.0f + __expf(-gate)), mix_acc);
            }
            out_mixed[size_t(row) * size_t(n_embd) + size_t(d)] = mix_acc * 0.25f;
        }
        return;
    }

    for (int c = 0; c < hc; ++c) {
        const int b64 = c * embd_b64 + b64_off;
        unsigned int acc = 0u;
        if constexpr (IS_U4_UP) {
            const int k128 = hc_lr >> 7;
            const uint4* wp = w_up + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 32 + k4;
                acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            }
        } else {
            const int k64 = hc_lr >> 6;
            const uint4* wp = w_up + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc);
                acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc);
                acc = __dp4a(wv.w, xp[12], acc);
            }
        }
        sred[tid] = acc;
        __syncthreads();
        if (tid < 32) {
            const int mr = c * n_embd + d;
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot_u - (wu_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot_u - ((wu_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
            const float xv = gr_xn[(size_t(row) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(d)];
            mix_acc = fmaf(xv, 1.0f / (1.0f + expf(-gate)), mix_acc);
        }
        if (c + 1 < hc) __syncthreads();
    }

    if (tid < 32) {
        out_mixed[size_t(row) * size_t(n_embd) + size_t(d)] = mix_acc * inv_hc;
    }
}

// ============================================================================
// 2g-H. Wave H1b/c/d: FULL-FUSED 2-Launch Hyper-Connection GR (0 standalone norm launches!)
//       Launch 1a (GR #2 & GR #0): 20x4x256T fused [r + gw*block_out] + RMSNorm + SMEM quant + GR_DOWN
//                  (r_io stays 100% read-only -> ZERO data race; sub_g==0 writes gr_xn).
//       Launch 1b (GR #1 after MoE): 10x4x512T fused MoE-combine + [r + gw*comb] + RMSNorm + SMEM quant + GR_DOWN
//                  (b32==0 && ks==0 writes comb_out; b32==0 writes gr_xn; r_io stays 100% read-only).
//       Launch 2  (ALL GR): 32x256T GR_UP + gate_mean + optional coalesced 256T `r_io += gw * prev_ao`!
// ============================================================================
// (imma_apply_smooth_f4 hoisted above fast_quant_compact_u8_kernel for DRY reuse across all SmoothQuant paths.)

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_kernel(const uint4* __restrict__ w,
                                        const float* __restrict__ r_io,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ prev_inj,
                                        const float* __restrict__ w_norm,
                                        const uint16_t* __restrict__ w_smooth,
                                        float* __restrict__ gr_xn,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, float eps) {
    // Grid: (n_out_padded / 16, 4, rows), Block: 256. Requires n_in == 8192 (seg_k == 2048), hc == 4.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y); // stream 0..3
    const int row = int(blockIdx.z);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int tid = int(threadIdx.x);

    // Wave M7-A: Alias mutually-exclusive sx[512] <-> red.{sr_a[64], sr_w[64]} so static SMEM drops
    // from 2,688 B -> 2,176 B (ELF <= 2,708 B <= 3,072 B 4-Cluster cliff on MTT S80!).
    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
    const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);

    float4 c0 = r4[tid];
    float4 c1 = r4[256 + tid];
    if constexpr (WRITE_PREV) {
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(ks)] * 0.25f)));
        const float4* ao4 = reinterpret_cast<const float4*>(block_out + size_t(row) * 2048u);
        const float4 a0 = ao4[tid];
        const float4 a1 = ao4[256 + tid];
        c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
        c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
        c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
        c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
    }

    // Wave J3: Match 512T imma_block_sum_f_512_shfl 16-warp reduction order bit-for-bit (0 extra barriers!)
    // so non-deferred chunked MoE (t=5..8) and deferred MoE combine (t=1..4) produce identical RMSNorm inv!
    float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
    float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    if ((tid & 31) == 0) {
        s_wrms[tid >> 5] = ss0;
        s_wrms[8 + (tid >> 5)] = ss1;
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
    const float4 w0 = wn4[tid];
    const float4 w1 = wn4[256 + tid];
    const float4 x0 = {c0.x * inv * w0.x, c0.y * inv * w0.y, c0.z * inv * w0.z, c0.w * inv * w0.w};
    const float4 x1 = {c1.x * inv * w1.x, c1.y * inv * w1.y, c1.z * inv * w1.z, c1.w * inv * w1.w};
    if (sub_g == 0) {
        float4* xn4 = reinterpret_cast<float4*>(gr_xn + stream_off);
        xn4[tid] = x0;
        xn4[256 + tid] = x1;
    }

    // Wave K (Black Magic 5B): Apply SmoothQuant factors ONLY to sx quantization input,
    // leaving gr_xn (consumed by up_gate_mean -> out_mixed) and w_norm 100% untouched!
    float4 q0 = x0;
    float4 q1 = x1;
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        q0 = imma_apply_smooth_f4(q0, smooth_s, tid);
        q1 = imma_apply_smooth_f4(q1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
    const float amax = imma_block_max_256_shfl(am, s_wmax);
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        sm.sx[tid] = pack4_u8_from_f4(q0, qinv, lsum);
        sm.sx[256 + tid] = pack4_u8_from_f4(q1, qinv, lsum);
    } else {
        sm.sx[tid] = 0x80808080u;
        sm.sx[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    const uint32_t xsu = imma_block_sum_u_256_shfl(lsum, s_wsum);

    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc = 0u, wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc = __dp4a(lo, xp[0], acc);
            acc = __dp4a(hi, xp[4], acc);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        // Wave L1A: 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k128_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k128_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k128_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp + 0);
                dp_u4_w(wv.y, xp + 8);
                dp_u4_w(wv.z, xp + 16);
                dp_u4_w(wv.w, xp + 24);
                wv = wv_nxt;
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        // Wave L1A: 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k64_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k64_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k64_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc); acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc); acc = __dp4a(wv.w, xp[12], acc);
                wsum = __dp4a(wv.x, 0x01010101u, wsum); wsum = __dp4a(wv.y, 0x01010101u, wsum);
                wsum = __dp4a(wv.z, 0x01010101u, wsum); wsum = __dp4a(wv.w, 0x01010101u, wsum);
                wv = wv_nxt;
            }
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Convergent WAR barrier before writing union-aliased sm.red!
    __syncthreads();
    if (k4 == 0) {
        sm.red.sr_a[k_sub * 16 + (lane64 >> 2)] = acc;
        sm.red.sr_w[k_sub * 16 + (lane64 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t dot_u = sm.red.sr_a[tid] + sm.red.sr_a[16 + tid] + sm.red.sr_a[32 + tid] + sm.red.sr_a[48 + tid];
        const uint32_t ws_u  = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (ws_u << 7) - (xsu << 3) + (2048u << 10));
        } else {
            sd = int32_t(dot_u - ((ws_u + xsu) << 7) + 2048u * 16384u);
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
            float(sd) * xsc;
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4* __restrict__ w,
                                                    const float* __restrict__ r_io,
                                                    const float* __restrict__ fo,
                                                    const float* __restrict__ sg,
                                                    const float* __restrict__ d_exp,
                                                    const float* __restrict__ w_moe,
                                                    const float* __restrict__ prev_inj,
                                                    const float* __restrict__ w_norm,
                                                    const uint16_t* __restrict__ w_smooth,
                                                    float* __restrict__ gr_xn,
                                                    float* __restrict__ comb_out,
                                                    float* __restrict__ partials,
                                                    int n_in, int n_out_padded, int n_used, float eps) {
    // Grid: (n_out_padded / 32, 4, rows), Block: 512 (40 CTAs, avoids 2x redundant 88 KB 8-expert combine
    // read and stays <=43 regs below mp_21 48-reg occupancy cliff!). Requires n_in == 8192, hc == 4, n_used <= 16.
    const int b32 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row = int(blockIdx.z);
    const int tid = int(threadIdx.x);

    // Wave M3 (O-09f): Union mutually-exclusive sx / (sr_a,sr_w) and rbuf (wrms/wmax/wsum)
    // -> 3,332 B -> 2,180 B <= 3 KiB S80 4-cluster SMEM cliff (restoring full 32/32 CTA concurrency)!
    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a[128];
            unsigned int sr_w[128];
        } red;
    } sm;
    __shared__ union {
        float wrms[16];
        float wmax[16];
        uint32_t wsum[16];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ float s_sg;

    const size_t first = size_t(row) * size_t(n_used);
    if (tid == 0) s_sg = 1.0f / (1.0f + expf(-sg[row]));
    if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
    __syncthreads();

    const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(ks)] * 0.25f)));
    const float sgv = s_sg;
    float4 f0 = reinterpret_cast<const float4*>(fo + size_t(row) * 2048u)[tid];
    f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
    for (int k = 0; k < n_used; ++k) {
        const float wk = s_wm[k];
        const float4 d0 = reinterpret_cast<const float4*>(d_exp + (first + size_t(k)) * 2048u)[tid];
        f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
        f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
    }
    if (b32 == 0 && ks == 0) {
        reinterpret_cast<float4*>(comb_out + size_t(row) * 2048u)[tid] = f0;
    }

    const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
    float4 c0 = reinterpret_cast<const float4*>(r_io + stream_off)[tid];
    c0.x = fmaf(f0.x, gw, c0.x); c0.y = fmaf(f0.y, gw, c0.y);
    c0.z = fmaf(f0.z, gw, c0.z); c0.w = fmaf(f0.w, gw, c0.w);
    const float ss = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
    const float inv = rsqrtf(imma_block_sum_f_512_shfl(ss, rbuf.wrms) * (1.0f / 2048.0f) + eps);
    __syncthreads();
    const float4 w0 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u)[tid];
    const float4 x0 = {c0.x * inv * w0.x, c0.y * inv * w0.y, c0.z * inv * w0.z, c0.w * inv * w0.w};
    if (b32 == 0) {
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = x0;
    }

    float4 q0 = x0;
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        q0 = imma_apply_smooth_f4(q0, smooth_s, tid);
    }

    const float am = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
    const float amax = imma_block_max_512_shfl(am, rbuf.wmax);
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        sm.sx[tid] = pack4_u8_from_f4(q0, qinv, lsum);
    } else {
        sm.sx[tid] = 0x80808080u;
        lsum = 4u * 128u;
    }
    const uint32_t xsu = imma_block_sum_u_512_shfl(lsum, rbuf.wsum);

    const int lane128 = tid & 127;
    const int k_sub = tid >> 7;
    const int k4 = tid & 3;
    const int b64 = b32 >> 1;
    const int loff = (b32 & 1) * 128 + lane128;
    unsigned int acc = 0u, wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + size_t(b64) * size_t(k128) * 256u + size_t(loff);
        // Wave M6-A (O-10): 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k128_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k128_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k128_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                const uint32_t l0 = wv.x & 0x0F0F0F0Fu, h0 = (wv.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t l1 = wv.y & 0x0F0F0F0Fu, h1 = (wv.y >> 4) & 0x0F0F0F0Fu;
                const uint32_t l2 = wv.z & 0x0F0F0F0Fu, h2 = (wv.z >> 4) & 0x0F0F0F0Fu;
                const uint32_t l3 = wv.w & 0x0F0F0F0Fu, h3 = (wv.w >> 4) & 0x0F0F0F0Fu;
                acc = __dp4a(l0, xp[0],  acc); acc = __dp4a(h0, xp[4],  acc);
                acc = __dp4a(l1, xp[8],  acc); acc = __dp4a(h1, xp[12], acc);
                acc = __dp4a(l2, xp[16], acc); acc = __dp4a(h2, xp[20], acc);
                acc = __dp4a(l3, xp[24], acc); acc = __dp4a(h3, xp[28], acc);
                wsum = __dp4a(l0, 0x01010101u, wsum); wsum = __dp4a(h0, 0x01010101u, wsum);
                wsum = __dp4a(l1, 0x01010101u, wsum); wsum = __dp4a(h1, 0x01010101u, wsum);
                wsum = __dp4a(l2, 0x01010101u, wsum); wsum = __dp4a(h2, 0x01010101u, wsum);
                wsum = __dp4a(l3, 0x01010101u, wsum); wsum = __dp4a(h3, 0x01010101u, wsum);
                wv = wv_nxt;
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + size_t(b64) * size_t(k64) * 256u + size_t(loff);
        // Wave M6-A (O-10): 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k64_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k64_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k64_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc); acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc); acc = __dp4a(wv.w, xp[12], acc);
                wsum = __dp4a(wv.x, 0x01010101u, wsum); wsum = __dp4a(wv.y, 0x01010101u, wsum);
                wsum = __dp4a(wv.z, 0x01010101u, wsum); wsum = __dp4a(wv.w, 0x01010101u, wsum);
                wv = wv_nxt;
            }
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Barrier before aliasing sm.sx with sm.red.sr_a/sr_w so no warp still reads sm.sx!
    __syncthreads();
    if (k4 == 0) {
        sm.red.sr_a[k_sub * 32 + (lane128 >> 2)] = acc;
        sm.red.sr_w[k_sub * 32 + (lane128 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 32) {
        const uint32_t dot_u = sm.red.sr_a[tid] + sm.red.sr_a[32 + tid] + sm.red.sr_a[64 + tid] + sm.red.sr_a[96 + tid];
        const uint32_t ws_u  = sm.red.sr_w[tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[64 + tid] + sm.red.sr_w[96 + tid];
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (ws_u << 7) - (xsu << 3) + (2048u << 10));
        } else {
            sd = int32_t(dot_u - ((ws_u + xsu) << 7) + 2048u * 16384u);
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(b32 * 32 + tid)] =
            float(sd) * xsc;
    }
}

template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_kernel(const float* __restrict__ partials,
                                          const float* __restrict__ wd_scales,
                                          float down_out_scale, int down_n_pad,
                                          float* __restrict__ gr_lo,
                                          float* __restrict__ out_inj,
                                          bool fused_inj,
                                          const uint4* __restrict__ w_up,
                                          const float* __restrict__ wu_scales,
                                          const uint32_t* __restrict__ wu_sums,
                                          const float* __restrict__ gr_xn,
                                          float* __restrict__ out_mixed,
                                          float* __restrict__ r_io,
                                          const float* __restrict__ prev_ao,
                                          const float* __restrict__ prev_inj,
                                          float up_out_scale, int hc_lr) {
    // Wave L1A: Grid: (64, rows), Block: 256 (64 CTAs = 2.0 full waves for n_embd=2048!).
    // Requires n_embd == 2048, hc == 4, hc_lr <= 256, (hc_lr & 63) == 0.
    // Half-block 2-stream split (half 0 -> streams 0,1; half 1 -> streams 2,3) + 0-VGPR ping-pong 2-deep prefetch.
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub32 = b32 & 1;
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint8_t s_lo_q[256];
    __shared__ uint32_t s_lo[64];
    __shared__ float s_gw[4];
    __shared__ float s_ao[32];
    __shared__ float s_mix[32];

    if constexpr (UPDATE_R) {
        if (tid < 4) s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f)));
        if (tid < 32) s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
    }

    const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[3 * size_t(down_n_pad) + size_t(mr)];
        return sum4 * (wd_scales[mr] * down_out_scale);
    };

    if (b32 == 0 && fused_inj && out_inj && tid < 4) {
        out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float y = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * 0.25f;
        y = v / (1.0f + __expf(-v));
        if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }

    const float row_amax = imma_block_max_256_shfl(fabsf(y), s_wmax);
    // Threads 0..127 update r_io coalesced (4 streams x 32 cols = 128 floats; s_gw & s_ao visible after bmax barrier!)
    if constexpr (UPDATE_R) {
        if (tid < 128) {
            const int c = tid >> 5;
            const int col = tid & 31;
            const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
            r_io[r_off] = fmaf(s_ao[col], s_gw[c], r_io[r_off]);
        }
    }

    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t u = 0u;
    if (tid < hc_lr) {
        u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
        s_lo_q[tid] = uint8_t(u);
    }
    const uint32_t lo_su = imma_block_sum_u_256_shfl(u, s_wsum);
    if (tid < (hc_lr >> 2)) {
        s_lo[tid] = *reinterpret_cast<const uint32_t*>(&s_lo_q[tid * 4]);
    }
    __syncthreads();

    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int loff = sub32 * 128 + l128;
    const int k4 = tid & 3;
    unsigned int aA = 0u, aB = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const size_t step_c = 32u * size_t(k128) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 32 + k4;
                const uint32_t x0 = xp[0],  x1 = xp[4],  x2 = xp[8],  x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                aA = __dp4a(wA.x & 0x0F0F0F0Fu, x0, aA); aA = __dp4a((wA.x >> 4) & 0x0F0F0F0Fu, x1, aA);
                aA = __dp4a(wA.y & 0x0F0F0F0Fu, x2, aA); aA = __dp4a((wA.y >> 4) & 0x0F0F0F0Fu, x3, aA);
                aA = __dp4a(wA.z & 0x0F0F0F0Fu, x4, aA); aA = __dp4a((wA.z >> 4) & 0x0F0F0F0Fu, x5, aA);
                aA = __dp4a(wA.w & 0x0F0F0F0Fu, x6, aA); aA = __dp4a((wA.w >> 4) & 0x0F0F0F0Fu, x7, aA);
                if (kt + 1 < k128) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                aB = __dp4a(wB.x & 0x0F0F0F0Fu, x0, aB); aB = __dp4a((wB.x >> 4) & 0x0F0F0F0Fu, x1, aB);
                aB = __dp4a(wB.y & 0x0F0F0F0Fu, x2, aB); aB = __dp4a((wB.y >> 4) & 0x0F0F0F0Fu, x3, aB);
                aB = __dp4a(wB.z & 0x0F0F0F0Fu, x4, aB); aB = __dp4a((wB.z >> 4) & 0x0F0F0F0Fu, x5, aB);
                aB = __dp4a(wB.w & 0x0F0F0F0Fu, x6, aB); aB = __dp4a((wB.w >> 4) & 0x0F0F0F0Fu, x7, aB);
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const size_t step_c = 32u * size_t(k64) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 16 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                aA = __dp4a(wA.x, x0, aA); aA = __dp4a(wA.y, x1, aA);
                aA = __dp4a(wA.z, x2, aA); aA = __dp4a(wA.w, x3, aA);
                if (kt + 1 < k64) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                aB = __dp4a(wB.x, x0, aB); aB = __dp4a(wB.y, x1, aB);
                aB = __dp4a(wB.z, x2, aB); aB = __dp4a(wB.w, x3, aB);
            }
        }
    }

    aA += __shfl_xor_sync(0xffffffffu, aA, 1); aA += __shfl_xor_sync(0xffffffffu, aA, 2);
    aB += __shfl_xor_sync(0xffffffffu, aB, 1); aB += __shfl_xor_sync(0xffffffffu, aB, 2);

    const int row32 = l128 >> 2;
    const int d = b32 * 32 + row32;
    float mix_half = 0.0f;
    if (k4 == 0) {
        auto accum_stream = [&](int c, uint32_t dot_u) {
            const int mr = c * 2048 + d;
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot_u - (wu_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot_u - ((wu_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
            const float xv = gr_xn[(size_t(row) * 4u + size_t(c)) * 2048u + size_t(d)];
            mix_half = fmaf(xv, 1.0f / (1.0f + __expf(-gate)), mix_half);
        };
        accum_stream(half * 2, aA);
        accum_stream(half * 2 + 1, aB);
        if (half == 1) s_mix[row32] = mix_half;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        out_mixed[size_t(row) * 2048u + size_t(d)] = (mix_half + s_mix[row32]) * 0.25f;
    }
}

// ============================================================================
// Wave M6-A: 0-ULP 100% EXACT Weight-Sharing GR Norm+Down (r2) & Up+Gate+Mean (r2/r4)
//   - Cuts GPU1 HC weight traffic -54.1% (-211 MB/beat, ~-0.52 ms/beat lower bound) at B=2,
//     -65.2% (-511 MB/beat) at B=4, -65.2% (-1,023 MB/beat) at B=8 with ZERO accuracy loss!
//   - Zero-Reload 2-Pass K-Half keeps 20x4x256_r2 SMEM at 2,176 B <= 3 KiB 4-Cluster cliff.
//   - 1-Pass Shared-Weight 32x256_rN keeps SMEM at 992 B (R=2) / 1,568 B (R=4), 0-LMEM, 0-atomic!
// ============================================================================
// R2 projects two 8192-wide rows. The CTA shares one K quarter of the weights.
template <bool IS_U4, class Scratch, class OutputView>
__device__ __forceinline__ void imma_gr_down_project_r2(const uint4* __restrict__ w, Scratch& sm,
                                                        const uint32_t* s_ep, uint32_t q0_hi, uint32_t q1_hi,
                                                        const OutputView& output, int tid) {
    constexpr int kTile = IS_U4 ? 128 : 64;
    constexpr int kTiles = 8192 / kTile;
    constexpr int kSeg = kTiles / 4;
    constexpr int kHalf = kSeg / 2;
    constexpr int kWords = kTile / 4;
    int ks = int(s_ep[4]);
    int sub_g = int(s_ep[5]);
    HERD_KEEP_REG_2(ks, sub_g);
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    const size_t k_begin = size_t(sub_g >> 2) * kTiles + size_t(ks * kSeg + k_sub);
    const uint4* wp = w + k_begin * 256u + size_t((sub_g & 3) * 64 + lane64);
    uint32_t acc0 = 0u, acc1 = 0u, wsum = 0u;

    auto dot_word = [&](uint32_t packed, const uint32_t* x) {
        if constexpr (IS_U4) {
            const uint32_t lo = packed & 0x0F0F0F0Fu;
            const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, x[0], acc0);
            acc0 = __dp4a(hi, x[4], acc0);
            acc1 = __dp4a(lo, x[256], acc1);
            acc1 = __dp4a(hi, x[260], acc1);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        } else {
            acc0 = __dp4a(packed, x[0], acc0);
            acc1 = __dp4a(packed, x[256], acc1);
            wsum = __dp4a(packed, 0x01010101u, wsum);
        }
    };
    auto dot_tile = [&](uint4 value, int kt) {
        const uint32_t* x = sm.sx + kt * kWords + k4;
        constexpr int stride = kWords / 4;
        dot_word(value.x, x);
        asm volatile("" ::: "memory");
        dot_word(value.y, x + stride);
        asm volatile("" ::: "memory");
        dot_word(value.z, x + 2 * stride);
        asm volatile("" ::: "memory");
        dot_word(value.w, x + 3 * stride);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int kt = k_sub; kt < kHalf; kt += 4) {
        // kHalf is a multiple of four. The last step prefetches the next pass.
        wp += 1024u;
        const uint4 next = wp[0];
        dot_tile(wv, kt);
        wv = next;
    }
    __syncthreads();
    sm.sx[tid] = q0_hi;
    sm.sx[256 + tid] = q1_hi;
    __syncthreads();
#pragma unroll 1
    for (int kt = k_sub; kt < kHalf; kt += 4) {
        uint4 next{};
        if (kt + 4 < kHalf) {
            wp += 1024u;
            next = wp[0];
        }
        dot_tile(wv, kt);
        wv = next;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1); wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Wait for all activation reads before writing the reduction in the same union.
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rslot] = acc0;
        sm.red.sr_a1[rslot] = acc1;
        sm.red.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        float* const partials = output.partials;
        const int n_out_padded = output.n_out_padded;
        int ep_ks = int(s_ep[4]);
        int ep_sub_g = int(s_ep[5]);
        HERD_KEEP_REG_2(ep_ks, ep_sub_g);
        const uint32_t ws_u = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        auto emit = [&](int row, const uint32_t* d) {
            const uint32_t dp = d[tid] + d[16 + tid] + d[32 + tid] + d[48 + tid];
            const uint32_t xsu = s_ep[2 + row];
            const int32_t centered = IS_U4 ? int32_t(dp - (ws_u << 7) - (xsu << 3) + (2048u << 10))
                                           : int32_t(dp - ((ws_u + xsu) << 7) + 2048u * 16384u);
            const size_t out = (size_t(row) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid);
            partials[out] = float(centered) * __uint_as_float(s_ep[row]);
        };
        emit(0, sm.red.sr_a0);
        emit(1, sm.red.sr_a1);
    }
}

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
                                           const float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn,
                                           float* __restrict__ partials,
                                           int n_out_padded, float eps) {
    // Grid: one tile of output columns, one K quarter, exactly two rows.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // Pass 0: [0..255]=r0_lo, [256..511]=r1_lo; Pass 1: [0..255]=r0_hi, [256..511]=r1_hi
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ uint32_t s_ep[6]; // Row scales, row sums, K quarter, output tile.
    __shared__ float s_gw[2];    // Wave N1: precomputed gw before for(ri) so expf never overlaps live c0/c1 (<=64 VGPR!)
    // Wave O-2A: Park post-loop projection descriptors in SMEM so w/partials/n_out_padded stay dead across ri-loop (<=60 VGPR!).
    __shared__ struct {
        const uint4* w;
        float* partials;
        int n_out_padded;
    } s_proj;

    if (tid == 0) {
        s_proj.w = w;
        s_proj.partials = partials;
        s_proj.n_out_padded = n_out_padded;
        s_ep[4] = uint32_t(ks);
        s_ep[5] = uint32_t(sub_g);
    }
    if constexpr (WRITE_PREV) {
        if (tid < 2) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(tid) * 4u + size_t(ks)] * 0.25f)));
        }
        __syncthreads();
    }

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        HERD_KEEP_REG_1(ri);
        const int r_idx = ri;
        uint32_t r_qhi;
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);

        float4 c0 = r4[tid];
        float4 c1 = r4[256 + tid];
        if constexpr (WRITE_PREV) {
            const float gw = s_gw[ri];
            const float4* ao4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
            {
                const float4 a0 = ao4[tid];
                c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
                c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
            }
            {
                const float4 a1 = ao4[256 + tid];
                c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
                c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
            }
        }

        // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to r1 and 10x4x512).
        float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
        float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
        float ss_tot = s_wrms[0];
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
        // Wave M8-A: Split w0/w1 in-place overwrite (left-assoc (c*inv)*w, gr_xn written strictly BEFORE smooth!)
        {
            const float4 w0 = wn4[tid];
            c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            c1 = {(c1.x * inv) * w1.x, (c1.y * inv) * w1.y, (c1.z * inv) * w1.z, (c1.w * inv) * w1.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = c1;
        }

        // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
        if constexpr (IS_U4) {
            if (w_smooth) {
                const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
                c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
                c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
            }
        }

        float am = fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c0.z), fabsf(c0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(c1.x), fabsf(c1.y)), fmaxf(fabsf(c1.z), fabsf(c1.w))));
        const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
        __syncthreads();
        const float r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        if (amax > 0.0f) {
            sm.sx[ri * 256 + tid] = pack4_u8_from_f4(c0, qinv, lsum);
            r_qhi = pack4_u8_from_f4(c1, qinv, lsum);
        } else {
            sm.sx[ri * 256 + tid] = 0x80808080u;
            r_qhi = 0x80808080u;
            lsum = 8u * 128u;
        }
        const uint32_t r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (tid == 0) {
            s_ep[ri] = __float_as_uint(r_xsc);
            s_ep[2 + ri] = r_xsu;
        }
        if (ri == 0) q0_hi = r_qhi;
        else         q1_hi = r_qhi;
        // Convergent WAR barrier between rows (protects s_wrms and rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    const struct { float* partials; int n_out_padded; } output{s_proj.partials, s_proj.n_out_padded};
    imma_gr_down_project_r2<IS_U4>(s_proj.w, sm, s_ep, q0_hi, q1_hi, output, tid);
}

// ============================================================================
// Wave M7-A: 0-ULP 4-Row Weight-Sharing GR Norm + Down (4-Pass K-Quarter, Zero-Reload!)
//   - Shares hc_down weights across 4 rows (cuts B=4/B=8 GR down weight traffic another -50% vs r2:
//     -91.4 MB/beat at B=4, -182.7 MB/beat at B=8 with 100% 0-ULP bit parity!).
//   - Static SMEM strictly 2,176 B (ELF <= 2,708 B <= 3,072 B S80 4-Cluster cliff), 0-LMEM, 0-atomic!
//   - Bijective K-Quarter register staging:
//       Pass 0 (K[0..511]):    tid < 128 writes v_lo directly into sm.sx[ri*128 + tid]
//       Pass 1 (K[512..1023]): tid >= 128 parks v_lo in q_a[ri], swaps into sm.sx[ri*128 + (tid-128)]
//       Pass 2 (K[1024..1535]):tid < 128 parks v_hi in q_a[ri], swaps into sm.sx[ri*128 + tid]
//       Pass 3 (K[1536..2047]):tid >= 128 parks v_hi in q_b[ri], swaps into sm.sx[ri*128 + (tid-128)]
// ============================================================================
template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w,
                                           const float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn,
                                           float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows, float eps) {
    // Grid: ((n_act + 15) / 16, 4, (rows + 3) / 4), Block: 256. Requires n_in == 8192, hc == 4.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // 4 rows x 128 words (1 K-Quarter = 512 elements per pass)
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_a2[64];
            unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red; // 5 * 256 B = 1,280 B <= 2,048 B
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ uint32_t s_ep[12]; // [0..3]=xsc[0..3], [4..7]=xsu[0..3], [8..11]={row_base, m_rows, ks, sub_g}

    uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
    uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;

    auto quant_row = [&](int r_i, float& out_xsc, uint32_t& out_xsu, uint32_t& out_qa, uint32_t& out_qb) {
        const int r_idx = row_base + r_i;
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);

        float4 c0 = r4[tid];
        float4 c1 = r4[256 + tid];
        if constexpr (WRITE_PREV) {
            asm volatile("" ::: "memory");
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[uint32_t(r_idx) * 4u + uint32_t(ks)] * 0.25f)));
            const float4* ao4 = reinterpret_cast<const float4*>(block_out + uint32_t(r_idx) * 2048u);
            {
                const float4 a0 = ao4[tid];
                c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
                c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
            }
            asm volatile("" ::: "memory");
            {
                const float4 a1 = ao4[256 + tid];
                c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
                c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
            }
            asm volatile("" ::: "memory");
        }

        // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to r1, r2, and 10x4x512).
        float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
        float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
        float ss_tot = s_wrms[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
        {
            const float4 w0 = wn4[tid];
            c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            c1 = {(c1.x * inv) * w1.x, (c1.y * inv) * w1.y, (c1.z * inv) * w1.z, (c1.w * inv) * w1.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = c1;
        }

        if (w_smooth) {
            const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
            c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
            c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
        }

        float am = fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c0.z), fabsf(c0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(c1.x), fabsf(c1.y)), fmaxf(fabsf(c1.z), fabsf(c1.w))));
        const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
        __syncthreads();
        out_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (amax > 0.0f) {
            v_lo = pack4_u8_from_f4(c0, qinv, lsum);
            v_hi = pack4_u8_from_f4(c1, qinv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        if (tid < 128) {
            sm.sx[r_i * 128 + tid] = v_lo;
            out_qa = v_hi; // Quarter 2
        } else {
            out_qa = v_lo; // Quarter 1
            out_qb = v_hi; // Quarter 3
        }
        out_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
    };

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        asm volatile("" ::: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < m_rows) {
            quant_row(ri, r_xsc, r_xsu, r_qa, r_qb);
        } else if (tid < 128) {
            sm.sx[ri * 128 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[4 + ri] = r_xsu;
        }
        if (ri == 0)      { q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { q_a2 = r_qa; q_b2 = r_qb; }
        else              { q_a3 = r_qa; q_b3 = r_qb; }
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[8] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[9] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[10] = ks;
        reinterpret_cast<int32_t*>(s_ep)[11] = sub_g;
    }
    __syncthreads();

    int k_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
    int k_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
    HERD_KEEP_REG_2(k_ks, k_sub_g);
    const int b64 = k_sub_g >> 2;
    const int sub = k_sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u, wsum = 0u;

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier outside any k_sub branch!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_a0;
                sm.sx[1 * 128 + lt] = q_a1;
                sm.sx[2 * 128 + lt] = q_a2;
                sm.sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sm.sx[0 * 128 + tid] = q_a0;
                sm.sx[1 * 128 + tid] = q_a1;
                sm.sx[2 * 128 + tid] = q_a2;
                sm.sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_b0;
                sm.sx[1 * 128 + lt] = q_b1;
                sm.sx[2 * 128 + lt] = q_b2;
                sm.sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_qtr = k128_seg >> 2; // 4 for seg_k=2048
        const int kt_beg = k_ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0],         acc0);
            acc1 = __dp4a(lo, xp0[128 + 0],   acc1);
            acc2 = __dp4a(lo, xp0[256 + 0],   acc2);
            acc3 = __dp4a(lo, xp0[384 + 0],   acc3);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            asm volatile("" ::: "memory");
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[4],         acc0);
            acc1 = __dp4a(hi, xp0[128 + 4],   acc1);
            acc2 = __dp4a(hi, xp0[256 + 4],   acc2);
            acc3 = __dp4a(hi, xp0[384 + 4],   acc3);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.y, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.z, xp0 + 16);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.w, xp0 + 24);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_qtr = k64_seg >> 2; // 8 for seg_k=2048
        const int kt_beg = k_ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0],   acc0);
            acc1 = __dp4a(ww, xp0[128], acc1);
            acc2 = __dp4a(ww, xp0[256], acc2);
            acc3 = __dp4a(ww, xp0[384], acc3);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.y, xp0 + 4);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.z, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1); wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Convergent WAR barrier before aliasing sm.sx with sm.red!
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rslot] = acc0;
        sm.red.sr_a1[rslot] = acc1;
        sm.red.sr_a2[rslot] = acc2;
        sm.red.sr_a3[rslot] = acc3;
        sm.red.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        int ep_row_base = reinterpret_cast<const int32_t*>(s_ep)[8];
        int m_rows = reinterpret_cast<const int32_t*>(s_ep)[9];
        int ep_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
        int ep_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
        HERD_KEEP_REG_4(ep_row_base, m_rows, ep_ks, ep_sub_g);
        const float* s_xsc = reinterpret_cast<const float*>(s_ep);
        const uint32_t* s_xsu = s_ep + 4;
        const uint32_t ws_u = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        auto emit_r4 = [&](int ri, const unsigned int* sr_a) {
            const uint32_t dot_u = sr_a[tid] + sr_a[16 + tid] + sr_a[32 + tid] + sr_a[48 + tid];
            const uint32_t xsu_r = s_xsu[ri];
            int32_t sd;
            if constexpr (IS_U4) {
                sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
            } else {
                sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
            }
            partials[(size_t(ep_row_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] =
                float(sd) * s_xsc[ri];
        };
        emit_r4(0, sm.red.sr_a0);
        if (m_rows >= 2) emit_r4(1, sm.red.sr_a1);
        if (m_rows >= 3) emit_r4(2, sm.red.sr_a2);
        if (m_rows >= 4) emit_r4(3, sm.red.sr_a3);
    }
}

// ============================================================================
// Wave M10-S1: Decoupled full-wave 0-ULP MoE combine kernel (0 atomics, 0 LMEM, 64 B SMEM, <= 24 VGPR).
// Eliminates 68x (B=2/4) / 136x (B=8) redundant d_exp+fo reads (8.5 / 17.0 / 34.0 MiB/layer!)
// inside fused moe_combine_norm_down_r{2,4} by writing comb_buf ONCE and feeding existing
// lightweight imma_gr_fused_norm_down_20x4x256_r{2,4}_kernel<IS_U4, WRITE_PREV=true> (0-ULP identical!).
// ============================================================================
template <int BLOCK_T>
__global__ void __launch_bounds__(BLOCK_T, 4)
imma_gr_moe_combine_only_kernel(const float* __restrict__ fo,
                                const float* __restrict__ sg,
                                const float* __restrict__ d_exp,
                                const float* __restrict__ w_moe,
                                float* __restrict__ comb_out,
                                int n_used) {
    static_assert(BLOCK_T == 128 || BLOCK_T == 256);
    const int tid = int(threadIdx.x);
    const int r_idx = int(blockIdx.y);
    const int idx = int(blockIdx.x) * BLOCK_T + tid; // 0..2047 exact (128B full cache-line coalesced)
    __shared__ float s_wm[16];
    const size_t first = size_t(r_idx) * size_t(n_used);
    if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
    __syncthreads();

    const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
    float f = fo[size_t(r_idx) * 2048u + size_t(idx)] * sgv;
    if (n_used > 0) {
        const float* dp = d_exp + first * 2048u + size_t(idx);
        float d_cur = dp[0];
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = s_wm[k];
            float d_nxt = 0.0f;
            if (k + 1 < n_used) d_nxt = dp[size_t(k + 1) * 2048u];
            f = fmaf(wk, d_cur, f);
            d_cur = d_nxt;
        }
    }
    comb_out[size_t(r_idx) * 2048u + size_t(idx)] = f;
}

// ============================================================================
// Wave M9-A1: 0-ULP 2-Row & 4-Row Weight-Sharing GR MoE-Combine + Norm + Down
//   - Shares hc_down weights across 2 or 4 rows on do_moe path (cuts B>=2 MoE-GR down traffic -50%/-75%!).
//   - 0 local stack arrays (0 LMEM), 0 atomics, exact expf + 16-warp RMSNorm tree -> 0-ULP identical to 10x4x512!
// ============================================================================
template <bool IS_U4>
__global__ void __launch_bounds__(256, 2)
imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
                                                       const float* __restrict__ r_io,
                                                       const float* __restrict__ fo,
                                                       const float* __restrict__ sg,
                                                       const float* __restrict__ d_exp,
                                                       const float* __restrict__ w_moe,
                                                       const float* __restrict__ prev_inj,
                                                       const float* __restrict__ w_norm,
                                                       const uint16_t* __restrict__ w_smooth,
                                                       float* __restrict__ gr_xn,
                                                       float* __restrict__ comb_out,
                                                       float* __restrict__ partials,
                                                       int n_out_padded, int n_used, float eps) {
    // Grid: one tile of output columns, one K quarter, exactly two rows.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // Pass 0: [0..255]=r0_lo, [256..511]=r1_lo; Pass 1: [0..255]=r0_hi, [256..511]=r1_hi
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[6]; // Row scales, row sums, K quarter, output tile.
    __shared__ float s_sgv[2];   // Wave N1: precompute sgv & gw before for(ri) -> zero expf inside f0/f1 live range!
    __shared__ float s_gw[2];
    __shared__ struct {
        const uint4* w;
        float* partials;
        int n_out_padded;
    } s_proj;
    // Wave O-2B: Park all post-combine pointers & eps in SMEM so they stay dead across MoE combine -> <=64 VGPR!
    __shared__ struct {
        const float* r_io;
        const float* w_norm;
        const uint16_t* w_smooth;
        float* gr_xn;
        float* comb_out;
        float eps;
    } s_post;

    if (tid < 2) {
        if (tid == 0) {
            s_proj = {w, partials, n_out_padded};
            s_post = {r_io, w_norm, w_smooth, gr_xn, comb_out, eps};
            s_ep[4] = uint32_t(ks);
            s_ep[5] = uint32_t(sub_g);
        }
        const int r_idx = tid;
        s_sgv[tid] = 1.0f / (1.0f + expf(-sg[r_idx]));
        s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
    }
    __syncthreads();

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        HERD_KEEP_REG_1(ri);
        const int r_idx = ri;
        uint32_t r_qhi;
        const size_t first = size_t(r_idx) * size_t(n_used);
        if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
        __syncthreads();

        const float sgv = s_sgv[ri];
        const float4* fo4 = reinterpret_cast<const float4*>(fo + size_t(r_idx) * 2048u);
        float4 f0 = fo4[tid];
        float4 f1 = fo4[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        const float4* d4 = reinterpret_cast<const float4*>(d_exp + first * 2048u);
#pragma unroll 1
        for (int k = 0; k < n_used; ++k, d4 += 512) {
            HERD_KEEP_REG_1(k);
            const float wk = s_wm[k];
            {
                const float4 d0 = d4[tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            }
            {
                const float4 d1 = d4[256 + tid];
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        // Read these addresses only after the expert accumulation.
        const volatile auto& post = s_post;
        if (sub_g == 0 && ks == 0) {
            float4* co4 = reinterpret_cast<float4*>(post.comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
        asm volatile("" ::: "memory");

        const float gw = s_gw[ri];
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(post.r_io + stream_off);
        {
            const float4 r0 = r4[tid];
            f0.x = fmaf(f0.x, gw, r0.x); f0.y = fmaf(f0.y, gw, r0.y);
            f0.z = fmaf(f0.z, gw, r0.z); f0.w = fmaf(f0.w, gw, r0.w);
        }
        {
            const float4 r1 = r4[256 + tid];
            f1.x = fmaf(f1.x, gw, r1.x); f1.y = fmaf(f1.y, gw, r1.y);
            f1.z = fmaf(f1.z, gw, r1.z); f1.w = fmaf(f1.w, gw, r1.w);
        }

        // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to 10x4x512).
        float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
        float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
        float ss_tot = s_wrms[0];
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + post.eps);
        const float4* wn4 = reinterpret_cast<const float4*>(post.w_norm + size_t(ks) * 2048u);
        float4* xn4 = sub_g == 0 ? reinterpret_cast<float4*>(post.gr_xn + stream_off) : nullptr;
        {
            const float4 w0 = wn4[tid];
            f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
            if (sub_g == 0) xn4[tid] = f0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
            if (sub_g == 0) xn4[256 + tid] = f1;
        }

        // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
        if constexpr (IS_U4) {
            const uint16_t* sm_base = post.w_smooth;
            if (sm_base) {
                const uint16_t* smooth_s = sm_base + size_t(ks) * 2048u;
                f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
                f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
            }
        }

        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
        // Convergent WAR barrier before reusing rbuf union for wsum!
        __syncthreads();
        const float r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        if (amax > 0.0f) {
            sm.sx[ri * 256 + tid] = pack4_u8_from_f4(f0, qinv, lsum);
            r_qhi = pack4_u8_from_f4(f1, qinv, lsum);
        } else {
            sm.sx[ri * 256 + tid] = 0x80808080u;
            r_qhi = 0x80808080u;
            lsum = 8u * 128u;
        }
        const uint32_t r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (tid == 0) {
            s_ep[ri] = __float_as_uint(r_xsc);
            s_ep[2 + ri] = r_xsu;
        }
        if (ri == 0) q0_hi = r_qhi;
        else         q1_hi = r_qhi;
        // Convergent WAR barrier between rows (protects s_wm, s_wrms, and tail-less rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    // The last row barrier also publishes its scale, sum and low words.
    // Only the projection epilogue needs the output pointer and stride.
    const volatile auto& proj = s_proj;
    const uint4* w_proj = proj.w;
    imma_gr_down_project_r2<IS_U4>(w_proj, sm, s_ep, q0_hi, q1_hi, proj, tid);
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w,
                                                       const float* __restrict__ r_io,
                                                       const float* __restrict__ fo,
                                                       const float* __restrict__ sg,
                                                       const float* __restrict__ d_exp,
                                                       const float* __restrict__ w_moe,
                                                       const float* __restrict__ prev_inj,
                                                       const float* __restrict__ w_norm,
                                                       const uint16_t* __restrict__ w_smooth,
                                                       float* __restrict__ gr_xn,
                                                       float* __restrict__ comb_out,
                                                       float* __restrict__ partials,
                                                       int n_in, int n_out_padded, int n_used, int rows, float eps) {
    // Grid: ((n_act + 15) / 16, 4, (rows + 3) / 4), Block: 256. Requires n_in == 8192, hc == 4, n_used <= 16.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // 4 rows x 128 words (1 K-Quarter = 512 elements per pass)
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_a2[64];
            unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red; // 5 * 256 B = 1,280 B <= 2,048 B
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[12]; // [0..3]=xsc[0..3], [4..7]=xsu[0..3], [8..11]={row_base, m_rows, ks, sub_g}

    uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
    uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        asm volatile("" ::: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < m_rows) {
            const int r_idx = row_base + ri;
            const size_t first = size_t(r_idx) * size_t(n_used);
            if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();

            const uint32_t row_off = uint32_t(r_idx) * 2048u;
            const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
            float4 f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
            float4 f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
            f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
            f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
            asm volatile("" ::: "memory");
            const uint32_t first_u = uint32_t(first);
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                asm volatile("" ::: "memory");
                const float wk = s_wm[k];
                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k)) * 2048u);
                {
                    const float4 d0 = d4[tid];
                    f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                    f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                }
                asm volatile("" ::: "memory");
                {
                    const float4 d1 = d4[256 + tid];
                    f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                    f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
                }
            }
            asm volatile("" ::: "memory");
            if (sub_g == 0 && ks == 0) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }

            // Wave M10-T1: Defer gw strictly AFTER for(k) so expf never overlaps sgv or stays live across experts!
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            {
                const float4 r0 = r4[tid];
                f0.x = fmaf(f0.x, gw, r0.x); f0.y = fmaf(f0.y, gw, r0.y);
                f0.z = fmaf(f0.z, gw, r0.z); f0.w = fmaf(f0.w, gw, r0.w);
            }
            {
                const float4 r1 = r4[256 + tid];
                f1.x = fmaf(f1.x, gw, r1.x); f1.y = fmaf(f1.y, gw, r1.y);
                f1.z = fmaf(f1.z, gw, r1.z); f1.w = fmaf(f1.w, gw, r1.w);
            }

            // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to 10x4x512).
            float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
            float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
            if ((tid & 31) == 0) {
                s_wrms[tid >> 5] = ss0;
                s_wrms[8 + (tid >> 5)] = ss1;
            }
            __syncthreads();
            float ss_tot = s_wrms[0];
#pragma unroll
            for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
            const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
            {
                const float4 w0 = wn4[tid];
                f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
            }
            {
                const float4 w1 = wn4[256 + tid];
                f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
            }

            // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
            if (w_smooth) {
                const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
                f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
                f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
            }

            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
            // Convergent WAR barrier before reusing rbuf union for wsum!
            __syncthreads();
            r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u;
            uint32_t v_hi = 0x80808080u;
            if (amax > 0.0f) {
                v_lo = pack4_u8_from_f4(f0, qinv, lsum);
                v_hi = pack4_u8_from_f4(f1, qinv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                sm.sx[ri * 128 + tid] = v_lo;
                r_qa = v_hi; // Quarter 2
            } else {
                r_qa = v_lo; // Quarter 1
                r_qb = v_hi; // Quarter 3
            }
            r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        } else if (tid < 128) {
            sm.sx[ri * 128 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[4 + ri] = r_xsu;
        }
        if (ri == 0)      { q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { q_a2 = r_qa; q_b2 = r_qb; }
        else              { q_a3 = r_qa; q_b3 = r_qb; }
        // Convergent WAR barrier between rows (protects s_wm, s_wrms, and tail-less rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[8] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[9] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[10] = ks;
        reinterpret_cast<int32_t*>(s_ep)[11] = sub_g;
    }
    __syncthreads();

    int k_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
    int k_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
    HERD_KEEP_REG_2(k_ks, k_sub_g);
    const int b64 = k_sub_g >> 2;
    const int sub = k_sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u, wsum = 0u;

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier outside any k_sub branch!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_a0;
                sm.sx[1 * 128 + lt] = q_a1;
                sm.sx[2 * 128 + lt] = q_a2;
                sm.sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sm.sx[0 * 128 + tid] = q_a0;
                sm.sx[1 * 128 + tid] = q_a1;
                sm.sx[2 * 128 + tid] = q_a2;
                sm.sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_b0;
                sm.sx[1 * 128 + lt] = q_b1;
                sm.sx[2 * 128 + lt] = q_b2;
                sm.sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_qtr = k128_seg >> 2; // 4 for seg_k=2048
        const int kt_beg = k_ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0],         acc0); acc0 = __dp4a(hi, xp0[4],         acc0);
            acc1 = __dp4a(lo, xp0[128 + 0],   acc1); acc1 = __dp4a(hi, xp0[128 + 4],   acc1);
            acc2 = __dp4a(lo, xp0[256 + 0],   acc2); acc2 = __dp4a(hi, xp0[256 + 4],   acc2);
            acc3 = __dp4a(lo, xp0[384 + 0],   acc3); acc3 = __dp4a(hi, xp0[384 + 4],   acc3);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.y, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.z, xp0 + 16);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.w, xp0 + 24);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_qtr = k64_seg >> 2; // 8 for seg_k=2048
        const int kt_beg = k_ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0],   acc0);
            acc1 = __dp4a(ww, xp0[128], acc1);
            acc2 = __dp4a(ww, xp0[256], acc2);
            acc3 = __dp4a(ww, xp0[384], acc3);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.y, xp0 + 4);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.z, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1); wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Convergent WAR barrier before aliasing sm.sx with sm.red!
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rslot] = acc0;
        sm.red.sr_a1[rslot] = acc1;
        sm.red.sr_a2[rslot] = acc2;
        sm.red.sr_a3[rslot] = acc3;
        sm.red.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        int ep_row_base = reinterpret_cast<const int32_t*>(s_ep)[8];
        int m_rows = reinterpret_cast<const int32_t*>(s_ep)[9];
        int ep_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
        int ep_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
        HERD_KEEP_REG_4(ep_row_base, m_rows, ep_ks, ep_sub_g);
        const float* s_xsc = reinterpret_cast<const float*>(s_ep);
        const uint32_t* s_xsu = s_ep + 4;
        const uint32_t ws_u = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        auto emit_r4 = [&](int ri, const unsigned int* sr_a) {
            const uint32_t dot_u = sr_a[tid] + sr_a[16 + tid] + sr_a[32 + tid] + sr_a[48 + tid];
            const uint32_t xsu_r = s_xsu[ri];
            int32_t sd;
            if constexpr (IS_U4) {
                sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
            } else {
                sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
            }
            partials[(size_t(ep_row_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] =
                float(sd) * s_xsc[ri];
        };
        emit_r4(0, sm.red.sr_a0);
        if (m_rows >= 2) emit_r4(1, sm.red.sr_a1);
        if (m_rows >= 3) emit_r4(2, sm.red.sr_a2);
        if (m_rows >= 4) emit_r4(3, sm.red.sr_a3);
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_rN_kernel(const float* __restrict__ partials,
                                             const float* __restrict__ wd_scales,
                                             float down_out_scale, int down_n_pad,
                                             float* __restrict__ gr_lo,
                                             float* __restrict__ out_inj,
                                             bool fused_inj,
                                             const uint4* __restrict__ w_up,
                                             const float* __restrict__ wu_scales,
                                             const uint32_t* __restrict__ wu_sums,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ out_mixed,
                                             float* __restrict__ r_io,
                                             const float* __restrict__ prev_ao,
                                             const float* __restrict__ prev_inj,
                                             float up_out_scale, int hc_lr, int rows) {
    // Grid: (64, (rows + R - 1) / R), Block: 256. R in {2, 4, 8}.
    // Wave M10-H: Drop s_lo_q[256] via 4-lane warp-shuffle word pack, union s_wmax/s_wsum (32 B),
    // and alias Phase-3 s_mix[R*32] over retired Phase-2 s_lo[R*64]!
    // Static SMEM: R=2 -> 704 B, R=4 -> 1,232 B, R=8 -> 2,288 B (~2,820 B ELF <= 3 KiB 4-Cluster cliff, 0 LMEM, 0 ATOM!).
    static_assert(R == 2 || R == 4 || R == 8);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub32 = b32 & 1;
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    const int tid = int(threadIdx.x);

    __shared__ struct {
        union {
            float s_wmax[8];
            uint32_t s_wsum[8];
        } rw;
        float s_gw[4];
        float s_ao[32];
    } prep; // 176 B
    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 32];   // R=8: 1,024 B (aliased after Phase 2 WAR sync)
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];

    // Phase 1: Per-row down-finish + SiLU + r_io update + 4-lane shuffle Compact-U8 pack into buf.s_lo[r*64..].
    // Convergent __syncthreads() OUTSIDE `if (r < m_rows)` separates prep.rw.s_wmax -> prep.rw.s_wsum and EVERY row.
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float y = 0.0f;
        float row_amax = 0.0f;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 4) prep.s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f)));
                if (tid < 32) prep.s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
            }
            const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
            auto finish_dot = [&](int mr) -> float {
                const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr)];
                return sum4 * (wd_scales[mr] * down_out_scale);
            };
            if (b32 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
            }
            if (tid < hc_lr) {
                const float v = finish_dot(tid) * 0.25f;
                y = v / (1.0f + __expf(-v));
                if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
            }
            row_amax = imma_block_max_256_shfl(fabsf(y), prep.rw.s_wmax);
        }
        // Convergent WAR barrier OUTSIDE `if (r < m_rows)` before reusing prep.rw union for s_wsum!
        __syncthreads();
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 128) {
                    const int c = tid >> 5;
                    const int col = tid & 31;
                    const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
                    r_io[r_off] = fmaf(prep.s_ao[col], prep.s_gw[c], r_io[r_off]);
                }
            }
            const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t u = 0u;
            if (tid < hc_lr) {
                u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            }
            const uint32_t b0 = u & 0xFFu;
            // Use __shfl_xor_sync instead of __shfl_down_sync: mcc on mp_21 emulates __shfl_down_sync
            // with 512 B hidden SMEM (pushing R=8 to 3,332 B > 3 KiB!), while xor uses 0 B hardware butterfly
            // and for (tid & 3) == 0, tid^1 == tid+1, tid^2 == tid+2, tid^3 == tid+3 bit-identically!
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if (tid < hc_lr && (tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            const uint32_t lo_su = imma_block_sum_u_256_shfl(u, prep.rw.s_wsum);
            if (tid == 0) {
                s_lo_sc[r] = lo_sc;
                s_lo_su[r] = lo_su;
            }
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
            if (tid == 0) {
                s_lo_sc[r] = 0.0f;
                s_lo_su[r] = 0u;
            }
        }
        __syncthreads();
    }

    // Phase 2: 1-Pass shared-weight GEMV across all R rows with 0-VGPR ping-pong 2-deep prefetch.
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int loff = sub32 * 128 + l128;
    const int k4 = tid & 3;
    unsigned int aA0 = 0u, aB0 = 0u, aA1 = 0u, aB1 = 0u;
    unsigned int aA2 = 0u, aB2 = 0u, aA3 = 0u, aB3 = 0u;
    unsigned int aA4 = 0u, aB4 = 0u, aA5 = 0u, aB5 = 0u;
    unsigned int aA6 = 0u, aB6 = 0u, aA7 = 0u, aB7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const size_t step_c = 32u * size_t(k128) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 32 + k4;
                dp_u4_row(wA, buf.s_lo + 0 * 64 + off, aA0);
                dp_u4_row(wA, buf.s_lo + 1 * 64 + off, aA1);
                if constexpr (R >= 3) dp_u4_row(wA, buf.s_lo + 2 * 64 + off, aA2);
                if constexpr (R >= 4) dp_u4_row(wA, buf.s_lo + 3 * 64 + off, aA3);
                if constexpr (R >= 5) dp_u4_row(wA, buf.s_lo + 4 * 64 + off, aA4);
                if constexpr (R >= 6) dp_u4_row(wA, buf.s_lo + 5 * 64 + off, aA5);
                if constexpr (R >= 7) dp_u4_row(wA, buf.s_lo + 6 * 64 + off, aA6);
                if constexpr (R >= 8) dp_u4_row(wA, buf.s_lo + 7 * 64 + off, aA7);
                if (kt + 1 < k128) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                dp_u4_row(wB, buf.s_lo + 0 * 64 + off, aB0);
                dp_u4_row(wB, buf.s_lo + 1 * 64 + off, aB1);
                if constexpr (R >= 3) dp_u4_row(wB, buf.s_lo + 2 * 64 + off, aB2);
                if constexpr (R >= 4) dp_u4_row(wB, buf.s_lo + 3 * 64 + off, aB3);
                if constexpr (R >= 5) dp_u4_row(wB, buf.s_lo + 4 * 64 + off, aB4);
                if constexpr (R >= 6) dp_u4_row(wB, buf.s_lo + 5 * 64 + off, aB5);
                if constexpr (R >= 7) dp_u4_row(wB, buf.s_lo + 6 * 64 + off, aB6);
                if constexpr (R >= 8) dp_u4_row(wB, buf.s_lo + 7 * 64 + off, aB7);
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const size_t step_c = 32u * size_t(k64) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 16 + k4;
                dp_u8_row(wA, buf.s_lo + 0 * 64 + off, aA0);
                dp_u8_row(wA, buf.s_lo + 1 * 64 + off, aA1);
                if constexpr (R >= 3) dp_u8_row(wA, buf.s_lo + 2 * 64 + off, aA2);
                if constexpr (R >= 4) dp_u8_row(wA, buf.s_lo + 3 * 64 + off, aA3);
                if constexpr (R >= 5) dp_u8_row(wA, buf.s_lo + 4 * 64 + off, aA4);
                if constexpr (R >= 6) dp_u8_row(wA, buf.s_lo + 5 * 64 + off, aA5);
                if constexpr (R >= 7) dp_u8_row(wA, buf.s_lo + 6 * 64 + off, aA6);
                if constexpr (R >= 8) dp_u8_row(wA, buf.s_lo + 7 * 64 + off, aA7);
                if (kt + 1 < k64) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                dp_u8_row(wB, buf.s_lo + 0 * 64 + off, aB0);
                dp_u8_row(wB, buf.s_lo + 1 * 64 + off, aB1);
                if constexpr (R >= 3) dp_u8_row(wB, buf.s_lo + 2 * 64 + off, aB2);
                if constexpr (R >= 4) dp_u8_row(wB, buf.s_lo + 3 * 64 + off, aB3);
                if constexpr (R >= 5) dp_u8_row(wB, buf.s_lo + 4 * 64 + off, aB4);
                if constexpr (R >= 6) dp_u8_row(wB, buf.s_lo + 5 * 64 + off, aB5);
                if constexpr (R >= 7) dp_u8_row(wB, buf.s_lo + 6 * 64 + off, aB6);
                if constexpr (R >= 8) dp_u8_row(wB, buf.s_lo + 7 * 64 + off, aB7);
            }
        }
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(aA0); shfl4(aB0);
    shfl4(aA1); shfl4(aB1);
    if constexpr (R >= 3) { shfl4(aA2); shfl4(aB2); }
    if constexpr (R >= 4) { shfl4(aA3); shfl4(aB3); }
    if constexpr (R >= 5) { shfl4(aA4); shfl4(aB4); }
    if constexpr (R >= 6) { shfl4(aA5); shfl4(aB5); }
    if constexpr (R >= 7) { shfl4(aA6); shfl4(aB6); }
    if constexpr (R >= 8) { shfl4(aA7); shfl4(aB7); }

    // Convergent WAR barrier: all warps finish reading buf.s_lo before Phase 3 writes union-aliased buf.s_mix!
    __syncthreads();

    // Phase 3: Share 1 load of wu_sums/wu_scales across all R rows, then half-exchange via buf.s_mix[R*32].
    const int row32 = l128 >> 2;
    const int d = b32 * 32 + row32;
    float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;
    float mh4 = 0.0f, mh5 = 0.0f, mh6 = 0.0f, mh7 = 0.0f;
    if (k4 == 0) {
        const int cA = half * 2;
        const int cB = half * 2 + 1;
        const int mrA = cA * 2048 + d;
        const int mrB = cB * 2048 + d;
        const uint32_t wu_suA = wu_sums[mrA];
        const uint32_t wu_suB = wu_sums[mrB];
        const float wu_scA = wu_scales[mrA];
        const float wu_scB = wu_scales[mrB];

        auto finish_row = [&](int r, uint32_t dotA, uint32_t dotB) -> float {
            if (r >= m_rows) return 0.0f;
            const int row = row_base + r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            float mix_half = 0.0f;
            int32_t sdA, sdB;
            if constexpr (IS_U4_UP) {
                sdA = int32_t(dotA - (wu_suA << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                sdB = int32_t(dotB - (wu_suB << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sdA = int32_t(dotA - ((wu_suA + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                sdB = int32_t(dotB - ((wu_suB + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gateA = float(sdA) * (wu_scA * lo_sc);
            const float xvA = gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)];
            mix_half = fmaf(xvA, 1.0f / (1.0f + __expf(-gateA)), mix_half);
            const float gateB = float(sdB) * (wu_scB * lo_sc);
            const float xvB = gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)];
            mix_half = fmaf(xvB, 1.0f / (1.0f + __expf(-gateB)), mix_half);
            if (half == 1) buf.s_mix[r * 32 + row32] = mix_half;
            return mix_half;
        };

        mh0 = finish_row(0, aA0, aB0);
        mh1 = finish_row(1, aA1, aB1);
        if constexpr (R >= 3) mh2 = finish_row(2, aA2, aB2);
        if constexpr (R >= 4) mh3 = finish_row(3, aA3, aB3);
        if constexpr (R >= 5) mh4 = finish_row(4, aA4, aB4);
        if constexpr (R >= 6) mh5 = finish_row(5, aA5, aB5);
        if constexpr (R >= 7) mh6 = finish_row(6, aA6, aB6);
        if constexpr (R >= 8) mh7 = finish_row(7, aA7, aB7);
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
        if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
        if constexpr (R >= 3) if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
        if constexpr (R >= 4) if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
        if constexpr (R >= 5) if (4 < m_rows) out_mixed[size_t(row_base + 4) * 2048u + size_t(d)] = (mh4 + buf.s_mix[4 * 32 + row32]) * 0.25f;
        if constexpr (R >= 6) if (5 < m_rows) out_mixed[size_t(row_base + 5) * 2048u + size_t(d)] = (mh5 + buf.s_mix[5 * 32 + row32]) * 0.25f;
        if constexpr (R >= 7) if (6 < m_rows) out_mixed[size_t(row_base + 6) * 2048u + size_t(d)] = (mh6 + buf.s_mix[6 * 32 + row32]) * 0.25f;
        if constexpr (R >= 8) if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)] = (mh7 + buf.s_mix[7 * 32 + row32]) * 0.25f;
    }
}

// ============================================================================

// ============================================================================
// Wave CDM-6A: High-Occupancy Zero-Redundancy GR_DOWN_R8 + 128-CTA GR_UP_R8
//   - GR_DOWN: 1x moe_combine + RMSNorm + quantize (dim3(4, rows) = 16/32 CTAs,
//     eliminating 17x redundant moe_combine/RMSNorm!) -> 1x w_down read across
//     all 4 or 8 rows (dim3((n_act+15)/16, 4, 1), full uint4 ping-pong, <=48 VGPR!).
//   - GR_UP: 1x parallel finish_lo_quant (dim3(rows, 1)) -> 128-CTA 4-stream-parallel
//     up_gate_mean (dim3(128, 1) = 100% of all 128 MPs active, half accumulators,
//     full uint4 ping-pong, <=56 VGPR, 0-ULP identical ((c0+c1)+(c2+c3))*0.25f!).
// ============================================================================
static bool imma_gr_prep_0shfl_enabled() noexcept {
    return false;
}

// Wave X90: Default-OFF fail-closed toggle for float4 LD_B128 vectorized GR NOQ down (136 CTA, 25V)
// & GR up f32magic v3 (128 CTA, float4 s_lo4[128]). Strictly 0-ULP vs NOQ_SMEM4K + GR_UP_F32M_V2.
static bool imma_gr_noq_vec4_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X100: Default-OFF fail-closed toggle for the standalone __ldg clone of the
// NOQ GR down vec4 kernel. Only the read-only activation/weight cache hints differ.
static bool imma_gr_down_ld128_cache_enabled() noexcept {
    return false;
}

// Wave X94 (Campaign 2A-PMAX): Default-OFF fail-closed toggle for GR_up partial_amax
// + 32-CTA 0-shfl fast_quant_pack_from_pmax + consumer 16-way x_part_sums epilogue (n_in=2048, rows=2).
static bool imma_gr_pmax_quant_enabled() noexcept {
    return false;
}

// Wave X100: Default-OFF fail-closed toggle for the vectorized-tail PMAX producer clone.
static bool imma_gr_pmax_tail_vec_enabled() noexcept {
    return false;
}

// Wave X107: Default-OFF fail-closed toggle for single-warp coalesced epilogue in 2xGR NOQ up (rows<=2, 0-ULP).
static bool imma_gr_up_opt_warp_enabled() noexcept {
    return false;
}

// Wave X112: Default-OFF fail-closed toggle for T97 U7 (gr_down_136_prescale + gr_up_128 U1+U2).
static bool imma_gr_down_prescale_r2_enabled() noexcept {
    return false;
}

// Wave X72: Default OFF + fail-closed 512-thread GR prep_norm_quant (1 float4/thread, <=128 B static SMEM, 0-atomic).
static bool imma_gr_prep_t512_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

union ImmaGrPrepRed256 {
    float s_f[256];
    uint32_t s_u[256];
};
struct ImmaGrPrepRedEmpty {};

__global__ void __launch_bounds__(64, 8)
imma_gr_moe_combine_only_kernel(const float* __restrict__ fo,
                                const float* __restrict__ sg,
                                const float* __restrict__ d_exp,
                                const float* __restrict__ w_moe,
                                float* __restrict__ comb_out,
                                int n_used) {
    const int chunk = int(blockIdx.x); // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..63
    const int idx0 = chunk * 128 + tid;
    const int idx1 = idx0 + 64;
    const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
    const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
    const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
    const float4* fo4 = reinterpret_cast<const float4*>(fo + row_off);
    float4 f0 = fo4[idx0];
    float4 f1 = fo4[idx1];
    f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
    f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
    if (n_used > 0) {
        const uint32_t first_u = uint32_t(r_idx * n_used);
        const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
        float4 d0 = d4_cur[idx0];
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = w_moe[size_t(first_u) + size_t(k)];
            const float4 d1 = d4_cur[idx1];
            f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
            f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            if (k + 1 < n_used) {
                d4_cur += 512u;
                d0 = d4_cur[idx0];
            }
            f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
            f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
        }
    }
    float4* co4 = reinterpret_cast<float4*>(comb_out + row_off);
    co4[idx0] = f0;
    co4[idx1] = f1;
}

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_kernel(float* __restrict__ r_io,
                               const float* __restrict__ block_out,
                               const float* __restrict__ fo,
                               const float* __restrict__ sg,
                               const float* __restrict__ d_exp,
                               const float* __restrict__ w_moe,
                               const float* __restrict__ prev_inj,
                               const float* __restrict__ w_norm,
                               const uint16_t* __restrict__ w_smooth,
                               float* __restrict__ gr_xn,
                               float* __restrict__ comb_out,
                               uint32_t* __restrict__ seg_u32,
                               float* __restrict__ seg_sc,
                               uint32_t* __restrict__ seg_su,
                               int n_used, float eps) {
    const int ks = int(blockIdx.x);   // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..255

    // Wave X3.5 (CF-06b) + Wave X7-C: 8-CTA gr_prep is contention-free; drops s_wm[16]+barrier (-64 B SMEM, -1 barrier)
    // and uses strict serial-fmaf 2-deep d_exp software prefetch (100% 0-ULP, preserves rbuf union for cdm9g).
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ typename std::conditional<ZERO_SHFL, ImmaGrPrepRed256, ImmaGrPrepRedEmpty>::type s_red;

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        if (n_used > 0) {
            // Wave X9-A: Staggered half-step prefetch (4 live float4s vs 6 -> 53V -> <=45V 3-Wave,
            // pointer advance +=512u eliminates 64-bit offset mul, strict serial fmaf = 100% 0-ULP!).
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d0 = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                const float4 d1 = d4_cur[256 + tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d0 = d4_cur[tid];
                }
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        if (ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    if constexpr (ZERO_SHFL) {
        s_red.s_f[tid] = ss0;
        __syncthreads();
        if (tid < 8) s_wrms[tid] = imma_tree32_sum_f(s_red.s_f + tid * 32);
        __syncthreads();
        s_red.s_f[tid] = ss1;
        __syncthreads();
        if (tid < 8) s_wrms[8 + tid] = imma_tree32_sum_f(s_red.s_f + tid * 32);
        __syncthreads();
    } else {
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
    }
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    {
        const float4 w0 = wn4[tid];
        f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
        f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    float amax;
    if constexpr (ZERO_SHFL) {
        amax = imma_block_max_256_smem(am, s_red.s_f, rbuf.wmax);
    } else {
        amax = imma_block_max_256_shfl(am, rbuf.wmax);
    }
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = pack4_u8_from_f4(f0, qinv, lsum);
        v_hi = pack4_u8_from_f4(f1, qinv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;
    uint32_t xsu;
    if constexpr (ZERO_SHFL) {
        xsu = imma_block_sum_u_256_smem(lsum, s_red.s_u, rbuf.wsum);
    } else {
        xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
    }
    if (tid == 0) {
        seg_sc[seg_idx] = xsc;
        seg_su[seg_idx] = xsu;
    }
}

// Wave X72: 512-thread GR prep_norm_quant (1 float4/thread, 16 warps, 128 B static SMEM, 0-atomic).
// Matches 256T s_wrms[0..15] warp ordering 1:1 for 0-ULP RMSNorm/quant parity; halves per-thread live float4s.
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(512, 2)
imma_gr_prep_norm_quant_t512_kernel(float* __restrict__ r_io,
                                    const float* __restrict__ block_out,
                                    const float* __restrict__ fo,
                                    const float* __restrict__ sg,
                                    const float* __restrict__ d_exp,
                                    const float* __restrict__ w_moe,
                                    const float* __restrict__ prev_inj,
                                    const float* __restrict__ w_norm,
                                    const uint16_t* __restrict__ w_smooth,
                                    float* __restrict__ gr_xn,
                                    float* __restrict__ comb_out,
                                    uint32_t* __restrict__ seg_u32,
                                    float* __restrict__ seg_sc,
                                    uint32_t* __restrict__ seg_su,
                                    int n_used, float eps) {
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..511

    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[16];
        uint32_t wsum[16];
    } rbuf;

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f.x *= sgv; f.y *= sgv; f.z *= sgv; f.w *= sgv;
        if (n_used > 0) {
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d_cur = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                float4 d_nxt = d_cur;
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d_nxt = d4_cur[tid];
                }
                f.x = fmaf(wk, d_cur.x, f.x);
                f.y = fmaf(wk, d_cur.y, f.y);
                f.z = fmaf(wk, d_cur.z, f.z);
                f.w = fmaf(wk, d_cur.w, f.w);
                d_cur = d_nxt;
            }
        }
        if (ks == 0 && comb_out) {
            reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u)[tid] = f;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        f = {fmaf(f.x, gw, r0.x), fmaf(f.y, gw, r0.y), fmaf(f.z, gw, r0.z), fmaf(f.w, gw, r0.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid];
        const float4 b0 = b4[tid];
        f = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f = r4[tid];
    }

    float ss = f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if ((tid & 31) == 0) {
        s_wrms[tid >> 5] = ss;
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    const float4 w0 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u)[tid];
    f = {(f.x * inv) * w0.x, (f.y * inv) * w0.y, (f.z * inv) * w0.z, (f.w * inv) * w0.w};
    reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f;
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        f = imma_apply_smooth_f4(f, smooth_s, tid);
    }

    const float am = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
    const float amax = imma_block_max_512_shfl(am, rbuf.wmax);
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    uint32_t v = 0x80808080u;
    if (amax > 0.0f) {
        v = pack4_u8_from_f4(f, qinv, lsum);
    } else {
        lsum = 4u * 128u;
    }
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    seg_u32[seg_idx * 512u + size_t(tid)] = v;
    const uint32_t xsu = imma_block_sum_u_512_shfl(lsum, rbuf.wsum);
    if (tid == 0) {
        seg_sc[seg_idx] = xsc;
        seg_su[seg_idx] = xsu;
    }
}

// Wave X22-C: Single-Launch 2-Half GR Prep for rows in [9..16] (grid=(4, rows), 64 CTAs for rows=16).
// Identical 0-ULP math to imma_gr_prep_norm_quant_kernel; stores rows 0..7 in half 0 (slots 0..31)
// and rows 8..rows-1 in half 1 (slots 32..63) back-to-back so down_r8_2half reuses exact R=8 layout.
#if defined(__MUSA_BUILD__)
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_r16_kernel(float* __restrict__ r_io,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ fo,
                                   const float* __restrict__ sg,
                                   const float* __restrict__ d_exp,
                                   const float* __restrict__ w_moe,
                                   const float* __restrict__ prev_inj,
                                   const float* __restrict__ w_norm,
                                   const uint16_t* __restrict__ w_smooth,
                                   float* __restrict__ gr_xn,
                                   float* __restrict__ comb_out,
                                   uint32_t* __restrict__ seg_u32,
                                   float* __restrict__ seg_sc,
                                   uint32_t* __restrict__ seg_su,
                                   int n_used, float eps) {
    const int ks = int(blockIdx.x);   // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1 (rows in 9..16)
    const int tid = int(threadIdx.x);  // 0..255

    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    // Wave X30-B: 0-shfl SMEM scratch (+1024 B when ZERO_SHFL -> raw 1,120 B, 4-Cluster safe).
    __shared__ union {
        float s256[ZERO_SHFL ? 256 : 1];
        uint32_t u256[ZERO_SHFL ? 256 : 1];
    } s_red;

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        if (n_used > 0) {
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d0 = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                const float4 d1 = d4_cur[256 + tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d0 = d4_cur[tid];
                }
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        if (ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    if constexpr (ZERO_SHFL) {
        s_red.s256[tid] = ss0;
        __syncthreads();
        if (tid < 8) s_wrms[tid] = imma_tree32_sum_f(s_red.s256 + tid * 32);
        __syncthreads();
        s_red.s256[tid] = ss1;
        __syncthreads();
        if (tid < 8) s_wrms[8 + tid] = imma_tree32_sum_f(s_red.s256 + tid * 32);
        __syncthreads();
    } else {
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
    }
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    {
        const float4 w0 = wn4[tid];
        f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
        f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    float amax;
    if constexpr (ZERO_SHFL) {
        amax = imma_block_max_256_smem(am, s_red.s256, rbuf.wmax);
    } else {
        amax = imma_block_max_256_shfl(am, rbuf.wmax);
    }
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = pack4_u8_from_f4(f0, qinv, lsum);
        v_hi = pack4_u8_from_f4(f1, qinv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const int half = r_idx >> 3;
    const int rl = r_idx & 7;
    const size_t seg_idx = size_t(half) * 32u + size_t(ks) * 8u + size_t(rl);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;
    uint32_t xsu;
    if constexpr (ZERO_SHFL) {
        xsu = imma_block_sum_u_256_smem(lsum, s_red.u256, rbuf.wsum);
    } else {
        xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
    }
    if (tid == 0) {
        seg_sc[seg_idx] = xsc;
        seg_su[seg_idx] = xsu;
    }
}
#endif // defined(__MUSA_BUILD__)

template <int R, bool IS_U4, bool FULL_SMEM = false, bool SPLIT_SM = false, bool U2 = false, bool PF_META = false, bool EPI64 = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_rN_kernel(const uint4* __restrict__ w,
                                const uint32_t* __restrict__ seg_u32,
                                const float* __restrict__ seg_sc,
                                const uint32_t* __restrict__ seg_su,
                                float* __restrict__ partials,
                                int n_in, int n_out_padded, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[(FULL_SMEM && (R == 2 || R == 4) && !IS_U4) ? (R * 512) : 512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_a_sep[SPLIT_SM ? (R * 64) : 1];
    __shared__ unsigned int sr_w[64];

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    uint32_t xsu_pf0 = 0u, xsu_pf1 = 0u, xsu_pf2 = 0u, xsu_pf3 = 0u;
    float xsc_pf0 = 0.0f, xsc_pf1 = 0.0f, xsc_pf2 = 0.0f, xsc_pf3 = 0.0f;
    if constexpr (PF_META && R == 4 && !IS_U4) {
        if (tid < 16) {
            const size_t sc_b = size_t(ks) * 8u;
            xsu_pf0 = seg_su[sc_b + 0u]; xsc_pf0 = seg_sc[sc_b + 0u];
            xsu_pf1 = seg_su[sc_b + 1u]; xsc_pf1 = seg_sc[sc_b + 1u];
            xsu_pf2 = seg_su[sc_b + 2u]; xsc_pf2 = seg_sc[sc_b + 2u];
            xsu_pf3 = seg_su[sc_b + 3u]; xsc_pf3 = seg_sc[sc_b + 3u];
        }
    }
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
        } else if constexpr (R == 3 || R == 4) {
            const int ri = tid >> 7;        // 0..1
            const int wi = tid & 127;       // 0..127
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;        // 0..3
            const int wi = tid & 63;        // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) ? 512 : ((R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64));
    constexpr int kPasses = (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) ? 1 : ((R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8));

    if constexpr (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) {
        const uint4* seg_u4 = reinterpret_cast<const uint4*>(seg_base);
        uint4* sx_u4 = reinterpret_cast<uint4*>(sm.sx);
        const int r0 = tid >> 7;
        const int c0 = tid & 127;
        sx_u4[r0 * 128 + c0] = seg_u4[r0 * 128 + c0];
        if constexpr (R == 4) {
            sx_u4[(r0 + 2) * 128 + c0] = seg_u4[(r0 + 2) * 128 + c0];
        }
    } else {
        load_chunk(0);
    }
    __syncthreads();

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 4 for R=4, 2 for R=8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                } else if (p + 1 < kPasses) {
                    wp += size_t(k_p + k_sub - kt) * 256u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 8 for R=4, 4 for R=8
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = wp[0];
        if constexpr (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) {
            if constexpr (U2 && R == 4) {
#pragma unroll 2
                for (int kt = k_sub; kt < k64_seg; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k64_seg) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
            } else {
#pragma unroll 1
            for (int kt = k_sub; kt < k64_seg; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k64_seg) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                dp_u8_w(wv.y, xp0 + 4);
                dp_u8_w(wv.z, xp0 + 8);
                dp_u8_w(wv.w, xp0 + 12);
                wv = wv_nxt;
            }
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_p) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < kPasses) {
                        wp += size_t(k_p + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (!SPLIT_SM) { __syncthreads(); } // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    if constexpr (R == 3) { imma_reduce4_u32_smem(acc2, sm.sx); }
    imma_reduce4_u32_smem(wsum, sm.sx);

    unsigned int* sr_a_ptr = SPLIT_SM ? sr_a_sep : &sm.sr_a[0][0];
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sr_a_ptr[0 * 64 + rslot] = acc0;
        sr_a_ptr[1 * 64 + rslot] = acc1;
        if constexpr (R >= 3) {
            sr_a_ptr[2 * 64 + rslot] = acc2;
        }
        if constexpr (R >= 4) {
            sr_a_ptr[3 * 64 + rslot] = acc3;
        }
        if constexpr (R == 8) {
            sr_a_ptr[4 * 64 + rslot] = acc4;
            sr_a_ptr[5 * 64 + rslot] = acc5;
            sr_a_ptr[6 * 64 + rslot] = acc6;
            sr_a_ptr[7 * 64 + rslot] = acc7;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if constexpr (EPI64 && R == 4 && !IS_U4) {
        if (tid < 64) {
            const int c = tid & 15;
            const int ri = tid >> 4;
            const uint32_t ws_u = sr_w[c] + sr_w[16 + c] + sr_w[32 + c] + sr_w[48 + c];
            if (ri < rows) {
                const uint32_t dot_u = sr_a_ptr[ri * 64 + c] + sr_a_ptr[ri * 64 + 16 + c]
                                     + sr_a_ptr[ri * 64 + 32 + c] + sr_a_ptr[ri * 64 + 48 + c];
                const uint32_t xsu_r = seg_su[size_t(ks) * 8u + size_t(ri)];
                const float xsc_r = seg_sc[size_t(ks) * 8u + size_t(ri)];
                const int32_t sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + c)] =
                    float(sd) * xsc_r;
            }
        }
    } else if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sr_a_ptr[ri * 64 + tid] + sr_a_ptr[ri * 64 + 16 + tid]
                                     + sr_a_ptr[ri * 64 + 32 + tid] + sr_a_ptr[ri * 64 + 48 + tid];
                uint32_t xsu_r;
                float xsc_r;
                if constexpr (PF_META && R == 4 && !IS_U4) {
                    xsu_r = (ri == 0) ? xsu_pf0 : ((ri == 1) ? xsu_pf1 : ((ri == 2) ? xsu_pf2 : xsu_pf3));
                    xsc_r = (ri == 0) ? xsc_pf0 : ((ri == 1) ? xsc_pf1 : ((ri == 2) ? xsc_pf2 : xsc_pf3));
                } else {
                    xsu_r = seg_su[sc_base + size_t(ri)];
                    xsc_r = seg_sc[sc_base + size_t(ri)];
                }
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * xsc_r;
            }
        }
    }
}

// Wave X22-C: Single-Launch 2-Half GR Down Prequant for rows in [9..16] (grid=((n_act+15)/16, 4), 256T).
// Runs an unrolled-1 outer 2-half loop reusing the exact R=8 8-accumulator / 2,304 B 4-Cluster SMEM body
// so half 1 hits L1/SLC-hot weight tiles (32 KiB U8 / 16 KiB U4 per CTA) with 0-ULP equivalence & 0 __shfl.
#if defined(__MUSA_BUILD__)
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r8_2half_kernel(const uint4* __restrict__ w,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const uint32_t* __restrict__ seg_su,
                                      float* __restrict__ partials,
                                      int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[8][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    static_assert(sizeof(sm) + sizeof(sr_w) <= 2560u,
                  "gr_down_prequant_r8_2half raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    constexpr int kStride = 64;
    constexpr int kPasses = 8;

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
        if (h_rows <= 0) break;
        if (half > 0) __syncthreads(); // WAR barrier: retire sm.sr_a / sr_w before next half load_chunk(0)

        const size_t sc_base = size_t(half) * 32u + size_t(ks) * 8u;
        const uint32_t* seg_base = seg_u32 + sc_base * 512u;
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        unsigned int wsum = 0u;

        auto load_chunk = [&](int p) {
            const int ri = tid >> 6;        // 0..3
            const int wi = tid & 63;        // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < h_rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < h_rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        };

        load_chunk(0);
        __syncthreads();

        if constexpr (IS_U4) {
            const int k128 = n_in >> 7;
            const int k128_seg = k128 >> 2;
            const int k_p = k128_seg / kPasses;
            const int kt_beg = ks * k128_seg;
            const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + k_sub) * 256u;
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
                wsum = __dp4a(lo, 0x01010101u, wsum);
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
                acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
                wsum = __dp4a(hi, 0x01010101u, wsum);
            };
            uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_p) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < kPasses) {
                        wp += size_t(k_p + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_w(wv.x, xp0 + 0);
                    dp_u4_w(wv.y, xp0 + 8);
                    dp_u4_w(wv.z, xp0 + 16);
                    dp_u4_w(wv.w, xp0 + 24);
                    wv = wv_nxt;
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }
        } else {
            const int k64 = n_in >> 6;
            const int k64_seg = k64 >> 2;
            const int k_p = k64_seg / kPasses;
            const int kt_beg = ks * k64_seg;
            const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + k_sub) * 256u;
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
                acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
                wsum = __dp4a(ww, 0x01010101u, wsum);
            };
            uint4 wv = wp[0];
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_p) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < kPasses) {
                        wp += size_t(k_p + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }
        }

        __syncthreads();
        imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
        imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
        imma_reduce4_u32_smem(wsum, sm.sx);

        if (k4 == 0) {
            const int rslot = k_sub * 16 + (lane64 >> 2);
            sm.sr_a[0][rslot] = acc0;
            sm.sr_a[1][rslot] = acc1;
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
            sm.sr_a[4][rslot] = acc4;
            sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6;
            sm.sr_a[7][rslot] = acc7;
            sr_w[rslot] = wsum;
        }
        __syncthreads();
        if (tid < 16) {
            const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < h_rows) {
                    const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                         + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                    const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    partials[(size_t(r_base + ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                        float(sd) * seg_sc[sc_base + size_t(ri)];
                }
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X23-A + Wave X25-A: 0-Loop 4-Cluster 2-Half Grid GR Down Prequant for rows in [9..16] (256T).
// Adjacent CTAs (2*sub_g, 2*sub_g+1) map to (half=0, half=1) on the exact same weight tile so L1/SLC coalesces
// concurrent weight reads. Wave X25-A parks (half, sub_g, ks, h_rows) in __shared__ volatile int s_ep[4] (16 B)
// so all 9 cross-K-loop scalar/pointer VGPRs die before the K-loop (U8 50 -> <=44, U4 53 -> <=47, 4-Cluster, 0-ULP).
#if defined(__MUSA_BUILD__)
template <bool IS_U4, bool PIGGYBACK_INJ = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r8_2half_grid_kernel(const uint4* __restrict__ w,
                                           const uint32_t* __restrict__ seg_u32,
                                           const float* __restrict__ seg_sc,
                                           const uint32_t* __restrict__ seg_su,
                                           float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows,
                                           const uint4* __restrict__ w_inj = nullptr,
                                           const uint32_t* __restrict__ seg_u32_inj = nullptr,
                                           int n_in_inj = 0) {
    const int half = int(blockIdx.x) & 1;
    const int sub_g = int(blockIdx.x) >> 1;
    const int ks = int(blockIdx.y);
    const int r_base = half * 8;
    const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
    if (h_rows <= 0) return;

    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[8][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ volatile int s_ep[4];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_ep) <= 2560u,
                  "gr_down_prequant_r8_2half_grid raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    constexpr int kStride = 64;
    constexpr int kPasses = 8;

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    if (tid == 0) {
        s_ep[0] = half;
        s_ep[1] = sub_g;
        s_ep[2] = ks;
        s_ep[3] = h_rows;
    }
    {
        const uint32_t* seg0 = seg_u32 + (size_t(half) * 32u + size_t(ks) * 8u) * 512u;
        const int ri = tid >> 6;        // 0..3
        const int wi = tid & 63;        // 0..63
        sm.sx[ri * 64 + wi]       = (ri < h_rows)     ? seg0[size_t(ri) * 512u + size_t(wi)]     : 0x80808080u;
        sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < h_rows) ? seg0[size_t(ri + 4) * 512u + size_t(wi)] : 0x80808080u;
    }
    __syncthreads();

    auto load_chunk = [&](int p) {
        const int ep_half = s_ep[0];
        const int ep_ks = s_ep[2];
        const int ep_h_rows = s_ep[3];
        const uint32_t* seg_base = seg_u32 + (size_t(ep_half) * 32u + size_t(ep_ks) * 8u) * 512u;
        const int ri = tid >> 6;        // 0..3
        const int wi = tid & 63;        // 0..63
        const int off = p * 64 + wi;
        sm.sx[ri * 64 + wi]       = (ri < ep_h_rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
        sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < ep_h_rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
            acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
            acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
            acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
            acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
            acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
            acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                } else if (p + 1 < kPasses) {
                    wp += size_t(k_p + k_sub - kt) * 256u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
            acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
            acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
            acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = wp[0];
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                } else if (p + 1 < kPasses) {
                    wp += size_t(k_p + k_sub - kt) * 256u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                dp_u8_w(wv.y, xp0 + 4);
                dp_u8_w(wv.z, xp0 + 8);
                dp_u8_w(wv.w, xp0 + 12);
                wv = wv_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = tid >> 2;
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        sm.sr_a[2][rslot] = acc2;
        sm.sr_a[3][rslot] = acc3;
        sm.sr_a[4][rslot] = acc4;
        sm.sr_a[5][rslot] = acc5;
        sm.sr_a[6][rslot] = acc6;
        sm.sr_a[7][rslot] = acc7;
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const int ep_half = s_ep[0];
        const int ep_sub_g = s_ep[1];
        const int ep_ks = s_ep[2];
        const int ep_h_rows = s_ep[3];
        const int ep_r_base = ep_half * 8;
        const size_t ep_sc_base = size_t(ep_half) * 32u + size_t(ep_ks) * 8u;
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            if (ri < ep_h_rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = seg_su[ep_sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ep_r_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] =
                    float(sd) * seg_sc[ep_sc_base + size_t(ri)];
            }
        }
    }
    // Wave X33-E: Post-epilogue CTA-uniform piggyback of the 4 fused out_inj columns (sub_g < 4 -> 1 col/CTA),
    // eliminating the 8-CTA 2nd wave tail (136 -> 128 CTAs) with +0 B SMEM, V<=44 (4-Cluster), strict 0-ULP.
    if constexpr (PIGGYBACK_INJ) {
        const int ep_sub_g_i = s_ep[1];
        if (ep_sub_g_i < 4) {
            const int inj_row_base = (int(gridDim.x) >> 1) * 16;
            unsigned int i_acc0 = 0u, i_acc1 = 0u, i_acc2 = 0u, i_acc3 = 0u;
            unsigned int i_acc4 = 0u, i_acc5 = 0u, i_acc6 = 0u, i_acc7 = 0u;
            unsigned int i_wsum = 0u;
            {
                const int ep_half_i = s_ep[0];
                const int ep_ks_i = s_ep[2];
                const int ep_h_rows_i = s_ep[3];
                const int b64_i = inj_row_base >> 6;
                const int sub_i = (inj_row_base >> 4) & 3;
                const int kt_init = tid >> 2;
                const uint32_t* seg_i = seg_u32_inj + (size_t(ep_half_i) * 32u + size_t(ep_ks_i) * 8u) * 512u;
                if constexpr (IS_U4) {
                    const int k128_i = n_in_inj >> 7;
                    const int k128_seg_i = k128_i >> 2;
                    if (kt_init < k128_seg_i) {
                        const uint4* wpi = w_inj + (size_t(b64_i) * size_t(k128_i) * 4u + size_t(sub_i)) * 64u
                                         + size_t(ep_sub_g_i * 4 + k4)
                                         + size_t(ep_ks_i * k128_seg_i + kt_init) * 256u;
                        const uint4 wv = wpi[0];
                        const int xoff_base = kt_init * 32 + k4;
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi) {
                            const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
#pragma unroll 1
                            for (int nib = 0; nib < 2; ++nib) {
                                const uint32_t wn = (nib == 0) ? (ww & 0x0F0F0F0Fu) : ((ww >> 4) & 0x0F0F0F0Fu);
                                const uint32_t* xp = seg_i + size_t(xoff_base + wi * 8 + nib * 4);
                                i_acc0 = __dp4a(wn, (0 < ep_h_rows_i) ? xp[0 * 512] : 0x80808080u, i_acc0);
                                i_acc1 = __dp4a(wn, (1 < ep_h_rows_i) ? xp[1 * 512] : 0x80808080u, i_acc1);
                                i_acc2 = __dp4a(wn, (2 < ep_h_rows_i) ? xp[2 * 512] : 0x80808080u, i_acc2);
                                i_acc3 = __dp4a(wn, (3 < ep_h_rows_i) ? xp[3 * 512] : 0x80808080u, i_acc3);
                                i_acc4 = __dp4a(wn, (4 < ep_h_rows_i) ? xp[4 * 512] : 0x80808080u, i_acc4);
                                i_acc5 = __dp4a(wn, (5 < ep_h_rows_i) ? xp[5 * 512] : 0x80808080u, i_acc5);
                                i_acc6 = __dp4a(wn, (6 < ep_h_rows_i) ? xp[6 * 512] : 0x80808080u, i_acc6);
                                i_acc7 = __dp4a(wn, (7 < ep_h_rows_i) ? xp[7 * 512] : 0x80808080u, i_acc7);
                                i_wsum = __dp4a(wn, 0x01010101u, i_wsum);
                            }
                        }
                    }
                } else {
                    const int k64_i = n_in_inj >> 6;
                    const int k64_seg_i = k64_i >> 2;
                    if (kt_init < k64_seg_i) {
                        const uint4* wpi = w_inj + (size_t(b64_i) * size_t(k64_i) * 4u + size_t(sub_i)) * 64u
                                         + size_t(ep_sub_g_i * 4 + k4)
                                         + size_t(ep_ks_i * k64_seg_i + kt_init) * 256u;
                        const uint4 wv = wpi[0];
                        const int xoff_base = kt_init * 16 + k4;
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi) {
                            const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
                            const uint32_t* xp = seg_i + size_t(xoff_base + wi * 4);
                            i_acc0 = __dp4a(ww, (0 < ep_h_rows_i) ? xp[0 * 512] : 0x80808080u, i_acc0);
                            i_acc1 = __dp4a(ww, (1 < ep_h_rows_i) ? xp[1 * 512] : 0x80808080u, i_acc1);
                            i_acc2 = __dp4a(ww, (2 < ep_h_rows_i) ? xp[2 * 512] : 0x80808080u, i_acc2);
                            i_acc3 = __dp4a(ww, (3 < ep_h_rows_i) ? xp[3 * 512] : 0x80808080u, i_acc3);
                            i_acc4 = __dp4a(ww, (4 < ep_h_rows_i) ? xp[4 * 512] : 0x80808080u, i_acc4);
                            i_acc5 = __dp4a(ww, (5 < ep_h_rows_i) ? xp[5 * 512] : 0x80808080u, i_acc5);
                            i_acc6 = __dp4a(ww, (6 < ep_h_rows_i) ? xp[6 * 512] : 0x80808080u, i_acc6);
                            i_acc7 = __dp4a(ww, (7 < ep_h_rows_i) ? xp[7 * 512] : 0x80808080u, i_acc7);
                            i_wsum = __dp4a(ww, 0x01010101u, i_wsum);
                        }
                    }
                }
            }
            __syncthreads();
            imma_reduce4_u32_pair_smem(i_acc0, i_acc1, sm.sx);
            imma_reduce4_u32_pair_smem(i_acc2, i_acc3, sm.sx);
            imma_reduce4_u32_pair_smem(i_acc4, i_acc5, sm.sx);
            imma_reduce4_u32_pair_smem(i_acc6, i_acc7, sm.sx);
            imma_reduce4_u32_smem(i_wsum, sm.sx);
            if (k4 == 0) {
                const int rslot = tid >> 2;
                sm.sr_a[0][rslot] = i_acc0;
                sm.sr_a[1][rslot] = i_acc1;
                sm.sr_a[2][rslot] = i_acc2;
                sm.sr_a[3][rslot] = i_acc3;
                sm.sr_a[4][rslot] = i_acc4;
                sm.sr_a[5][rslot] = i_acc5;
                sm.sr_a[6][rslot] = i_acc6;
                sm.sr_a[7][rslot] = i_acc7;
                sr_w[rslot] = i_wsum;
            }
            __syncthreads();
            if (tid < 8) {
                const int ri = tid;
                const int ep_h_rows2 = s_ep[3];
                if (ri < ep_h_rows2) {
                    const int ep_half2 = s_ep[0];
                    const int ep_sub_g2 = s_ep[1];
                    const int ep_ks2 = s_ep[2];
                    const size_t ep_sc_base = size_t(ep_half2) * 32u + size_t(ep_ks2) * 8u;
                    uint32_t dot_u = 0u;
                    uint32_t ws_u = 0u;
#pragma unroll 1
                    for (int s = 0; s < 64; ++s) {
                        dot_u += sm.sr_a[ri][s];
                        ws_u += sr_w[s];
                    }
                    const uint32_t xsu_r = seg_su[ep_sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    partials[(size_t(ep_half2 * 8 + ri) * 4u + size_t(ep_ks2)) * size_t(n_out_padded)
                             + size_t(inj_row_base + ep_sub_g2)] =
                        float(sd) * seg_sc[ep_sc_base + size_t(ri)];
                }
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X25-A: 8-CTA 16-way L1-direct GR Down Fused Out-Inj4 Kernel (grid=(2, 4), 256T, 0-ULP, 0 __shfl, 0 atomic).
// Eliminates the 8-CTA 2nd wave tail on down_grid (136 -> 128 CTAs = 1.000 full 4-Cluster wave for hc_lr=256).
// 16 groups of k_sub = tid >> 4 x 16 lanes (col4 = lane16 >> 2, k4 = lane16 & 3) run 1 iter (U4) / 2 iters (U8).
#if defined(__MUSA_BUILD__)
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_inj4_r8_2half_kernel(const uint4* __restrict__ w,
                                  const uint32_t* __restrict__ seg_u32,
                                  const float* __restrict__ seg_sc,
                                  const uint32_t* __restrict__ seg_su,
                                  float* __restrict__ partials,
                                  int n_in, int n_out_padded, int hc_lr, int rows) {
    const int half = int(blockIdx.x) & 1;
    const int ks = int(blockIdx.y);
    const int r_base = half * 8;
    const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
    if (h_rows <= 0) return;

    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 4;        // 0..15
    const int lane16 = tid & 15;       // 0..15 (col4 = lane16 >> 2, k4 = lane16 & 3)
    const int col4 = lane16 >> 2;      // 0..3
    const int k4 = lane16 & 3;         // 0..3
    const int b64 = hc_lr >> 6;
    const int sub = (hc_lr >> 4) & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[8][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ volatile int s_ep[4];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_ep) <= 2560u,
                  "gr_down_inj4_r8_2half raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    if (tid == 0) {
        s_ep[0] = half;
        s_ep[1] = ks;
        s_ep[2] = h_rows;
        s_ep[3] = 0;
    }
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const uint4* wp_base = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane16)
                                 + size_t(ks * k128_seg) * 256u;
#pragma unroll 1
        for (int kt = k_sub; kt < k128_seg; kt += 16) {
            const uint4 wv = wp_base[size_t(kt) * 256u];
            const int xoff_base = kt * 32 + k4;
#pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
#pragma unroll 1
                for (int nib = 0; nib < 2; ++nib) {
                    const uint32_t wn = (nib == 0) ? (ww & 0x0F0F0F0Fu) : ((ww >> 4) & 0x0F0F0F0Fu);
                    const int hr = s_ep[2];
                    const uint32_t* xp = seg_u32
                        + (size_t(s_ep[0]) * 32u + size_t(s_ep[1]) * 8u) * 512u
                        + size_t(xoff_base + wi * 8 + nib * 4);
                    acc0 = __dp4a(wn, (0 < hr) ? xp[0 * 512] : 0x80808080u, acc0);
                    acc1 = __dp4a(wn, (1 < hr) ? xp[1 * 512] : 0x80808080u, acc1);
                    acc2 = __dp4a(wn, (2 < hr) ? xp[2 * 512] : 0x80808080u, acc2);
                    acc3 = __dp4a(wn, (3 < hr) ? xp[3 * 512] : 0x80808080u, acc3);
                    acc4 = __dp4a(wn, (4 < hr) ? xp[4 * 512] : 0x80808080u, acc4);
                    acc5 = __dp4a(wn, (5 < hr) ? xp[5 * 512] : 0x80808080u, acc5);
                    acc6 = __dp4a(wn, (6 < hr) ? xp[6 * 512] : 0x80808080u, acc6);
                    acc7 = __dp4a(wn, (7 < hr) ? xp[7 * 512] : 0x80808080u, acc7);
                    wsum = __dp4a(wn, 0x01010101u, wsum);
                }
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const uint4* wp_base = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane16)
                                 + size_t(ks * k64_seg) * 256u;
#pragma unroll 1
        for (int kt = k_sub; kt < k64_seg; kt += 16) {
            const uint4 wv = wp_base[size_t(kt) * 256u];
            const int xoff_base = kt * 16 + k4;
#pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
                const int hr = s_ep[2];
                const uint32_t* xp = seg_u32
                    + (size_t(s_ep[0]) * 32u + size_t(s_ep[1]) * 8u) * 512u
                    + size_t(xoff_base + wi * 4);
                acc0 = __dp4a(ww, (0 < hr) ? xp[0 * 512] : 0x80808080u, acc0);
                acc1 = __dp4a(ww, (1 < hr) ? xp[1 * 512] : 0x80808080u, acc1);
                acc2 = __dp4a(ww, (2 < hr) ? xp[2 * 512] : 0x80808080u, acc2);
                acc3 = __dp4a(ww, (3 < hr) ? xp[3 * 512] : 0x80808080u, acc3);
                acc4 = __dp4a(ww, (4 < hr) ? xp[4 * 512] : 0x80808080u, acc4);
                acc5 = __dp4a(ww, (5 < hr) ? xp[5 * 512] : 0x80808080u, acc5);
                acc6 = __dp4a(ww, (6 < hr) ? xp[6 * 512] : 0x80808080u, acc6);
                acc7 = __dp4a(ww, (7 < hr) ? xp[7 * 512] : 0x80808080u, acc7);
                wsum = __dp4a(ww, 0x01010101u, wsum);
            }
        }
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 4 + col4;
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        sm.sr_a[2][rslot] = acc2;
        sm.sr_a[3][rslot] = acc3;
        sm.sr_a[4][rslot] = acc4;
        sm.sr_a[5][rslot] = acc5;
        sm.sr_a[6][rslot] = acc6;
        sm.sr_a[7][rslot] = acc7;
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 4) {
        const int ep_half = s_ep[0];
        const int ep_ks = s_ep[1];
        const int ep_h_rows = s_ep[2];
        const int ep_r_base = ep_half * 8;
        const size_t ep_sc_base = size_t(ep_half) * 32u + size_t(ep_ks) * 8u;
        uint32_t ws_u = 0u;
#pragma unroll 1
        for (int ks16 = 0; ks16 < 16; ++ks16) {
            ws_u += sr_w[ks16 * 4 + tid];
        }
#pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            if (ri < ep_h_rows) {
                uint32_t dot_u = 0u;
#pragma unroll 1
                for (int ks16 = 0; ks16 < 16; ++ks16) {
                    dot_u += sm.sr_a[ri][ks16 * 4 + tid];
                }
                const uint32_t xsu_r = seg_su[ep_sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ep_r_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(hc_lr + tid)] =
                    float(sd) * seg_sc[ep_sc_base + size_t(ri)];
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X10-A Part A: Zero-Tail 64-CTA (hc_lr=256, 2.000 full waves) / 32-CTA (hc_lr=128, 1.000 full wave)
// GR Down Prequant kernel. Piggybacks the 4 fused out_inj rows (inj_row_base + 0..3) onto sub_g < 4 via
// SMEM accumulators sr_inj[R][16] + sr_inj_w[16] (+0 persistent VGPRs, +0 barriers, <3 KiB SMEM, 0-ULP).
template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_64cta_rN_kernel(const uint4* __restrict__ w,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const uint32_t* __restrict__ seg_su,
                                      float* __restrict__ partials,
                                      int n_in, int n_out_padded, int rows,
                                      int inj_row_base) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ unsigned int sr_inj[R][16];
    __shared__ unsigned int sr_inj_w[16];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2944u,
                  "gr_down_prequant_64cta raw SMEM must stay <= 2,944 B (< 3 KiB cliff)");

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);

    load_chunk(0);
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            sr_inj[ri][tid] = 0u;
        }
    }
    __syncthreads();

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 8 for R=2, 4 for R=4, 2 for R=8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                } else if (p + 1 < kPasses) {
                    wp += size_t(k_p + k_sub - kt) * 256u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k128) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u4 = [&](uint32_t ww, const uint32_t* xpi) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsum_i = __dp4a(lo, 0x01010101u, wsum_i);
                    wsum_i = __dp4a(hi, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        unsigned int ia = sr_inj[ri][slot16];
                        ia = __dp4a(lo, xpi[ri * kStride], ia);
                        ia = __dp4a(hi, xpi[ri * kStride + 4], ia);
                        sr_inj[ri][slot16] = ia;
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_inj_u4(wvi.x, xp0 + 0);
                    dp_inj_u4(wvi.y, xp0 + 8);
                    dp_inj_u4(wvi.z, xp0 + 16);
                    dp_inj_u4(wvi.w, xp0 + 24);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 16 for R=2, 8 for R=4, 4 for R=8
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = wp[0];
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                } else if (p + 1 < kPasses) {
                    wp += size_t(k_p + k_sub - kt) * 256u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                dp_u8_w(wv.y, xp0 + 4);
                dp_u8_w(wv.z, xp0 + 8);
                dp_u8_w(wv.w, xp0 + 12);
                wv = wv_nxt;
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k64) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u8 = [&](uint32_t ww, const uint32_t* xpi) {
                    wsum_i = __dp4a(ww, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        sr_inj[ri][slot16] = __dp4a(ww, xpi[ri * kStride], sr_inj[ri][slot16]);
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_inj_u8(wvi.x, xp0 + 0);
                    dp_inj_u8(wvi.y, xp0 + 4);
                    dp_inj_u8(wvi.z, xp0 + 8);
                    dp_inj_u8(wvi.w, xp0 + 12);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R >= 4) {
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
        }
        if constexpr (R == 8) {
            sm.sr_a[4][rslot] = acc4;
            sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6;
            sm.sr_a[7][rslot] = acc7;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * seg_sc[sc_base + size_t(ri)];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += sr_inj_w[s];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += sr_inj[ri][s];
                const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * seg_sc[sc_base + size_t(ri)];
            }
        }
    }
}

// Wave X10-C1 split (VGPR relief): standalone 8-CTA prep for the R==2 split path.
// Byte-identical 0-ULP math to the retired in-kernel Phase 0 of
// imma_gr_fused_prep_down_64cta_rN_kernel (same reduce32 xor-tree, same amax/8-way-max,
// same lsum summaries, same pack4_u8_from_f4) but writes seg_* scratch instead of holding
// q_lo/q_hi registers across the down GEMV (they pushed the fused R2 instances to VGPR 75/79,
// over the 64-VGPR 2-Cluster cliff). grid=(4, rows); each CTA owns (ks, r_idx).
// WRITE_PREV: r_io read-only here; the deferred r_io update stays in finish_up (UPDATE_R),
// exactly as the fused kernel and the 3-launch fallback prep (WRITE_R_INPLACE=false under
// fused semantics). NOTE: fused Phase 0 wrote gr_xn only from sub_g==0 CTAs; here every
// (ks, r_idx) CTA writes its own stream exactly once -- same values, no cross-CTA race.
// VGPR of this kernel is NOT locally verified (no mcc on this host); see scope report.
template <bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_prep_r2_kernel(float* __restrict__ r_io,
                             const float* __restrict__ block_out,
                             const float* __restrict__ prev_inj,
                             const float* __restrict__ w_norm,
                             const uint16_t* __restrict__ w_smooth,
                             float* __restrict__ gr_xn,
                             uint32_t* __restrict__ seg_u32,
                             float* __restrict__ seg_sc,
                             uint32_t* __restrict__ seg_su,
                             float eps) {
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1 (rows==2 on the split path)
    const int tid = int(threadIdx.x);

    __shared__ union {
        float red_f[256];
        uint32_t red_u[256];
    } sm0;
    __shared__ union {
        float s_wrms[16];
        uint32_t s_wsum[16];
    } sr0;
    // R==2 static-SMEM ledger: sm0 1024B + sr0 64B = 1088B (<< 3072B hard gate).
    static_assert(sizeof(sm0) + sizeof(sr0) <= 2656u,
                  "gr_fused_prep_r2 raw SMEM exceeded budget");

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    const uint16_t* smooth_s = w_smooth ? (w_smooth + size_t(ks) * 2048u) : nullptr;

    auto reduce32_xor_tree_f = [](const float* p) -> float {
        const float s0a = (p[0] + p[16]) + (p[8] + p[24]);
        asm volatile("" ::: "memory");
        const float s0 = s0a + ((p[4] + p[20]) + (p[12] + p[28]));
        asm volatile("" ::: "memory");
        const float s1a = (p[2] + p[18]) + (p[10] + p[26]);
        asm volatile("" ::: "memory");
        const float s1 = s1a + ((p[6] + p[22]) + (p[14] + p[30]));
        asm volatile("" ::: "memory");
        const float s01 = s0 + s1;
        const float s2a = (p[1] + p[17]) + (p[9] + p[25]);
        asm volatile("" ::: "memory");
        const float s2 = s2a + ((p[5] + p[21]) + (p[13] + p[29]));
        asm volatile("" ::: "memory");
        const float s3a = (p[3] + p[19]) + (p[11] + p[27]);
        asm volatile("" ::: "memory");
        const float s3 = s3a + ((p[7] + p[23]) + (p[15] + p[31]));
        return s01 + (s2 + s3);
    };

    const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
    float4 f0 = r4[tid];
    float4 f1 = r4[256 + tid];
    if constexpr (WRITE_PREV) {
        const float pv = prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f;
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(pv);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-pv)));
#endif
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        {
            const float4 b0 = b4[tid];
            f0 = make_float4(fmaf(b0.x, gw, f0.x), fmaf(b0.y, gw, f0.y),
                             fmaf(b0.z, gw, f0.z), fmaf(b0.w, gw, f0.w));
        }
        asm volatile("" ::: "memory");
        {
            const float4 b1 = b4[256 + tid];
            f1 = make_float4(fmaf(b1.x, gw, f1.x), fmaf(b1.y, gw, f1.y),
                             fmaf(b1.z, gw, f1.z), fmaf(b1.w, gw, f1.w));
        }
    }
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    sm0.red_f[tid] = ss0;
    __syncthreads();
    if (tid < 8) sr0.s_wrms[tid] = reduce32_xor_tree_f(sm0.red_f + tid * 32);
    __syncthreads();
    sm0.red_f[tid] = ss1;
    __syncthreads();
    if (tid < 8) sr0.s_wrms[8 + tid] = reduce32_xor_tree_f(sm0.red_f + tid * 32);
    __syncthreads();
    float ss_tot = sr0.s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += sr0.s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    {
        const float4 w0 = wn4[tid];
        f0 = make_float4((f0.x * inv) * w0.x, (f0.y * inv) * w0.y,
                         (f0.z * inv) * w0.z, (f0.w * inv) * w0.w);
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = make_float4((f1.x * inv) * w1.x, (f1.y * inv) * w1.y,
                         (f1.z * inv) * w1.z, (f1.w * inv) * w1.w);
        reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }
    if (smooth_s) {
        f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
        f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    sm0.red_f[tid] = am;
    __syncthreads();
    if (tid < 8) {
        const float* wp_r = sm0.red_f + tid * 32;
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) m = fmaxf(m, wp_r[j]);
        sr0.s_wrms[tid] = m;
    }
    __syncthreads();
    const float amax = fmaxf(fmaxf(fmaxf(sr0.s_wrms[0], sr0.s_wrms[1]),
                                   fmaxf(sr0.s_wrms[2], sr0.s_wrms[3])),
                             fmaxf(fmaxf(sr0.s_wrms[4], sr0.s_wrms[5]),
                                   fmaxf(sr0.s_wrms[6], sr0.s_wrms[7])));
    uint32_t lsum = 0u;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        const float qinv = 127.0f / amax;
        v_lo = pack4_u8_from_f4(f0, qinv, lsum);
        v_hi = pack4_u8_from_f4(f1, qinv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;
    sm0.red_u[tid] = lsum;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* wp_u = sm0.red_u + tid * 32;
        uint32_t su = 0u;
#pragma unroll
        for (int j = 0; j < 32; ++j) su += wp_u[j];
        sr0.s_wsum[tid] = su;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t xsu = ((sr0.s_wsum[0] + sr0.s_wsum[1]) + (sr0.s_wsum[2] + sr0.s_wsum[3]))
                           + ((sr0.s_wsum[4] + sr0.s_wsum[5]) + (sr0.s_wsum[6] + sr0.s_wsum[7]));
        seg_sc[seg_idx] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        seg_su[seg_idx] = xsu;
    }
}

// Wave X10-C1: 64-CTA 0-shfl Down for DO_MOE=false (hc_ffn, 40x/beat, R==2 only), split from
// its former fused prep (Phase 0 now lives in imma_gr_fused_prep_r2_kernel above; VGPR relief).
// The R==4 instance is retired: its static SMEM totaled 4724B > 3072B hard limit (sx alone
// 1024 words = 4096B), so rows>=3 take the 3-launch fallback in imma_gr_64cta_fused_norm_down_and_up_gate_mean.
// Poka-yoke: r_io is strictly read-only when WRITE_PREV=true (WRITE_R_INPLACE=false) so sub_g==0
// and sub_g>0 NEVER race on r_io; deferred r_io update executes race-free in Launch 2 (finish_up).
template <int R, bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_prep_down_64cta_rN_kernel(const uint4* __restrict__ w,
                                        const uint32_t* __restrict__ seg_u32,
                                        const float* __restrict__ seg_sc,
                                        const uint32_t* __restrict__ seg_su,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, int rows,
                                        int inj_row_base) {
    static_assert(R == 2, "gr_fused_prep_down_64cta_rN_kernel: R==4 retired (SMEM 4724B > 3072B hard limit); rows>=3 use the 3-launch fallback");
    static_assert(!WRITE_PREV, "gr_fused_prep_down: prep moved to imma_gr_fused_prep_r2_kernel (VGPR relief)");
    if (rows <= 0) return;
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    constexpr int kSxWords = 512;
    __shared__ union {
        uint32_t sx[kSxWords];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ float s_xsc[R];
    __shared__ uint32_t s_xsu[R];
    __shared__ unsigned int sr_inj[R][16];
    __shared__ unsigned int sr_inj_w[16];
    // R==2 static-SMEM ledger: sm 2048B + sr_w 256B + s_xsc/s_xsu 16B + sr_inj 128B + sr_inj_w 64B = 2512B.
    // Hard gate is 3072B (<= 2656u budget kept); the retired R==4 instance totaled 4724B, hence banned above.
    // Phase 0 (prep) was split into imma_gr_fused_prep_r2_kernel: the quantized words are no
    // longer held in registers across the GEMV (VGPR relief, fused R2 was 75/79 > 64-VGPR cliff);
    // the seg_* scratch written by the prep kernel is the handoff (layout unchanged).
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2656u,
                  "gr_fused_prep_down_64cta raw SMEM exceeded budget");

    // Phase 0 (prep) was split into imma_gr_fused_prep_r2_kernel (VGPR relief); seg_* scratch
    // written by that kernel is the handoff. This kernel consumes it exactly like the sibling
    // imma_gr_down_prequant_64cta_rN_kernel (same seg layout, 0-ULP identical down math).
    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;

    // Stage Pass 0 (low half, 256 words per row) from seg_u32 scratch into sm.sx (verbatim
    // sibling load_chunk(0) for R==2) and zero out_inj SMEM accumulators.
    {
        const int off = tid;
        sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
        sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
    }
    if (tid < R) {
        s_xsc[tid] = (tid < rows) ? seg_sc[size_t(ks) * 8u + size_t(tid)] : 0.0f;
        s_xsu[tid] = (tid < rows) ? seg_su[size_t(ks) * 8u + size_t(tid)] : 2048u * 128u;
    }
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) sr_inj[ri][tid] = 0u;
    }
    __syncthreads();

    // Phase 1: 2-pass 64-CTA zero-tail GR Down GEMV + sub_g < 4 LPT out_inj piggyback.
    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.y, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.z, xp0 + 16);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.w, xp0 + 24);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k128) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u4 = [&](uint32_t ww, const uint32_t* xpi) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsum_i = __dp4a(lo, 0x01010101u, wsum_i);
                    wsum_i = __dp4a(hi, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        unsigned int ia = sr_inj[ri][slot16];
                        ia = __dp4a(lo, xpi[ri * kStride], ia);
                        ia = __dp4a(hi, xpi[ri * kStride + 4], ia);
                        sr_inj[ri][slot16] = ia;
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_inj_u4(wvi.x, xp0 + 0);
                    dp_inj_u4(wvi.y, xp0 + 8);
                    dp_inj_u4(wvi.z, xp0 + 16);
                    dp_inj_u4(wvi.w, xp0 + 24);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                {
                    const int off = (p + 1) * 256 + tid;
                    sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
                    sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
                }
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 16
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.y, xp0 + 4);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.z, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.w, xp0 + 12);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k64) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u8 = [&](uint32_t ww, const uint32_t* xpi) {
                    wsum_i = __dp4a(ww, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        sr_inj[ri][slot16] = __dp4a(ww, xpi[ri * kStride], sr_inj[ri][slot16]);
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_inj_u8(wvi.x, xp0 + 0);
                    dp_inj_u8(wvi.y, xp0 + 4);
                    dp_inj_u8(wvi.z, xp0 + 8);
                    dp_inj_u8(wvi.w, xp0 + 12);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                {
                    const int off = (p + 1) * 256 + tid;
                    sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
                    sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
                }
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R == 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R == 4) {
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * s_xsc[ri];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += sr_inj_w[s];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += sr_inj[ri][s];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * s_xsc[ri];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_kernel(const float* __restrict__ partials,
                               const float* __restrict__ wd_scales,
                               float down_out_scale, int down_n_pad,
                               float* __restrict__ gr_lo,
                               float* __restrict__ out_inj, bool fused_inj,
                               uint32_t* __restrict__ lo_u32,
                               float* __restrict__ lo_sc_out,
                               uint32_t* __restrict__ lo_su_out,
                               float up_out_scale, int hc_lr) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    // Wave X33-E: 0-shfl SMEM tree + s_b[256] byte pack eliminates all 13 MUTEX_LOCK_CLUSTER per launch
    // (V=22, SMEM=1332 B, 0 __shfl*, 0 reinterpret_cast, exact __expf, strict 0-ULP).
    __shared__ union {
        float s_f[256];
        uint32_t s_u[256];
    } rw;
    __shared__ union {
        float sw_f[8];
        uint32_t sw_u[8];
    } rsw;
    __shared__ uint8_t s_b[256];

    const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[3 * size_t(down_n_pad) + size_t(mr)];
        return sum4 * (wd_scales[mr] * down_out_scale);
    };
    if (fused_inj && out_inj && tid < 4) {
        out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
    }
    float y = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * 0.25f;
#if defined(__MUSA_ARCH__)
        y = v * herd::musa_math::sigmoidf_fast(v);
#else
        y = v / (1.0f + __expf(-v));
#endif
        if (gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }
    const float row_amax = imma_block_max_256_smem(fabsf(y), rw.s_f, rsw.sw_f);
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t u = 0u;
    if (tid < hc_lr) {
        u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
    }
    s_b[tid] = uint8_t(u & 0xFFu);
    __syncthreads();
    if (tid < (hc_lr >> 2)) {
        const int b = tid << 2;
        lo_u32[size_t(row) * 64u + size_t(tid)] =
            uint32_t(s_b[b]) | (uint32_t(s_b[b + 1]) << 8) |
            (uint32_t(s_b[b + 2]) << 16) | (uint32_t(s_b[b + 3]) << 24);
    }
    const uint32_t lo_su = imma_block_sum_u_256_smem(u, rw.s_u, rsw.sw_u);
    if (tid == 0) {
        lo_sc_out[row] = lo_sc;
        lo_su_out[row] = lo_su;
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                      const float* __restrict__ lo_sc_in,
                                      const uint32_t* __restrict__ lo_su_in,
                                      const uint4* __restrict__ w_up,
                                      const float* __restrict__ wu_scales,
                                      const uint32_t* __restrict__ wu_sums,
                                      const float* __restrict__ gr_xn,
                                      float* __restrict__ out_mixed,
                                      float* __restrict__ r_io,
                                      const float* __restrict__ prev_ao,
                                      const float* __restrict__ prev_inj,
                                      int hc_lr, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x); // 0..127 (128 CTAs = 100% of all 128 MPs!)
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3 (1 quarter per HC stream!)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 8 rows x 16 cols x 4 streams = 2,048 B
        uint32_t s_red[512];   // Wave X8-C: unified 512-word scratch enables pair_smem for R=2/4/8 (-2/-4 barriers, <=2112 B << 3 KiB)
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];

    // Load pre-quantized lo_u32 (SLC-hot 0.5-2 KiB) into SMEM
    if constexpr (R == 2) {
        if (tid < 128) {
            const int r = tid >> 6;
            buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
        }
    } else if constexpr (R == 3) {
        const int r0 = tid >> 7;
        const int r1 = r0 + 2;
        buf.s_lo[r0 * 64 + (tid & 63)] = (r0 < rows) ? lo_u32[r0 * 64 + (tid & 63)] : 0x80808080u;
        buf.s_lo[r1 * 64 + (tid & 63)] = (r1 < rows) ? lo_u32[r1 * 64 + (tid & 63)] : 0x80808080u;
    } else if constexpr (R == 4) {
        const int r = tid >> 6;
        buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
    } else {
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid] = (r0 < rows) ? lo_u32[tid] : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < rows) ? lo_u32[256 + tid] : 0x80808080u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }
    if constexpr (UPDATE_R) {
        // 256 threads = 4 streams x 16 cols x 4 rows (k4) -> zero SMEM needed!
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    } else if constexpr (R == 3) {
        unsigned int a2_zero = 0u;
        imma_reduce4_u32_pair_smem(a2, a2_zero, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 3) {
            store_stream(2, a2);
        }
        if constexpr (R >= 4) {
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X73: Parameterized 256/512-CTA GR up_gate_mean (default OFF via musa_gr_up_ctas).
// Preserves exact w_up layout (loff 0..255), 0-atomic, and 0-ULP reduction ordering.
static int imma_gr_up_ctas_mode() {
    return 128;
}

// Wave X76: Default-OFF fail-closed toggle for Zero-Finish GR Up via IEEE-754 FP32 Magic Unpack.
// Keeps down_136_t8 (4 KiB/CTA) untouched, skips imma_gr_finish_lo_quant_kernel completely,
// and reads 4-ks partials (8 KiB/CTA) directly inside up_128 with exact (nib - 8) FP32 unpack.
static bool imma_gr_up_f32magic_enabled() noexcept {
    return false;
}

static bool imma_gr_up_f32magic_qsim_enabled() noexcept {
    return false;
}

// Wave X78b: Revived Anti-Broadcast NOQ 3-Launch GR (default OFF + fail-closed).
// Skips amax + U8 quant in prep_t512 (writes FP32 gr_xn only), skips finish_lo_quant,
// reads gr_xn into 4 KiB SMEM (defeating GlobalL1CacheSupported=0 SLC repeat blowup!),
// and computes down+up via exact IEEE-754 FP32 magic unpack (0 quantization loss in GR!).
static bool imma_gr_noq_smem4k_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X81: Default-OFF fail-closed toggle for NOQ SMEM4K down kernel variants:
//   0 = legacy imma_gr_down_136_f32m_smem4k_r2_kernel (no prefetch, 4 passes)
//   1 = 2-deep register wv prefetch (keeps FP32 sx[1024] == 4,096 B, 0-ULP vs mode 0!)
//   2 = 2-pass FP16 sx (2,048 FP16 = 4,096 B, halves passes 4->2 & barriers 8->4, + 2-deep wv prefetch; non-0-ULP vs mode 0)
//   3 = 68-CTA 0-SMEM-K-loop register-reuse f32magic down (2 cols/thread, 2,048 B reduction SMEM, 0 pass barriers)
static int imma_gr_noq_down_v2_mode() noexcept {
    return 0;
}

// Wave X82: Default-OFF fail-closed toggle for Router 128CTA v2:
//   0 = legacy imma_u8_router_shgate_128cta_r2_kernel (sh_gate blocks 126 CTAs at barrier!)
//   1 = strict 0-ULP deferred sh_gate (126 CTAs skip sh_gate wait; sh_gate runs ONLY after rl_out write on blk<rows!)
static int imma_router_128cta_v2_mode() noexcept {
    return 0;
}

// Wave X83: Default-OFF fail-closed toggle for B=2 GDN seqs4_rN<2> specialization (cuts passes 4->2,
// drops wasted rows 2..3 and 1 redundant imma_reduce4_u32_pair_smem; 0-ULP).
static bool imma_gdn_seqs4_r2_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X88: Default-OFF fail-closed toggle for 128-CTA persistent 1-wave loops in:
//   - GDN qkv_ba_conv (imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<2, true>, 192 -> 128 CTAs)
//   - QSA lin_mixed   (imma_mixed4_u4u8_prequant_rN_kernel<2, true>, 146 -> 128 CTAs)
static bool imma_mixed_persist128_enabled() noexcept {
    return false;
}

// Wave X113 (T104 / T99 M1): Default-OFF fail-closed toggle for QSA lin_mixed R=2 1-pass 4KB SMEM kernel
// (70V / 4116B, all_u4 -1.517 us/L, mix_16u8 -1.076 us/L, 0-ULP).
static bool imma_mixed4_1pass_4k_r2_enabled() noexcept {
    return false;
}

// Campaign 3: Default-OFF fail-closed toggle for Trunk R=3/4 fast-kernel paths
// (GR noq_4k down/up, Router 128-CTA, lm_head persist128). Zero impact on rows<=2.
static bool imma_musa_trunk_r34_fast_enabled() noexcept {
    return false;
}

static int imma_router_128cta_mode() noexcept {
#if defined(__MUSA_BUILD__)
    return 2;
#else
    return 0;
#endif
}

// Wave X84: Default-OFF fail-closed toggle for GR up f32magic zero-alias 2-barrier + 0-s_qa variant.
//   0 = legacy imma_gr_up_gate_mean_128cta_f32magic_r2_kernel (4 epilogue barriers, s_qa[16] 64B dead SMEM)
//   1 = exact 0-ULP optimized epilogue (drops s_qa[16], separates s_lo[512] + s_mix[128] = 2,580 B <= 3,072 B, 1 fewer barrier!)
static bool imma_gr_up_f32m_v2_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X86: Default-OFF fail-closed toggle for 0-shfl SMEM reduction in imma_gr_prep_norm_noq_t512_kernel.
static bool imma_gr_prep_noq_0shfl_enabled() noexcept {
    return false;
}

// Wave X86: Default-OFF fail-closed toggle for 32-CTA x 128T BAR32 GR prep_noq:
//   0 = legacy 8x512T imma_gr_prep_norm_noq_t512_kernel
//   1 = 32-CTA BAR32 for DO_MOE (gr0: eliminates 4x redundant d_exp/fo reads, 576->144 KiB/call)
//   2 = 32-CTA BAR32 for both DO_MOE and WRITE_PREV (gr0 + gr1: fills all 32 MPs)
static int imma_gr_prep_noq_bar32_mode() noexcept {
    return 0;
}

__device__ __forceinline__ float imma_u4_to_f32_magic(uint32_t nib) {
    return __uint_as_float(0x4B000000u | (nib & 0xFu)) - 8388616.0f;
}

__device__ __forceinline__ float imma_u8_to_f32_magic(uint32_t b) {
    return __uint_as_float(0x4B000000u | (b & 0xFFu)) - 8388736.0f;
}

struct ImmaGrNoqRed512Empty { float a[1]; };
struct ImmaGrNoqRed512Full  { float a[512]; };

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>
__global__ void __launch_bounds__(512, 2)
imma_gr_prep_norm_noq_t512_kernel(float* __restrict__ r_io,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ fo,
                                  const float* __restrict__ sg,
                                  const float* __restrict__ d_exp,
                                  const float* __restrict__ w_moe,
                                  const float* __restrict__ prev_inj,
                                  const float* __restrict__ w_norm,
                                  float* __restrict__ gr_xn,
                                  float* __restrict__ comb_out,
                                  int n_used, float eps) {
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..511

    __shared__ float s_wrms[16];
    __shared__ typename std::conditional<ZERO_SHFL, ImmaGrNoqRed512Full, ImmaGrNoqRed512Empty>::type s_red_u;
    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f.x *= sgv; f.y *= sgv; f.z *= sgv; f.w *= sgv;
        if (n_used > 0) {
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d_cur = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                float4 d_nxt = d_cur;
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d_nxt = d4_cur[tid];
                }
                f.x = fmaf(wk, d_cur.x, f.x);
                f.y = fmaf(wk, d_cur.y, f.y);
                f.z = fmaf(wk, d_cur.z, f.z);
                f.w = fmaf(wk, d_cur.w, f.w);
                d_cur = d_nxt;
            }
        }
        if (ks == 0 && comb_out) {
            reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u)[tid] = f;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        f = {fmaf(f.x, gw, r0.x), fmaf(f.y, gw, r0.y), fmaf(f.z, gw, r0.z), fmaf(f.w, gw, r0.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid];
        const float4 b0 = b4[tid];
        f = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f = r4[tid];
    }

    float ss = f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
    if constexpr (ZERO_SHFL) {
        s_red_u.a[tid] = ss;
        __syncthreads();
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float v = s_red_u.a[tid] + s_red_u.a[tid ^ off];
            __syncthreads();
            s_red_u.a[tid] = v;
            __syncthreads();
        }
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = s_red_u.a[tid];
        }
    } else {
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss;
        }
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    const float4 wn = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u)[tid];
    const float4 y = {f.x * inv * wn.x, f.y * inv * wn.y, f.z * inv * wn.z, f.w * inv * wn.w};
    reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = y;
}

// Wave X86: 32-CTA x 128T BAR32 GR prep_noq kernel (grid=(16, 2) = 32 CTAs, 1 CTA/MP on mp_21).
// Eliminates 4x redundant d_exp/fo reads in DO_MOE (576 -> 144 KiB/call, -9.5 MB/beat) and fills
// all 32 MPs instead of leaving 24/32 MPs idle. Strictly 0-atomic, 0-shfl, Graph-replay-safe BAR32.
// Buffer layout (`bar_buf`, >= 1,184 uint32_t words):
//   [0..1023]    : arrive flags (32 CTAs x 32-word stride = 128 B/CTA)
//   [1024]       : monotonic device epoch g_ep
//   [1025]       : timeout diagnostic slot
//   [1056..1183] : float ss_part[2][16][4] (128 floats = 512 B)
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(128, 4)
imma_gr_prep_noq_bar32_32cta_kernel(float* __restrict__ r_io,
                                    const float* __restrict__ block_out,
                                    const float* __restrict__ fo,
                                    const float* __restrict__ sg,
                                    const float* __restrict__ d_exp,
                                    const float* __restrict__ w_moe,
                                    const float* __restrict__ prev_inj,
                                    const float* __restrict__ w_norm,
                                    float* __restrict__ gr_xn,
                                    float* __restrict__ comb_out,
                                    uint32_t* __restrict__ bar_buf,
                                    int n_used, float eps) {
    const int c_blk = int(blockIdx.x); // 0..15
    const int r_idx = int(blockIdx.y); // 0..1
    const int bid = r_idx * 16 + c_blk; // 0..31
    const int tid = int(threadIdx.x);   // 0..127
    const int col = c_blk * 128 + tid;  // 0..2047

    __shared__ float s_red[128];
    __shared__ float s_w[4][4]; // 4 ks x 4 warps
    __shared__ float s_part[64]; // 16 c_blk x 4 ks
    __shared__ uint32_t s_ep;
    __shared__ int s_to;

    float comb = 0.0f;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        comb = fo[size_t(r_idx) * 2048u + size_t(col)] * sgv;
        if (n_used > 0) {
            const float* d_ptr = d_exp + first * 2048u + size_t(col);
            float d_cur = d_ptr[0];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                float d_nxt = d_cur;
                if (k + 1 < n_used) {
                    d_ptr += 2048u;
                    d_nxt = d_ptr[0];
                }
                comb = fmaf(wk, d_cur, comb);
                d_cur = d_nxt;
            }
        }
        if (comb_out) comb_out[size_t(r_idx) * 2048u + size_t(col)] = comb;
    } else if constexpr (WRITE_PREV) {
        comb = block_out[size_t(r_idx) * 2048u + size_t(col)];
    }

    float f[4];
    const size_t r_base = size_t(r_idx) * 4u * 2048u + size_t(col);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const size_t off = r_base + size_t(ks) * 2048u;
        float val = r_io[off];
        if constexpr (DO_MOE || WRITE_PREV) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
            val = fmaf(comb, gw, val);
            if constexpr (WRITE_R_INPLACE) r_io[off] = val;
        }
        f[ks] = val;
        s_red[tid] = val * val;
        __syncthreads();
        if ((tid & 31) == 0) {
            const float* p = s_red + tid;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc += (p[j] + p[j + 8]) + (p[j + 16] + p[j + 24]);
            }
            s_w[ks][tid >> 5] = acc;
        }
        __syncthreads();
    }

    float* ss_part = reinterpret_cast<float*>(bar_buf + 1056u);
    if (tid < 4) {
        const float s_tot = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]);
        ss_part[bid * 4 + tid] = s_tot;
    }
    if (tid == 0) {
        const uint32_t ep = reinterpret_cast<const volatile uint32_t*>(bar_buf)[1024] + 1u;
        s_ep = ep;
        s_to = 0;
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        reinterpret_cast<volatile uint32_t*>(bar_buf)[bid * 32] = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    if (tid < 32) {
#if defined(__MUSA_ARCH__)
        const uint64_t t0 = clock64();
        while (static_cast<int32_t>(reinterpret_cast<const volatile uint32_t*>(bar_buf)[tid * 32] - ep) < 0) {
            if ((clock64() - t0) > 250000ull) {
                s_to = 1;
                break;
            }
        }
#else
        while (static_cast<int32_t>(reinterpret_cast<const volatile uint32_t*>(bar_buf)[tid * 32] - ep) < 0) {}
#endif
    }
    __syncthreads();
    if (s_to != 0) {
        if (tid == 0) reinterpret_cast<volatile uint32_t*>(bar_buf)[1025] = ep;
        return;
    }
    if (bid == 0 && tid == 0) {
        reinterpret_cast<volatile uint32_t*>(bar_buf)[1024] = ep;
    }
    if (tid < 64) {
        s_part[tid] = reinterpret_cast<const volatile float*>(ss_part + r_idx * 64)[tid];
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        float ss_tot = 0.0f;
#pragma unroll
        for (int b = 0; b < 16; ++b) ss_tot += s_part[b * 4 + ks];
#if defined(__MUSA_ARCH__)
        const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
        const float wn = w_norm[size_t(ks) * 2048u + size_t(col)];
        gr_xn[r_base + size_t(ks) * 2048u] = f[ks] * inv * wn;
    }
}

template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_r2_kernel(const uint4* __restrict__ w_down,
                                       const float* __restrict__ gr_xn,
                                       float* __restrict__ partials,
                                       int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x); // 0..33 (136 CTAs @ n_out_padded=260..272)
    const int ks = int(blockIdx.y);  // 0..3
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ float sx[1024];       // 4,096 B: 2 rows x 512 floats/pass (eliminates GlobalL1=0 SLC repeat blowup!)
    // Alias sr inside sx[512..639] after WAR barrier to keep total raw SMEM == 4,096 B!

    const float* x0b = gr_xn + size_t(ks) * 2048u;
    const float* x1b = gr_xn + 8192u + size_t(ks) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (IS_U4_DOWN) {
        const int k128 = n_in >> 7;
        const int k128_s = k128 >> 2;
        const int k_p = k128_s / 4;
        const int kt_b = ks * k128_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u4 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u4_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u4_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = (rows > 1) ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = (rows > 1) ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 128 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u4(wv.x & 0x0F0F0F0Fu,        p0 + 0,  p1 + 0);
                dot4_u4((wv.x >> 4) & 0x0F0F0F0Fu, p0 + 16, p1 + 16);
                dot4_u4(wv.y & 0x0F0F0F0Fu,        p0 + 32, p1 + 32);
                dot4_u4((wv.y >> 4) & 0x0F0F0F0Fu, p0 + 48, p1 + 48);
                dot4_u4(wv.z & 0x0F0F0F0Fu,        p0 + 64, p1 + 64);
                dot4_u4((wv.z >> 4) & 0x0F0F0F0Fu, p0 + 80, p1 + 80);
                dot4_u4(wv.w & 0x0F0F0F0Fu,        p0 + 96, p1 + 96);
                dot4_u4((wv.w >> 4) & 0x0F0F0F0Fu, p0 + 112,p1 + 112);
            }
            __syncthreads();
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;
        const int k_p = k64_s / 4; // 8 for n_in=8192
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u8 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u8_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = (rows > 1) ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = (rows > 1) ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 64 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u8(wv.x, p0 + 0,  p1 + 0);
                dot4_u8(wv.y, p0 + 16, p1 + 16);
                dot4_u8(wv.z, p0 + 32, p1 + 32);
                dot4_u8(wv.w, p0 + 48, p1 + 48);
            }
            __syncthreads();
        }
    }

    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X90: Standalone float4 LD_B128 vectorized GR down (!IS_U4_DOWN / U8 weights, 136 CTAs x 256T).
// Microbench proven: 21.48 -> 17.97 us/GR (-3.51 us/GR, 44x = -0.154 ms, 25V / 4,128 B / P=0 / 0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_r2_kernel(const uint4* __restrict__ w_down,
                                            const float* __restrict__ gr_xn,
                                            float* __restrict__ partials,
                                            int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256]; // 4,096 B: 2 rows x 128 float4/pass (1x LD_B128 per thread!)

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4; // 8 for n_in=8192
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? x0_4[p * 128 + c_ld]
                               : ((rows > 1) ? x1_4[p * 128 + c_ld] : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X112: T97 U7 coupled prescale clone of gr_down_136_f32m_smem4k_vec4_r2_kernel.
// Multiplies partials by wd_scales[mr] * down_out_scale * 0.25f at store time so paired up skips wd_sc.
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_prescale_r2_kernel(const uint4* __restrict__ w_down,
                                                     const float* __restrict__ gr_xn,
                                                     const float* __restrict__ wd_scales,
                                                     float down_out_scale,
                                                     float* __restrict__ partials,
                                                     int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256];

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4;
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? x0_4[p * 128 + c_ld]
                               : ((rows > 1) ? x1_4[p * 128 + c_ld] : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            const float sc = wd_scales[mr] * down_out_scale * 0.25f;
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0 * sc;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1 * sc;
            }
        }
    }
}

// Wave X100: Standalone O-24 __ldg clone of imma_gr_down_136_f32m_smem4k_vec4_r2_kernel.
// Only the read-only gr_xn float4 and w_down uint4 global loads use __ldg; the SMEM layout,
// dot order, barriers, reduction tree, and partials stores remain identical to the source kernel.
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_ldg_r2_kernel(const uint4* __restrict__ w_down,
                                                const float* __restrict__ gr_xn,
                                                float* __restrict__ partials,
                                                int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256]; // 4,096 B: 2 rows x 128 float4/pass (1x LD_B128 per thread!)

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4; // 8 for n_in=8192
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? __ldg(x0_4 + p * 128 + c_ld)
                               : ((rows > 1) ? __ldg(x1_4 + p * 128 + c_ld) : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = __ldg(wp + size_t(p * k_p + kt - k_sub) * 256u);
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X81 mode=1: Exact FP32 sx[1024] (4,096 B, 0-ULP vs v1) + cross-pass 2-deep register wv prefetch.
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_pf_r2_kernel(const uint4* __restrict__ w_down,
                                          const float* __restrict__ gr_xn,
                                          float* __restrict__ partials,
                                          int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ float sx[1024]; // strictly 4,096 B (6 CTA/MP on mp_21, 136 CTA single wave)
    const float* x0b = gr_xn + size_t(ks) * 2048u;
    const float* x1b = gr_xn + 8192u + size_t(ks) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (!IS_U4_DOWN) {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;
        const int k_p = k64_s / 4; // 8 for n_in=8192
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u8 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u8_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), p1[3], a1);
        };
        // Cross-pass 2-deep register wv prefetch (1x uint4 in flight across barrier + compute).
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = (rows > 1) ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = (rows > 1) ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
            const uint4 w_nxt = (p + 1 < 4) ? wp[size_t((p + 1) * k_p) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const float* p0 = sx + k_sub * 64 + k4 * 4;
            const float* p1 = p0 + 512;
            dot4_u8(w_cur.x, p0 + 0,  p1 + 0);
            dot4_u8(w_cur.y, p0 + 16, p1 + 16);
            dot4_u8(w_cur.z, p0 + 32, p1 + 32);
            dot4_u8(w_cur.w, p0 + 48, p1 + 48);
            w_cur = w_nxt;
            __syncthreads();
        }
    }

    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 GR down (smem4k, grid=(2*((n_act+15)/16), 4, 2) x 256T).
// blockIdx.z selects row-pair [2*z, 2*z+1] -> preserves 4,096 B SMEM and <=30V, 0-atomic, priv=0.
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_r34_kernel(const uint4* __restrict__ w_down,
                                        const float* __restrict__ gr_xn,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int r_base = int(blockIdx.z) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ float sx[1024]; // 4,096 B: 2 rows x 512 floats/pass

    const float* x0b = gr_xn + (size_t(r_base) * 4u + size_t(ks)) * 2048u;
    const float* x1b = gr_xn + (size_t(r_base + 1) * 4u + size_t(ks)) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (IS_U4_DOWN) {
        const int k128 = n_in >> 7;
        const int k128_s = k128 >> 2;
        const int k_p = k128_s / 4;
        const int kt_b = ks * k128_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u4 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u4_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u4_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = has_r1 ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = has_r1 ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 128 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u4(wv.x & 0x0F0F0F0Fu,        p0 + 0,  p1 + 0);
                dot4_u4((wv.x >> 4) & 0x0F0F0F0Fu, p0 + 16, p1 + 16);
                dot4_u4(wv.y & 0x0F0F0F0Fu,        p0 + 32, p1 + 32);
                dot4_u4((wv.y >> 4) & 0x0F0F0F0Fu, p0 + 48, p1 + 48);
                dot4_u4(wv.z & 0x0F0F0F0Fu,        p0 + 64, p1 + 64);
                dot4_u4((wv.z >> 4) & 0x0F0F0F0Fu, p0 + 80, p1 + 80);
                dot4_u4(wv.w & 0x0F0F0F0Fu,        p0 + 96, p1 + 96);
                dot4_u4((wv.w >> 4) & 0x0F0F0F0Fu, p0 + 112,p1 + 112);
            }
            __syncthreads();
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;
        const int k_p = k64_s / 4;
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u8 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u8_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = has_r1 ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = has_r1 ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 64 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u8(wv.x, p0 + 0,  p1 + 0);
                dot4_u8(wv.y, p0 + 16, p1 + 16);
                dot4_u8(wv.z, p0 + 32, p1 + 32);
                dot4_u8(wv.w, p0 + 48, p1 + 48);
            }
            __syncthreads();
        }
    }

    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[(size_t(r_base) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (has_r1) {
                partials[(size_t(r_base + 1) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 float4 LD_B128 vectorized GR down (!IS_U4_DOWN, grid=(34, 4, 2) x 256T).
// Preserves 4,096 B SMEM and ~26V (4-Cluster), 0-atomic, priv=0, 0-ULP.
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_r34_kernel(const uint4* __restrict__ w_down,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ partials,
                                             int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int r_base = int(blockIdx.z) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256]; // 4,096 B: 2 rows x 128 float4/pass

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + (size_t(r_base) * 4u + size_t(ks)) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + (size_t(r_base + 1) * 4u + size_t(ks)) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4;
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? x0_4[p * 128 + c_ld]
                               : (has_r1 ? x1_4[p * 128 + c_ld] : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[(size_t(r_base) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (has_r1) {
                partials[(size_t(r_base + 1) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X81 mode=2: FP16 sx_h2[1024] (4,096 B, 2x fewer passes/barriers)
// + cross-pass 2-deep register wv prefetch + FP32 accumulation (non-0-ULP due to FP16 activation cache).
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_h16p2_r2_kernel(const uint4* __restrict__ w_down,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ partials,
                                             int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ union {
        __half2 sx_h2[1024]; // 2 rows x 1024 half = 4,096 B (same SMEM cliff as mode=0/1, 2x fewer passes/barriers)
        float sx_f[1024];
    } sm;
    const float4* x0v = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1v = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (!IS_U4_DOWN) {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;   // 32 for n_in=8192
        const int k_p = k64_s / 2;    // 16 kt per pass (2 passes total)
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_h2_u8 = [&](uint32_t ww, const __half2* p0, const __half2* p1) {
            const float2 x0a = __half22float2(p0[0]), x0b = __half22float2(p0[1]);
            const float2 x1a = __half22float2(p1[0]), x1b = __half22float2(p1[1]);
            a0 = fmaf(imma_u8_to_f32_magic(ww),       x0a.x, a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       x1a.x, a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  x0a.y, a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  x1a.y, a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), x0b.x, a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), x1b.x, a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), x0b.y, a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), x1b.y, a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const float4 f0 = x0v[p * 256 + tid];
            sm.sx_h2[tid * 2 + 0] = __floats2half2_rn(f0.x, f0.y);
            sm.sx_h2[tid * 2 + 1] = __floats2half2_rn(f0.z, f0.w);
            if (rows > 1) {
                const float4 f1 = x1v[p * 256 + tid];
                sm.sx_h2[512 + tid * 2 + 0] = __floats2half2_rn(f1.x, f1.y);
                sm.sx_h2[512 + tid * 2 + 1] = __floats2half2_rn(f1.z, f1.w);
            } else {
                sm.sx_h2[512 + tid * 2 + 0] = __floats2half2_rn(0.0f, 0.0f);
                sm.sx_h2[512 + tid * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
            }
            __syncthreads();
            const uint4 w_nxt0 = wp[size_t(p * k_p + 8) * 256u];
            {
                const __half2* p0 = sm.sx_h2 + k_sub * 32 + k4 * 2;
                const __half2* p1 = p0 + 512;
                dot4_h2_u8(w_cur.x, p0 + 0,  p1 + 0);
                dot4_h2_u8(w_cur.y, p0 + 8,  p1 + 8);
                dot4_h2_u8(w_cur.z, p0 + 16, p1 + 16);
                dot4_h2_u8(w_cur.w, p0 + 24, p1 + 24);
            }
            const uint4 w_nxt1 = (p + 1 < 2) ? wp[size_t((p + 1) * k_p) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            {
                const __half2* p0 = sm.sx_h2 + (k_sub + 8) * 32 + k4 * 2;
                const __half2* p1 = p0 + 512;
                dot4_h2_u8(w_nxt0.x, p0 + 0,  p1 + 0);
                dot4_h2_u8(w_nxt0.y, p0 + 8,  p1 + 8);
                dot4_h2_u8(w_nxt0.z, p0 + 16, p1 + 16);
                dot4_h2_u8(w_nxt0.w, p0 + 24, p1 + 24);
            }
            w_cur = w_nxt1;
            __syncthreads();
        }
    }

    sm.sx_f[tid] = a0;
    sm.sx_f[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sm.sx_f[512 + slot] = (sm.sx_f[tid] + sm.sx_f[tid + 1]) + (sm.sx_f[tid + 2] + sm.sx_f[tid + 3]);
        sm.sx_f[576 + slot] = (sm.sx_f[256 + tid] + sm.sx_f[256 + tid + 1]) + (sm.sx_f[256 + tid + 2] + sm.sx_f[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sm.sx_f[512 + k * 8 + tid];
                s1 += sm.sx_f[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X82 mode=3: 0-SMEM, 0-barrier register-reuse f32magic GR down kernel (mirrors B6_reg_reuse_0smem: 1,899.5 GB/s!).
// Launches (34, 4) = 136? NO: grid=(9, 4) = 36? Wait: let each CTA handle 32 cols -> (9, 4)=36 CTAs,
// OR grid=(17, 4) = 68 CTAs x 256T: each thread reads 1x float4 (x0/x1) per step and reuses across 2x mr (half=0,1),
// OR grid=(34, 4)=136 CTAs x 128T? Better: grid=(17, 4)=68 CTAs x 256T (sub_g16=0..16, ks=0..3):
//   Each thread loads x0/x1 (4 floats each) from gr_xn ONCE into registers and multiplies 2 cols (half=0,1 -> 2 uint4s)!
//   ZERO SMEM (0 B!), ZERO __syncthreads() in K-loop!
// Even better reuse: grid=(9, 4) = 36 CTAs x 256T? At 9x4=36 CTAs, only 1.125 wave on 32 MPs -> 4 cols/thread?
// For exact 100% 32-MP utilization with max reuse: grid=(17, 4) = 68 CTAs x 256T (2.125 CTA/MP, 0 SMEM, 8x128T=4x256T)!
// Wait: in w_down layout, l64 = (half*8 + r8)*4 + k4. So two columns (half=0 and half=1) share IDENTICAL (r8, k4, k_sub) => IDENTICAL x0/x1 floats!
// Generalize via COLS_PER_THR=2 (68 CTAs, 2x reuse) — let's use exact sub_g16 mapping, 2048 B only? NO: 512 B reduction SMEM only!
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_68_f32m_reg_r2_kernel(const uint4* __restrict__ w_down,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ partials,
                                   int n_in, int n_out_padded, int rows) {
    const int sg16 = int(blockIdx.x); // 0..16
    const int ks = int(blockIdx.y);   // 0..3
    const int tid = int(threadIdx.x);
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int k_sub = tid >> 5;       // 0..7

    const float* x0b = gr_xn + size_t(ks) * 2048u;
    const float* x1b = gr_xn + 8192u + size_t(ks) * 2048u;
    float a0_h0 = 0.0f, a1_h0 = 0.0f;
    float a0_h1 = 0.0f, a1_h1 = 0.0f;

    if constexpr (!IS_U4_DOWN) {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;   // 32 for n_in=8192
        const size_t w_base = (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(ks * k64_s) * 256u;
        const uint4* wp0 = w_down + w_base + size_t(r8 * 4 + k4) + size_t(k_sub) * 256u;
        const uint4* wp1 = wp0 + 32u; // half=1 => l64 = 32 + r8*4 + k4 (SAME x0/x1!)
        auto dot4_x = [&](uint32_t ww, const float4 x0, const float4 x1, float& acc0, float& acc1) {
            const float w0 = imma_u8_to_f32_magic(ww);
            const float w1 = imma_u8_to_f32_magic(ww >> 8);
            const float w2 = imma_u8_to_f32_magic(ww >> 16);
            const float w3 = imma_u8_to_f32_magic(ww >> 24);
            acc0 = fmaf(w0, x0.x, acc0); acc1 = fmaf(w0, x1.x, acc1);
            acc0 = fmaf(w1, x0.y, acc0); acc1 = fmaf(w1, x1.y, acc1);
            acc0 = fmaf(w2, x0.z, acc0); acc1 = fmaf(w2, x1.z, acc1);
            acc0 = fmaf(w3, x0.w, acc0); acc1 = fmaf(w3, x1.w, acc1);
        };
        // 4 passes x 1 uint4 per half, ZERO SMEM, ZERO pass barriers!
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint4 wv0 = wp0[size_t(p * 8) * 256u];
            const uint4 wv1 = wp1[size_t(p * 8) * 256u];
            const int xoff = p * 512 + k_sub * 64 + k4 * 4;
            const float4 x0a = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 0));
            const float4 x1a = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 0)) : make_float4(0,0,0,0);
            dot4_x(wv0.x, x0a, x1a, a0_h0, a1_h0); dot4_x(wv1.x, x0a, x1a, a0_h1, a1_h1);
            const float4 x0b4 = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 16));
            const float4 x1b4 = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 16)) : make_float4(0,0,0,0);
            dot4_x(wv0.y, x0b4, x1b4, a0_h0, a1_h0); dot4_x(wv1.y, x0b4, x1b4, a0_h1, a1_h1);
            const float4 x0c = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 32));
            const float4 x1c = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 32)) : make_float4(0,0,0,0);
            dot4_x(wv0.z, x0c, x1c, a0_h0, a1_h0); dot4_x(wv1.z, x0c, x1c, a0_h1, a1_h1);
            const float4 x0d = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 48));
            const float4 x1d = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 48)) : make_float4(0,0,0,0);
            dot4_x(wv0.w, x0d, x1d, a0_h0, a1_h0); dot4_x(wv1.w, x0d, x1d, a0_h1, a1_h1);
        }
    }

    // Strictly 2,048 B SMEM (<< 3,072 B 8-CTA/MP cliff on mp_21!).
    __shared__ float sr[2][256];
    auto reduce_store = [&](float a0, float a1, int half) {
        sr[0][tid] = a0;
        sr[1][tid] = a1;
        __syncthreads();
        float v0 = 0.0f, v1 = 0.0f;
        if (k4 == 0) {
            v0 = (sr[0][tid] + sr[0][tid + 1]) + (sr[0][tid + 2] + sr[0][tid + 3]);
            v1 = (sr[1][tid] + sr[1][tid + 1]) + (sr[1][tid + 2] + sr[1][tid + 3]);
        }
        __syncthreads();
        if (k4 == 0) {
            const int slot = k_sub * 8 + r8;
            sr[0][slot] = v0;
            sr[1][slot] = v1;
        }
        __syncthreads();
        if (tid < 8) {
            const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
            if (mr < n_out_padded) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s0 += sr[0][k * 8 + tid];
                    s1 += sr[1][k * 8 + tid];
                }
                partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
                if (rows > 1) partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
        __syncthreads();
    };
    reduce_store(a0_h0, a1_h0, 0);
    reduce_store(a0_h1, a1_h1, 1);
}

template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_r2_kernel(const float* __restrict__ partials,
                                               const float* __restrict__ wd_scales,
                                               float down_out_scale, int down_n_pad,
                                               float* __restrict__ gr_lo,
                                               float* __restrict__ out_inj, bool fused_inj,
                                               const uint4* __restrict__ w_up,
                                               const float* __restrict__ wu_scales,
                                               float up_out_scale,
                                               const float* __restrict__ gr_xn,
                                               float* __restrict__ out_mixed,
                                               float* __restrict__ r_io,
                                               const float* __restrict__ prev_ao,
                                               const float* __restrict__ prev_inj,
                                               int hc_lr, int rows, bool qsim = false) {
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        float s_lo[512];  // 2 rows x 256 floats = 2,048 B
        float s_mix[128]; // 2 rows x 16 cols x 4 streams = 512 B
    } buf;
    __shared__ float s_qa[16];
    static_assert(sizeof(buf) <= 2560u, "gr_up_f32magic_r2 SMEM must stay <= 2,560 B");

    // 1 thread/elem over hc_lr==256: reads 2 rows x 4 ks x 256 floats = 8 KiB/CTA (0 row_amax, 0 quant).
    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        buf.s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        buf.s_lo[256 + tid] = y1;
        if (qsim) {
            // Diagnostic-only (default OFF): simulate finish_lo_quant U8 round-trip to isolate quantization vs kernel bug.
            __syncthreads();
            if (tid < 16) {
                const int base = (tid >> 3) * 256 + (tid & 7) * 32;
                float m = fabsf(buf.s_lo[base]);
                for (int i = 1; i < 32; ++i) m = fmaxf(m, fabsf(buf.s_lo[base + i]));
                s_qa[tid] = m;
            }
            __syncthreads();
            const float am0 = fmaxf(fmaxf(fmaxf(s_qa[0], s_qa[1]), fmaxf(s_qa[2], s_qa[3])),
                                    fmaxf(fmaxf(s_qa[4], s_qa[5]), fmaxf(s_qa[6], s_qa[7])));
            const float am1 = fmaxf(fmaxf(fmaxf(s_qa[8], s_qa[9]), fmaxf(s_qa[10], s_qa[11])),
                                    fmaxf(fmaxf(s_qa[12], s_qa[13]), fmaxf(s_qa[14], s_qa[15])));
            if (am0 > 0.0f) {
                const float inv0 = 127.0f / am0;
                const float sc0 = am0 * (1.0f / 127.0f);
                const int q0 = max(-127, min(127, __float2int_rn(y0 * inv0)));
                buf.s_lo[tid] = float(q0) * sc0;
            }
            if (rows > 1 && am1 > 0.0f) {
                const float inv1 = 127.0f / am1;
                const float sc1 = am1 * (1.0f / 127.0f);
                const int q1 = max(-127, min(127, __float2int_rn(y1 * inv1)));
                buf.s_lo[256 + tid] = float(q1) * sc1;
            }
            __syncthreads();
        }
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7; // 2
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto f32_u4_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u4_to_f32_magic(ww);
            const float w1 = imma_u4_to_f32_magic(ww >> 8);
            const float w2 = imma_u4_to_f32_magic(ww >> 16);
            const float w3 = imma_u4_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 128 + k4 * 4;
            const float* x0 = buf.s_lo + off;
            const float* x1 = buf.s_lo + 256 + off;
            f32_u4_4(w_cur.x & 0x0F0F0F0Fu,        x0 + 0,   x1 + 0);
            f32_u4_4((w_cur.x >> 4) & 0x0F0F0F0Fu, x0 + 16,  x1 + 16);
            f32_u4_4(w_cur.y & 0x0F0F0F0Fu,        x0 + 32,  x1 + 32);
            f32_u4_4((w_cur.y >> 4) & 0x0F0F0F0Fu, x0 + 48,  x1 + 48);
            f32_u4_4(w_cur.z & 0x0F0F0F0Fu,        x0 + 64,  x1 + 64);
            f32_u4_4((w_cur.z >> 4) & 0x0F0F0F0Fu, x0 + 80,  x1 + 80);
            f32_u4_4(w_cur.w & 0x0F0F0F0Fu,        x0 + 96,  x1 + 96);
            f32_u4_4((w_cur.w >> 4) & 0x0F0F0F0Fu, x0 + 112, x1 + 112);
            w_cur = w_nxt;
        }
    } else {
        const int k64 = hc_lr >> 6; // 4
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto f32_u8_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u8_to_f32_magic(ww);
            const float w1 = imma_u8_to_f32_magic(ww >> 8);
            const float w2 = imma_u8_to_f32_magic(ww >> 16);
            const float w3 = imma_u8_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 64 + k4 * 4;
            const float* x0 = buf.s_lo + off;
            const float* x1 = buf.s_lo + 256 + off;
            f32_u8_4(w_cur.x, x0 + 0,  x1 + 0);
            f32_u8_4(w_cur.y, x0 + 16, x1 + 16);
            f32_u8_4(w_cur.z, x0 + 32, x1 + 32);
            f32_u8_4(w_cur.w, x0 + 48, x1 + 48);
            w_cur = w_nxt;
        }
    }
    __syncthreads(); // WAR barrier before reusing buf.s_lo
    buf.s_lo[tid] = a0;
    buf.s_lo[256 + tid] = a1;
    __syncthreads();
    float s0_r = 0.0f, s1_r = 0.0f;
    if (k4 == 0) {
        s0_r = (buf.s_lo[tid] + buf.s_lo[tid + 1]) + (buf.s_lo[tid + 2] + buf.s_lo[tid + 3]);
        s1_r = (buf.s_lo[256 + tid] + buf.s_lo[256 + tid + 1]) + (buf.s_lo[256 + tid + 2] + buf.s_lo[256 + tid + 3]);
    }
    __syncthreads(); // WAR barrier: all warps finish reading buf.s_lo before any writes buf.s_mix (union alias!)
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            buf.s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                buf.s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            buf.s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) buf.s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

// Wave X90: Standalone float4-vectorized GR up f32magic v3 (!IS_U4_UP / U8 weights, 128 CTAs x 256T).
// Uses float4 s_lo4[128] (2,048 B) + s_mix[128] (512 B) = 2,560 B raw SMEM (<= 3,072 B, 4x fewer SMEM loads, 0-ULP vs v2).
template <bool UPDATE_R, bool OPT_WARP = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel(const float* __restrict__ partials,
                                                       const float* __restrict__ wd_scales,
                                                       float down_out_scale, int down_n_pad,
                                                       float* __restrict__ gr_lo,
                                                       float* __restrict__ out_inj, bool fused_inj,
                                                       const uint4* __restrict__ w_up,
                                                       const float* __restrict__ wu_scales,
                                                       float up_out_scale,
                                                       const float* __restrict__ gr_xn,
                                                       float* __restrict__ out_mixed,
                                                       float* __restrict__ r_io,
                                                       const float* __restrict__ prev_ao,
                                                       const float* __restrict__ prev_inj,
                                                       int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128]; // 2,048 B: aligned for float4 vector SMEM reads!
    __shared__ float s_mix[128];  // 512 B -> total raw SMEM = 2,560 B (<= 3,072 B!)
    float* s_lo = reinterpret_cast<float*>(s_lo4);

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6; // 4
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if constexpr (OPT_WARP) {
        if (tid < 32) {
            const int r = tid >> 4;
            if (r < rows) {
                const int r16 = tid & 15;
                const int od = b16 * 16 + r16;
                const float* m4 = &s_mix[(r * 16 + r16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(od)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(od)];
                out_mixed[size_t(r) * 2048u + size_t(od)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    } else if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 float4-vectorized GR up f32magic v3 (!IS_U4_UP, grid=(128, 2) x 256T).
// blockIdx.y selects row-pair [2*y, 2*y+1] -> preserves 2,560 B SMEM (<=3,072 B) and ~31V, 0-atomic, priv=0.
template <bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r34_kernel(const float* __restrict__ partials,
                                                        const float* __restrict__ wd_scales,
                                                        float down_out_scale, int down_n_pad,
                                                        float* __restrict__ gr_lo,
                                                        float* __restrict__ out_inj, bool fused_inj,
                                                        const uint4* __restrict__ w_up,
                                                        const float* __restrict__ wu_scales,
                                                        float up_out_scale,
                                                        const float* __restrict__ gr_xn,
                                                        float* __restrict__ out_mixed,
                                                        float* __restrict__ r_io,
                                                        const float* __restrict__ prev_ao,
                                                        const float* __restrict__ prev_inj,
                                                        int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int r_base = int(blockIdx.y) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128]; // 2,048 B
    __shared__ float s_mix[128];  // 512 B -> total raw SMEM = 2,560 B (<= 3,072 B)
    float* s_lo = reinterpret_cast<float*>(s_lo4);

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials + size_t(r_base) * 4u * size_t(down_n_pad);
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (has_r1) {
            const float* p1 = partials + size_t(r_base + 1) * 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[size_t(r_base) * size_t(hc_lr) + size_t(tid)] = y0;
                if (has_r1) gr_lo[size_t(r_base + 1) * size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r_loc = tid >> 2;
                const int j = tid & 3;
                const int r_abs = r_base + r_loc;
                if (r_abs < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r_abs) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r_abs) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < 2) {
            const int r_abs = r_base + k4;
            if (r_abs < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_abs) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_abs) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(r_abs) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r_abs) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6; // 4
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[(size_t(r_base) * 4u + size_t(c)) * 2048u + size_t(d)], sig0, 0.0f);
            if (has_r1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(size_t(r_base + 1) * 4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (has_r1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int r_abs = r_base + r;
            if (r_abs < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r_abs) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r_abs) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r_abs) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

// Wave X112: T97 U7 coupled prescale + c13_premux clone of up_128cta_f32magic_v3_vec4_r2_kernel (28V/2592B).
// Requires paired imma_gr_down_136_f32m_smem4k_vec4_prescale_r2_kernel (fused_inj uses sum4 * 4.0f).
template <bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_prescale_r2_kernel(const float* __restrict__ partials,
                                                                const float* __restrict__ wd_scales,
                                                                float down_out_scale, int down_n_pad,
                                                                float* __restrict__ gr_lo,
                                                                float* __restrict__ out_inj, bool fused_inj,
                                                                const uint4* __restrict__ w_up,
                                                                const float* __restrict__ wu_scales,
                                                                float up_out_scale,
                                                                const float* __restrict__ gr_xn,
                                                                float* __restrict__ out_mixed,
                                                                float* __restrict__ r_io,
                                                                const float* __restrict__ prev_ao,
                                                                const float* __restrict__ prev_inj,
                                                                int hc_lr, int rows) {
    (void)wd_scales;
    (void)down_out_scale;
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128];
    __shared__ float s_mix[128];
    float* s_lo = reinterpret_cast<float*>(s_lo4);

    {
        const float* p0 = partials;
        const float s0 = (p0[tid] + p0[down_n_pad + tid])
                       + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid]);
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = (p1[tid] + p1[down_n_pad + tid])
                           + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid]);
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * 4.0f;
            }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6;
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        s_mix[row16 * 4 + c] = gr_xn[size_t(c) * 2048u + size_t(d)] * sig0;
        if (rows > 1) {
            s_mix[(16 + row16) * 4 + c] = gr_xn[(4u + size_t(c)) * 2048u + size_t(d)] * sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                out_mixed[size_t(r) * 2048u + size_t(d)] = ((m4[0] + m4[1]) + (m4[2] + m4[3])) * 0.25f;
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 float4-vectorized GR up f32magic v3 (!IS_U4_UP, grid=(128, 2) x 256T).
// Preserves 2,048 B SMEM (<=3,072 B) and ~33V, 0-atomic, priv=0.
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_r34_kernel(const float* __restrict__ partials,
                                                const float* __restrict__ wd_scales,
                                                float down_out_scale, int down_n_pad,
                                                float* __restrict__ gr_lo,
                                                float* __restrict__ out_inj, bool fused_inj,
                                                const uint4* __restrict__ w_up,
                                                const float* __restrict__ wu_scales,
                                                float up_out_scale,
                                                const float* __restrict__ gr_xn,
                                                float* __restrict__ out_mixed,
                                                float* __restrict__ r_io,
                                                const float* __restrict__ prev_ao,
                                                const float* __restrict__ prev_inj,
                                                int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int r_base = int(blockIdx.y) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        float s_lo[512];
        float s_mix[128];
    } buf; // 2,048 B

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials + size_t(r_base) * 4u * size_t(down_n_pad);
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        buf.s_lo[tid] = y0;
        float y1 = 0.0f;
        if (has_r1) {
            const float* p1 = partials + size_t(r_base + 1) * 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        buf.s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[size_t(r_base) * size_t(hc_lr) + size_t(tid)] = y0;
                if (has_r1) gr_lo[size_t(r_base + 1) * size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r_loc = tid >> 2;
                const int j = tid & 3;
                const int r_abs = r_base + r_loc;
                if (r_abs < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r_abs) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r_abs) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < 2) {
            const int r_abs = r_base + k4;
            if (r_abs < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_abs) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_abs) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(r_abs) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r_abs) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7; // 2
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto f32_u4_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u4_to_f32_magic(ww);
            const float w1 = imma_u4_to_f32_magic(ww >> 8);
            const float w2 = imma_u4_to_f32_magic(ww >> 16);
            const float w3 = imma_u4_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 128 + k4 * 4;
            const float* x0 = buf.s_lo + off;
            const float* x1 = buf.s_lo + 256 + off;
            f32_u4_4(w_cur.x & 0x0F0F0F0Fu,        x0 + 0,   x1 + 0);
            f32_u4_4((w_cur.x >> 4) & 0x0F0F0F0Fu, x0 + 16,  x1 + 16);
            f32_u4_4(w_cur.y & 0x0F0F0F0Fu,        x0 + 32,  x1 + 32);
            f32_u4_4((w_cur.y >> 4) & 0x0F0F0F0Fu, x0 + 48,  x1 + 48);
            f32_u4_4(w_cur.z & 0x0F0F0F0Fu,        x0 + 64,  x1 + 64);
            f32_u4_4((w_cur.z >> 4) & 0x0F0F0F0Fu, x0 + 80,  x1 + 80);
            f32_u4_4(w_cur.w & 0x0F0F0F0Fu,        x0 + 96,  x1 + 96);
            f32_u4_4((w_cur.w >> 4) & 0x0F0F0F0Fu, x0 + 112, x1 + 112);
            w_cur = w_nxt;
        }
    } else {
        const int k64 = hc_lr >> 6; // 4
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto f32_u8_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u8_to_f32_magic(ww);
            const float w1 = imma_u8_to_f32_magic(ww >> 8);
            const float w2 = imma_u8_to_f32_magic(ww >> 16);
            const float w3 = imma_u8_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 64 + k4 * 4;
            const float* x0 = buf.s_lo + off;
            const float* x1 = buf.s_lo + 256 + off;
            f32_u8_4(w_cur.x, x0 + 0,  x1 + 0);
            f32_u8_4(w_cur.y, x0 + 16, x1 + 16);
            f32_u8_4(w_cur.z, x0 + 32, x1 + 32);
            f32_u8_4(w_cur.w, x0 + 48, x1 + 48);
            w_cur = w_nxt;
        }
    }
    __syncthreads();
    buf.s_lo[tid] = a0;
    buf.s_lo[256 + tid] = a1;
    __syncthreads();
    float s0_r = 0.0f, s1_r = 0.0f;
    if (k4 == 0) {
        s0_r = (buf.s_lo[tid] + buf.s_lo[tid + 1]) + (buf.s_lo[tid + 2] + buf.s_lo[tid + 3]);
        s1_r = (buf.s_lo[256 + tid] + buf.s_lo[256 + tid + 1]) + (buf.s_lo[256 + tid + 2] + buf.s_lo[256 + tid + 3]);
    }
    __syncthreads();
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            buf.s_mix[row16 * 4 + c] = fmaf(gr_xn[(size_t(r_base) * 4u + size_t(c)) * 2048u + size_t(d)], sig0, 0.0f);
            if (has_r1) {
                buf.s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(size_t(r_base + 1) * 4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            buf.s_mix[row16 * 4 + c] = sig0;
            if (has_r1) buf.s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int r_abs = r_base + r;
            if (r_abs < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r_abs) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r_abs) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r_abs) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 clone of imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel
// that also reduces per-CTA (16-elem) partial_amax[rows][128] into already-free s_lo (0 extra SMEM, 0 shfl, 0 atomic).
template <bool UPDATE_R, bool OPT_WARP = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel(const float* __restrict__ partials,
                                                            const float* __restrict__ wd_scales,
                                                            float down_out_scale, int down_n_pad,
                                                            float* __restrict__ gr_lo,
                                                            float* __restrict__ out_inj, bool fused_inj,
                                                            const uint4* __restrict__ w_up,
                                                            const float* __restrict__ wu_scales,
                                                            float up_out_scale,
                                                            const float* __restrict__ gr_xn,
                                                            float* __restrict__ out_mixed,
                                                            float* __restrict__ r_io,
                                                            const float* __restrict__ prev_ao,
                                                            const float* __restrict__ prev_inj,
                                                            int hc_lr, int rows,
                                                            float* __restrict__ partial_amax) {
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128]; // 2,048 B: aligned for float4 vector SMEM reads!
    __shared__ float s_mix[128];  // 512 B -> total raw SMEM = 2,560 B (<= 3,072 B!)
    float* s_lo = reinterpret_cast<float*>(s_lo4);

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6; // 4
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if constexpr (OPT_WARP) {
        if (tid < 32) {
            const int r = tid >> 4;
            if (r < rows) {
                const int r16 = tid & 15;
                const int od = b16 * 16 + r16;
                const float* m4 = &s_mix[(r * 16 + r16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(od)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(od)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(od)] = val;
                s_lo[tid] = fabsf(val);
            }
        }
    } else if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(d)] = val;
                s_lo[r * 16 + row16] = fabsf(val);
            }
        }
    }
    __syncthreads();
    if (tid < rows) {
        const float* pm = s_lo + tid * 16;
        float mx = pm[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) mx = fmaxf(mx, pm[i]);
        partial_amax[size_t(tid) * 128u + size_t(b16)] = mx;
    }
}

// Wave X100: Standalone O-24 clone of the PMAX producer with independent vector-tail staging.
// The final fabs values use s_pmax4 instead of aliasing s_lo; the tail reduction reads four
// float4 values per row. The extra tail barrier deliberately remains to isolate one variable.
template <bool UPDATE_R, bool OPT_WARP = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel(const float* __restrict__ partials,
                                                                const float* __restrict__ wd_scales,
                                                                float down_out_scale, int down_n_pad,
                                                                float* __restrict__ gr_lo,
                                                                float* __restrict__ out_inj, bool fused_inj,
                                                                const uint4* __restrict__ w_up,
                                                                const float* __restrict__ wu_scales,
                                                                float up_out_scale,
                                                                const float* __restrict__ gr_xn,
                                                                float* __restrict__ out_mixed,
                                                                float* __restrict__ r_io,
                                                                const float* __restrict__ prev_ao,
                                                                const float* __restrict__ prev_inj,
                                                                int hc_lr, int rows,
                                                                float* __restrict__ partial_amax) {
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128];  // 2,048 B
    __shared__ float s_mix[128];   // 512 B
    __shared__ float4 s_pmax4[8];  // 128 B -> total raw SMEM = 2,688 B
    float* s_lo = reinterpret_cast<float*>(s_lo4);
    float* s_pmax = reinterpret_cast<float*>(s_pmax4);

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6; // 4
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if constexpr (OPT_WARP) {
        if (tid < 32) {
            const int r = tid >> 4;
            if (r < rows) {
                const int r16 = tid & 15;
                const int od = b16 * 16 + r16;
                const float* m4 = &s_mix[(r * 16 + r16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(od)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(od)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(od)] = val;
                s_pmax[tid] = fabsf(val);
            }
        }
    } else if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(d)] = val;
                s_pmax[r * 16 + row16] = fabsf(val);
            }
        }
    }
    __syncthreads();
    if (tid < rows) {
        const float4* pm4 = s_pmax4 + tid * 4;
        const float4 q0 = pm4[0];
        const float4 q1 = pm4[1];
        const float4 q2 = pm4[2];
        const float4 q3 = pm4[3];
        float mx = fmaxf(fmaxf(q0.x, q0.y), fmaxf(q0.z, q0.w));
        mx = fmaxf(mx, fmaxf(fmaxf(q1.x, q1.y), fmaxf(q1.z, q1.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(q2.x, q2.y), fmaxf(q2.z, q2.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(q3.x, q3.y), fmaxf(q3.z, q3.w)));
        partial_amax[size_t(tid) * 128u + size_t(b16)] = mx;
    }
}

// Wave X94 (Campaign 2A-PMAX): 32-CTA (16 x 2) x 64T high-occupancy 0-shfl pack kernel for n_in=2048, rows=2.
// Strict 0-ULP: reduces partial_amax[r][0..127] via SMEM tree, packs 32 float4/CTA -> x_u32, writes x_part_sums[r][0..15].
__global__ void __launch_bounds__(64, 4)
fast_quant_pack_from_pmax_32cta_r2_kernel(const float* __restrict__ x,
                                          const float* __restrict__ partial_amax,
                                          uint32_t* __restrict__ x_u32,
                                          float* __restrict__ x_scales,
                                          uint32_t* __restrict__ x_part_sums) {
    const int bx = int(blockIdx.x);   // 0..15 (128 floats = 32 float4 per CTA)
    const int r  = int(blockIdx.y);   // 0..1
    const int tid = int(threadIdx.x); // 0..63

    __shared__ float s_pmax[64];
    __shared__ uint32_t s_sum[32];

    const float* pm = partial_amax + size_t(r) * 128u;
    s_pmax[tid] = fmaxf(pm[tid], pm[tid + 64]);
    __syncthreads();
    if (tid < 32) s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 32]);
    __syncthreads();
    if (tid < 16) s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 16]);
    __syncthreads();
    if (tid < 8)  s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 8]);
    __syncthreads();
    if (tid < 4)  s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 4]);
    __syncthreads();
    if (tid < 2)  s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 2]);
    __syncthreads();
    if (tid == 0) s_pmax[0]   = fmaxf(s_pmax[0],   s_pmax[1]);
    __syncthreads();

    const float row_amax = s_pmax[0];
    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (bx == 0 && tid == 0) {
        x_scales[r] = scale;
    }

    if (tid < 32) {
        const size_t w_idx = size_t(bx) * 32u + size_t(tid);
        uint32_t lsum = 0u;
        uint32_t packed = 0x80808080u;
        if (row_amax > 0.0f) {
            const float4 v = reinterpret_cast<const float4*>(x + size_t(r) * 2048u)[w_idx];
            packed = pack4_u8_from_f4(v, inv, lsum);
        } else {
            lsum = 4u * 128u;
        }
        x_u32[size_t(r) * 512u + w_idx] = packed;
        s_sum[tid] = lsum;
    }
    __syncthreads();
    if (tid < 16) s_sum[tid] += s_sum[tid + 16];
    __syncthreads();
    if (tid < 8)  s_sum[tid] += s_sum[tid + 8];
    __syncthreads();
    if (tid < 4)  s_sum[tid] += s_sum[tid + 4];
    __syncthreads();
    if (tid < 2)  s_sum[tid] += s_sum[tid + 2];
    __syncthreads();
    if (tid == 0) {
        x_part_sums[size_t(r) * 16u + size_t(bx)] = s_sum[0] + s_sum[1];
    }
}

// Wave X84: Zero-s_qa, 1-fewer-barrier exact 0-ULP optimization of imma_gr_up_gate_mean_128cta_f32magic_r2_kernel.
// Separates s_lo[512] (2,048 B) and s_mix[128] (512 B) so raw SMEM = 2,580 B <= 3,072 B (0-shfl, no 512 B mutex),
// removing the union WAR barrier before writing s_mix and dead s_qa[16] (64 B).
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel(const float* __restrict__ partials,
                                                  const float* __restrict__ wd_scales,
                                                  float down_out_scale, int down_n_pad,
                                                  float* __restrict__ gr_lo,
                                                  float* __restrict__ out_inj, bool fused_inj,
                                                  const uint4* __restrict__ w_up,
                                                  const float* __restrict__ wu_scales,
                                                  float up_out_scale,
                                                  const float* __restrict__ gr_xn,
                                                  float* __restrict__ out_mixed,
                                                  float* __restrict__ r_io,
                                                  const float* __restrict__ prev_ao,
                                                  const float* __restrict__ prev_inj,
                                                  int hc_lr, int rows) {
    static_assert(!IS_U4_UP, "imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel only implements !IS_U4_UP");
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float s_lo[512]; // strictly 2,048 B (no s_qa[16], no s_mix union!)

    // 1 thread/elem over hc_lr==256
    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (!IS_U4_UP) {
        const int k64 = hc_lr >> 6; // 4
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto f32_u8_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u8_to_f32_magic(ww);
            const float w1 = imma_u8_to_f32_magic(ww >> 8);
            const float w2 = imma_u8_to_f32_magic(ww >> 16);
            const float w3 = imma_u8_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 64 + k4 * 4;
            const float* x0 = s_lo + off;
            const float* x1 = s_lo + 256 + off;
            f32_u8_4(w_cur.x, x0 + 0,  x1 + 0);
            f32_u8_4(w_cur.y, x0 + 16, x1 + 16);
            f32_u8_4(w_cur.z, x0 + 32, x1 + 32);
            f32_u8_4(w_cur.w, x0 + 48, x1 + 48);
            w_cur = w_nxt;
        }
    }
    __shared__ float s_mix[128]; // 512 B -> total raw SMEM = 2,580 B (<< 3,072 B 8-CTA/MP cliff!)
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R, int CTAS>
__global__ void __launch_bounds__((CTAS == 256) ? 128 : 64, 4)
imma_gr_up_gate_mean_ncta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                    const float* __restrict__ lo_sc_in,
                                    const uint32_t* __restrict__ lo_su_in,
                                    const uint4* __restrict__ w_up,
                                    const float* __restrict__ wu_scales,
                                    const uint32_t* __restrict__ wu_sums,
                                    const float* __restrict__ gr_xn,
                                    float* __restrict__ out_mixed,
                                    float* __restrict__ r_io,
                                    const float* __restrict__ prev_ao,
                                    const float* __restrict__ prev_inj,
                                    int hc_lr, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    static_assert(CTAS == 256 || CTAS == 512);
    constexpr int BLOCK_T = (CTAS == 256) ? 128 : 64;
    constexpr int ROWS_PER_CTA = (CTAS == 256) ? 8 : 4;
    constexpr int L_SHIFT = (CTAS == 256) ? 5 : 4;
    constexpr int L_MASK = (CTAS == 256) ? 31 : 15;
    constexpr int SUB_SHIFT = (CTAS == 256) ? 3 : 4;
    constexpr int SUB_MASK = (CTAS == 256) ? 7 : 15;

    const int b_tile = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> L_SHIFT;            // 0..3 (1 quarter per HC stream)
    const int l_tile = tid & L_MASK;         // 0..31 (256 CTA) or 0..15 (512 CTA)
    const int row_local = l_tile >> 2;       // 0..7 (256 CTA) or 0..3 (512 CTA)
    const int k4 = l_tile & 3;               // 0..3
    const int b64 = b_tile >> SUB_SHIFT;     // 0..31
    const int sub = b_tile & SUB_MASK;       // 0..7 (256 CTA) or 0..15 (512 CTA)
    const int loff = sub * (L_MASK + 1) + l_tile; // 0..255
    const int d = b_tile * ROWS_PER_CTA + row_local;

    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * ROWS_PER_CTA * 4];
        uint32_t s_red[2 * BLOCK_T];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2560u,
                  "gr_up_gate_mean_ncta raw SMEM must stay <= 2,560 B");

    constexpr int LO_WORDS = R * 64;
#pragma unroll
    for (int i = tid; i < LO_WORDS; i += BLOCK_T) {
        const int r = i >> 6;
        buf.s_lo[i] = (r < rows) ? lo_u32[i] : 0x80808080u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }
    if constexpr (UPDATE_R) {
#pragma unroll
        for (int r_base = 0; r_base < R; r_base += 4) {
            const int rr = r_base + k4;
            if (rr < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rr) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rr) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rr) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rr) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem_n<BLOCK_T>(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a2, a3, buf.s_red);
    } else if constexpr (R == 3) {
        unsigned int a2_zero = 0u;
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a2, a2_zero, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * ROWS_PER_CTA + row_local) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * ROWS_PER_CTA + row_local) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 3) {
            store_stream(2, a2);
        }
        if constexpr (R >= 4) {
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * ROWS_PER_CTA + row_local) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X22-C: Single-Launch 2-Half GR Up-Gate-Mean for rows in [9..16] (grid=128 CTAs, 256T).
// Runs an unrolled-1 outer 2-half loop reusing the exact R=8 2,112 B 4-Cluster SMEM body; each CTA's
// weight slice is only 16 KiB (U8) / 8 KiB (U4) so half 1 hits L1 cache with 0-ULP equivalence & 0 __shfl.
#if defined(__MUSA_BUILD__)
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r8_2half_kernel(const uint32_t* __restrict__ lo_u32,
                                            const float* __restrict__ lo_sc_in,
                                            const uint32_t* __restrict__ lo_su_in,
                                            const uint4* __restrict__ w_up,
                                            const float* __restrict__ wu_scales,
                                            const uint32_t* __restrict__ wu_sums,
                                            const float* __restrict__ gr_xn,
                                            float* __restrict__ out_mixed,
                                            float* __restrict__ r_io,
                                            const float* __restrict__ prev_ao,
                                            const float* __restrict__ prev_inj,
                                            int hc_lr, int rows) {
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[8 * 64]; // 2,048 B
        float s_mix[8 * 64];   // 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2560u,
                  "gr_up_gate_mean_128cta_r8_2half raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
        if (h_rows <= 0) break;
        if (half > 0) __syncthreads(); // WAR barrier: retire buf.s_mix reads before next half buf.s_lo loads

        const uint32_t* lo_u32_h = lo_u32 + size_t(r_base) * 64u;
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid] = (r0 < h_rows) ? lo_u32_h[tid] : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < h_rows) ? lo_u32_h[256 + tid] : 0x80808080u;
        if (tid < 8) {
            s_lo_sc[tid] = (tid < h_rows) ? lo_sc_in[r_base + tid] : 0.0f;
            s_lo_su[tid] = (tid < h_rows) ? lo_su_in[r_base + tid] : 0u;
        }
        if constexpr (UPDATE_R) {
            if (k4 < h_rows) {
                const int rg = r_base + k4;
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
            const int r2 = 4 + k4;
            if (r2 < h_rows) {
                const int rg = r_base + r2;
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
        __syncthreads();

        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

        if constexpr (IS_U4_UP) {
            const int k128 = hc_lr >> 7;
            if (k128 > 0) {
                const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
                auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                    a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                    a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                    a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                    a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
                };
                uint4 w_cur = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < k128; ++kt) {
                    const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    const int off = kt * 32 + k4;
                    dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                    dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                    w_cur = w_nxt;
                }
            }
        } else {
            const int k64 = hc_lr >> 6;
            if (k64 > 0) {
                const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
                auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                    a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                    a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
                };
                uint4 w_cur = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < k64; ++kt) {
                    const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    const int off = kt * 16 + k4;
                    dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                    dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                    w_cur = w_nxt;
                }
            }
        }

        __syncthreads();
        imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);

        if (k4 == 0) {
            const int mr = c * 2048 + d;
            const uint32_t wu_su = wu_sums[mr];
            const float wu_sc = wu_scales[mr];
            auto store_stream = [&](int r, uint32_t dot) {
                if (r >= h_rows) return;
                const int rg = r_base + r;
                const float lo_sc = s_lo_sc[r];
                const uint32_t lo_su = s_lo_su[r];
                int32_t sd;
                if constexpr (IS_U4_UP) {
                    sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                } else {
                    sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                }
                const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
                const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
                const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
                if ((c & 1) == 0) {
                    const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                    buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
                } else {
                    buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
                }
            };
            store_stream(0, a0);
            store_stream(1, a1);
            store_stream(2, a2);
            store_stream(3, a3);
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
        __syncthreads();
        if (c == 0 && k4 == 0) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < h_rows) {
                    const int rg = r_base + r;
                    const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                    const float xv1 = gr_xn[(size_t(rg) * 4u + 1u) * 2048u + size_t(d)];
                    const float xv3 = gr_xn[(size_t(rg) * 4u + 3u) * 2048u + size_t(d)];
                    const float mh01 = fmaf(xv1, m4[1], m4[0]);
                    const float mh23 = fmaf(xv3, m4[3], m4[2]);
                    out_mixed[size_t(rg) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
                }
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X23-A: 0-Loop 4-Cluster 2-Half Grid GR Up-Gate-Mean for rows in [9..16] (grid=256 CTAs, 256T).
// Adjacent CTAs (2*b16, 2*b16+1) map to (half=0, half=1) on the exact same 16 KiB (U8) / 8 KiB (U4) weight slice,
// eliminating the outer 2-half loop (drops V=64..75 1/2-Cluster -> <=48 4-Cluster, 0-ULP, 0 __shfl).
#if defined(__MUSA_BUILD__)
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel(const uint32_t* __restrict__ lo_u32,
                                                 const float* __restrict__ lo_sc_in,
                                                 const uint32_t* __restrict__ lo_su_in,
                                                 const uint4* __restrict__ w_up,
                                                 const float* __restrict__ wu_scales,
                                                 const uint32_t* __restrict__ wu_sums,
                                                 const float* __restrict__ gr_xn,
                                                 float* __restrict__ out_mixed,
                                                 float* __restrict__ r_io,
                                                 const float* __restrict__ prev_ao,
                                                 const float* __restrict__ prev_inj,
                                                 int hc_lr, int rows) {
    const int half = int(blockIdx.x) & 1;
    const int b16 = int(blockIdx.x) >> 1; // 0..127
    const int r_base = half * 8;
    const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
    if (h_rows <= 0) return;

    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[8 * 64]; // 2,048 B
        float s_mix[8 * 64];   // 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2560u,
                  "gr_up_gate_mean_128cta_r8_2half_grid raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    const uint32_t* lo_u32_h = lo_u32 + size_t(r_base) * 64u;
    const int r0 = tid >> 6;
    const int r1 = r0 + 4;
    buf.s_lo[tid] = (r0 < h_rows) ? lo_u32_h[tid] : 0x80808080u;
    buf.s_lo[256 + tid] = (r1 < h_rows) ? lo_u32_h[256 + tid] : 0x80808080u;
    if (tid < 8) {
        s_lo_sc[tid] = (tid < h_rows) ? lo_sc_in[r_base + tid] : 0.0f;
        s_lo_su[tid] = (tid < h_rows) ? lo_su_in[r_base + tid] : 0u;
    }
    if constexpr (UPDATE_R) {
        if (k4 < h_rows) {
            const int rg = r_base + k4;
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
            const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        const int r2 = 4 + k4;
        if (r2 < h_rows) {
            const int rg = r_base + r2;
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
            const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
    imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);

    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= h_rows) return;
            const int rg = r_base + r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        store_stream(2, a2);
        store_stream(3, a3);
        store_stream(4, a4);
        store_stream(5, a5);
        store_stream(6, a6);
        store_stream(7, a7);
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < h_rows) {
                const int rg = r_base + r;
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(rg) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(rg) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(rg) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X8-C: 32-CTA Single-Pass No-Split-K GR Down (eliminates partials + finish_lo_quant + 68-CTA 4-CTA tail wave!).
// Grid=(hc_lr/8, 1) -> 32 CTAs (1.000 full wave on S80 for hc_lr=256). Each CTA computes 8 gr_lo outputs
// across all 4 ks segments in exact (((p0+p1)+p2)+p3) order (0-ULP); CTAs b8<4 piggyback 1 out_inj row each.
template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_singlepass_rN_kernel(const uint4* __restrict__ w,
                                  const uint32_t* __restrict__ seg_u32,
                                  const float* __restrict__ seg_sc,
                                  const uint32_t* __restrict__ seg_su,
                                  const float* __restrict__ wd_scales,
                                  float down_out_scale,
                                  float* __restrict__ gr_lo,
                                  float* __restrict__ out_inj, bool fused_inj,
                                  int n_in, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int row8 = lane32 >> 2;
    const int k4 = lane32 & 3;
    const int k_sub = tid >> 5; // 0..7

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ float s_sum4[R][8];
    __shared__ float s_inj[R];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_sum4) + sizeof(s_inj) <= 2700u,
                  "gr_down_singlepass_rN raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);

    auto load_chunk = [&](int ks, int p) {
        const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    const int k_tiles_total = IS_U4 ? (n_in >> 7) : (n_in >> 6);
    const int k_tiles_seg = k_tiles_total >> 2;
    const int k_p = k_tiles_seg / kPasses;
    const uint4* w_row_base = w + size_t(b64) * size_t(k_tiles_total) * 256u + size_t(sub8 * 32 + lane32);

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        load_chunk(ks, 0);
        __syncthreads();

        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        unsigned int wsum = 0u;
        const int kt_beg = ks * k_tiles_seg;

        if constexpr (IS_U4) {
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                    acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
                }
                if constexpr (R == 8) {
                    acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                    acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                    acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                    acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
                }
                wsum = __dp4a(lo, 0x01010101u, wsum);
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
                acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                    acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
                }
                if constexpr (R == 8) {
                    acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                    acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                    acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                    acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
                }
                wsum = __dp4a(hi, 0x01010101u, wsum);
            };
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = w_row_base[size_t(kt_beg + p * k_p + kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_w(wv.x, xp0 + 0);
                    dp_u4_w(wv.y, xp0 + 8);
                    dp_u4_w(wv.z, xp0 + 16);
                    dp_u4_w(wv.w, xp0 + 24);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(ks, p + 1);
                    __syncthreads();
                }
            }
        } else {
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
                acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                    acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
                }
                if constexpr (R == 8) {
                    acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                    acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                    acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                    acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
                }
                wsum = __dp4a(ww, 0x01010101u, wsum);
            };
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = w_row_base[size_t(kt_beg + p * k_p + kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(ks, p + 1);
                    __syncthreads();
                }
            }
        }

        __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
        imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
        if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
        if constexpr (R == 8) {
            imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
            imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
        }
        imma_reduce4_u32_smem(wsum, sm.sx);

        if (k4 == 0) {
            const int rslot = k_sub * 8 + row8;
            sm.sr_a[0][rslot] = acc0;
            sm.sr_a[1][rslot] = acc1;
            if constexpr (R >= 4) {
                sm.sr_a[2][rslot] = acc2;
                sm.sr_a[3][rslot] = acc3;
            }
            if constexpr (R == 8) {
                sm.sr_a[4][rslot] = acc4;
                sm.sr_a[5][rslot] = acc5;
                sm.sr_a[6][rslot] = acc6;
                sm.sr_a[7][rslot] = acc7;
            }
            sr_w[rslot] = wsum;
        }
        __syncthreads();

        if (tid < 8) {
            uint32_t ws_u = 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) ws_u += sr_w[k * 8 + tid];
            const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    const float p_ks = float(sd) * seg_sc[sc_base + size_t(ri)];
                    s_sum4[ri][tid] = (ks == 0) ? p_ks : (s_sum4[ri][tid] + p_ks);
                }
            }
        }
        if (ks + 1 < 4) __syncthreads();
    }

    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < hc_lr) {
            const float wds = wd_scales[mr] * down_out_scale;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    const float v = (s_sum4[ri][tid] * wds) * 0.25f;
#if defined(__MUSA_ARCH__)
                    const float y = v * herd::musa_math::sigmoidf_fast(v);
#else
                    const float y = v / (1.0f + __expf(-v));
#endif
                    gr_lo[size_t(ri) * size_t(hc_lr) + size_t(mr)] = y;
                }
            }
        }
    }

    // LPT piggyback of the 4 out_inj rows (hc_lr + 0..3) onto CTAs b8 = 0..3 (CTA-uniform!).
    const bool do_inj = fused_inj && (out_inj != nullptr) && (b8 < 4);
    if (do_inj) {
        __syncthreads(); // WAR guard before reusing sm.sx / sr_w
        const int mr_inj = hc_lr + b8;
        const int b64_i = mr_inj >> 6;
        const int r64_i = mr_inj & 63;
        const int k_sub_i = tid >> 2; // 0..63
        const int k4_i = tid & 3;
        const int active_t = k_p * 4; // <= 64
        const uint4* wi_base = w + size_t(b64_i) * size_t(k_tiles_total) * 256u + size_t(r64_i * 4 + k4_i);

#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            load_chunk(ks, 0);
            __syncthreads();

            unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
            unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
            unsigned int wsum = 0u;
            const int kt_beg = ks * k_tiles_seg;

            if constexpr (IS_U4) {
                auto dp_u4_i = [&](uint32_t ww, const uint32_t* xp0) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                    acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                        acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
                    }
                    if constexpr (R == 8) {
                        acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                        acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                        acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                        acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
                    }
                    wsum = __dp4a(lo, 0x01010101u, wsum);
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
                    acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                        acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
                    }
                    if constexpr (R == 8) {
                        acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                        acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                        acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                        acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
                    }
                    wsum = __dp4a(hi, 0x01010101u, wsum);
                };
#pragma unroll 1
                for (int p = 0; p < kPasses; ++p) {
                    if (k_sub_i < k_p) {
                        const uint4 wv = wi_base[size_t(kt_beg + p * k_p + k_sub_i) * 256u];
                        const uint32_t* xp0 = sm.sx + k_sub_i * 32 + k4_i;
                        dp_u4_i(wv.x, xp0 + 0);
                        dp_u4_i(wv.y, xp0 + 8);
                        dp_u4_i(wv.z, xp0 + 16);
                        dp_u4_i(wv.w, xp0 + 24);
                    }
                    if (p + 1 < kPasses) {
                        __syncthreads();
                        load_chunk(ks, p + 1);
                        __syncthreads();
                    }
                }
            } else {
                auto dp_u8_i = [&](uint32_t ww, const uint32_t* xp0) {
                    acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                    acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                        acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
                    }
                    if constexpr (R == 8) {
                        acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                        acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                        acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                        acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
                    }
                    wsum = __dp4a(ww, 0x01010101u, wsum);
                };
#pragma unroll 1
                for (int p = 0; p < kPasses; ++p) {
                    if (k_sub_i < k_p) {
                        const uint4 wv = wi_base[size_t(kt_beg + p * k_p + k_sub_i) * 256u];
                        const uint32_t* xp0 = sm.sx + k_sub_i * 16 + k4_i;
                        dp_u8_i(wv.x, xp0 + 0);
                        dp_u8_i(wv.y, xp0 + 4);
                        dp_u8_i(wv.z, xp0 + 8);
                        dp_u8_i(wv.w, xp0 + 12);
                    }
                    if (p + 1 < kPasses) {
                        __syncthreads();
                        load_chunk(ks, p + 1);
                        __syncthreads();
                    }
                }
            }

            __syncthreads(); // WAR guard before reusing sm.sx[0..R*64-1] and sr_w[0..63]
            if (tid < active_t) {
                sr_w[tid] = wsum;
                sm.sx[0 * 64 + tid] = acc0;
                sm.sx[1 * 64 + tid] = acc1;
                if constexpr (R >= 4) {
                    sm.sx[2 * 64 + tid] = acc2;
                    sm.sx[3 * 64 + tid] = acc3;
                }
                if constexpr (R == 8) {
                    sm.sx[4 * 64 + tid] = acc4;
                    sm.sx[5 * 64 + tid] = acc5;
                    sm.sx[6 * 64 + tid] = acc6;
                    sm.sx[7 * 64 + tid] = acc7;
                }
            }
            __syncthreads();

            if (tid < R && tid < rows) {
                uint32_t ws_u = 0u;
                uint32_t dot_u = 0u;
                const uint32_t* ap = sm.sx + tid * 64;
#pragma unroll 1
                for (int k = 0; k < active_t; ++k) {
                    ws_u += sr_w[k];
                    dot_u += ap[k];
                }
                const size_t sc_base = size_t(ks) * 8u;
                const uint32_t xsu_r = seg_su[sc_base + size_t(tid)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                const float p_ks = float(sd) * seg_sc[sc_base + size_t(tid)];
                s_inj[tid] = (ks == 0) ? p_ks : (s_inj[tid] + p_ks);
            }
            if (ks + 1 < 4) __syncthreads();
        }

        if (tid < R && tid < rows) {
            out_inj[size_t(tid) * 4u + size_t(b8)] = s_inj[tid] * (wd_scales[mr_inj] * down_out_scale);
        }
    }
}

// Wave X8-C: 128-CTA 0-shfl Inline-Lo-Quant + Up-Gate-Mean (pairs with imma_gr_down_singlepass_rN_kernel).
// Reads only SLC-hot gr_lo (1 KiB/row -> 4x less traffic than legacy partials), 64T float4 direct pack4_u8
// (0 shfl, 0 expf in prologue, UPDATE_R=false, raw SMEM 2,400 B << 3 KiB 4-Cluster cliff, 0-ULP).
template <int R, bool IS_U4_UP>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_inline_lo_128cta_rN_kernel(const float* __restrict__ gr_lo,
                                      const uint4* __restrict__ w_up,
                                      const float* __restrict__ wu_scales,
                                      const uint32_t* __restrict__ wu_sums,
                                      const float* __restrict__ gr_xn,
                                      float* __restrict__ out_mixed,
                                      float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ union {
        float f[64];
        uint32_t u[64];
    } s_q;
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_q) + sizeof(s_q8) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_up_inline_lo_128cta raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    // Phase 1: 64T float4 0-shfl inline quantization of SLC-hot gr_lo (1 KiB/row, 0-ULP vs finish_lo_quant).
    const int n4 = hc_lr >> 2; // 32 (hc_lr=128) or 64 (hc_lr=256)
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < n4) {
            v4 = reinterpret_cast<const float4*>(gr_lo + size_t(r) * size_t(hc_lr))[tid];
            s_q.f[tid] = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
        }
        __syncthreads();
        if (tid < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = tid * 8 + k;
                if (idx < n4) m = fmaxf(m, s_q.f[idx]);
            }
            s_q8[tid] = m;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (tid < n4) {
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                buf.s_lo[r * 64 + tid] = pack4_u8_from_f4(v4, lo_inv, lsum);
            } else {
                buf.s_lo[r * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
            s_q.u[tid] = lsum;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) tot_su += s_q.u[k];
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            s_lo_su[r] = tot_su;
        }
        if (r + 1 < rows) __syncthreads();
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoidf_fast gate + exact 4-stream mean.
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X65-D2: 64-CTA 0-shfl GR Down for DO_MOE=false (hc_ffn, 40x/beat) rows in {3, 4}.
// Opt-in via musa_gr_fpd_r34=1 (default OFF, fail-closed); leaves the retired R==4
// fused single-kernel path and the existing R==2 split path untouched. Uses 4-pass chunking
// over sm.sx[512] (kStride=128, kPasses=4) so static SMEM stays exactly 2,656 B (<< 3,072 B
// 4-Cluster hard limit): sm 2048B + sr_w 256B + s_xsc 16B + s_xsu 16B + sr_inj 256B +
// sr_inj_w 64B = 2656B. Consumes seg_* scratch written by imma_gr_fused_prep_r2_kernel
// (r_io read-only; deferred r_io update executes race-free in finish_up UPDATE_R=true).
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fpd_r34_down_64cta_kernel(const uint4* __restrict__ w,
                                   const uint32_t* __restrict__ seg_u32,
                                   const float* __restrict__ seg_sc,
                                   const uint32_t* __restrict__ seg_su,
                                   float* __restrict__ partials,
                                   int n_in, int n_out_padded, int rows,
                                   int inj_row_base) {
    constexpr int R = 4;
    if (rows < 3 || rows > 4) return;
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    constexpr int kSxWords = 512;
    __shared__ union {
        uint32_t sx[kSxWords];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ float s_xsc[R];
    __shared__ uint32_t s_xsu[R];
    __shared__ unsigned int sr_inj[R][16];
    __shared__ unsigned int sr_inj_w[16];
    // R==4 4-pass static-SMEM ledger: 2048 + 256 + 16 + 16 + 256 + 64 = 2656 B (<= 3072 B).
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2656u,
                  "gr_fpd_r34_down_64cta raw SMEM exceeded budget");

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    auto load_chunk = [&](int p) {
        const int ri = tid >> 7;
        const int wi = tid & 127;
        const int off = p * 128 + wi;
        sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
        sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
    };

    load_chunk(0);
    if (tid < R) {
        s_xsc[tid] = (tid < rows) ? seg_sc[size_t(ks) * 8u + size_t(tid)] : 0.0f;
        s_xsu[tid] = (tid < rows) ? seg_su[size_t(ks) * 8u + size_t(tid)] : 2048u * 128u;
    }
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) sr_inj[ri][tid] = 0u;
    }
    __syncthreads();

    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 4
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.y, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.z, xp0 + 16);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.w, xp0 + 24);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k128) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u4 = [&](uint32_t ww, const uint32_t* xpi) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsum_i = __dp4a(lo, 0x01010101u, wsum_i);
                    wsum_i = __dp4a(hi, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        unsigned int ia = sr_inj[ri][slot16];
                        ia = __dp4a(lo, xpi[ri * kStride], ia);
                        ia = __dp4a(hi, xpi[ri * kStride + 4], ia);
                        sr_inj[ri][slot16] = ia;
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_inj_u4(wvi.x, xp0 + 0);
                    dp_inj_u4(wvi.y, xp0 + 8);
                    dp_inj_u4(wvi.z, xp0 + 16);
                    dp_inj_u4(wvi.w, xp0 + 24);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 8
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.y, xp0 + 4);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.z, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.w, xp0 + 12);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k64) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u8 = [&](uint32_t ww, const uint32_t* xpi) {
                    wsum_i = __dp4a(ww, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        sr_inj[ri][slot16] = __dp4a(ww, xpi[ri * kStride], sr_inj[ri][slot16]);
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_inj_u8(wvi.x, xp0 + 0);
                    dp_inj_u8(wvi.y, xp0 + 4);
                    dp_inj_u8(wvi.z, xp0 + 8);
                    dp_inj_u8(wvi.w, xp0 + 12);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        sm.sr_a[2][rslot] = acc2;
        sm.sr_a[3][rslot] = acc3;
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * s_xsc[ri];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += sr_inj_w[s];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += sr_inj[ri][s];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * s_xsc[ri];
            }
        }
    }
}

// Wave X10-A Part B: 128-CTA 0-shfl / 64T-float4 / SFU Fused Finish + Lo-Quant + Up-Gate-Mean.
// Eliminates ALL 80x/beat imma_gr_finish_lo_quant_kernel micro-launches without legacy CF-06 shfl
// contention or slow __expf: Phase 1 uses only tid < n4 (64T) float4 reads of SLC-hot partials,
// strict left-associative 4-partial sums, native SFU sigmoidf_fast, and double-buffered s_qf/s_qu
// (2*rows + 2 barriers total, 0 WAR/RAW races, raw SMEM <= 2,656 B << 3 KiB, 100% 0-ULP).
template <int R, bool IS_U4_UP, bool UPDATE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_0shfl_128cta_rN_kernel(const float* __restrict__ partials,
                                         const float* __restrict__ wd_scales,
                                         float down_out_scale, int down_n_pad,
                                         float* __restrict__ gr_lo,
                                         float* __restrict__ out_inj, bool fused_inj,
                                         const uint4* __restrict__ w_up,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const float* __restrict__ gr_xn,
                                         float* __restrict__ out_mixed,
                                         float up_out_scale, int hc_lr, int rows,
                                         float* __restrict__ r_io_upd = nullptr,
                                         const float* __restrict__ block_out_upd = nullptr,
                                         const float* __restrict__ prev_inj_upd = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8);
    if (rows <= 0) return;
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ float s_qf[64];
    __shared__ uint32_t s_qu[64];
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_qf) + sizeof(s_qu) + sizeof(s_q8) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_finish_up_0shfl_128cta raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    // Phase 1: 64T float4 0-shfl fused finish_lo_quant (strictly 0-ULP vs imma_gr_finish_lo_quant_kernel).
    const int n4 = hc_lr >> 2; // 32 (hc_lr=128) or 64 (hc_lr=256)
    const size_t pad_s = size_t(down_n_pad);
    float4 wds4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n4) {
        const float4 raw_wds = reinterpret_cast<const float4*>(wd_scales)[tid];
        wds4 = make_float4(raw_wds.x * down_out_scale, raw_wds.y * down_out_scale,
                           raw_wds.z * down_out_scale, raw_wds.w * down_out_scale);
    }
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && tid < 4)
                              ? (wd_scales[hc_lr + tid] * down_out_scale)
                              : 0.0f;

    auto silu_eval = [](float v) -> float {
#if defined(__MUSA_ARCH__)
        return v * herd::musa_math::sigmoidf_fast(v);
#else
        return v / (1.0f + __expf(-v));
#endif
    };

#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * pad_s;
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const size_t mr = size_t(hc_lr + tid);
            const float sum4_inj = ((pbase[0u * pad_s + mr] + pbase[1u * pad_s + mr])
                                  + pbase[2u * pad_s + mr]) + pbase[3u * pad_s + mr];
            out_inj[size_t(r) * 4u + size_t(tid)] = sum4_inj * wds_inj;
        }
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < n4) {
            const float4 p0 = reinterpret_cast<const float4*>(pbase + 0u * pad_s)[tid];
            const float4 p1 = reinterpret_cast<const float4*>(pbase + 1u * pad_s)[tid];
            const float4 p2 = reinterpret_cast<const float4*>(pbase + 2u * pad_s)[tid];
            const float4 p3 = reinterpret_cast<const float4*>(pbase + 3u * pad_s)[tid];
            const float vx = ((((p0.x + p1.x) + p2.x) + p3.x) * wds4.x) * 0.25f;
            const float vy = ((((p0.y + p1.y) + p2.y) + p3.y) * wds4.y) * 0.25f;
            const float vz = ((((p0.z + p1.z) + p2.z) + p3.z) * wds4.z) * 0.25f;
            const float vw = ((((p0.w + p1.w) + p2.w) + p3.w) * wds4.w) * 0.25f;
            y4 = make_float4(silu_eval(vx), silu_eval(vy), silu_eval(vz), silu_eval(vw));
            if (b16 == 0 && gr_lo) {
                reinterpret_cast<float4*>(gr_lo + size_t(r) * size_t(hc_lr))[tid] = y4;
            }
            s_qf[tid] = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
        }
        __syncthreads(); // Sync A: s_qf[0..n4-1] ready & previous row s_qu[0..n4-1] ready
        if (tid < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = tid * 8 + k;
                if (idx < n4) m = fmaxf(m, s_qf[idx]);
            }
            s_q8[tid] = m;
        }
        if (r > 0 && tid == 0) {
            uint32_t prev_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) prev_su += s_qu[k];
            s_lo_su[r - 1] = prev_su;
        }
        __syncthreads(); // Sync B: s_q8 ready, s_qf retired for next row, previous s_qu retired
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (tid < n4) {
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                buf.s_lo[r * 64 + tid] = pack4_u8_from_f4(y4, lo_inv, lsum);
            } else {
                buf.s_lo[r * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
            s_qu[tid] = lsum;
        }
        if (tid == 0) {
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        }
    }
    __syncthreads(); // Final row s_qu ready
    if (tid == 0) {
        uint32_t last_su = 0u;
#pragma unroll 1
        for (int k = 0; k < n4; ++k) last_su += s_qu[k];
        s_lo_su[rows - 1] = last_su;
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoidf_fast gate + exact 4-stream mean.
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
    // Wave X10-C1: Compile-time gated race-free deferred r_io update (128 CTA x 64 k4==0 threads = exact 8192 coverage!).
    if constexpr (UPDATE_R) {
        if (r_io_upd && k4 == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    const float pv = prev_inj_upd[size_t(r) * 4u + size_t(c)] * 0.25f;
#if defined(__MUSA_ARCH__)
                    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(pv);
#else
                    const float gw = 2.0f * (1.0f / (1.0f + expf(-pv)));
#endif
                    const size_t roff = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io_upd[roff] = fmaf(block_out_upd[size_t(r) * 2048u + size_t(d)], gw, r_io_upd[roff]);
                }
            }
        }
    }
}

// Wave CDM-9G-1: 128-CTA Fused GR Finish + Lo-Quant + Up-Gate-Mean (cuts 80 micro-launches/beat!).
// Eliminates the 2/4/8-CTA imma_gr_finish_lo_quant_kernel full-GPU drain by folding SLC-hot
// 4-partial reduction + SiLU + Compact-U8 quantize directly into the 128-CTA prologue.
// Separate s_wmax[8] & s_wsum[8] (+64 B) form a race-free alternating-sync pipeline across rows:
// R=2: 592 B, R=4: 1120 B, R=8: 2176 B raw SMEM (strictly <= 3072 B 4-Cluster cliff, 0 atomics, 0-ULP).
template <int R, bool IS_U4_UP, bool UPDATE_R, bool P1_PAR4 = false, bool P2_PF4 = false, bool P1_PF_UP = false, bool SPLIT_BUF = false, bool DROP_B2 = false, bool P2_PF_GRXN = false, bool P2_PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_128cta_rN_kernel(const float* __restrict__ partials,
                                   const float* __restrict__ wd_scales,
                                   float down_out_scale, int down_n_pad,
                                   float* __restrict__ gr_lo,
                                   float* __restrict__ out_inj, bool fused_inj,
                                   const uint4* __restrict__ w_up,
                                   const float* __restrict__ wu_scales,
                                   const uint32_t* __restrict__ wu_sums,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ out_mixed,
                                   float* __restrict__ r_io,
                                   const float* __restrict__ prev_ao,
                                   const float* __restrict__ prev_inj,
                                   float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x); // 0..127 (128 CTAs = 4 CTAs/MP across all 32 MPs)
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 8 rows x 16 cols x 4 streams = 2,048 B
    } buf;
    __shared__ float s_mix_sep[SPLIT_BUF ? (R * 64) : 1];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_wsum4_top[(DROP_B2 && R == 4) ? 4 : 1][8];

    // Phase 1: Fused finish_lo_quant prologue (0-ULP identical to imma_gr_finish_lo_quant_kernel).
    // Only CTA b16 == 0 publishes global gr_lo and out_inj to eliminate multi-CTA write races.
    const float wds_tid = (tid < hc_lr) ? (wd_scales[tid] * down_out_scale) : 0.0f;
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && tid < 4)
                              ? (wd_scales[hc_lr + tid] * down_out_scale)
                              : 0.0f;
    uint4 w_up_pf0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (P1_PF_UP && R == 4 && P1_PAR4 && !IS_U4_UP) {
        const int k64_pf = hc_lr >> 6;
        if (k64_pf > 0) {
            const int c_pf = tid >> 6;
            const int b64_pf = b16 >> 2;
            const int loff_pf = (b16 & 3) * 64 + (tid & 63);
            const uint4* wp_pf = w_up + size_t(c_pf * 32 + b64_pf) * size_t(k64_pf) * 256u + size_t(loff_pf);
            w_up_pf0 = wp_pf[0];
        }
    }
    if constexpr (P1_PAR4 && R == 4) {
        __shared__ float s_wmax4[4][8];
        __shared__ uint32_t s_wsum4[4][8];
        const size_t np = size_t(down_n_pad);
        const size_t row_stride = 4u * np;
        const float* p0 = partials + 0u * row_stride;
        const float* p1 = partials + 1u * row_stride;
        const float* p2 = partials + 2u * row_stride;
        const float* p3 = partials + 3u * row_stride;
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float s0 = p0[0 * np + size_t(mr_inj)] + p0[1 * np + size_t(mr_inj)] + p0[2 * np + size_t(mr_inj)] + p0[3 * np + size_t(mr_inj)];
            const float s1 = p1[0 * np + size_t(mr_inj)] + p1[1 * np + size_t(mr_inj)] + p1[2 * np + size_t(mr_inj)] + p1[3 * np + size_t(mr_inj)];
            const float s2 = p2[0 * np + size_t(mr_inj)] + p2[1 * np + size_t(mr_inj)] + p2[2 * np + size_t(mr_inj)] + p2[3 * np + size_t(mr_inj)];
            const float s3 = p3[0 * np + size_t(mr_inj)] + p3[1 * np + size_t(mr_inj)] + p3[2 * np + size_t(mr_inj)] + p3[3 * np + size_t(mr_inj)];
            out_inj[0u * 4u + size_t(tid)] = s0 * wds_inj;
            out_inj[1u * 4u + size_t(tid)] = s1 * wds_inj;
            out_inj[2u * 4u + size_t(tid)] = s2 * wds_inj;
            out_inj[3u * 4u + size_t(tid)] = s3 * wds_inj;
        }
        const float t0 = p0[0 * np + size_t(tid)] + p0[1 * np + size_t(tid)] + p0[2 * np + size_t(tid)] + p0[3 * np + size_t(tid)];
        const float t1 = p1[0 * np + size_t(tid)] + p1[1 * np + size_t(tid)] + p1[2 * np + size_t(tid)] + p1[3 * np + size_t(tid)];
        const float t2 = p2[0 * np + size_t(tid)] + p2[1 * np + size_t(tid)] + p2[2 * np + size_t(tid)] + p2[3 * np + size_t(tid)];
        const float t3 = p3[0 * np + size_t(tid)] + p3[1 * np + size_t(tid)] + p3[2 * np + size_t(tid)] + p3[3 * np + size_t(tid)];
        const float v0 = (t0 * wds_tid) * 0.25f;
        const float v1 = (t1 * wds_tid) * 0.25f;
        const float v2 = (t2 * wds_tid) * 0.25f;
        const float v3 = (t3 * wds_tid) * 0.25f;
        const float y0 = v0 / (1.0f + __expf(-v0));
        const float y1 = v1 / (1.0f + __expf(-v1));
        const float y2 = v2 / (1.0f + __expf(-v2));
        const float y3 = v3 / (1.0f + __expf(-v3));
        if (b16 == 0 && gr_lo) {
            gr_lo[0u * size_t(hc_lr) + size_t(tid)] = y0;
            gr_lo[1u * size_t(hc_lr) + size_t(tid)] = y1;
            gr_lo[2u * size_t(hc_lr) + size_t(tid)] = y2;
            gr_lo[3u * size_t(hc_lr) + size_t(tid)] = y3;
        }
        auto wmax32 = [](float a) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
            return a;
        };
        const float m0 = wmax32(fabsf(y0));
        const float m1 = wmax32(fabsf(y1));
        const float m2 = wmax32(fabsf(y2));
        const float m3 = wmax32(fabsf(y3));
        if ((tid & 31) == 0) {
            const int wi = tid >> 5;
            s_wmax4[0][wi] = m0; s_wmax4[1][wi] = m1;
            s_wmax4[2][wi] = m2; s_wmax4[3][wi] = m3;
        }
        __syncthreads();
        auto rmax8 = [&](int r) {
            const float* sw = s_wmax4[r];
            return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                         fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
        };
        auto quant_pack = [&](int r, float y, float ramax) -> uint32_t {
            const float lo_inv = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
            const uint32_t u = (ramax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            const uint32_t b0 = u & 0xFFu;
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if ((tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            return u;
        };
        const float amax0 = rmax8(0), amax1 = rmax8(1), amax2 = rmax8(2), amax3 = rmax8(3);
        const uint32_t u0 = quant_pack(0, y0, amax0);
        const uint32_t u1 = quant_pack(1, y1, amax1);
        const uint32_t u2 = quant_pack(2, y2, amax2);
        const uint32_t u3 = quant_pack(3, y3, amax3);
        auto wsum32 = [](uint32_t v) {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        const uint32_t su0 = wsum32(u0), su1 = wsum32(u1), su2 = wsum32(u2), su3 = wsum32(u3);
        if constexpr (DROP_B2 && R == 4) {
            if ((tid & 31) == 0) {
                const int wi = tid >> 5;
                s_wsum4_top[0][wi] = su0; s_wsum4_top[1][wi] = su1;
                s_wsum4_top[2][wi] = su2; s_wsum4_top[3][wi] = su3;
            }
            if (tid < 4) {
                const int r = tid;
                const float ramax = (r == 0) ? amax0 : ((r == 1) ? amax1 : ((r == 2) ? amax2 : amax3));
                s_lo_sc[r] = ((ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            }
        } else {
            if ((tid & 31) == 0) {
                const int wi = tid >> 5;
                s_wsum4[0][wi] = su0; s_wsum4[1][wi] = su1;
                s_wsum4[2][wi] = su2; s_wsum4[3][wi] = su3;
            }
            __syncthreads();
            if (tid < 4) {
                const int r = tid;
                const float ramax = (r == 0) ? amax0 : ((r == 1) ? amax1 : ((r == 2) ? amax2 : amax3));
                s_lo_sc[r] = ((ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const uint32_t* sw = s_wsum4[r];
                s_lo_su[r] = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
            }
        }
    } else if constexpr (P1_PAR4 && R == 2) {
        __shared__ float s_wmax2[2][8];
        __shared__ uint32_t s_wsum2[2][8];
        const size_t np = size_t(down_n_pad);
        const size_t row_stride = 4u * np;
        const float* p0 = partials + 0u * row_stride;
        const float* p1 = partials + 1u * row_stride;
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float s0 = p0[0 * np + size_t(mr_inj)] + p0[1 * np + size_t(mr_inj)] + p0[2 * np + size_t(mr_inj)] + p0[3 * np + size_t(mr_inj)];
            const float s1 = p1[0 * np + size_t(mr_inj)] + p1[1 * np + size_t(mr_inj)] + p1[2 * np + size_t(mr_inj)] + p1[3 * np + size_t(mr_inj)];
            out_inj[0u * 4u + size_t(tid)] = s0 * wds_inj;
            out_inj[1u * 4u + size_t(tid)] = s1 * wds_inj;
        }
        const float t0 = p0[0 * np + size_t(tid)] + p0[1 * np + size_t(tid)] + p0[2 * np + size_t(tid)] + p0[3 * np + size_t(tid)];
        const float t1 = p1[0 * np + size_t(tid)] + p1[1 * np + size_t(tid)] + p1[2 * np + size_t(tid)] + p1[3 * np + size_t(tid)];
        const float v0 = (t0 * wds_tid) * 0.25f;
        const float v1 = (t1 * wds_tid) * 0.25f;
        const float y0 = v0 / (1.0f + __expf(-v0));
        const float y1 = v1 / (1.0f + __expf(-v1));
        if (b16 == 0 && gr_lo) {
            gr_lo[0u * size_t(hc_lr) + size_t(tid)] = y0;
            gr_lo[1u * size_t(hc_lr) + size_t(tid)] = y1;
        }
        auto wmax32 = [](float a) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
            return a;
        };
        const float m0 = wmax32(fabsf(y0));
        const float m1 = wmax32(fabsf(y1));
        if ((tid & 31) == 0) {
            const int wi = tid >> 5;
            s_wmax2[0][wi] = m0; s_wmax2[1][wi] = m1;
        }
        __syncthreads();
        auto rmax8 = [&](int r) {
            const float* sw = s_wmax2[r];
            return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                         fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
        };
        auto quant_pack = [&](int r, float y, float ramax) -> uint32_t {
            const float lo_inv = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
            const uint32_t u = (ramax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            const uint32_t b0 = u & 0xFFu;
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if ((tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            return u;
        };
        const float amax0 = rmax8(0), amax1 = rmax8(1);
        const uint32_t u0 = quant_pack(0, y0, amax0);
        const uint32_t u1 = quant_pack(1, y1, amax1);
        auto wsum32 = [](uint32_t v) {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        const uint32_t su0 = wsum32(u0), su1 = wsum32(u1);
        if ((tid & 31) == 0) {
            const int wi = tid >> 5;
            s_wsum2[0][wi] = su0; s_wsum2[1][wi] = su1;
        }
        __syncthreads();
        if (tid < 2) {
            const float ramax = (tid == 0) ? amax0 : amax1;
            s_lo_sc[tid] = ((ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const uint32_t* sw = s_wsum2[tid];
            s_lo_su[tid] = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
        }
    } else {
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * size_t(down_n_pad);
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float sum4_inj = pbase[0 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr_inj)];
            out_inj[size_t(r) * 4u + size_t(tid)] = sum4_inj * wds_inj;
        }
        float y = 0.0f;
        if (tid < hc_lr) {
            const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[1 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[2 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[3 * size_t(down_n_pad) + size_t(tid)];
            const float v = (sum4 * wds_tid) * 0.25f;
            y = v / (1.0f + __expf(-v));
            if (b16 == 0 && gr_lo) gr_lo[size_t(r) * size_t(hc_lr) + size_t(tid)] = y;
        }
        const float row_amax = imma_block_max_256_shfl(fabsf(y), s_wmax);
        const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t u = 0u;
        if (tid < hc_lr) {
            u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
        }
        const uint32_t b0 = u & 0xFFu;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
        if (tid < hc_lr && (tid & 3) == 0) {
            buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        const uint32_t lo_su = imma_block_sum_u_256_shfl(u, s_wsum);
        if (tid == 0) {
            s_lo_sc[r] = lo_sc;
            s_lo_su[r] = lo_su;
        }
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    }

    const int c = tid >> 6;          // 0..3 (1 quarter per HC stream)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    if constexpr (UPDATE_R) {
        if (k4 < rows) {
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoid gate + exact 4-stream mean.
    float gx1_0 = 0.0f, gx1_1 = 0.0f, gx1_2 = 0.0f, gx1_3 = 0.0f;
    float gx3_0 = 0.0f, gx3_1 = 0.0f, gx3_2 = 0.0f, gx3_3 = 0.0f;
    if constexpr (P2_PF_GRXN && R == 4) {
        if (c == 0 && k4 == 0) {
            gx1_0 = gr_xn[1u * 2048u + size_t(d)];
            gx3_0 = gr_xn[3u * 2048u + size_t(d)];
            gx1_1 = gr_xn[5u * 2048u + size_t(d)];
            gx3_1 = gr_xn[7u * 2048u + size_t(d)];
            gx1_2 = gr_xn[9u * 2048u + size_t(d)];
            gx3_2 = gr_xn[11u * 2048u + size_t(d)];
            gx1_3 = gr_xn[13u * 2048u + size_t(d)];
            gx3_3 = gr_xn[15u * 2048u + size_t(d)];
        }
    }
    uint32_t wu_su_pf = 0u;
    float wu_sc_pf = 0.0f;
    float gxe_0 = 0.0f, gxe_1 = 0.0f, gxe_2 = 0.0f, gxe_3 = 0.0f;
    if constexpr (P2_PF_META && R == 4) {
        if (k4 == 0) {
            const int mr_pf = c * 2048 + d;
            wu_su_pf = wu_sums[mr_pf];
            wu_sc_pf = wu_scales[mr_pf];
            if ((c & 1) == 0) {
                gxe_0 = gr_xn[(0u * 4u + size_t(c)) * 2048u + size_t(d)];
                gxe_1 = gr_xn[(1u * 4u + size_t(c)) * 2048u + size_t(d)];
                gxe_2 = gr_xn[(2u * 4u + size_t(c)) * 2048u + size_t(d)];
                gxe_3 = gr_xn[(3u * 4u + size_t(c)) * 2048u + size_t(d)];
            }
        }
    }
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            if constexpr (P2_PF4 && R == 4) {
                if (k64 == 4) {
                    const uint4 w0 = wp[0];
                    const uint4 w1 = wp[256u];
                    const uint4 w2 = wp[512u];
                    const uint4 w3 = wp[768u];
                    dp_u8_row(w0, buf.s_lo + 0 * 64 + 0 + k4, a0);
                    dp_u8_row(w0, buf.s_lo + 1 * 64 + 0 + k4, a1);
                    dp_u8_row(w0, buf.s_lo + 2 * 64 + 0 + k4, a2);
                    dp_u8_row(w0, buf.s_lo + 3 * 64 + 0 + k4, a3);
                    dp_u8_row(w1, buf.s_lo + 0 * 64 + 16 + k4, a0);
                    dp_u8_row(w1, buf.s_lo + 1 * 64 + 16 + k4, a1);
                    dp_u8_row(w1, buf.s_lo + 2 * 64 + 16 + k4, a2);
                    dp_u8_row(w1, buf.s_lo + 3 * 64 + 16 + k4, a3);
                    dp_u8_row(w2, buf.s_lo + 0 * 64 + 32 + k4, a0);
                    dp_u8_row(w2, buf.s_lo + 1 * 64 + 32 + k4, a1);
                    dp_u8_row(w2, buf.s_lo + 2 * 64 + 32 + k4, a2);
                    dp_u8_row(w2, buf.s_lo + 3 * 64 + 32 + k4, a3);
                    dp_u8_row(w3, buf.s_lo + 0 * 64 + 48 + k4, a0);
                    dp_u8_row(w3, buf.s_lo + 1 * 64 + 48 + k4, a1);
                    dp_u8_row(w3, buf.s_lo + 2 * 64 + 48 + k4, a2);
                    dp_u8_row(w3, buf.s_lo + 3 * 64 + 48 + k4, a3);
                } else {
                    uint4 w_cur = wp[0];
#pragma unroll 1
                    for (int kt = 0; kt < k64; ++kt) {
                        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                        const int off = kt * 16 + k4;
                        dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                        dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                        dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                        dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                        w_cur = w_nxt;
                    }
                }
            } else {
            uint4 w_cur;
            if constexpr (P1_PF_UP && R == 4 && P1_PAR4 && !IS_U4_UP) {
                w_cur = w_up_pf0;
            } else {
                w_cur = wp[0];
            }
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
            }
        }
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(a0); shfl4(a1);
    if constexpr (R >= 3) { shfl4(a2); }
    if constexpr (R >= 4) { shfl4(a3); }
    if constexpr (R == 8) { shfl4(a4); shfl4(a5); shfl4(a6); shfl4(a7); }

    if constexpr (!SPLIT_BUF) { __syncthreads(); } // WAR barrier: retire buf.s_lo before writing buf.s_mix
    float* s_mix_ptr = SPLIT_BUF ? s_mix_sep : buf.s_mix;
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = (P2_PF_META && R == 4) ? wu_su_pf : wu_sums[mr];
        const float wu_sc = (P2_PF_META && R == 4) ? wu_sc_pf : wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            uint32_t lo_su;
            if constexpr (DROP_B2 && R == 4) {
                const uint32_t* sw = s_wsum4_top[r];
                lo_su = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
            } else {
                lo_su = s_lo_su[r];
            }
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                float xv;
                if constexpr (P2_PF_META && R == 4) {
                    xv = (r == 0) ? gxe_0 : ((r == 1) ? gxe_1 : ((r == 2) ? gxe_2 : gxe_3));
                } else {
                    xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                }
                s_mix_ptr[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                s_mix_ptr[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 3) {
            store_stream(2, a2);
        }
        if constexpr (R >= 4) {
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix_ptr[(r * 16 + row16) * 4];
                float xv1, xv3;
                if constexpr (P2_PF_GRXN && R == 4) {
                    xv1 = (r == 0) ? gx1_0 : ((r == 1) ? gx1_1 : ((r == 2) ? gx1_2 : gx1_3));
                    xv3 = (r == 0) ? gx3_0 : ((r == 1) ? gx3_1 : ((r == 2) ? gx3_2 : gx3_3));
                } else {
                    xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                    xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                }
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// 2h. Wave F3: 1-Launch Heterogeneous U4+U8 Mixed Decode for rows==1, n_in==2048
//     Inlines 8 KiB FP32 -> SMEM sx[512] quantization in named float4 registers
//     and uses unrolled scalar parameters (ZERO arrays -> 0 localSizeBytes!).
// ============================================================================
__device__ __forceinline__ void
inline_quant_fp32_2048_to_sx(const float* __restrict__ x, uint32_t* sx,
                             float& out_scale, uint32_t& out_sum) {
    const int tid = int(threadIdx.x); // 256 threads, 2x float4 = 8 floats/thread
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[256 + tid];

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = imma_block_max_256_shfl(am, s_wmax);

    out_scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto pack4 = [&](const float4& v) -> uint32_t {
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
            const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
            const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
            const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
            lsum += a + b + c + d;
            return a | (b << 8) | (c << 16) | (d << 24);
        };
        sx[tid] = pack4(v0);
        sx[256 + tid] = pack4(v1);
    } else {
        sx[tid] = 0x80808080u;
        sx[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    out_sum = imma_block_sum_u_256_shfl(lsum, s_wsum);
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                         float* y, int logical_n_out, float out_scale, int b64,
                         const uint32_t* sx, float x_scale, uint32_t x_sum) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);

    unsigned int acc = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sx + kt * 32 + k4;
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32; // 2048 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(w_cur.x, xp[0],  acc);
            acc = __dp4a(w_cur.y, xp[4],  acc);
            acc = __dp4a(w_cur.z, xp[8],  acc);
            acc = __dp4a(w_cur.w, xp[12], acc);
            w_cur = w_nxt;
        }
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier! wqkv_gate 54.84 -> 50.64 us).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            int32_t sd;
            if (is_u4) {
                sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
            } else {
                sd = int32_t(acc - ((w_su[mr] + x_sum) << 7) + 2048u * 16384u);
            }
            y[mr] = float(sd) * (w_sc[mr] * out_scale * x_scale);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk - nb0, sx, x_scale, x_sum);
    }
}

// Wave M1 (O-07 / P0-1): Zero-barrier, zero-atomic, 0-LMEM fused GDN projection + conv4 + SiLU + past + gates.
// Wave M10-GDN-1: 192-CTA straggler-free layout (6.00 exact waves on 32-MP S80, eliminating 193-CTA tail!).
// All b64 in [0..nb_wqkv) run 16-step U4 wqkv_gate -> mr < conv_dim runs exact fmaf conv4 + past/snap_past + SiLU -> qkv_out,
// while mr in [conv_dim..wqkv_n_out) writes z gate directly to qkv_gate_out[mr];
// CTAs b64 in [0..ba_n_out) piggyback row `b64` of 32-step U8 beta_alpha on tid 0..3 -> beta_out/alpha_out directly (0 extra CTA, 0-ULP exact!).
// Exact 4-warp shfl L2 norm for Q/K is performed in downstream leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true>.
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    (void)snap_stride;
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    const auto* w_sc = reinterpret_cast<const float*>(wb + wqkv_sc_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const int32_t sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
            const float v = float(sd) * (w_sc[mr] * wqkv_os * x_scale);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum = fmaf(v, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst = snap_past + size_t(mr) * 3u;
                    dst[0] = s1;
                    dst[1] = s2;
                    dst[2] = v;
                }
                st[0] = s1;
                st[1] = s2;
                st[2] = v;
                qkv_out[mr] = sum * (1.0f / (1.0f + expf(-sum)));
            } else {
                qkv_gate_out[mr] = v;
            }
        }
    }

    if (b64 < ba_n_out) {
        // Piggyback row `b64` of U8 beta_alpha (64 rows -> CTAs 0..ba_n_out-1, tid 0..3) while sx[512] stays live.
        unsigned int ba_acc = 0u;
        if (tid < 4) {
            constexpr int k64 = 32;
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < k64) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
                const uint32_t* xp = sx + kt * 16 + k4;
                ba_acc = __dp4a(bw_cur.x, xp[0],  ba_acc);
                ba_acc = __dp4a(bw_cur.y, xp[4],  ba_acc);
                ba_acc = __dp4a(bw_cur.z, xp[8],  ba_acc);
                ba_acc = __dp4a(bw_cur.w, xp[12], ba_acc);
                bw_cur = bw_nxt;
            }
        }
        if (tid < 32) {
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
            if (tid == 0) {
                const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
                const float w_sc_b = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64];
                const uint32_t w_su_b = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
                const int32_t sd = int32_t(ba_acc - ((w_su_b + x_sum) << 7) + 2048u * 16384u);
                const float val = float(sd) * (w_sc_b * ba_os * x_scale);
                if (b64 < v_heads) {
                    beta_out[b64] = 1.0f / (1.0f + expf(-val));
                } else {
                    const int i = b64 - v_heads;
                    if (i < v_heads) {
                        const float g = val + dt[i];
                        alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
                    }
                }
            }
        }
    }
}

// Wave M4-B (O-07-r2): Zero-reload 2-Pass K-Half quantizer for 2 rows using ONLY sx[512] (2,048 B)
// + s_wmax/s_wsum (64 B) = 2,112 B <= 3,072 B S80 4-Cluster SMEM cliff!
// Holds the second K-half [1024..2048) quantized words in 2 registers (q0_hi, q1_hi) -> 0 extra global loads, 0-ULP exact!
__device__ __forceinline__ void
inline_quant_fp32_2048_r2_half0(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16]; // Wave X7-A: double-buffered row0/row1 sums -> 6 -> 4 barriers (96 B SMEM <= 128 B).

    // Wave X3.5 (CF-06b) + Wave X7-A: Primary hot caller is 32-CTA contention-free router_shgate_inline_rN
    // (1 CTA/Cluster); double-buffered s_wsum eliminates inter-row WAR & trailing redundant RAW barriers!
    auto quant_row = [&](const float* rx, uint32_t* dst_lo, uint32_t* sw_sum,
                         float& out_sc, uint32_t& out_su, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto pack4 = [&](const float4& v) -> uint32_t {
                const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
                const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
                const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
                const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
                lsum += a + b + c + d;
                return a | (b << 8) | (c << 16) | (d << 24);
            };
            dst_lo[tid] = pack4(v0);
            out_hi = pack4(v1);
        } else {
            dst_lo[tid] = 0x80808080u;
            out_hi = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = imma_block_sum_u_256_shfl(lsum, sw_sum);
    };

    quant_row(x, sx, s_wsum, xsc0, xsu0, q0_hi);
    const int r1 = (1 < rows) ? 1 : 0;
    quant_row(x + size_t(r1) * 2048u, sx + 256, s_wsum + 8, xsc1, xsu1, q1_hi);
}

// Wave M4-B (O-07-r2) + M10-GDN-1: 192-CTA straggler-free (6.00 exact waves on 32-MP S80),
// zero-barrier, zero-atomic, 0-LMEM, <= 3 KiB SMEM (2,112 B) fused 2-row GDN projection
// + 2-step causal conv4 + SiLU + past/snap_past(__popc) + piggybacked alpha/beta epilogue for B=2 --batch-mtp & Pure MTP!
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_half0(x, 2, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;

    auto dp_u4_r2_word = [&](uint32_t w, const uint32_t* xp0, const uint32_t* xp1, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[o0], acc0);
        acc0 = __dp4a(hi, xp0[o1], acc0);
        acc1 = __dp4a(lo, xp1[o0], acc1);
        acc1 = __dp4a(hi, xp1[o1], acc1);
    };

    // Pass 0 (K[0..1023]): U4 wqkv_gate (kt=0..7) + piggybacked row `b64` of U8 beta_alpha (kt=0..15, tid<4)
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        const uint32_t* xp1 = sx + 256 + ko;
        dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4);
        dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12);
        dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20);
        dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28);
        w_cur = w_nxt;
    }
    if (b64 < ba_n_out && tid < 4) {
        const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
        uint4 bw_cur = ba_wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            uint4 bw_nxt;
            if (kt + 1 < 16) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
            ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
            ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
            ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
            bw_cur = bw_nxt;
        }
    }

    // Convergent CTA-wide swap to K-half 1 [1024..2047]
    __syncthreads();
    sx[tid] = q0_hi;
    sx[256 + tid] = q1_hi;
    __syncthreads();

    // Pass 1 (K[1024..2047]): U4 wqkv_gate (kt=8..15) + epilogue
#pragma unroll 1
    for (int kt = 8; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = (kt - 8) * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        const uint32_t* xp1 = sx + 256 + ko;
        dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4);
        dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12);
        dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20);
        dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28);
        w_cur = w_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst0 = snap_past + size_t(mr) * 3u;
                    dst0[0] = s1;
                    dst0[1] = s2;
                    dst0[2] = v0;
                }
                if (snap_past && (snaps & 2u)) {
                    const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                    float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                    dst1[0] = s2;
                    dst1[1] = v0;
                    dst1[2] = v1;
                }
                st[0] = s2;
                st[1] = v0;
                st[2] = v1;
                qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
                qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
            } else {
                qkv_gate_out[mr] = v0;
                qkv_gate_out[size_t(wqkv_n_out) + size_t(mr)] = v1;
            }
        }
    }

    // Pass 1 (K[1024..2047]): piggybacked row `b64` of U8 beta_alpha (kt=16..31) + gates epilogue
    if (b64 < ba_n_out) {
        if (tid < 4) {
            constexpr int k64 = 32;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[16u * 256u];
#pragma unroll 1
            for (int kt = 16; kt < k64; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < k64) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
                const int ko = (kt - 16) * 16 + k4;
                const uint32_t* xp0 = sx + ko;
                const uint32_t* xp1 = sx + 256 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                bw_cur = bw_nxt;
            }
        }
        if (tid < 32) {
            ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
            ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
            if (tid == 0) {
                const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
                const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
                const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
                const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
                const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
                if (b64 < v_heads) {
                    beta_out[b64] = 1.0f / (1.0f + expf(-val0));
                    beta_out[v_heads + b64] = 1.0f / (1.0f + expf(-val1));
                } else {
                    const int i = b64 - v_heads;
                    if (i < v_heads) {
                        const float dt_i = dt[i];
                        const float a_i = a[i];
                        const float g0 = val0 + dt_i;
                        const float g1 = val1 + dt_i;
                        alpha_out[i] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_i);
                        alpha_out[v_heads + i] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_i);
                    }
                }
            }
        }
    }
}

// Wave M10-D: Zero-reload 4-Pass K-Quarter quantizer for R in {3, 4} (K=2048 -> 128 u32 words/row/pass).
// R=3 uses only sx[384] + 32 B rbuf = 1,568 B raw (~2,100 B ELF <= 3 KiB);
// R=4 uses only sx[512] + 32 B rbuf = 2,080 B raw (~2,612 B ELF <= 3 KiB).
// Zero local arrays -> 0 B/thread LMEM; convergent __syncthreads() around rbuf union reuse.
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_qtr0(const float* __restrict__ x, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    static_assert(R == 3 || R == 4, "inline_quant_fp32_2048_rN_qtr0 supports R in {3, 4}");
    const int tid = int(threadIdx.x);
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;

#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, rbuf.wmax);
        // Convergent WAR barrier before reusing rbuf union for wsum!
        __syncthreads();
        const float r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (row_amax > 0.0f) {
            v_lo = pack4_u8_from_f4(v0, inv, lsum);
            v_hi = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        uint32_t r_qa = 0x80808080u;
        uint32_t r_qb = 0x80808080u;
        if (tid < 128) {
            sx[ri * 128 + tid] = v_lo;
            r_qa = v_hi;
        } else {
            r_qa = v_lo;
            r_qb = v_hi;
        }
        const uint32_t r_su = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else if constexpr (R == 4) { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
        // Convergent WAR/RAW barrier between rows and before K-loop Pass 0!
        __syncthreads();
    }
}

// Wave M10-D: 192-CTA 4-Pass K-Quarter (<= 3 KiB SMEM, 0-LMEM, 0-atomic, 0-ULP)
// fused GDN U4 wqkv_gate + U8 beta_alpha + R-step causal conv4 + SiLU + past/snap_past + alpha/beta epilogue.
// Strictly for single-sequence causal windows (rows == R in {3, 4}).
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "imma_mixed2_gdn_conv_gates_rN_kernel supports R in {3, 4}");
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u;
    uint32_t q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(
        x, sx,
        xsc0, xsu0, q_a0, q_b0,
        xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2,
        xsc3, xsu3, q_a3, q_b3);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto dp_u4_rN_word = [&](uint32_t w, int ko, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sx[0 * 128 + ko + o0], acc0);
        acc0 = __dp4a(hi, sx[0 * 128 + ko + o1], acc0);
        acc1 = __dp4a(lo, sx[1 * 128 + ko + o0], acc1);
        acc1 = __dp4a(hi, sx[1 * 128 + ko + o1], acc1);
        acc2 = __dp4a(lo, sx[2 * 128 + ko + o0], acc2);
        acc2 = __dp4a(hi, sx[2 * 128 + ko + o1], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sx[3 * 128 + ko + o0], acc3);
            acc3 = __dp4a(hi, sx[3 * 128 + ko + o1], acc3);
        }
    };

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        // U4 wqkv_gate: 4 steps per K-quarter (kt_abs = p*4 + kt in [0..15]) with 2-deep prefetch
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int kt_abs = p * 4 + kt;
            uint4 w_nxt;
            if (kt_abs + 1 < k128) w_nxt = wp[size_t(kt_abs + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_u4_rN_word(w_cur.x, ko, 0,  4);
            dp_u4_rN_word(w_cur.y, ko, 8,  12);
            dp_u4_rN_word(w_cur.z, ko, 16, 20);
            dp_u4_rN_word(w_cur.w, ko, 24, 28);
            w_cur = w_nxt;
        }
        // Piggybacked U8 beta_alpha row `b64`: 8 steps per K-quarter (kt_abs = p*8 + kt in [0..31])
        if (b64 < ba_n_out && tid < 4) {
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[size_t(p * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < 8) bw_nxt = ba_wp[size_t(p * 8 + kt + 1) * 256u];
                const int ko = kt * 16 + k4;
                const uint32_t* xp0 = sx + 0 * 128 + ko;
                const uint32_t* xp1 = sx + 1 * 128 + ko;
                const uint32_t* xp2 = sx + 2 * 128 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                ba_acc2 = __dp4a(bw_cur.x, xp2[0],  ba_acc2); ba_acc2 = __dp4a(bw_cur.y, xp2[4],  ba_acc2);
                ba_acc2 = __dp4a(bw_cur.z, xp2[8],  ba_acc2); ba_acc2 = __dp4a(bw_cur.w, xp2[12], ba_acc2);
                if constexpr (R == 4) {
                    const uint32_t* xp3 = sx + 3 * 128 + ko;
                    ba_acc3 = __dp4a(bw_cur.x, xp3[0],  ba_acc3); ba_acc3 = __dp4a(bw_cur.y, xp3[4],  ba_acc3);
                    ba_acc3 = __dp4a(bw_cur.z, xp3[8],  ba_acc3); ba_acc3 = __dp4a(bw_cur.w, xp3[12], ba_acc3);
                }
                bw_cur = bw_nxt;
            }
        }
        // Convergent CTA-wide swap to next K-quarter
        if (p < 3) {
            __syncthreads();
            if (p == 0) {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_a0;
                    sx[1 * 128 + t] = q_a1;
                    sx[2 * 128 + t] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
                }
            } else if (p == 1) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_a0;
                    sx[1 * 128 + tid] = q_a1;
                    sx[2 * 128 + tid] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_a3;
                }
            } else {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_b0;
                    sx[1 * 128 + t] = q_b1;
                    sx[2 * 128 + t] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_b3;
                }
            }
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    if constexpr (R == 4) {
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            const float v2 = float(int32_t(acc2 - (wsu << 7) - (xsu2 << 3) + (2048u << 10))) * (ws * xsc2);
            float v3 = 0.0f;
            if constexpr (R == 4) {
                v3 = float(int32_t(acc3 - (wsu << 7) - (xsu3 << 3) + (2048u << 10))) * (ws * xsc3);
            }
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                    s0 = s1;
                    s1 = s2;
                    s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0;
                        dst[1] = s1;
                        dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };
                step_conv(0, v0);
                step_conv(1, v1);
                step_conv(2, v2);
                if constexpr (R == 4) step_conv(3, v3);
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            } else {
                qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
                qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
                qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
                if constexpr (R == 4) {
                    qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
                }
            }
        }
    }

    if (b64 < ba_n_out && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);
        if constexpr (R == 4) {
            ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 2);
        }
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            const float val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            float val3 = 0.0f;
            if constexpr (R == 4) {
                val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
            if (b64 < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val1));
                beta_out[size_t(2) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) {
                    beta_out[size_t(3) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val3));
                }
            } else {
                const int i = b64 - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    auto store_alpha = [&](int r, float val) {
                        const float g = val + dt_i;
                        alpha_out[size_t(r) * size_t(v_heads) + size_t(i)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_i);
                    };
                    store_alpha(0, val0);
                    store_alpha(1, val1);
                    store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

// Wave X96 (Campaign 3B, O-24 standalone sibling-tree kernel): strictly for single-sequence
// sibling-tree draft windows (R in {3, 4}, parent = {-1, 0, 0} or {-1, 0, 0, 0}).
// Row 0 advances from cur_past, saves post-row0 state in registers (r0_s0..r0_s2) and writes snap_slot[0];
// Row 1 advances from post-row0 and writes snap_slot[1];
// Row 2 restores post-row0 from registers (0 global reads), advances, and writes snap_slot[2] (R==4) or cur_past (R==3);
// Row 3 (R==4) restores post-row0 from registers, advances, and writes cur_past.
// Preserves priv=0, atom=0, .has_barrier=true.
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_sibling_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "imma_mixed2_gdn_conv_gates_sibling_rN_kernel supports R in {3, 4}");
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u;
    uint32_t q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(
        x, sx,
        xsc0, xsu0, q_a0, q_b0,
        xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2,
        xsc3, xsu3, q_a3, q_b3);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto dp_u4_rN_word = [&](uint32_t w, int ko, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sx[0 * 128 + ko + o0], acc0);
        acc0 = __dp4a(hi, sx[0 * 128 + ko + o1], acc0);
        acc1 = __dp4a(lo, sx[1 * 128 + ko + o0], acc1);
        acc1 = __dp4a(hi, sx[1 * 128 + ko + o1], acc1);
        acc2 = __dp4a(lo, sx[2 * 128 + ko + o0], acc2);
        acc2 = __dp4a(hi, sx[2 * 128 + ko + o1], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sx[3 * 128 + ko + o0], acc3);
            acc3 = __dp4a(hi, sx[3 * 128 + ko + o1], acc3);
        }
    };

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int kt_abs = p * 4 + kt;
            uint4 w_nxt;
            if (kt_abs + 1 < k128) w_nxt = wp[size_t(kt_abs + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_u4_rN_word(w_cur.x, ko, 0,  4);
            dp_u4_rN_word(w_cur.y, ko, 8,  12);
            dp_u4_rN_word(w_cur.z, ko, 16, 20);
            dp_u4_rN_word(w_cur.w, ko, 24, 28);
            w_cur = w_nxt;
        }
        if (b64 < ba_n_out && tid < 4) {
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[size_t(p * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < 8) bw_nxt = ba_wp[size_t(p * 8 + kt + 1) * 256u];
                const int ko = kt * 16 + k4;
                const uint32_t* xp0 = sx + 0 * 128 + ko;
                const uint32_t* xp1 = sx + 1 * 128 + ko;
                const uint32_t* xp2 = sx + 2 * 128 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                ba_acc2 = __dp4a(bw_cur.x, xp2[0],  ba_acc2); ba_acc2 = __dp4a(bw_cur.y, xp2[4],  ba_acc2);
                ba_acc2 = __dp4a(bw_cur.z, xp2[8],  ba_acc2); ba_acc2 = __dp4a(bw_cur.w, xp2[12], ba_acc2);
                if constexpr (R == 4) {
                    const uint32_t* xp3 = sx + 3 * 128 + ko;
                    ba_acc3 = __dp4a(bw_cur.x, xp3[0],  ba_acc3); ba_acc3 = __dp4a(bw_cur.y, xp3[4],  ba_acc3);
                    ba_acc3 = __dp4a(bw_cur.z, xp3[8],  ba_acc3); ba_acc3 = __dp4a(bw_cur.w, xp3[12], ba_acc3);
                }
                bw_cur = bw_nxt;
            }
        }
        if (p < 3) {
            __syncthreads();
            if (p == 0) {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_a0;
                    sx[1 * 128 + t] = q_a1;
                    sx[2 * 128 + t] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
                }
            } else if (p == 1) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_a0;
                    sx[1 * 128 + tid] = q_a1;
                    sx[2 * 128 + tid] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_a3;
                }
            } else {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_b0;
                    sx[1 * 128 + t] = q_b1;
                    sx[2 * 128 + t] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_b3;
                }
            }
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    if constexpr (R == 4) {
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            const float v2 = float(int32_t(acc2 - (wsu << 7) - (xsu2 << 3) + (2048u << 10))) * (ws * xsc2);
            float v3 = 0.0f;
            if constexpr (R == 4) {
                v3 = float(int32_t(acc3 - (wsu << 7) - (xsu3 << 3) + (2048u << 10))) * (ws * xsc3);
            }
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                    s0 = s1;
                    s1 = s2;
                    s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0;
                        dst[1] = s1;
                        dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };
                step_conv(0, v0);
                const float r0_s0 = s0, r0_s1 = s1, r0_s2 = s2;
                step_conv(1, v1);
                s0 = r0_s0;
                s1 = r0_s1;
                s2 = r0_s2;
                step_conv(2, v2);
                if constexpr (R == 4) {
                    s0 = r0_s0;
                    s1 = r0_s1;
                    s2 = r0_s2;
                    step_conv(3, v3);
                }
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            } else {
                qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
                qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
                qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
                if constexpr (R == 4) {
                    qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
                }
            }
        }
    }

    if (b64 < ba_n_out && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);
        if constexpr (R == 4) {
            ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 2);
        }
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            const float val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            float val3 = 0.0f;
            if constexpr (R == 4) {
                val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
            if (b64 < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val1));
                beta_out[size_t(2) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) {
                    beta_out[size_t(3) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val3));
                }
            } else {
                const int i = b64 - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    auto store_alpha = [&](int r, float val) {
                        const float g = val + dt_i;
                        alpha_out[size_t(r) * size_t(v_heads) + size_t(i)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_i);
                    };
                    store_alpha(0, val0);
                    store_alpha(1, val1);
                    store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

