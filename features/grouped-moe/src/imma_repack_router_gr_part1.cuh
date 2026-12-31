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

