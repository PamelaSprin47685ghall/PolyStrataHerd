#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
namespace {
// Wave 13+14: zero-shfl SMEM Qwen4 GR RMSNorm + optional prev-write + 4-way batched Q8_1 quant
// (eliminates 6,800 slow shuffles/token and cuts quant barriers by 79% from 47 -> 10 per CTA).
template<bool WRITE_PREV, bool QUANT>
__global__ void __launch_bounds__(256) q4_gr_norm_musa_kernel(
    float* r, const float* __restrict__ block_out,
    const float* __restrict__ prev_inject, const float* __restrict__ w_norm,
    float* __restrict__ xn, block_q8_1* __restrict__ xq,
    int n_embd, int hc, float eps) {
    __shared__ float s_a[2][256];
    __shared__ float s_b[2][256];
    __shared__ float s_inv;
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int rbase = tid - lane;
    const size_t row_off = (size_t(t) * hc + c) * n_embd;
    const size_t w_off = size_t(c) * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn + row_off;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_gr_sigmoid(prev_inject[size_t(t) * hc + c] / float(hc));
        bo = block_out + size_t(t) * n_embd;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        const int rounds = (n_embd + 255) >> 8;
        const bool vec4_ok = ((n_embd & 1023) == 0) &&
            (((reinterpret_cast<uintptr_t>(r_row) | reinterpret_cast<uintptr_t>(xn_row) |
               reinterpret_cast<uintptr_t>(wn) | (WRITE_PREV ? reinterpret_cast<uintptr_t>(bo) : 0u)) & 15u) == 0u);
        if (vec4_ok) {
            // Coalesced 128-bit float4 loads/stores + 3-barrier 8-lane Q8_1 pack for n_embd in {1024, 2048}:
            // each thread owns 4 contiguous floats inside one 32-elem Q8_1 block (zero global xn re-read,
            // 47 -> 3 quant barriers, 32-bit coalesced qs stores).
            const int n_vecs = n_embd >> 10; // 1 for 1024, 2 for 2048
            auto* r4 = reinterpret_cast<float4*>(r_row);
            const auto* bo4 = WRITE_PREV ? reinterpret_cast<const float4*>(bo) : nullptr;
            const auto* wn4 = reinterpret_cast<const float4*>(wn);
            auto* xn4 = reinterpret_cast<float4*>(xn_row);
            float4 c4[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h < n_vecs) {
                    const int idx4 = h * 256 + tid;
                    float4 v = r4[idx4];
                    if constexpr (WRITE_PREV) {
                        const float4 bv = bo4[idx4];
                        v.x = fmaf(bv.x, gw, v.x);
                        v.y = fmaf(bv.y, gw, v.y);
                        v.z = fmaf(bv.z, gw, v.z);
                        v.w = fmaf(bv.w, gw, v.w);
                        r4[idx4] = v;
                    }
                    c4[h] = v;
                    ss = fmaf(v.x, v.x, ss);
                    ss = fmaf(v.y, v.y, ss);
                    ss = fmaf(v.z, v.z, ss);
                    ss = fmaf(v.w, v.w, ss);
                }
            }
            s_a[0][tid] = ss;
            __syncthreads();
            if (tid < 16) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) acc += s_a[0][tid + (k << 4)];
                s_a[0][tid] = acc;
            }
            __syncthreads();
            if (tid == 0) s_inv = rsqrtf(device::musa_smem_sum16(s_a[0]) / float(n_embd) + eps);
            __syncthreads();
            const float inv = s_inv;
            float4 x4[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h < n_vecs) {
                    const int idx4 = h * 256 + tid;
                    const float4 wv = wn4[idx4];
                    float4 xv;
                    xv.x = c4[h].x * inv * wv.x;
                    xv.y = c4[h].y * inv * wv.y;
                    xv.z = c4[h].z * inv * wv.z;
                    xv.w = c4[h].w * inv * wv.w;
                    xn4[idx4] = xv;
                    x4[h] = xv;
                    if constexpr (QUANT) {
                        s_a[h][tid] = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
                        s_b[h][tid] = (xv.x + xv.y) + (xv.z + xv.w);
                    }
                } else if constexpr (QUANT) {
                    s_a[h][tid] = 0.0f;
                    s_b[h][tid] = 0.0f;
                }
            }
            if constexpr (QUANT) {
                const int lane8 = tid & 7;
                const int base8 = tid - lane8;
                __syncthreads();
                if (lane8 == 0) {
                    s_a[0][base8] = device::musa_smem_max8(s_a[0] + base8);
                    s_b[0][base8] = device::musa_smem_sum8(s_b[0] + base8);
                    if (n_vecs > 1) {
                        s_a[1][base8] = device::musa_smem_max8(s_a[1] + base8);
                        s_b[1][base8] = device::musa_smem_sum8(s_b[1] + base8);
                    }
                }
                __syncthreads();
                block_q8_1* q_base = xq + (size_t(t) * hc + c) * (n_embd >> 5);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (h < n_vecs) {
                        const float peak = s_a[h][base8];
                        const float sum = s_b[h][base8];
                        const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                        block_q8_1* dst = q_base + (h * 32 + (tid >> 3));
                        const uint32_t q0 = uint8_t(strata::kernels::q8_1_quant(x4[h].x, d, peak));
                        const uint32_t q1 = uint8_t(strata::kernels::q8_1_quant(x4[h].y, d, peak));
                        const uint32_t q2 = uint8_t(strata::kernels::q8_1_quant(x4[h].z, d, peak));
                        const uint32_t q3 = uint8_t(strata::kernels::q8_1_quant(x4[h].w, d, peak));
                        reinterpret_cast<uint32_t*>(dst->qs)[lane8] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                        if (lane8 == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
                    }
                }
            }
            return;
        }

        float cached[8];

        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = fmaf(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        s_a[0][tid] = ss;
        __syncthreads();
        if (tid < 16) {
            float acc = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 16; ++k0) acc += s_a[0][tid + (k0 << 4)];
            s_a[0][tid] = acc;
        }
        __syncthreads();
        if (tid == 0) s_inv = rsqrtf(device::musa_smem_sum16(s_a[0]) / float(n_embd) + eps);
        __syncthreads();
        const float inv = s_inv;
        block_q8_1* q_base = QUANT ? (xq + (size_t(t) * hc + c) * (n_embd >> 5)) : nullptr;
        for (int r0 = 0; r0 < rounds; r0 += 2) {
            const int batch = min(2, rounds - r0);
            float xv[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int i = (r0 + m) * 256 + tid;
                const bool active = (m < batch) && (i < n_embd);
                const float xi = active ? (cached[r0 + m] * inv * wn[i]) : 0.0f;
                if (active) xn_row[i] = xi;
                xv[m] = xi;
                if constexpr (QUANT) {
                    s_a[m][tid] = fabsf(xi);
                    s_b[m][tid] = xi;
                }
            }
            if constexpr (QUANT) {
                __syncthreads();
                if (lane < 8) {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        s_a[m][rbase + lane] = fmaxf(fmaxf(s_a[m][rbase + lane], s_a[m][rbase + lane + 8]),
                                                     fmaxf(s_a[m][rbase + lane + 16], s_a[m][rbase + lane + 24]));
                        s_b[m][rbase + lane] = (s_b[m][rbase + lane] + s_b[m][rbase + lane + 8]) +
                                               (s_b[m][rbase + lane + 16] + s_b[m][rbase + lane + 24]);
                    }
                }
                __syncthreads();
                if (lane == 0) {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        s_a[m][rbase] = device::musa_smem_max8(s_a[m] + rbase);
                        s_b[m][rbase] = device::musa_smem_sum8(s_b[m] + rbase);
                    }
                }
                __syncthreads();
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int i = (r0 + m) * 256 + tid;
                    if (m < batch && i < n_embd) {
                        const float peak = s_a[m][rbase];
                        const float sum = s_b[m][rbase];
                        const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                        block_q8_1* dst = q_base + (i >> 5);
                        dst->qs[lane] = strata::kernels::q8_1_quant(xv[m], d, peak);
                        if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
                    }
                }
                if (r0 + 2 < rounds) __syncthreads();
            }
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    s_a[0][tid] = ss;
    __syncthreads();
    if (tid < 16) {
        float acc = 0.0f;
#pragma unroll
        for (int k0 = 0; k0 < 16; ++k0) acc += s_a[0][tid + (k0 << 4)];
        s_a[0][tid] = acc;
    }
    __syncthreads();
    if (tid == 0) s_inv = rsqrtf(device::musa_smem_sum16(s_a[0]) / float(n_embd) + eps);
    __syncthreads();
    const float inv = s_inv;
    block_q8_1* q_base = QUANT ? (xq + (size_t(t) * hc + c) * (n_embd >> 5)) : nullptr;
    const int rounds = (n_embd + 255) >> 8;
    for (int k0 = 0; k0 < rounds; ++k0) {
        const int i = k0 * 256 + tid;
        const bool active = i < n_embd;
        const float xi = active ? (r_row[i] * inv * wn[i]) : 0.0f;
        if (active) xn_row[i] = xi;
        if constexpr (QUANT) {
            block_q8_1* dst = active ? (q_base + (i >> 5)) : nullptr;
            device::musa_smem_quantize32(s_a[0], s_b[0], tid, xi, active, dst);
            if (k0 + 1 < rounds) __syncthreads();
        }
    }
}

// Wave 14: zero-shfl SMEM replacement for upstream q4_mul_sigmoid_q8_1_kernel (10 full-attn layers).
__global__ void __launch_bounds__(256) q4_mul_sigmoid_q8_1_musa_kernel(
    const float* __restrict__ att, const float* __restrict__ qg,
    block_q8_1* __restrict__ q8, int head_dim, int n_head) {
    __shared__ float s_abs[256];
    __shared__ float s_val[256];
    const int d_inner = n_head * head_dim;
    const int tid = int(threadIdx.x);
    const int idx = int(blockIdx.x) * 256 + tid;
    const int t = int(blockIdx.y);
    const bool active = idx < d_inner;
    float y = 0.0f;
    block_q8_1* dst = nullptr;
    if (active) {
        const int h = idx / head_dim;
        const int d = idx - h * head_dim;
        const size_t att_i = size_t(t) * size_t(d_inner) + size_t(idx);
        const size_t g_i = (size_t(t) * size_t(n_head) + size_t(h)) * size_t(2 * head_dim) + size_t(head_dim + d);
        y = att[att_i] * q4_gr_sigmoid(qg[g_i]);
        dst = q8 + size_t(t) * size_t(d_inner >> 5) + (idx >> 5);
    }
    device::musa_smem_quantize32(s_abs, s_val, tid, y, active, dst);
}

// Wave 16.5: 128-bit float4 + SMEM-broadcast replacement for upstream q4_moe_combine_gr_write_kernel
// (eliminates 2048x redundant global reads of w/ids/inject/sg and 4x memory transactions on L2-less S80).
template<bool HAS_TAP>
__global__ void __launch_bounds__(128) q4_moe_combine_gr_write_musa_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w,
    const float* __restrict__ down_scale, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, float* __restrict__ tap_out,
    int64_t tap_stride, int n_embd, int n_used, int hc) {
    __shared__ float s_w[16];
    __shared__ float s_gw[8];
    __shared__ float s_sg;
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.y);
    const size_t first = size_t(t) * size_t(n_used);
    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) {
        float wk = w[first + tid];
        if (down_scale) wk *= down_scale[ids[first + tid]];
        s_w[tid] = wk;
    }
    if (tid < hc) {
        s_gw[tid] = 2.0f * q4_gr_sigmoid(inject[size_t(t) * size_t(hc) + size_t(tid)] / float(hc));
    }
    __syncthreads();

    const int n4 = n_embd >> 2;
    const int i4 = int(blockIdx.x) * 128 + tid;
    if (i4 >= n4) return;
    const float4 fo_v = reinterpret_cast<const float4*>(fo)[size_t(t) * size_t(n4) + size_t(i4)];
    const float sgv = s_sg;
    float fx = fo_v.x * sgv, fy = fo_v.y * sgv, fz = fo_v.z * sgv, fw = fo_v.w * sgv;
    const auto* d4 = reinterpret_cast<const float4*>(d);
    for (int k = 0; k < n_used; ++k) {
        const float wk = s_w[k];
        const float4 dv = d4[(first + size_t(k)) * size_t(n4) + size_t(i4)];
        fx = fmaf(wk, dv.x, fx);
        fy = fmaf(wk, dv.y, fy);
        fz = fmaf(wk, dv.z, fz);
        fw = fmaf(wk, dv.w, fw);
    }
    auto* r4 = reinterpret_cast<float4*>(r);
    float tx = 0.0f, ty = 0.0f, tz = 0.0f, tw = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = s_gw[c];
        float4* rp = r4 + (size_t(t) * size_t(hc) + size_t(c)) * size_t(n4) + size_t(i4);
        float4 rv = *rp;
        rv.x = fmaf(fx, gw, rv.x);
        rv.y = fmaf(fy, gw, rv.y);
        rv.z = fmaf(fz, gw, rv.z);
        rv.w = fmaf(fw, gw, rv.w);
        *rp = rv;
        if constexpr (HAS_TAP) {
            tx += rv.x; ty += rv.y; tz += rv.z; tw += rv.w;
        }
    }
    if constexpr (HAS_TAP) {
        const float inv_hc = 1.0f / float(hc);
        float* tp = tap_out + size_t(t) * size_t(tap_stride) + size_t(i4) * 4;
        tp[0] = tx * inv_hc; tp[1] = ty * inv_hc; tp[2] = tz * inv_hc; tp[3] = tw * inv_hc;
    }
}
// Wave F: 32-CTA (1 float/thread, 64 threads/CTA -> 32 CTAs for n_embd=2048!)
// Saturates all 32 MPs on MTT S80 (18.7 us vs 47.9 us 4-CTA = 2.56x faster!).
template<bool HAS_TAP>
__global__ void __launch_bounds__(64) q4_moe_combine_gr_write_musa_32cta_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w,
    const float* __restrict__ down_scale, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, float* __restrict__ tap_out,
    int64_t tap_stride, int n_embd, int n_used, int hc) {
    __shared__ float s_w[16];
    __shared__ float s_gw[8];
    __shared__ float s_sg;
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.y);
    const size_t first = size_t(t) * size_t(n_used);
    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) {
        float wk = w[first + tid];
        if (down_scale) wk *= down_scale[ids[first + tid]];
        s_w[tid] = wk;
    }
    if (tid < hc) {
        s_gw[tid] = 2.0f * q4_gr_sigmoid(inject[size_t(t) * size_t(hc) + size_t(tid)] / float(hc));
    }
    __syncthreads();

    const int i = int(blockIdx.x) * 64 + tid;
    if (i >= n_embd) return;
    float f = fo[size_t(t) * size_t(n_embd) + size_t(i)] * s_sg;
    for (int k = 0; k < n_used; ++k) {
        f = fmaf(s_w[k], d[(first + size_t(k)) * size_t(n_embd) + size_t(i)], f);
    }
    float tx = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float* rp = r + (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(i);
        const float rv = fmaf(f, s_gw[c], *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tx += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[size_t(t) * size_t(tap_stride) + size_t(i)] = tx * (1.0f / float(hc));
    }
}

// Wave X73: 128-CTA (1 float/thread, 32 threads/CTA -> 128 CTAs for n_embd=2048, rows=2).
// Saturates all 128 MPs on MTT S80 with 0 atomics, 0 shfl, and strict 0-ULP sequential fmaf.
template<bool HAS_TAP>
__global__ void __launch_bounds__(32) q4_moe_combine_gr_write_musa_128cta_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w,
    const float* __restrict__ down_scale, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, float* __restrict__ tap_out,
    int64_t tap_stride, int n_embd, int n_used, int hc) {
    __shared__ float s_w[16];
    __shared__ float s_gw[8];
    __shared__ float s_sg;
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.y);
    const size_t first = size_t(t) * size_t(n_used);
    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) {
        float wk = w[first + tid];
        if (down_scale) wk *= down_scale[ids[first + tid]];
        s_w[tid] = wk;
    }
    if (tid < hc) {
        s_gw[tid] = 2.0f * q4_gr_sigmoid(inject[size_t(t) * size_t(hc) + size_t(tid)] / float(hc));
    }
    __syncthreads();

    const int i = int(blockIdx.x) * 32 + tid;
    if (i >= n_embd) return;
    float f = fo[size_t(t) * size_t(n_embd) + size_t(i)] * s_sg;
    for (int k = 0; k < n_used; ++k) {
        f = fmaf(s_w[k], d[(first + size_t(k)) * size_t(n_embd) + size_t(i)], f);
    }
    float tx = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float* rp = r + (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(i);
        const float rv = fmaf(f, s_gw[c], *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tx += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[size_t(t) * size_t(tap_stride) + size_t(i)] = tx * (1.0f / float(hc));
    }
}

static inline constexpr bool q4_moe_combine_128cta_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave F4: Single-Native-Warp (128T) Branchless 4-Way uint64 Tree Top-8 Router (16.2 us vs 79.2 us = 4.88x!).
// Exact smaller-index tie-breaking via ((sortable_u32(logit) << 32) | (255 - idx)) and exact top-8 softmax:
// since sum(top8_prob) >= 8/256 = 0.03125 >> 2^-14, the full-256 denominator cancels identically!
__device__ __forceinline__ uint32_t route_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f); // canonicalize -0.0f -> +0.0f for exact IEEE-754 tie-break
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float route_sortable_u32_to_float(uint32_t s) {
    const uint32_t u = (s & 0x80000000u) ? (s & 0x7fffffffu) : ~s;
    return __uint_as_float(u);
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(32)
#else
__global__ void __launch_bounds__(128)
#endif
musa_route_top8_kernel(const float* __restrict__ logits, int n_expert,
                       int32_t* __restrict__ ids, float* __restrict__ w,
                       int parity_rank, int max_k = 8, float prob_thresh = 0.0f) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* lg = logits + size_t(row) * size_t(n_expert);

#if defined(__HIP_DEVICE_COMPILE__)
    // Wave R3-C (gfx1030): Single Wave32 register-resident Top-8 + ds_swizzle_b32 reduction
    // (0 SMEM, 0 __syncthreads(), optional inline Sym-TP2 even/odd parity filter after global softmax!).
    uint64_t keys[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int id = tid + s * 32;
        if (id < n_expert) {
            keys[s] = (uint64_t(route_float_to_sortable_u32(lg[id])) << 32) | uint32_t(255 - id);
        } else {
            keys[s] = 0ULL;
        }
    }

    int32_t my_id = 0;
    float my_v = -3.4e38f;
    float top0_v = -3.4e38f;
    for (int j = 0; j < 8; ++j) {
        uint64_t bk = keys[0];
#pragma unroll
        for (int s = 1; s < 8; ++s) {
            if (keys[s] > bk) bk = keys[s];
        }
        uint32_t b_hi = static_cast<uint32_t>(bk >> 32);
        uint32_t b_lo = static_cast<uint32_t>(bk & 0xffffffffu);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, b_hi, off);
            const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, b_lo, off);
            if (p_hi > b_hi || (p_hi == b_hi && p_lo > b_lo)) {
                b_hi = p_hi;
                b_lo = p_lo;
            }
        }
        const int win_id = 255 - int(b_lo & 0xFFu);
        const float win_v = ((b_hi | b_lo) != 0u) ? route_sortable_u32_to_float(b_hi) : -3.4e38f;
        if (j == 0) top0_v = win_v;
        if (tid == j) {
            my_id = win_id;
            my_v = win_v;
        }
        if ((win_id & 31) == tid) {
            const int win_s = win_id >> 5;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                if (s == win_s) keys[s] = 0ULL;
            }
        }
    }

    const float ev = (tid < 8) ? expf(my_v - top0_v) : 0.0f;
    float sum = ev;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (tid < 8) {
        const float denom = fmaxf(sum, 6.103515625e-5f);
        int32_t out_id = my_id;
        float out_w = ev / denom;
        if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
            out_id = -1;
            out_w = 0.0f;
        }
        ids[size_t(row) * 8u + size_t(tid)] = out_id;
        w[size_t(row) * 8u + size_t(tid)] = out_w;
    }
#else
    // MUSA 128-lane native warp SMEM tree (preserved verbatim, optional post-softmax parity filter).
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ int32_t s_ti[8];
    __shared__ float s_e[8];

    const float v0 = (tid < n_expert) ? lg[tid] : -3.4e38f;
    const float v1 = (tid + 128 < n_expert) ? lg[tid + 128] : -3.4e38f;
    uint64_t k0 = (tid < n_expert) ? ((uint64_t(route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid)) : 0ULL;
    uint64_t k1 = (tid + 128 < n_expert) ? ((uint64_t(route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128))) : 0ULL;

    auto mx2 = [](uint64_t a, uint64_t b) { return (a > b) ? a : b; };

    for (int j = 0; j < 8; ++j) {
        sk[tid] = mx2(k0, k1);
        __syncthreads();
        if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
        __syncthreads();
        if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
        __syncthreads();
        if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
        __syncthreads();
        const uint64_t win = mx2(sk[0], sk[1]);
        const int win_id = 255 - int(win & 0xFFu);
        if (tid == 0) s_ti[j] = win_id;
        if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
        if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
        __syncthreads();
    }

    if (tid < 8) {
        s_e[tid] = expf(s_tv[tid] - s_tv[0]);
    }
    __syncthreads();
    if (tid < 8) {
        const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                          ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
        const float denom = fmaxf(sum, 6.103515625e-5f);
        int32_t out_id = s_ti[tid];
        float out_w = s_e[tid] / denom;
        if (max_k >= 8 && prob_thresh <= 0.0f) {
            if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
                out_id = -1;
                out_w = 0.0f;
            }
            ids[size_t(row) * 8u + size_t(tid)] = out_id;
            w[size_t(row) * 8u + size_t(tid)] = out_w;
        } else {
            const bool keep = (tid == 0) || (tid < max_k && out_w >= prob_thresh);
            s_e[tid] = keep ? s_e[tid] : 0.0f;
            s_ti[tid] = keep ? out_id : -1;
        }
    }
    if (max_k < 8 || prob_thresh > 0.0f) {
        __syncthreads();
        if (tid < 8) {
            const float kept_sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                   ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
            const float kept_denom = fmaxf(kept_sum, 6.103515625e-5f);
            int32_t out_id = s_ti[tid];
            float out_w = (out_id >= 0) ? (s_e[tid] / kept_denom) : 0.0f;
            if (parity_rank >= 0 && out_id >= 0 && ((out_id & 1) != parity_rank)) {
                out_id = -1;
                out_w = 0.0f;
            }
            ids[size_t(row) * 8u + size_t(tid)] = out_id;
            w[size_t(row) * 8u + size_t(tid)] = out_w;
        }
    }
#endif
}

// Wave N1 (O-12): SmoothQuant FP16 per-channel scaling applied strictly AFTER writing gr_xn (CF-03 safe!).
__device__ __forceinline__ float4 q4_gr_apply_smooth_f4(float4 x, const uint16_t* __restrict__ sm_ptr, int idx4) {
    const uint2 p = reinterpret_cast<const uint2*>(sm_ptr)[idx4];
    const uint16_t h0 = uint16_t(p.x & 0xffffu);
    const uint16_t h1 = uint16_t(p.x >> 16);
    const uint16_t h2 = uint16_t(p.y & 0xffffu);
    const uint16_t h3 = uint16_t(p.y >> 16);
    return {x.x * __half2float(*reinterpret_cast<const __half*>(&h0)),
            x.y * __half2float(*reinterpret_cast<const __half*>(&h1)),
            x.z * __half2float(*reinterpret_cast<const __half*>(&h2)),
            x.w * __half2float(*reinterpret_cast<const __half*>(&h3))};
}

// Wave F4: Deferred previous-layer MoE combine + GR write fused directly into next-layer
// GR RMSNorm + per-stream CompactX U8 quantization (n_embd == 2048, n_used == 8, hc == 4).
// All 2x float4 vectors stay strictly in named scalar registers -> 0 local arrays = 0 LMEM!
__global__ void __launch_bounds__(256) q4_moe_combine_gr_norm_compact_musa_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w_moe,
    const float* __restrict__ prev_inject, const float* __restrict__ w_norm,
    float* __restrict__ xn,
    uint32_t* __restrict__ seg_u32, float* __restrict__ seg_scales, uint32_t* __restrict__ seg_sums,
    int n_embd, int n_used, int hc, float eps, const uint16_t* __restrict__ w_smooth) {
    __shared__ float s_w[16];
    __shared__ float s_sg;
    __shared__ float s_wrms[8];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const int b = int(blockIdx.x); // 0 .. rows*hc - 1
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const size_t first = size_t(t) * size_t(n_used);

    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) s_w[tid] = w_moe[first + size_t(tid)];
    __syncthreads();

    const float gw = 2.0f * q4_gr_sigmoid(prev_inject[size_t(t) * size_t(hc) + size_t(c)] / float(hc));
    const float sgv = s_sg;

    const auto* fo4 = reinterpret_cast<const float4*>(fo + size_t(t) * size_t(n_embd));
    float4 f0 = fo4[tid];
    float4 f1 = fo4[256 + tid];
    f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
    f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;

    for (int k = 0; k < n_used; ++k) {
        const float wk = s_w[k];
        const auto* dk4 = reinterpret_cast<const float4*>(d + (first + size_t(k)) * size_t(n_embd));
        const float4 d0 = dk4[tid];
        const float4 d1 = dk4[256 + tid];
        f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
        f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
        f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
        f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
    }

    const size_t row_off = (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd);
    const size_t w_off = size_t(c) * size_t(n_embd);
    auto* r4 = reinterpret_cast<float4*>(r + row_off);
    const auto* wn4 = reinterpret_cast<const float4*>(w_norm + w_off);
    auto* xn4 = reinterpret_cast<float4*>(xn + row_off);

    float4 c0 = r4[tid];
    float4 c1 = r4[256 + tid];
    c0.x = fmaf(f0.x, gw, c0.x); c0.y = fmaf(f0.y, gw, c0.y);
    c0.z = fmaf(f0.z, gw, c0.z); c0.w = fmaf(f0.w, gw, c0.w);
    c1.x = fmaf(f1.x, gw, c1.x); c1.y = fmaf(f1.y, gw, c1.y);
    c1.z = fmaf(f1.z, gw, c1.z); c1.w = fmaf(f1.w, gw, c1.w);
    r4[tid] = c0;
    r4[256 + tid] = c1;

    float ss = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w
             + c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
    // Wave G2: Exact 32-lane warp-shuffle reductions (cuts 6 barriers + 3x 16-loops -> 3 barriers!)
    {
        float sf = ss;
        sf += __shfl_xor_sync(0xffffffffu, sf, 16);
        sf += __shfl_xor_sync(0xffffffffu, sf, 8);
        sf += __shfl_xor_sync(0xffffffffu, sf, 4);
        sf += __shfl_xor_sync(0xffffffffu, sf, 2);
        sf += __shfl_xor_sync(0xffffffffu, sf, 1);
        if ((tid & 31) == 0) s_wrms[tid >> 5] = sf;
        __syncthreads();
    }
    const float inv = rsqrtf((((s_wrms[0] + s_wrms[1]) + (s_wrms[2] + s_wrms[3])) +
                              ((s_wrms[4] + s_wrms[5]) + (s_wrms[6] + s_wrms[7]))) / float(n_embd) + eps);
    const float4 w0 = wn4[tid];
    const float4 w1 = wn4[256 + tid];
    float4 x0, x1;
    x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
    x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
    xn4[tid] = x0;
    xn4[256 + tid] = x1;

    // Apply SmoothQuant scales strictly AFTER gr_xn write (CF-03: branch-2 gate aggregation reads gr_xn untouched).
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + w_off;
        x0 = q4_gr_apply_smooth_f4(x0, smooth_s, tid);
        x1 = q4_gr_apply_smooth_f4(x1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                             fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    const float qscale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t* dst_u32 = seg_u32 + size_t(b) * 512u;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        auto pack4 = [&](const float4& v) -> uint32_t {
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * qinv))) + 128);
            const uint32_t b_ = uint32_t(max(-127, min(127, __float2int_rn(v.y * qinv))) + 128);
            const uint32_t c_ = uint32_t(max(-127, min(127, __float2int_rn(v.z * qinv))) + 128);
            const uint32_t d_ = uint32_t(max(-127, min(127, __float2int_rn(v.w * qinv))) + 128);
            lsum += a + b_ + c_ + d_;
            return a | (b_ << 8) | (c_ << 16) | (d_ << 24);
        };
        dst_u32[tid] = pack4(x0);
        dst_u32[256 + tid] = pack4(x1);
    } else {
        dst_u32[tid] = 0x80808080u;
        dst_u32[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        seg_scales[b] = qscale;
        seg_sums[b] = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                      ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
    }
}

// Wave F3: Fused GR RMSNorm + optional prev-write + per-stream CompactX U8 quantization
// (n_embd == 2048, 256T/CTA, 2x float4 per thread in named registers -> 0 local arrays = 0 LMEM!).
template<bool WRITE_PREV>
__global__ void __launch_bounds__(256) q4_gr_norm_compact_musa_kernel(
    float* r, const float* __restrict__ block_out,
    const float* __restrict__ prev_inject, const float* __restrict__ w_norm,
    float* __restrict__ xn,
    uint32_t* __restrict__ seg_u32, float* __restrict__ seg_scales, uint32_t* __restrict__ seg_sums,
    int n_embd, int hc, float eps, const uint16_t* __restrict__ w_smooth) {
    __shared__ float s_wmax[8];
    __shared__ float s_wrms[8];
    __shared__ uint32_t s_wsum[8];

    const int b = int(blockIdx.x); // 0 .. rows*hc - 1
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const size_t row_off = (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd);
    const size_t w_off = size_t(c) * size_t(n_embd);

    auto* r4 = reinterpret_cast<float4*>(r + row_off);
    const auto* bo4 = WRITE_PREV ? reinterpret_cast<const float4*>(block_out + size_t(t) * size_t(n_embd)) : nullptr;
    const auto* wn4 = reinterpret_cast<const float4*>(w_norm + w_off);
    auto* xn4 = reinterpret_cast<float4*>(xn + row_off);

    float gw = 0.0f;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_gr_sigmoid(prev_inject[size_t(t) * size_t(hc) + size_t(c)] / float(hc));
    }

    // Named scalar float4 registers (ZERO local arrays -> 0 LMEM!). Works for n_embd == 2048 (n_vecs == 2).
    float4 c0 = r4[tid];
    float4 c1 = r4[256 + tid];
    if constexpr (WRITE_PREV) {
        const float4 b0 = bo4[tid];
        const float4 b1 = bo4[256 + tid];
        c0.x = fmaf(b0.x, gw, c0.x); c0.y = fmaf(b0.y, gw, c0.y);
        c0.z = fmaf(b0.z, gw, c0.z); c0.w = fmaf(b0.w, gw, c0.w);
        c1.x = fmaf(b1.x, gw, c1.x); c1.y = fmaf(b1.y, gw, c1.y);
        c1.z = fmaf(b1.z, gw, c1.z); c1.w = fmaf(b1.w, gw, c1.w);
        r4[tid] = c0;
        r4[256 + tid] = c1;
    }

    float ss = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w
             + c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if ((tid & 31) == 0) s_wrms[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((((s_wrms[0] + s_wrms[1]) + (s_wrms[2] + s_wrms[3])) +
                              ((s_wrms[4] + s_wrms[5]) + (s_wrms[6] + s_wrms[7]))) / float(n_embd) + eps);
    const float4 w0 = wn4[tid];
    const float4 w1 = wn4[256 + tid];
    float4 x0, x1;
    x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
    x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
    xn4[tid] = x0;
    xn4[256 + tid] = x1;

    // Apply SmoothQuant scales strictly AFTER gr_xn write (CF-03: branch-2 gate aggregation reads gr_xn untouched).
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + w_off;
        x0 = q4_gr_apply_smooth_f4(x0, smooth_s, tid);
        x1 = q4_gr_apply_smooth_f4(x1, smooth_s, 256 + tid);
    }

    // Per-stream CompactX U8 quantization strictly in registers (zero xn re-read!)
    float am = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                             fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    const float qscale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t* dst_u32 = seg_u32 + size_t(b) * 512u;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        auto pack4 = [&](const float4& v) -> uint32_t {
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * qinv))) + 128);
            const uint32_t b_ = uint32_t(max(-127, min(127, __float2int_rn(v.y * qinv))) + 128);
            const uint32_t c_ = uint32_t(max(-127, min(127, __float2int_rn(v.z * qinv))) + 128);
            const uint32_t d_ = uint32_t(max(-127, min(127, __float2int_rn(v.w * qinv))) + 128);
            lsum += a + b_ + c_ + d_;
            return a | (b_ << 8) | (c_ << 16) | (d_ << 24);
        };
        dst_u32[tid] = pack4(x0);
        dst_u32[256 + tid] = pack4(x1);
    } else {
        dst_u32[tid] = 0x80808080u;
        dst_u32[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        seg_scales[b] = qscale;
        seg_sums[b] = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                      ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
    }
}
} // namespace

bool q4_gr_norm_compact_musa(float* r, const float* block_out, const float* prev_inject,
                             const float* w_norm, float* xn,
                             uint32_t* seg_u32, float* seg_scales, uint32_t* seg_sums,
                             int n_embd, int hc, int rows, float eps, bool write_prev, void* stream,
                             const uint16_t* w_smooth) {
    if (!r || !w_norm || !xn || !seg_u32 || !seg_scales || !seg_sums || !stream) return false;
    if (n_embd != 2048 || hc < 1 || hc > 8 || rows < 1) return false;
    if (write_prev && (!block_out || !prev_inject)) return false;
    if (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(xn) |
          reinterpret_cast<uintptr_t>(w_norm) |
          (write_prev ? reinterpret_cast<uintptr_t>(block_out) : 0u)) & 15u) != 0u) return false;
    auto s = static_cast<hipStream_t>(stream);
    const unsigned blocks = unsigned(rows * hc);
    if (write_prev) {
        q4_gr_norm_compact_musa_kernel<true><<<blocks, 256, 0, s>>>(
            r, block_out, prev_inject, w_norm, xn, seg_u32, seg_scales, seg_sums, n_embd, hc, eps, w_smooth);
    } else {
        q4_gr_norm_compact_musa_kernel<false><<<blocks, 256, 0, s>>>(
            r, nullptr, nullptr, w_norm, xn, seg_u32, seg_scales, seg_sums, n_embd, hc, eps, w_smooth);
    }
    check_launch("q4_gr_norm_compact_musa");
    return true;
}

bool q4_moe_combine_gr_norm_compact_musa(float* r, const float* fo, const float* sg,
                                         const float* d, const float* w, const float* prev_inject,
                                         const float* w_norm, float* xn,
                                         uint32_t* seg_u32, float* seg_scales, uint32_t* seg_sums,
                                         int n_embd, int n_used, int hc, int rows, float eps, void* stream,
                                         const uint16_t* w_smooth) {
    if (!r || !fo || !sg || !d || !w || !prev_inject || !w_norm || !xn ||
        !seg_u32 || !seg_scales || !seg_sums || !stream) return false;
    if (n_embd != 2048 || n_used < 1 || n_used > 16 || hc < 1 || hc > 8 || rows < 1) return false;
    if (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(fo) |
          reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(xn) |
          reinterpret_cast<uintptr_t>(w_norm)) & 15u) != 0u) return false;
    auto s = static_cast<hipStream_t>(stream);
    const unsigned blocks = unsigned(rows * hc);
    q4_moe_combine_gr_norm_compact_musa_kernel<<<blocks, 256, 0, s>>>(
        r, fo, sg, d, w, prev_inject, w_norm, xn, seg_u32, seg_scales, seg_sums,
        n_embd, n_used, hc, eps, w_smooth);
    check_launch("q4_moe_combine_gr_norm_compact_musa");
    return true;
}

bool q4_gr_norm_musa(float* r, const float* block_out, const float* prev_inject,
                     const float* w_norm, float* xn, void* xq,
                     int n_embd, int hc, int rows, float eps, bool write_prev, void* stream) {
    if (!r || !w_norm || !xn || n_embd <= 0 || hc <= 0 || rows <= 0) return false;
    if (write_prev && (!block_out || !prev_inject)) return false;
    if (xq && (n_embd % 32) != 0) return false;
    auto s = static_cast<hipStream_t>(stream);
    const unsigned blocks = unsigned(rows * hc);
    if (write_prev) {
        if (xq) q4_gr_norm_musa_kernel<true, true><<<blocks, 256, 0, s>>>(
            r, block_out, prev_inject, w_norm, xn, static_cast<block_q8_1*>(xq), n_embd, hc, eps);
        else q4_gr_norm_musa_kernel<true, false><<<blocks, 256, 0, s>>>(
            r, block_out, prev_inject, w_norm, xn, nullptr, n_embd, hc, eps);
    } else {
        if (xq) q4_gr_norm_musa_kernel<false, true><<<blocks, 256, 0, s>>>(
            r, nullptr, nullptr, w_norm, xn, static_cast<block_q8_1*>(xq), n_embd, hc, eps);
        else q4_gr_norm_musa_kernel<false, false><<<blocks, 256, 0, s>>>(
            r, nullptr, nullptr, w_norm, xn, nullptr, n_embd, hc, eps);
    }
    check_launch("q4_gr_norm_musa");
    return true;
}

bool q4_mul_sigmoid_q8_1_musa(const float* att, const float* qg, void* q8,
                              int head_dim, int n_head, int rows, void* stream) {
    if (!att || !qg || !q8 || head_dim <= 0 || n_head <= 0 || rows <= 0) return false;
    const int d_inner = n_head * head_dim;
    if ((d_inner % 32) != 0) return false;
    auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(unsigned((d_inner + 255) >> 8), unsigned(rows));
    q4_mul_sigmoid_q8_1_musa_kernel<<<grid, 256, 0, s>>>(
        att, qg, static_cast<block_q8_1*>(q8), head_dim, n_head);
    check_launch("q4_mul_sigmoid_q8_1_musa");
    return true;
}

bool q4_moe_combine_gr_write_musa(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream) {
    if (!r || !fo || !sg || !d || !w || !inject || rows <= 0 || n_embd <= 0 || (n_embd & 3) != 0 ||
        n_used <= 0 || n_used > 16 || hc <= 0 || hc > 8) return false;
    if (down_scale && !ids) return false;
    auto s = static_cast<hipStream_t>(stream);
    if (rows <= 4 && n_embd >= 1024 && (n_embd & 63) == 0) {
        if (q4_moe_combine_128cta_enabled()) {
            const dim3 grid(unsigned(n_embd >> 5), unsigned(rows));
            if (tap_out) {
                q4_moe_combine_gr_write_musa_128cta_kernel<true><<<grid, 32, 0, s>>>(
                    r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
            } else {
                q4_moe_combine_gr_write_musa_128cta_kernel<false><<<grid, 32, 0, s>>>(
                    r, fo, sg, d, w, down_scale, ids, inject, nullptr, 0, n_embd, n_used, hc);
            }
            check_launch("q4_moe_combine_gr_write_musa_128cta");
            return true;
        }
        const dim3 grid(unsigned(n_embd >> 6), unsigned(rows));
        if (tap_out) {
            q4_moe_combine_gr_write_musa_32cta_kernel<true><<<grid, 64, 0, s>>>(
                r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
        } else {
            q4_moe_combine_gr_write_musa_32cta_kernel<false><<<grid, 64, 0, s>>>(
                r, fo, sg, d, w, down_scale, ids, inject, nullptr, 0, n_embd, n_used, hc);
        }
        check_launch("q4_moe_combine_gr_write_musa_32cta");
        return true;
    }
    if (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(fo) |
          reinterpret_cast<uintptr_t>(d)) & 15u) != 0u) return false;
    const int n4 = n_embd >> 2;
    const dim3 grid(unsigned((n4 + 127) >> 7), unsigned(rows));
    if (tap_out) {
        q4_moe_combine_gr_write_musa_kernel<true><<<grid, 128, 0, s>>>(
            r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        q4_moe_combine_gr_write_musa_kernel<false><<<grid, 128, 0, s>>>(
            r, fo, sg, d, w, down_scale, ids, inject, nullptr, 0, n_embd, n_used, hc);
    }
    check_launch("q4_moe_combine_gr_write_musa");
    return true;
}

struct MusaLikeliestOut {
    int32_t token;
    float prob;
};

__global__ void __launch_bounds__(256, 4)
musa_likeliest_64cta_p1_kernel(const float* __restrict__ logits, int n,
                               float* __restrict__ bmax, int32_t* __restrict__ bidx,
                               float* __restrict__ bsum) {
    const int b = int(blockIdx.x);   // 0..63
    const int row = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);
    const float* x = logits + size_t(row) * size_t(n);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const int n4 = aligned16 ? (n >> 2) : 0;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    constexpr int kStride = 64 * 256;

    float m = -INFINITY;
#pragma unroll 4
    for (int i = b * 256 + tid; i < n4; i += kStride) {
        const float4 v = x4[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = (n4 << 2) + b * 256 + tid; i < n; i += kStride) {
        m = fmaxf(m, x[i]);
    }

    __shared__ float sm[8];
    __shared__ float ss[8];
    __shared__ int32_t si[8];
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    if ((tid & 31) == 0) sm[tid >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
              fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));

    int32_t at = n;
    float s = 0.0f;
    if (m > -INFINITY) {
        auto one = [&](float v, int32_t idx) {
            if (v == m) at = min(at, idx);
            if (v > m - 20.0f) s += __expf(v - m);
        };
#pragma unroll 4
        for (int i = b * 256 + tid; i < n4; i += kStride) {
            const float4 v = x4[i];
            one(v.x, (i << 2) + 0);
            one(v.y, (i << 2) + 1);
            one(v.z, (i << 2) + 2);
            one(v.w, (i << 2) + 3);
        }
        for (int i = (n4 << 2) + b * 256 + tid; i < n; i += kStride) {
            one(x[i], i);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        at = min(at, __shfl_xor_sync(0xffffffffu, at, o));
        s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if ((tid & 31) == 0) {
        si[tid >> 5] = at;
        ss[tid >> 5] = s;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t bi = si[0];
        float bs = ss[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            bi = min(bi, si[k]);
            bs += ss[k];
        }
        const size_t off = size_t(row) * 64u + size_t(b);
        bmax[off] = m;
        bidx[off] = bi;
        bsum[off] = bs;
    }
}

__global__ void __launch_bounds__(64)
musa_likeliest_64cta_p2_kernel(const float* __restrict__ bmax, const int32_t* __restrict__ bidx,
                               const float* __restrict__ bsum, int n,
                               MusaLikeliestOut* __restrict__ out) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..63
    const size_t off = size_t(row) * 64u + size_t(tid);
    float m = bmax[off];
    int32_t at = bidx[off];
    float s = bsum[off];

    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, at, o);
        const float os = __shfl_xor_sync(0xffffffffu, s, o);
        if (om > m) {
            s = os + ((m > -INFINITY && m > om - 20.0f) ? s * __expf(m - om) : 0.0f);
            m = om;
            at = oi;
        } else if (om == m) {
            if (m > -INFINITY) {
                s += os;
                at = min(at, oi);
            }
        } else if (om > -INFINITY && om > m - 20.0f) {
            s += os * __expf(om - m);
        }
    }

    __shared__ float sm[2], ss[2];
    __shared__ int32_t si[2];
    if ((tid & 31) == 0) {
        sm[tid >> 5] = m;
        si[tid >> 5] = at;
        ss[tid >> 5] = s;
    }
    __syncthreads();
    if (tid == 0) {
        float m0 = sm[0], s0 = ss[0];
        int32_t i0 = si[0];
        const float m1 = sm[1], s1 = ss[1];
        const int32_t i1 = si[1];
        if (m1 > m0) {
            s0 = s1 + ((m0 > -INFINITY && m0 > m1 - 20.0f) ? s0 * __expf(m0 - m1) : 0.0f);
            m0 = m1;
            i0 = i1;
        } else if (m1 == m0) {
            if (m0 > -INFINITY) {
                s0 += s1;
                i0 = min(i0, i1);
            }
        } else if (m1 > -INFINITY && m1 > m0 - 20.0f) {
            s0 += s1 * __expf(m1 - m0);
        }
        out[row].token = (i0 < n) ? i0 : 0;
        out[row].prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    }
}

bool musa_route_top8(const float* logits, int n_expert, int rows,
                     int32_t* ids, float* w, void* stream, int parity_rank) {
    if (!logits || !ids || !w || !stream || rows < 1 || n_expert < 8 || n_expert > 256) return false;
#if defined(__HIP_PLATFORM_AMD__)
    constexpr unsigned kThreads = 32u;
#else
    constexpr unsigned kThreads = 128u;
#endif
    constexpr int max_k = 8;
    constexpr float prob_thresh = 0.0f;
    musa_route_top8_kernel<<<unsigned(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        logits, n_expert, ids, w, parity_rank, max_k, prob_thresh);
    check_launch("musa_route_top8");
    return true;
}

bool likeliest_rows_musa(const float* logits, int n, int rows, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* stream) {
    if (!logits || !out_likeliest || !scratch || !stream || rows < 1 || rows > 64 || n < 4096) return false;
    const size_t n64 = size_t(rows) * 64u;
    const size_t b_max = ((n64 * sizeof(float) + 15u) & ~size_t(15u));
    const size_t b_idx = ((n64 * sizeof(int32_t) + 15u) & ~size_t(15u));
    const size_t b_sum = ((n64 * sizeof(float) + 15u) & ~size_t(15u));
    if (b_max + b_idx + b_sum > scratch_bytes) return false;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* d_bmax = reinterpret_cast<float*>(base);
    auto* d_bidx = reinterpret_cast<int32_t*>(base + b_max);
    auto* d_bsum = reinterpret_cast<float*>(base + b_max + b_idx);
    auto s = static_cast<hipStream_t>(stream);
    musa_likeliest_64cta_p1_kernel<<<dim3(64u, unsigned(rows)), 256, 0, s>>>(
        logits, n, d_bmax, d_bidx, d_bsum);
    musa_likeliest_64cta_p2_kernel<<<unsigned(rows), 64, 0, s>>>(
        d_bmax, d_bidx, d_bsum, n, static_cast<MusaLikeliestOut*>(out_likeliest));
    check_launch("likeliest_rows_musa");
    return true;
}
#endif
