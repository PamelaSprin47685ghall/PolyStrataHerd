__device__ __forceinline__ void gr_asym_pin_u4(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3) :: "memory");
#else
    (void)x0; (void)x1; (void)x2; (void)x3;
#endif
}

__device__ __forceinline__ void gr_asym_pin_f4(float& x0, float& x1, float& x2, float& x3) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3) :: "memory");
#else
    (void)x0; (void)x1; (void)x2; (void)x3;
#endif
}

// Wave CDM-12C: Strictly 1-cycle unsigned __dp4a -> __musa_dot8_u32 on mp_21.
// NEVER call signed __dp4a(int, int, int) on mp_21 (SDK expands it to 8 shifts + 2x int4 + dot8_s32).
__device__ __forceinline__ uint32_t gr_asym_dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) {
    return __dp4a(a, b, acc);
}

__device__ __forceinline__ uint32_t gr_asym_dp_u4_pair_u8(uint32_t w0, uint32_t w1, const uint32_t* xp) {
    uint32_t d = gr_asym_dp4a_u8(w0 & 0x0F0F0F0Fu, xp[0], 0u);
    d = gr_asym_dp4a_u8((w0 >> 4) & 0x0F0F0F0Fu, xp[4], d);
    d = gr_asym_dp4a_u8(w1 & 0x0F0F0F0Fu, xp[8], d);
    d = gr_asym_dp4a_u8((w1 >> 4) & 0x0F0F0F0Fu, xp[12], d);
    return d;
}

__device__ __forceinline__ void gr_asym_dp_u8_u4(uint4 wv, const uint32_t* xp, uint32_t& acc) {
    acc = gr_asym_dp4a_u8(wv.x, xp[0], acc);
    acc = gr_asym_dp4a_u8(wv.y, xp[4], acc);
    acc = gr_asym_dp4a_u8(wv.z, xp[8], acc);
    acc = gr_asym_dp4a_u8(wv.w, xp[12], acc);
}

// Wave X16-C: Exact branchless IEEE-754 half -> float.
// On MUSA device (__MUSA_ARCH__), use native _Float16 hardware fpext (single instruction,
// eliminating the legacy software do-while normalization loop).
// On host/CPU view (#else), provide branchless bit decoding matching IEEE-754 0-ULP for all
// 65,536 half bit patterns (normals, subnormals, +/-0, +/-Inf, NaN).
__device__ __forceinline__ float gr_asym_fp16_to_f32(uint16_t h) {
#if defined(__MUSA_ARCH__)
    union {
        uint16_t u;
        _Float16 f16;
    } x;
    x.u = h;
    return static_cast<float>(x.f16);
#else
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = uint32_t((h >> 10) & 0x1Fu);
    const uint32_t mant = uint32_t(h & 0x03FFu);
    uint32_t out_bits;
    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            const int shift = __builtin_clz(mant) - 21;
            const uint32_t norm_mant = (mant << shift) & 0x03FFu;
            out_bits = sign | ((uint32_t(113 - shift)) << 23) | (norm_mant << 13);
        }
    } else if (exp == 31) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union {
        uint32_t u;
        float f;
    } y;
    y.u = out_bits;
    return y.f;
#endif
}

__device__ __forceinline__ void gr_asym_unpack_h2(uint32_t h2_bits, float& s_out, float& m_out) {
    s_out = gr_asym_fp16_to_f32(uint16_t(h2_bits & 0xFFFFu));
    m_out = gr_asym_fp16_to_f32(uint16_t(h2_bits >> 16));
}

// Quantize float4 -> signed q in [-127, +127], pack as unsigned offset (q + 128) in [1, 255],
// and accumulate exact signed sum into sum_out.
__device__ __forceinline__ uint32_t gr_asym_pack4_u8_from_f4(float4 f, float qinv, int& sum_out) {
    const int q0 = max(-127, min(127, __float2int_rn(f.x * qinv)));
    const int q1 = max(-127, min(127, __float2int_rn(f.y * qinv)));
    const int q2 = max(-127, min(127, __float2int_rn(f.z * qinv)));
    const int q3 = max(-127, min(127, __float2int_rn(f.w * qinv)));
    sum_out += q0 + q1 + q2 + q3;
    return uint32_t(q0 + 128)
        | (uint32_t(q1 + 128) << 8)
        | (uint32_t(q2 + 128) << 16)
        | (uint32_t(q3 + 128) << 24);
}

// Wave X2 (CF-08): Native mp_21 SFU fast-math helpers guarded strictly by __MUSA_ARCH__
// so host pass never sees device-only builtins.
__device__ __forceinline__ float gr_asym_sigmoidf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + __expf(-x));
#endif
}

__device__ __forceinline__ float gr_asym_siluf(float v) {
    return v * gr_asym_sigmoidf(v);
}

__device__ __forceinline__ float gr_asym_rsqrtf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::rsqrtf_fast(x);
#else
    return rsqrtf(x);
#endif
}

// Wave X2 (CF-06): 0-shfl, 0-ULP SMEM tree reducers (never __restrict__ on union-aliased scratch!).
__device__ __forceinline__ float gr_asym_tree32_max_f(const float* p) {
    const float u0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8],  p[24]));
    const float u1 = fmaxf(fmaxf(p[1], p[17]), fmaxf(p[9],  p[25]));
    const float u2 = fmaxf(fmaxf(p[2], p[18]), fmaxf(p[10], p[26]));
    const float u3 = fmaxf(fmaxf(p[3], p[19]), fmaxf(p[11], p[27]));
    const float u4 = fmaxf(fmaxf(p[4], p[20]), fmaxf(p[12], p[28]));
    const float u5 = fmaxf(fmaxf(p[5], p[21]), fmaxf(p[13], p[29]));
    const float u6 = fmaxf(fmaxf(p[6], p[22]), fmaxf(p[14], p[30]));
    const float u7 = fmaxf(fmaxf(p[7], p[23]), fmaxf(p[15], p[31]));
    return fmaxf(fmaxf(fmaxf(u0, u4), fmaxf(u2, u6)),
                 fmaxf(fmaxf(u1, u5), fmaxf(u3, u7)));
}

__device__ __forceinline__ float gr_asym_tree32_sum_f(const float* p) {
    const float u0 = (p[0] + p[16]) + (p[8]  + p[24]);
    const float u1 = (p[1] + p[17]) + (p[9]  + p[25]);
    const float u2 = (p[2] + p[18]) + (p[10] + p[26]);
    const float u3 = (p[3] + p[19]) + (p[11] + p[27]);
    const float u4 = (p[4] + p[20]) + (p[12] + p[28]);
    const float u5 = (p[5] + p[21]) + (p[13] + p[29]);
    const float u6 = (p[6] + p[22]) + (p[14] + p[30]);
    const float u7 = (p[7] + p[23]) + (p[15] + p[31]);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}

__device__ __forceinline__ int gr_asym_tree16_sum_i(const int* p) {
    const int s0 = (p[0] + p[8])  + (p[4] + p[12]);
    const int s1 = (p[1] + p[9])  + (p[5] + p[13]);
    const int s2 = (p[2] + p[10]) + (p[6] + p[14]);
    const int s3 = (p[3] + p[11]) + (p[7] + p[15]);
    return (s0 + s2) + (s1 + s3);
}

__device__ __forceinline__ int gr_asym_tree32_sum_i(const int* p) {
    return gr_asym_tree16_sum_i(p) + gr_asym_tree16_sum_i(p + 16);
}

__device__ __forceinline__ float gr_asym_block_max_256_smem(float v, float* s256, float* s_wmax) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = v;
    __syncthreads();
    float m = s_wmax[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
    return m;
#else
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) s_wmax[tid] = gr_asym_tree32_max_f(s256 + tid * 32);
    __syncthreads();
    float m = s_wmax[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
    return m;
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_f_smem(float& v, float* s256) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_f_pair_smem(float& a, float& b, float* s512) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_u_smem(uint32_t& v, uint32_t* s256) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_u_pair_smem(uint32_t& a, uint32_t& b, uint32_t* s512) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
#endif
}

// ============================================================================
// Kernel 1: Fused [MoE Combine / Prev-Inject] + RMSNorm + Unsigned-Offset Grouped Quant
// Grid: (4 streams, rows), Block: 256, raw SMEM = 192 B (<= 2500 B), 0 atomics, 0 __shfl_down_sync.
// Outputs seg_u32 (unsigned offset q+128 in [1, 255], zero=0x80808080u), seg_sc,
// 0.25f pre-scaled seg_gsum[4*rows*(2048/G)], and exact seg_xsum[4*rows] = sum(q_x).
// When INPLACE_R is true, writes the updated residual to r_io before RMSNorm overwrites f0/f1
// (so the downstream up kernel runs UPDATE_R=false); otherwise r_io stays read-only here.
// ============================================================================
template <int G, bool DO_MOE, bool WRITE_PREV, bool INPLACE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(float* __restrict__ r_io,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ fo,
                                  const float* __restrict__ sg,
                                  const float* __restrict__ d_exp,
                                  const float* __restrict__ w_moe,
                                  const float* __restrict__ prev_inj,
                                  const float* __restrict__ w_norm,
                                  float* __restrict__ gr_xn,
                                  float* __restrict__ comb_out,
                                  uint32_t* __restrict__ seg_u32,
                                  float* __restrict__ seg_sc,
                                  float* __restrict__ seg_gsum,
                                  int32_t* __restrict__ seg_xsum,
                                  int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..255

    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ float s_wm[16];
    __shared__ int s_wsum[8];
    __shared__ union {
        float f[512];
        int i[512];
    } s_red; // 2,048 B (total 2,240 B <= 2,500 B; reclaims 512 B implicit shfl SMEM)

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
        __syncthreads();
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
        const float sgv = gr_asym_sigmoidf(sg[r_idx]);
        f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        const uint32_t first_u = uint32_t(first);
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = s_wm[k];
            const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k)) * 2048u);
            const float4 d0 = d4[tid];
            f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
            f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            const float4 d1 = d4[256 + tid];
            f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
            f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
        }
        if constexpr (!INPLACE_R) {
            if (ks == 0 && comb_out) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }
        }
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (INPLACE_R) {
            float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off);
            r4_w[tid] = f0;
            r4_w[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (INPLACE_R) {
            float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off);
            r4_w[tid] = f0;
            r4_w[256 + tid] = f1;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    // RMSNorm across 2048 elements of stream ks (0-shfl, 0-ULP)
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    s_red.f[tid] = ss0;
    s_red.f[256 + tid] = ss1;
    __syncthreads();
    if (tid < 8) {
        s_wrms[tid] = gr_asym_tree32_sum_f(s_red.f + tid * 32);
        s_wrms[8 + tid] = gr_asym_tree32_sum_f(s_red.f + 256 + tid * 32);
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = gr_asym_rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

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

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    const float amax = gr_asym_block_max_256_smem(am, s_red.f, s_wmax);
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int s0 = 0;
    int s1 = 0;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = gr_asym_pack4_u8_from_f4(f0, qinv, s0);
        v_hi = gr_asym_pack4_u8_from_f4(f1, qinv, s1);
    }

    const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(r_idx);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;

    // 0-shfl SMEM per-group activation sum (pre-scaled by 0.25f) and total segment sum.
    float* gsum_dst = seg_gsum + seg_idx * size_t(kSegGroups);
    s_red.i[tid] = s0;
    s_red.i[256 + tid] = s1;
    __syncthreads();
    if constexpr (G == 64) {
        if (tid < 16) {
            gsum_dst[tid] = float(gr_asym_tree16_sum_i(s_red.i + tid * 16)) * 0.25f;
            gsum_dst[16 + tid] = float(gr_asym_tree16_sum_i(s_red.i + 256 + tid * 16)) * 0.25f;
        }
    } else {
        if (tid < 8) {
            gsum_dst[tid] = float(gr_asym_tree32_sum_i(s_red.i + tid * 32)) * 0.25f;
            gsum_dst[8 + tid] = float(gr_asym_tree32_sum_i(s_red.i + 256 + tid * 32)) * 0.25f;
        }
    }
    if (tid < 8) {
        s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32)
                    + gr_asym_tree32_sum_i(s_red.i + 256 + tid * 32);
    }
    __syncthreads();
    if (tid == 0) {
        int seg_tot = s_wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) seg_tot += s_wsum[i];
        seg_xsum[seg_idx] = seg_tot;
        seg_sc[seg_idx] = xsc;
    }
}

// ============================================================================
// Kernel 2: Asymmetric Group-U4 GR Down + U8 Inject Tail (CTA-uniform sub_g split)
// 100% 1-cycle unsigned __dp4a + centered constant (-16384 / -32768) + offline u4_bias / tail_bias.
// Shared per-word nibble unpack + sequential G=64 metadata reuse -> <= 48 VGPR (4-Cluster)!
// Grid: ((n_act + 15) / 16, 4 streams, 1), Block: 256, __launch_bounds__(256, 4).
// R==2 host grid is capped at (hc_lr/16, 4, 1) = 64 CTAs (single wave at the
// <=48 VGPR / 4-Cluster budget) and CTAs sub_g 0..3 piggyback the U8 inject
// tail in Branch A below, so no 68-CTA second wave is launched.
// Raw SMEM: sx[512] (2048 B) + s_gsum[2048/G] (128 B for G=64, 64 B for G=128) = 2176 B / 2112 B.
// ============================================================================
template <int G, int R>
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN__)
__global__ void __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(64)))
#else
__global__ void __launch_bounds__(256, 4)
#endif
imma_gr_down_u4_asym_rN_kernel(const uint4* __restrict__ w_u4,
                               const void* __restrict__ w_meta,
                               const uint4* __restrict__ w_tail,
                               const float* __restrict__ w_tail_scales,
                               const float* __restrict__ w_u4_bias,
                               const uint32_t* __restrict__ w_tail_bias,
                               const uint32_t* __restrict__ seg_u32,
                               const float* __restrict__ seg_sc,
                               const float* __restrict__ seg_gsum,
                               const int32_t* __restrict__ seg_xsum,
                               float* __restrict__ partials,
                               int n_in, int u4_rows, int tail_rows,
                               int part_stride, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16);

    constexpr int kSegGroups = 2048 / G;                  // 32 (G=64) or 16 (G=128)
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R9-B + R14-C + R19-B2a1 (HIP-only): 1-pass LDS for R<=4 (2/4/8 KiB -> 0 pass barriers)
    // and 2-pass LDS for R==8 (8 KiB, 4+ CTA/CU) and R==16 (16 KiB, 3 CTA/CU).
    constexpr int kPasses = (R == 16) ? 2 : ((R == 8) ? 2 : 1);            // 1, 1, 1, 2, 2
    constexpr int kStride = (R == 16) ? 256 : ((R == 8) ? 256 : 512);      // 512, 512, 512, 256, 256 uint32s/row/pass
    constexpr int kSxElems = (R == 16) ? 4096 : ((R == 8) ? 2048 : (R * 512)); // 2/4/8/8/16 KiB
#else
    constexpr int kPasses = (R == 16) ? 8 : R;            // 1, 2, 4, 8, 8
    constexpr int kStride = (R == 16) ? 64 : (512 / R);   // 512, 256, 128, 64, 64 uint32s/row/pass
    constexpr int kSxElems = (R == 16) ? 1024 : 512;
#endif
    constexpr int kPassGroups = kSegGroups / kPasses;     // HIP R<=4: 32/16; R>=8: 16/8
    constexpr int kRedSlots = (R >= 8) ? 32 : 64;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kGsumElems = R * kPassGroups;
#else
    constexpr int kGsumElems = (R == 16) ? (16 * kPassGroups) : kSegGroups;
#endif
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int u4_sub_groups = u4_rows >> 4;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R10-B2 (HIP-only): Optional grid.z row-group tiling for R == 8 (blockIdx.z == 0 -> row_base == 0).
    const int row_base = (R == 8) ? (int(blockIdx.z) * 8) : 0;
#else
    const int row_base = 0;
#endif

    // Wave X16-C: 64 B scalar/pointer parking (blocks LLVM LICM from keeping derived pointers
    // and epilogue-only bases live in VGPRs across the K-loop).
    // MUSA minimal raw SMEM = 2048 + 128 + 64 = 2240 B (G=64) / 2176 B (G=128) <= 2500 B budget.
    // HIP-only Wave R19-B2a1 1-pass uses 4352/4224 B (R==2) and 8704/8448 B (R==4) (0 pass barriers, 4+ CTAs/CU);
    // HIP-only R==8 (Wave R14-C 2-pass) uses 8192 + 512 = 8704 B (G=64) / 8192 + 256 = 8448 B (G=128) (4+ CTAs/CU);
    // HIP-only R==16 (Wave R9-B 2-pass) uses 16384 + 1024 = 17408 B (G=64) / 16384 + 512 = 16896 B (G=128)
    // (RDNA2 64 KiB LDS/CU -> 3 CTAs/CU, 24 waves32/CU).
    __shared__ union {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        uint32_t sx[kSxElems];
#else
        uint32_t sx[512];
#endif
        float sf[512];
        uint32_t su[512];
        float sr_f[R][kRedSlots];
        uint32_t sr_tail[64];
    } sm;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ float s_gsum[kGsumElems]; // R * kPassGroups == kGsumElems always!
#else
    __shared__ float s_gsum[kSegGroups]; // R * kPassGroups == kSegGroups always!
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // HIP RDNA2: keep typed global pointers in SGPRs instead of round-tripping through
    // uint64_t volatile LDS (which erases addrspace(1) -> flat_load and adds +64B LDS & +1 barrier).
    const size_t seg_row_base0_hip = size_t(ks) * size_t(rows);
    const uint32_t* const hip_seg_base = seg_u32 + seg_row_base0_hip * 512u;
    const float* const hip_gsum_base = seg_gsum + seg_row_base0_hip * size_t(kSegGroups);
    const float* const hip_sc_base = seg_sc + seg_row_base0_hip;
#else
    __shared__ struct {
        uint64_t partials_addr;
        uint64_t sc_base_addr;
        uint64_t w_u4_bias_addr;
        uint64_t seg_base_addr;
        uint64_t gsum_base_addr;
        int32_t u4_rows;
        int32_t part_stride;
        uint32_t rows;
        uint32_t ks;
        uint32_t sub_g;
    } s_park;

    if (tid == 0) {
        const size_t seg_row_base0 = size_t(ks) * size_t(rows);
        const float* const sc_base = seg_sc + seg_row_base0;
        s_park.partials_addr = reinterpret_cast<uintptr_t>(partials);
        s_park.sc_base_addr = reinterpret_cast<uintptr_t>(sc_base);
        s_park.w_u4_bias_addr = reinterpret_cast<uintptr_t>(w_u4_bias);
        s_park.seg_base_addr = reinterpret_cast<uintptr_t>(seg_u32 + seg_row_base0 * 512u);
        s_park.gsum_base_addr = reinterpret_cast<uintptr_t>(seg_gsum + seg_row_base0 * size_t(kSegGroups));
        s_park.u4_rows = u4_rows;
        s_park.part_stride = part_stride;
        s_park.rows = uint32_t(rows);
        s_park.ks = uint32_t(ks);
        s_park.sub_g = uint32_t(sub_g);
    }
    __syncthreads();
#endif

    auto load_chunk = [&](int p) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const uint32_t* const seg_b = hip_seg_base;
        const float* const gsum_b = hip_gsum_base;
        const int rows_l = rows;
#else
        const volatile auto& pk_l = s_park;
        const uint32_t* const seg_b = reinterpret_cast<const uint32_t*>(uintptr_t(pk_l.seg_base_addr));
        const float* const gsum_b = reinterpret_cast<const float*>(uintptr_t(pk_l.gsum_base_addr));
        const int rows_l = int(pk_l.rows);
#endif
        const uint32_t* const seg_base = seg_b;
        const float* const gsum_base = gsum_b;
        if constexpr (R == 1) {
            sm.sx[tid]       = seg_b[size_t(tid)];
            sm.sx[256 + tid] = seg_b[256u + size_t(tid)];
        } else if constexpr (R == 2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R19-B2a1 (HIP-only 1-pass): 256T coalesced 128B loads for 2 rows x 512 u32 (4 KiB LDS).
            (void)p;
            sm.sx[tid]             = (0 < rows) ? seg_base[size_t(tid)]             : 0x80808080u;
            sm.sx[256 + tid]       = (0 < rows) ? seg_base[256u + size_t(tid)]      : 0x80808080u;
            sm.sx[512 + tid]       = (1 < rows) ? seg_base[512u + size_t(tid)]      : 0x80808080u;
            sm.sx[512 + 256 + tid] = (1 < rows) ? seg_base[768u + size_t(tid)]      : 0x80808080u;
#else
            const int off = p * 256 + tid;
            sm.sx[tid]       = seg_b[size_t(off)];
            sm.sx[256 + tid] = (1 < rows_l) ? seg_b[512u + size_t(off)] : 0x80808080u;
#endif
        } else if constexpr (R == 4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R19-B2a1 (HIP-only 1-pass): 256T coalesced 128B loads for 4 rows x 512 u32 (8 KiB LDS).
            (void)p;
#pragma unroll 1
            for (int ri = 0; ri < 4; ++ri) {
                const bool inb = (ri < rows);
                const uint32_t* xrow = inb ? (seg_base + size_t(ri) * 512u) : nullptr;
                sm.sx[ri * 512 + tid]       = inb ? xrow[tid]       : 0x80808080u;
                sm.sx[ri * 512 + 256 + tid] = inb ? xrow[256 + tid] : 0x80808080u;
            }
#else
            const int ri = tid >> 7;  // 0..1
            const int wi = tid & 127; // 0..127
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows_l)     ? seg_b[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows_l) ? seg_b[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
#endif
        } else if constexpr (R == 8) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R14-C (HIP-only 2-pass): 256T coalesced 128B loads for 8 rows x 256 u32/pass.
            const int off = p * 256 + tid;
#pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const int g_ri = row_base + ri;
                sm.sx[ri * 256 + tid] = (g_ri < rows) ? seg_base[size_t(g_ri) * 512u + size_t(off)] : 0x80808080u;
            }
#else
            const int ri = tid >> 6; // 0..3
            const int wi = tid & 63; // 0..63
            const int off = p * 64 + wi;
            const int g_ri0 = row_base + ri;
            const int g_ri1 = row_base + ri + 4;
            sm.sx[ri * 64 + wi]       = (g_ri0 < rows_l) ? seg_b[size_t(g_ri0) * 512u + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (g_ri1 < rows_l) ? seg_b[size_t(g_ri1) * 512u + size_t(off)] : 0x80808080u;
#endif
        } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R9-B (HIP-only 2-pass): 256T coalesced 128B loads for 16 rows x 256 u32/pass.
            const int off = p * 256 + tid;
#pragma unroll 1
            for (int ri = 0; ri < 16; ++ri) {
                sm.sx[ri * 256 + tid] = (ri < rows) ? seg_base[size_t(ri) * 512u + size_t(off)] : 0x80808080u;
            }
#else
            const int ri = tid >> 6; // 0..3
            const int wi = tid & 63; // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]        = (ri < rows_l)      ? seg_b[size_t(ri) * 512u + size_t(off)]      : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi]  = (ri + 4 < rows_l)  ? seg_b[size_t(ri + 4) * 512u + size_t(off)]  : 0x80808080u;
            sm.sx[(ri + 8) * 64 + wi]  = (ri + 8 < rows_l)  ? seg_b[size_t(ri + 8) * 512u + size_t(off)]  : 0x80808080u;
            sm.sx[(ri + 12) * 64 + wi] = (ri + 12 < rows_l) ? seg_b[size_t(ri + 12) * 512u + size_t(off)] : 0x80808080u;
#endif
        }
        if (tid < kGsumElems) {
            const int ri = tid / kPassGroups;
            const int gi = tid & (kPassGroups - 1);
            const int g_ri = row_base + ri;
            s_gsum[tid] = (g_ri < rows) ? gsum_base[size_t(g_ri) * size_t(kSegGroups) + size_t(p * kPassGroups + gi)]
                                        : 0.0f;
        }
    };

    if (sub_g < u4_sub_groups) {
        // ---- CTA-uniform Branch A: Contig64 Asymmetric Group-U4 (1-cycle unsigned __dp4a, 2-row split) ----
        load_chunk(0);
        __syncthreads();

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const struct {
            int32_t u4_rows, part_stride;
            uint32_t rows, ks, sub_g;
        } pk{u4_rows, part_stride, uint32_t(rows), uint32_t(ks), uint32_t(sub_g)};
#else
        const volatile auto& pk = s_park;
#endif
        const int b64 = int(pk.sub_g) >> 2;
        const int sub = int(pk.sub_g) & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2; // 16 for n_in=8192
        const int kt_beg = int(pk.ks) * k128_seg;

        auto accum_2rows_g64 = [](uint32_t w0, uint32_t w1, const uint32_t* xp, int xoff,
                                  float s0, float z0, float gsA, float gsB, float& fa, float& fb) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr int kRow = (R >= 8) ? 256 : 512;
#else
            constexpr int kRow = (R == 16) ? 64 : (512 / R);
#endif
            uint32_t da = 0u, db = 0u;
            uint32_t lo = w0 & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(lo, xp[xoff + 0], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 0], db);
            uint32_t hi = (w0 >> 4) & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(hi, xp[xoff + 4], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 4], db);
            lo = w1 & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(lo, xp[xoff + 8], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 8], db);
            hi = (w1 >> 4) & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(hi, xp[xoff + 12], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 12], db);
            fa = fmaf(s0, float(int32_t(da) - kCenter), fmaf(z0, gsA, fa));
            if constexpr (R >= 2) fb = fmaf(s0, float(int32_t(db) - kCenter), fmaf(z0, gsB, fb));
        };

        auto accum_2rows_g128 = [](uint4 wv, const uint32_t* xp, int xoff,
                                   float s0, float z0, float gsA, float gsB, float& fa, float& fb) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr int kRow = (R >= 8) ? 256 : 512;
#else
            constexpr int kRow = (R == 16) ? 64 : (512 / R);
#endif
            uint32_t da = 0u, db = 0u;
            uint32_t lo = wv.x & 0x0F0F0F0Fu;      da = gr_asym_dp4a_u8(lo, xp[xoff + 0],  da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 0],  db);
            uint32_t hi = (wv.x >> 4) & 0x0F0F0F0Fu; da = gr_asym_dp4a_u8(hi, xp[xoff + 4],  da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 4],  db);
            lo = wv.y & 0x0F0F0F0Fu;               da = gr_asym_dp4a_u8(lo, xp[xoff + 8],  da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 8],  db);
            hi = (wv.y >> 4) & 0x0F0F0F0Fu;        da = gr_asym_dp4a_u8(hi, xp[xoff + 12], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 12], db);
            lo = wv.z & 0x0F0F0F0Fu;               da = gr_asym_dp4a_u8(lo, xp[xoff + 16], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 16], db);
            hi = (wv.z >> 4) & 0x0F0F0F0Fu;        da = gr_asym_dp4a_u8(hi, xp[xoff + 20], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 20], db);
            lo = wv.w & 0x0F0F0F0Fu;               da = gr_asym_dp4a_u8(lo, xp[xoff + 24], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 24], db);
            hi = (wv.w >> 4) & 0x0F0F0F0Fu;        da = gr_asym_dp4a_u8(hi, xp[xoff + 28], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 28], db);
            fa = fmaf(s0, float(int32_t(da) - kCenter), fmaf(z0, gsA, fa));
            if constexpr (R >= 2) fb = fmaf(s0, float(int32_t(db) - kCenter), fmaf(z0, gsB, fb));
        };

        if constexpr (R == 8) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R14-C (HIP-only): 2-pass 8 KiB LDS + 2-deep weight prefetch (zero OOB on final step)
            // + 4-lane reduction (cuts 16 pass barriers -> 2, retains 4 CTA/CU).
            const int r_half = tid >> 7;        // 0 or 1
            const int kt_loc = (tid >> 6) & 1;  // 0 or 1
            const int r_off = r_half * 4;
            const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + kt_loc) * 256u;
            const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + kt_loc) * 64u;
            const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
            const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
            float hacc0 = 0.0f, hacc1 = 0.0f, hacc2 = 0.0f, hacc3 = 0.0f;
            uint4 wv = wp[0];
            wp += 512u;
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    const uint32_t* const xp = sm.sx + r_off * 256 + step * 64 + kt_loc * 32 + k4;
                    const bool has_next = (p == 0 || step < 3);
                    uint4 wv_next;
                    if (has_next) {
                        wv_next = wp[0];
                        wp += 512u;
                    }
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = step * 4 + kt_loc * 2;
                        accum_2rows_g64(wv.x, wv.y, xp, 0, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g0], s_gsum[(r_off + 1) * 16 + g0], hacc0, hacc1);
                        gr_asym_pin_f2(hacc0, hacc1);
                        accum_2rows_g64(wv.x, wv.y, xp, 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g0], s_gsum[(r_off + 3) * 16 + g0], hacc2, hacc3);
                        gr_asym_pin_f2(hacc2, hacc3);
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = g0 + 1;
                        accum_2rows_g64(wv.z, wv.w, xp, 16, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g1], s_gsum[(r_off + 1) * 16 + g1], hacc0, hacc1);
                        gr_asym_pin_f2(hacc0, hacc1);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g1], s_gsum[(r_off + 3) * 16 + g1], hacc2, hacc3);
                        gr_asym_pin_f2(hacc2, hacc3);
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = step * 2 + kt_loc;
                        accum_2rows_g128(wv, xp, 0, s0, z0,
                                         s_gsum[(r_off + 0) * 8 + g0], s_gsum[(r_off + 1) * 8 + g0], hacc0, hacc1);
                        gr_asym_pin_f2(hacc0, hacc1);
                        accum_2rows_g128(wv, xp, 512, s0, z0,
                                         s_gsum[(r_off + 2) * 8 + g0], s_gsum[(r_off + 3) * 8 + g0], hacc2, hacc3);
                        gr_asym_pin_f2(hacc2, hacc3);
                    }
                    if (has_next) wv = wv_next;
                }
                if (p == 0) {
                    __syncthreads();
                    load_chunk(1);
                    __syncthreads();
                }
            }

            auto reduce4_f = [](float& v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
            };
            reduce4_f(hacc0); reduce4_f(hacc1);
            reduce4_f(hacc2); reduce4_f(hacc3);
            __syncthreads(); // WAR barrier: retire sm.sx before writing union-aliased sm.sr_f
            if (k4 == 0) {
                const int rslot = kt_loc * 16 + r16;
                sm.sr_f[r_off + 0][rslot] = hacc0;
                sm.sr_f[r_off + 1][rslot] = hacc1;
                sm.sr_f[r_off + 2][rslot] = hacc2;
                sm.sr_f[r_off + 3][rslot] = hacc3;
            }
            __syncthreads();
            if (tid < 16) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                const float* const sc_base = hip_sc_base;
#else
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                const int col = int(pk.sub_g) * 16 + tid;
                const float b_u4 = w_u4_bias[size_t(int(pk.ks)) * size_t(pk.u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int g_ri = row_base + ri;
                    if (g_ri < int(pk.rows)) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(g_ri) * 4u + size_t(int(pk.ks))) * size_t(pk.part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[g_ri];
                    }
                }
            }
#else
            // Wave X16-C: 2-pass 2-row split (only facc0/facc1 live) cuts V=89/94 -> <=64 VGPR.
            // Pass 0 computes rows r_off+0..1; pass 1 computes rows r_off+2..3.
            float facc0 = 0.0f, facc1 = 0.0f;
            float c0_out = 0.0f, c1_out = 0.0f;
#pragma unroll 1
            for (int r_chunk = 0; r_chunk < 2; ++r_chunk) {
                if (r_chunk > 0) {
                    load_chunk(0);
                    __syncthreads();
                }
                const int r_pair_off = ((tid >> 7) << 2) + (r_chunk << 1);
                const int kt_loc0 = (tid >> 6) & 1;
                const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + kt_loc0) * 256u;
                const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                    + size_t(kt_beg + kt_loc0) * 64u;
                const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
                const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
                facc0 = 0.0f;
                facc1 = 0.0f;
#pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                    int xbase = (r_pair_off << 6) + (kt_loc0 << 5) + k4;
                    int gbase;
                    if constexpr (G == 64) {
                        gbase = (r_pair_off << 2) + (kt_loc0 << 1);
                    } else {
                        gbase = (r_pair_off << 1) + kt_loc0;
                    }
                    asm volatile("" : "+R"(xbase));
                    asm volatile("" : "+R"(gbase));
                    const uint32_t* const xp0 = sm.sx + xbase;
                    const uint4 wv = wp[0];
                    wp += 512u;
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        accum_2rows_g64(wv.x, wv.y, xp0, 0, s0, z0,
                                        s_gsum[gbase + 0], s_gsum[gbase + 4], facc0, facc1);
                        asm volatile("" ::: "memory");
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        accum_2rows_g64(wv.z, wv.w, xp0, 16, s0, z0,
                                        s_gsum[gbase + 1], s_gsum[gbase + 5], facc0, facc1);
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        accum_2rows_g128(wv, xp0, 0, s0, z0,
                                         s_gsum[gbase + 0], s_gsum[gbase + 2], facc0, facc1);
                    }
                    if (p + 1 < 8) {
                        __syncthreads();
                        load_chunk(p + 1);
                        __syncthreads();
                    }
                }
                __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
                gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
                if (r_chunk == 0) {
                    c0_out = facc0;
                    c1_out = facc1;
                } else if (k4 == 0) {
                    const int rslot = kt_loc0 * 16 + r16;
                    sm.sr_f[r_pair_off - 2][rslot] = c0_out;
                    sm.sr_f[r_pair_off - 1][rslot] = c1_out;
                    sm.sr_f[r_pair_off + 0][rslot] = facc0;
                    sm.sr_f[r_pair_off + 1][rslot] = facc1;
                }
            }
            __syncthreads();
            if (tid < 16) {
                const int ep_sub_g = int(pk.sub_g);
                const int ep_ks = int(pk.ks);
                const int ep_u4_rows = pk.u4_rows;
                const int ep_part_stride = pk.part_stride;
                const int ep_rows = int(pk.rows);
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
                const int col = ep_sub_g * 16 + tid;
                const float b_u4 = w_u4_bias[size_t(ep_ks) * size_t(ep_u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < ep_rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(ri) * 4u + size_t(ep_ks)) * size_t(ep_part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[ri];
                    }
                }
            }
#endif
        } else if constexpr (R == 16) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R6 + Wave R9-B (HIP-only): Single-weight-read 16-row GR Down.
            // HIP uses 2-pass 16 KiB LDS + 2-deep weight prefetch + warp __shfl_xor_sync 4-lane reduction
            // (cuts total barriers from 24 -> 5 and drops VGPR from 112/121 -> <=64, 0 spill).
            const int r_half = tid >> 7;        // 0 or 1
            const int kt_loc = (tid >> 6) & 1;  // 0 or 1
            const int r_off = r_half * 8;
            const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + kt_loc) * 256u;
            const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + kt_loc) * 64u;
            const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
            const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
            float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;
            float facc4 = 0.0f, facc5 = 0.0f, facc6 = 0.0f, facc7 = 0.0f;
            uint4 wv = wp[0];
            wp += 512u;
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    const uint32_t* const xp = sm.sx + r_off * 256 + step * 64 + kt_loc * 32 + k4;
                    const bool has_next = (p == 0 || step < 3);
                    uint4 wv_next;
                    if (has_next) {
                        wv_next = wp[0];
                        wp += 512u;
                    }
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = step * 4 + kt_loc * 2;
                        accum_2rows_g64(wv.x, wv.y, xp, 0, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g0], s_gsum[(r_off + 1) * 16 + g0], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g64(wv.x, wv.y, xp, 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g0], s_gsum[(r_off + 3) * 16 + g0], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                        accum_2rows_g64(wv.x, wv.y, xp, 1024, s0, z0,
                                        s_gsum[(r_off + 4) * 16 + g0], s_gsum[(r_off + 5) * 16 + g0], facc4, facc5);
                        gr_asym_pin_f2(facc4, facc5);
                        accum_2rows_g64(wv.x, wv.y, xp, 1536, s0, z0,
                                        s_gsum[(r_off + 6) * 16 + g0], s_gsum[(r_off + 7) * 16 + g0], facc6, facc7);
                        gr_asym_pin_f2(facc6, facc7);
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = g0 + 1;
                        accum_2rows_g64(wv.z, wv.w, xp, 16, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g1], s_gsum[(r_off + 1) * 16 + g1], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g1], s_gsum[(r_off + 3) * 16 + g1], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 1024, s0, z0,
                                        s_gsum[(r_off + 4) * 16 + g1], s_gsum[(r_off + 5) * 16 + g1], facc4, facc5);
                        gr_asym_pin_f2(facc4, facc5);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 1536, s0, z0,
                                        s_gsum[(r_off + 6) * 16 + g1], s_gsum[(r_off + 7) * 16 + g1], facc6, facc7);
                        gr_asym_pin_f2(facc6, facc7);
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = step * 2 + kt_loc;
                        accum_2rows_g128(wv, xp, 0, s0, z0,
                                         s_gsum[(r_off + 0) * 8 + g0], s_gsum[(r_off + 1) * 8 + g0], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g128(wv, xp, 512, s0, z0,
                                         s_gsum[(r_off + 2) * 8 + g0], s_gsum[(r_off + 3) * 8 + g0], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                        accum_2rows_g128(wv, xp, 1024, s0, z0,
                                         s_gsum[(r_off + 4) * 8 + g0], s_gsum[(r_off + 5) * 8 + g0], facc4, facc5);
                        gr_asym_pin_f2(facc4, facc5);
                        accum_2rows_g128(wv, xp, 1536, s0, z0,
                                         s_gsum[(r_off + 6) * 8 + g0], s_gsum[(r_off + 7) * 8 + g0], facc6, facc7);
                        gr_asym_pin_f2(facc6, facc7);
                    }
                    if (has_next) wv = wv_next;
                }
                if (p == 0) {
                    __syncthreads();
                    load_chunk(1);
                    __syncthreads();
                }
            }

            auto reduce4_f = [](float& v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
            };
            reduce4_f(facc0); reduce4_f(facc1);
            reduce4_f(facc2); reduce4_f(facc3);
            reduce4_f(facc4); reduce4_f(facc5);
            reduce4_f(facc6); reduce4_f(facc7);
            __syncthreads(); // WAR barrier: retire sm.sx before writing union-aliased sm.sr_f
            if (k4 == 0) {
                const int rslot = kt_loc * 16 + r16;
                sm.sr_f[r_off + 0][rslot] = facc0;
                sm.sr_f[r_off + 1][rslot] = facc1;
                sm.sr_f[r_off + 2][rslot] = facc2;
                sm.sr_f[r_off + 3][rslot] = facc3;
                sm.sr_f[r_off + 4][rslot] = facc4;
                sm.sr_f[r_off + 5][rslot] = facc5;
                sm.sr_f[r_off + 6][rslot] = facc6;
                sm.sr_f[r_off + 7][rslot] = facc7;
            }
            __syncthreads();
            if (tid < 16) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                const float* const sc_base = hip_sc_base;
#else
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                const int col = int(pk.sub_g) * 16 + tid;
                const float b_u4 = w_u4_bias[size_t(int(pk.ks)) * size_t(pk.u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < 16; ++ri) {
                    if (ri < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(ri) * 4u + size_t(int(pk.ks))) * size_t(pk.part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[ri];
                    }
                }
            }
#endif
        } else {
            // R in {1, 2, 4}: 2-row split + asm scheduling fence cuts live VGPRs to <=48V (4C)
            const int k_sub = tid >> 6;
            const int k_p = k128_seg / kPasses; // 16, 8, 4
            const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
            const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + k_sub) * 64u;
            const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
            const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
            float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;

            // Wave X64 D1-A: disable 2-deep wv_next prefetch for <128, 2> on MUSA to cut 4-8 live VGPRs.
#if defined(__MUSA_BUILD__)
            constexpr bool kMusaDownNoPrefetch2 = (G == 128 && R == 2);
#else
            constexpr bool kMusaDownNoPrefetch2 = false;
#endif
            // Wave X19-E: 2-deep weight prefetch (has_next guard prevents tail over-read).
            uint4 wv = kMusaDownNoPrefetch2 ? make_uint4(0u, 0u, 0u, 0u) : wp[0];
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const bool has_next = (kt + 4 < k_p) || (p + 1 < kPasses);
                    uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kMusaDownNoPrefetch2) {
                        wv = wp[0];
                    } else if (has_next) {
                        wv_next = wp[1024u];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 256u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = kt * 2;
                        accum_2rows_g64(wv.x, wv.y, xp0, 0, s0, z0,
                                        s_gsum[0 * kPassGroups + g0],
                                        (R >= 2) ? s_gsum[1 * kPassGroups + g0] : 0.0f, facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        if constexpr (R == 4) {
                            asm volatile("" ::: "memory");
                            accum_2rows_g64(wv.x, wv.y, xp0, 2 * kStride, s0, z0,
                                            s_gsum[2 * kPassGroups + g0], s_gsum[3 * kPassGroups + g0], facc2, facc3);
                            gr_asym_pin_f2(facc2, facc3);
                        }
                        asm volatile("" ::: "memory");
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = kt * 2 + 1;
                        accum_2rows_g64(wv.z, wv.w, xp0, 16, s0, z0,
                                        s_gsum[0 * kPassGroups + g1],
                                        (R >= 2) ? s_gsum[1 * kPassGroups + g1] : 0.0f, facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        if constexpr (R == 4) {
                            asm volatile("" ::: "memory");
                            accum_2rows_g64(wv.z, wv.w, xp0, 16 + 2 * kStride, s0, z0,
                                            s_gsum[2 * kPassGroups + g1], s_gsum[3 * kPassGroups + g1], facc2, facc3);
                            gr_asym_pin_f2(facc2, facc3);
                        }
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 256u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = kt;
                        accum_2rows_g128(wv, xp0, 0, s0, z0,
                                         s_gsum[0 * kPassGroups + g0],
                                         (R >= 2) ? s_gsum[1 * kPassGroups + g0] : 0.0f, facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        if constexpr (R == 4) {
                            asm volatile("" ::: "memory");
                            accum_2rows_g128(wv, xp0, 2 * kStride, s0, z0,
                                             s_gsum[2 * kPassGroups + g0], s_gsum[3 * kPassGroups + g0], facc2, facc3);
                            gr_asym_pin_f2(facc2, facc3);
                        }
                    }
                    if constexpr (kMusaDownNoPrefetch2) {
                        asm volatile("" ::: "memory");
                        if (has_next) wp += 1024u;
                    } else if (has_next) {
                        wp += 1024u;
                        wv = wv_next;
                    }
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }

            __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
            if constexpr (R == 1) {
                gr_asym_reduce4_f_smem(facc0, sm.sf);
            } else {
                gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
                if constexpr (R >= 4) gr_asym_reduce4_f_pair_smem(facc2, facc3, sm.sf);
            }
            if (k4 == 0) {
                const int rslot = k_sub * 16 + r16;
                sm.sr_f[0][rslot] = facc0;
                if constexpr (R >= 2) sm.sr_f[1][rslot] = facc1;
                if constexpr (R >= 4) {
                    sm.sr_f[2][rslot] = facc2;
                    sm.sr_f[3][rslot] = facc3;
                }
            }
            __syncthreads();
            if (tid < 16) {
                const int col = sub_g * 16 + tid;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                const float* const sc_base = hip_sc_base;
#else
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                const float b_u4 = w_u4_bias[size_t(ks) * size_t(u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < R; ++ri) {
                    if (ri < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]
                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];
                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[ri];
                    }
                }
            }
            if constexpr (R == 2) {
                // rows==2 capped grid (64 CTAs): CTAs sub_g 0..3 also carry the
                // U8 inject tail in the else arm below, in the identical
                // 1-accumulator sequential-row form as Branch B (same SMEM
                // reuse and barrier pattern, same per-row accumulation order).
                // This removes the 68-CTA second wave at n_act=260.
                if (sub_g >= 4 || tail_rows == 0) {
                    // CTAs outside sub_g 0..3 (or no tail rows): the U4
                    // epilogue above is the whole job for this CTA.
                } else {
                    __syncthreads(); // WAR: retire epilogue sm.sr_f reads before sm.sx reuse
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    const uint32_t* const tail_seg_base = hip_seg_base;
                    const float* const tail_sc_base = hip_sc_base;
#else
                    const uint32_t* const tail_seg_base =
                        reinterpret_cast<const uint32_t*>(uintptr_t(pk.seg_base_addr));
                    const float* const tail_sc_base =
                        reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                    const int32_t* const tail_xsum_base =
                        seg_xsum + size_t(pk.ks) * size_t(rows);
                    const int tail_ks = int(pk.ks);
                    const int tail_k64_seg = (n_in >> 6) >> 2; // 32 for n_in=8192
                    const int tail_kt64_beg = tail_ks * tail_k64_seg;
                    const int tail_k_sub16 = tid >> 4;    // 0..15
                    const int tail_tr = (tid >> 2) & 3;   // 0..3
#pragma unroll 1
                    for (int tail_ri = 0; tail_ri < rows; ++tail_ri) {
                        const uint32_t* const tail_xrow =
                            tail_seg_base + size_t(tail_ri) * 512u;
                        sm.sx[tid] = tail_xrow[tid];
                        sm.sx[256 + tid] = tail_xrow[256 + tid];
                        __syncthreads();
                        uint32_t tail_acc = 0u;
                        if (tail_tr < tail_rows) {
#pragma unroll 1
                            for (int kt = tail_k_sub16; kt < tail_k64_seg; kt += 16) {
                                const uint4 wv = w_tail[(size_t(tail_kt64_beg + kt) * size_t(tail_rows)
                                                         + size_t(tail_tr)) * 4u + size_t(k4)];
                                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                                gr_asym_dp_u8_u4(wv, xp0, tail_acc);
                            }
                        }
                        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
                        gr_asym_reduce4_u_smem(tail_acc, sm.su);
                        if (k4 == 0) sm.sr_tail[tail_tr * 16 + tail_k_sub16] = tail_acc;
                        __syncthreads();
                        if (tid < tail_rows) {
                            uint32_t udot = 0u;
#pragma unroll 1
                            for (int s = 0; s < 16; ++s) {
                                udot += sm.sr_tail[tid * 16 + s];
                            }
                            const uint32_t t_sum =
                                w_tail_bias[size_t(tail_ks) * size_t(tail_rows) + size_t(tid)];
                            const int32_t sdot = int32_t(udot - (t_sum << 7)
                                                         - (uint32_t(tail_xsum_base[tail_ri]) << 7));
                            partials[(size_t(tail_ri) * 4u + size_t(tail_ks))
                                         * size_t(part_stride) + size_t(u4_rows + tid)] =
                                float(sdot) * (w_tail_scales[tid] * tail_sc_base[tail_ri]);
                        }
                        __syncthreads();
                    }
                }
            }
        }
    } else {
        // ---- CTA-uniform Branch B: Ultra-lean 1-accumulator sequential-row U8 Inject Tail (0-shfl, 4 CTAs only) ----
        // Keeping only 1 accumulator + #pragma unroll 1 16-term SMEM reduce prevents inflating Branch A VGPRs!
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const uint32_t* const seg_base = hip_seg_base;
        const float* const sc_base = hip_sc_base;
        const struct {
            int32_t u4_rows, part_stride;
            uint32_t ks;
        } pkb{u4_rows, part_stride, uint32_t(ks)};
#else
        const volatile auto& pkb = s_park;
        const uint32_t* const seg_base = reinterpret_cast<const uint32_t*>(uintptr_t(pkb.seg_base_addr));
        const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pkb.sc_base_addr));
#endif
        const int32_t* const xsum_base = seg_xsum + size_t(pkb.ks) * size_t(rows);
        const int ks_b = int(pkb.ks);
        const int u4_rows_b = pkb.u4_rows;
        const int part_stride_b = pkb.part_stride;
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2; // 32 for n_in=8192
        const int kt64_beg = ks_b * k64_seg;
        const int k_sub16 = tid >> 4; // 0..15
        const int tr = (tid >> 2) & 3;
        const int k4 = tid & 3;

#pragma unroll 1
        for (int ri = 0; ri < rows; ++ri) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if constexpr (R == 8) {
                if (ri < row_base || ri >= row_base + 8) continue;
            }
#endif
            const uint32_t* xrow = seg_base + size_t(ri) * 512u;
            sm.sx[tid] = xrow[tid];
            sm.sx[256 + tid] = xrow[256 + tid];
            __syncthreads();

            uint32_t acc = 0u;
            if (tr < tail_rows) {
#pragma unroll 1
                for (int kt = k_sub16; kt < k64_seg; kt += 16) {
                    const uint4 wv = w_tail[(size_t(kt64_beg + kt) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    gr_asym_dp_u8_u4(wv, xp0, acc);
                }
            }
            __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
            gr_asym_reduce4_u_smem(acc, sm.su);
            if (k4 == 0) sm.sr_tail[tr * 16 + k_sub16] = acc;
            __syncthreads();
            if (tid < tail_rows) {
                uint32_t udot = 0u;
#pragma unroll 1
                for (int s = 0; s < 16; ++s) {
                    udot += sm.sr_tail[tid * 16 + s];
                }
                const uint32_t t_sum = w_tail_bias[size_t(ks_b) * size_t(tail_rows) + size_t(tid)];
                const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_base[ri]) << 7));
                partials[(size_t(ri) * 4u + size_t(ks_b)) * size_t(part_stride_b) + size_t(u4_rows_b + tid)] =
                    float(sdot) * (w_tail_scales[tid] * sc_base[ri]);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 3: GR 4-Stream Partial Reduction + Inject Out + SiLU + Unsigned-Offset Lo-Quant
// Grid: (rows), Block: 256, __launch_bounds__(256, 4), raw SMEM = 64 B.
// Outputs lo_u32 (unsigned offset q+128 in [1, 255]), lo_sc (pre-multiplied by up_out_scale),
// and 0.25f pre-scaled lo_gsum[rows * (256 / G)].
// ============================================================================
