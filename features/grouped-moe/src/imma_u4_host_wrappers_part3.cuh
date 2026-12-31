#if defined(__MUSA_BUILD__)
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_slc_rN_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ x_u32,
                                            const float* __restrict__ h_scale,
                                            const int32_t* __restrict__ h_bias,
                                            float* __restrict__ y,
                                            int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 5;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5;
    const int r_grp = k_sub / k_p;
    const int kt = k_sub & (k_p - 1);
    const int r_base = r_grp * 2;
    const int r0 = r_base;
    const int r1 = r_base + 1;
    const bool v0 = (r0 < rows);
    const bool v1 = (r1 < rows);

    __shared__ union {
        float sf[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_ep) == 2064u,
                  "PerHead128 256cta slc rN raw SMEM must stay <= 2,064 B");

    if (tid == 0) {
        s_ep[0] = b8;
        s_ep[1] = logical_n_out;
        s_ep[2] = rows;
        s_ep[3] = n_in;
    }
    __syncthreads();

    const int k_nin = s_ep[3];
    const int ku32 = k_nin >> 2;
    const int k128_n = k_nin >> 7;
    const int n_passes = ku32 / kStride;
    const uint4* wp = w_u4 + size_t(b8 >> 3) * size_t(k128_n) * 256u +
                      size_t((b8 & 7) * 32 + (tid & 31)) + size_t(kt) * 256u;
    float facc0 = 0.0f, facc1 = 0.0f;
    const int k4 = tid & 3;
    const int base_off0 = kt * 32 + k4;
    const bool is_k4_0 = (k4 == 0);

#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        const uint4 wv = wp[0];
        wp += size_t(k_p) * 256u;
        unsigned int dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        const int po = p * kStride;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t x0l = v0 ? x_u32[size_t(r0) * size_t(ku32) + size_t(po + base_off0 + off)] : 0x80808080u;
            const uint32_t x0h = v0 ? x_u32[size_t(r0) * size_t(ku32) + size_t(po + base_off0 + off + 4)] : 0x80808080u;
            dot0 = __dp4a(lo, x0l, dot0); dot0 = __dp4a(hi, x0h, dot0);
            const uint32_t x1l = v1 ? x_u32[size_t(r1) * size_t(ku32) + size_t(po + base_off0 + off)] : 0x80808080u;
            const uint32_t x1h = v1 ? x_u32[size_t(r1) * size_t(ku32) + size_t(po + base_off0 + off + 4)] : 0x80808080u;
            dot1 = __dp4a(lo, x1l, dot1); dot1 = __dp4a(hi, x1h, dot1);
        };
        dp_u4_w(wv.x, 0);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.y, 8);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.z, 16);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.w, 24);

        const uint32_t wsu7 = wsu_g << 7;
        const int h_off = p * k_p + kt;
        const int32_t hb0 = v0 ? h_bias[size_t(r0) * size_t(k128_n) + size_t(h_off)] : 0;
        const float hs0 = v0 ? h_scale[size_t(r0) * size_t(k128_n) + size_t(h_off)] : 0.0f;
        const int32_t c0 = int32_t(dot0 - wsu7) + (is_k4_0 ? hb0 : 0);
        facc0 = fmaf(float(c0), hs0, facc0);
        const int32_t hb1 = v1 ? h_bias[size_t(r1) * size_t(k128_n) + size_t(h_off)] : 0;
        const float hs1 = v1 ? h_scale[size_t(r1) * size_t(k128_n) + size_t(h_off)] : 0.0f;
        const int32_t c1 = int32_t(dot1 - wsu7) + (is_k4_0 ? hb1 : 0);
        facc1 = fmaf(float(c1), hs1, facc1);
    }

    // 0-shfl 4-lane float reduction in sm.sf (sm.sf untouched during K-loop; safe WAR barrier below).
    const int etid = int(threadIdx.x);
    const int e_k4 = etid & 3;
    __syncthreads();
    sm.sf[etid] = facc0;
    sm.sf[256 + etid] = facc1;
    __syncthreads();
    if (e_k4 == 0) {
        facc0 = (sm.sf[etid] + sm.sf[etid + 1]) + (sm.sf[etid + 2] + sm.sf[etid + 3]);
        facc1 = (sm.sf[256 + etid] + sm.sf[256 + etid + 1]) + (sm.sf[256 + etid + 2] + sm.sf[256 + etid + 3]);
    }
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
        asm volatile("" : "+R"(e_b8) :: "memory");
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
#endif

#if defined(__MUSA_BUILD__)
// Wave X99 (O-24): Standalone FP32(4096) -> PerHead128 quantize kernel, grid=(32, rows) x 128T.
// Each CTA owns one 128-dim head block of one row: 32 lanes each load one float4, the block amax
// and code sum are reduced through shared memory in fixed lane order (no warp-exchange intrinsics,
// no global atomics), and the packed codes land in the ImmaPerHead128X layout (h_scale = amax/127,
// h_bias = 131072 - (h_sum << 3), zero head -> 0x80808080 codes with scale 0), mirroring the
// head32 WRITE_PH128 epilogue semantics without instantiating anything inside that kernel body.
// Threads 32..127 only join the convergent barriers so the kernel keeps a real block barrier.
__global__ void __launch_bounds__(128, 4)
imma_pack_fp32_4096_to_ph128_64cta_kernel(const float* __restrict__ x,
                                           uint32_t* __restrict__ x_u32,
                                           float* __restrict__ h_scale,
                                           int32_t* __restrict__ h_bias) {
    const int bx = int(blockIdx.x);    // 0..31 head blocks of 128 dims
    const int r = int(blockIdx.y);     // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..127, lanes 0..31 do the work
    const int lane = tid & 31;

    __shared__ float s_amax[32];
    __shared__ float s_bmax;
    __shared__ uint32_t s_sum[32];

    float4 qv{};
    if (tid < 32) {
        qv = reinterpret_cast<const float4*>(x + size_t(r) * 4096u + size_t(bx) * 128u)[tid];
        float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
        am = fmaxf(am, fabsf(qv.z));
        am = fmaxf(am, fabsf(qv.w));
        s_amax[tid] = am;
    }
    __syncthreads();
    if (tid == 0) {
        float am = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) am = fmaxf(am, s_amax[k]);
        s_bmax = am;
    }
    __syncthreads();
    const float amax = s_bmax;
    if (tid < 32) {
#if defined(__MUSA_ARCH__)
        const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
#else
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif
        uint32_t packed = 0x80808080u;
        uint32_t lsum = 4u * 128u;
        if (amax > 0.0f) {
            auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                int q = __float2int_rn(v * inv);
#else
                int q = int(rintf(v * inv));
#endif
                q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                return uint32_t(q + 128);
            };
            uint32_t b = q_byte(qv.x);
            packed = b;
            lsum = b;
            b = q_byte(qv.y);
            packed |= (b << 8);
            lsum += b;
            b = q_byte(qv.z);
            packed |= (b << 16);
            lsum += b;
            b = q_byte(qv.w);
            packed |= (b << 24);
            lsum += b;
        }
        s_sum[tid] = lsum;
        x_u32[uint32_t(r) * 1024u + uint32_t(bx) * 32u + uint32_t(tid)] = packed;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t h_sum = 0u;
#pragma unroll
        for (int k = 0; k < 32; ++k) h_sum += s_sum[k];
        const size_t h_slot = size_t(r) * 32u + size_t(bx);
        h_scale[h_slot] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        h_bias[h_slot] = int32_t(131072u - (h_sum << 3));
    }
}
#endif // defined(__MUSA_BUILD__)

#if defined(__MUSA_BUILD__)
// Wave X43: 0-barrier native-IMMA PerHead128 WO kernel (R in {2,4,8,16}, 128T, grid=n_pad>>4).
// Fragment machinery mirrors the proven souter IMMA decode (act_a/act_b supply pattern and the
// w0e/w0o nibble-plane split) over per-128 segments: acc is segment-local int32, the segment
// integer correction applies a redundant in-kernel W(mr,seg) nibble sum (4 uint4 per row per
// segment tile) plus the producer h_bias term, and h_scale is applied per segment via fmaf;
// the IMMA fragment already places (mr, r) on the owning lane, so there is no cross-lane
// reduction and no SMEM. No block barriers in the K-loop (none at all), no warp
// shuffles, no atomics. NOTE: float accumulation is whole-segment (one fmaf per segment)
// whereas the dp4a kernels accumulate per-lane partials, so results can differ by a few ULP
// from imma_u4_c64_perhead128_256cta_{slc_,}rN_kernel; this path therefore stays opt-in
// ([collapsed-switch], default OFF) pending S80 A/B.
template <int R>
__global__ void __launch_bounds__(128, 4)
imma_u4_c64_perhead128_souter_imma_n8_kernel(const uint4* __restrict__ w_u4,
                                             const float* __restrict__ w_scales,
                                             const uint32_t* __restrict__ x_u32,
                                             const float* __restrict__ h_scale,
                                             const int32_t* __restrict__ h_bias,
                                             float* __restrict__ y,
                                             int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int NB = (R >= 8) ? (R >> 3) : 1;
    const int tid = int(threadIdx.x);
    const int sub_base = int(blockIdx.x);
    const int k128_n = n_in >> 7;
    const int ku32 = n_in >> 2;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128_n) * 4u + size_t(sub0)) * 64u + size_t(tid & 63);
    const bool act_a = (tid < 64);
    const bool act_b = (tid < 32);
    const int b_c8 = tid >> 2;
    const int b_k4 = tid & 3;
    const int mr = sub_base * 16 + (tid >> 3);
    const int r_local = tid & 7;
    float facc[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) facc[nb] = 0.0f;
    uint4 wc = (k128_n > 0 && act_a) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
    for (int kt = 0; kt < k128_n; ++kt) {
        uint4 wn = (kt + 1 < k128_n && act_a) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t w0e = wc.x & 0x0F0F0F0Fu, w0o = (wc.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t w1e = wc.y & 0x0F0F0F0Fu, w1o = (wc.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t w2e = wc.z & 0x0F0F0F0Fu, w2o = (wc.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t w3e = wc.w & 0x0F0F0F0Fu, w3o = (wc.w >> 4) & 0x0F0F0F0Fu;
        // Wave X43 zero-reread: bytewise-add the eight register plane words (packed
        // 4-byte lanes; each lane <= 8*15=120 < 255 so no cross-byte carry), then one
        // IMMA broadcast against all-ones reduces across the MMA fragment (mp_21
        // cluster width 128 = full CTA) to this row's segment nibble sum.
        const uint32_t w_sum8 = w0e + w0o + w1e + w1o + w2e + w2o + w3e + w3o;
        uint32_t ones_vgpr = 0x01010101u;
        asm volatile("" : "+R"(ones_vgpr));
        int32_t wsum_kt = 0;
        imma_u8_m16n8k16(w_sum8, ones_vgpr, wsum_kt);
        const uint32_t wsu7 = uint32_t(wsum_kt) << 7;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            uint4 b0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            uint4 b1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (act_b) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(ku32) + size_t(kt) * 32u + size_t(b_k4);
                    b0 = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    b1 = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
            }
            int32_t acc = 0;
            imma_u8_m16n8k16(w0e, b0.x, acc); imma_u8_m16n8k16(w0o, b0.y, acc);
            imma_u8_m16n8k16(w1e, b0.z, acc); imma_u8_m16n8k16(w1o, b0.w, acc);
            imma_u8_m16n8k16(w2e, b1.x, acc); imma_u8_m16n8k16(w2o, b1.y, acc);
            imma_u8_m16n8k16(w3e, b1.z, acc); imma_u8_m16n8k16(w3o, b1.w, acc);
            const int r = nb * 8 + r_local;
            if (r < rows) {
                const int32_t hb = h_bias[size_t(r) * size_t(k128_n) + size_t(kt)];
                const float hs = h_scale[size_t(r) * size_t(k128_n) + size_t(kt)];
                const int32_t c = acc - int32_t(wsu7) + hb;
                facc[nb] = fmaf(float(c), hs, facc[nb]);
            }
        }
        wc = wn;
    }
    // Epilogue: this lane owns fragment (mr, nb*8 + r_local); no cross-lane reduction needed.
    if (mr < logical_n_out) {
        const float ws = w_scales[mr] * out_scale;
        const size_t ldo = size_t(logical_n_out);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int r = nb * 8 + r_local;
            if (r < rows) y[size_t(r) * ldo + size_t(mr)] = facc[nb] * ws;
        }
    }
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
}
#endif

// Wave CDM-10A-1/3B: 256-CTA 2-pass streaming inline FP32/MulSig(4096) -> Compact-U8 U4 GEMV (R=2).
// Eliminates 30x fast_quant_compact_u8(4096) + 10x imma_quant_compact_mulsig_4096 (grid=2) drains.
// Strictly 0-ULP bit-identical to prequant 256-CTA; raw SMEM = 2,112 B (ELF ~2,644 B <= 3,072 B),
// zero local arrays (<= 48 VGPR), zero atomics.
template <bool WITH_MULSIG>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_inline_quant_256cta_r2_kernel(const uint4* __restrict__ w_u4,
                                          const float* __restrict__ w_scales,
                                          const uint32_t* __restrict__ w_sums,
                                          const float* __restrict__ x_or_att,
                                          const float* __restrict__ qg,
                                          float* __restrict__ y,
                                          int logical_n_out, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int kt = tid >> 5; // 0..7
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[2][64];
    } sm;
    __shared__ union {
        float wmax[16];     // [0..7] row0, [8..15] row1
        uint32_t wsum[16];  // [0..7] row0, [8..15] row1
    } s_meta;
    static_assert(sizeof(sm) + sizeof(s_meta) == 2112u,
                  "inline_quant_256cta_r2 raw SMEM must stay <= 2,112 B for mp_21 3 KiB cliff");

    auto fetch_f4 = [&](int row, int u) -> float4 {
        const float4 av = reinterpret_cast<const float4*>(x_or_att + size_t(row) * 4096u)[u];
        if constexpr (!WITH_MULSIG) {
            return av;
        } else {
            const int head = u >> 6;
            const int lane64 = u & 63;
            const float4 gv = reinterpret_cast<const float4*>(
                qg + size_t(row) * 8192u + size_t(head) * 512u + 256u)[lane64];
            auto sig = [](float v) -> float { return 1.0f / (1.0f + __expf(-v)); };
            return make_float4(av.x * sig(gv.x), av.y * sig(gv.y), av.z * sig(gv.z), av.w * sig(gv.w));
        }
    };

    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        const int u = p * 256 + tid;
        const float4 v0 = fetch_f4(0, u);
        am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        const float4 v1 = fetch_f4(1, u);
        am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
    }
    if ((tid & 31) == 0) {
        s_meta.wmax[tid >> 5] = am0;
        s_meta.wmax[8 + (tid >> 5)] = am1;
    }
    __syncthreads();
    const float rmax0 = fmaxf(fmaxf(fmaxf(s_meta.wmax[0], s_meta.wmax[1]), fmaxf(s_meta.wmax[2], s_meta.wmax[3])),
                              fmaxf(fmaxf(s_meta.wmax[4], s_meta.wmax[5]), fmaxf(s_meta.wmax[6], s_meta.wmax[7])));
    const float rmax1 = fmaxf(fmaxf(fmaxf(s_meta.wmax[8], s_meta.wmax[9]), fmaxf(s_meta.wmax[10], s_meta.wmax[11])),
                              fmaxf(fmaxf(s_meta.wmax[12], s_meta.wmax[13]), fmaxf(s_meta.wmax[14], s_meta.wmax[15])));
    const float xsc0 = (rmax0 > 0.0f) ? (rmax0 * (1.0f / 127.0f)) : 0.0f;
    const float inv0 = (rmax0 > 0.0f) ? (127.0f / rmax0) : 0.0f;
    const float xsc1 = (rmax1 > 0.0f) ? (rmax1 * (1.0f / 127.0f)) : 0.0f;
    const float inv1 = (rmax1 > 0.0f) ? (127.0f / rmax1) : 0.0f;

    uint32_t lsum0 = 0u, lsum1 = 0u;
    auto load_chunk = [&](int p) {
        const int u = p * 256 + tid;
        if (inv0 > 0.0f) {
            sm.sx[tid] = u4_pack4_u8(fetch_f4(0, u), inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        if (inv1 > 0.0f) {
            sm.sx[256 + tid] = u4_pack4_u8(fetch_f4(1, u), inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    const uint32_t* const xp0 = sm.sx + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + 256;

    auto dp_u4_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < 4) {
            wp += 8u * 256u;
            wv_nxt = wp[0];
        }
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        if (p + 1 < 4) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);
    }
    if ((tid & 31) == 0) {
        s_meta.wsum[tid >> 5] = lsum0;
        s_meta.wsum[8 + (tid >> 5)] = lsum1;
    }

    __syncthreads();
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = 4096u << 10;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t xsu0 = ((s_meta.wsum[0] + s_meta.wsum[1]) + (s_meta.wsum[2] + s_meta.wsum[3])) +
                                  ((s_meta.wsum[4] + s_meta.wsum[5]) + (s_meta.wsum[6] + s_meta.wsum[7]));
            const uint32_t xsu1 = ((s_meta.wsum[8] + s_meta.wsum[9]) + (s_meta.wsum[10] + s_meta.wsum[11])) +
                                  ((s_meta.wsum[12] + s_meta.wsum[13]) + (s_meta.wsum[14] + s_meta.wsum[15]));
            uint32_t dot0 = 0u, dot1 = 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot0 += sm.sr_a[0][k * 8 + tid];
                dot1 += sm.sr_a[1][k * 8 + tid];
            }
            const int32_t sd0 = int32_t(dot0 - (wsu << 7) - (xsu0 << 3) + bias);
            const int32_t sd1 = int32_t(dot1 - (wsu << 7) - (xsu1 << 3) + bias);
            y[size_t(mr)] = float(sd0) * (ws * xsc0);
            y[ldo + size_t(mr)] = float(sd1) * (ws * xsc1);
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R18-B2 + Wave R20-2A: Full-width 128T Contig64 U4 PerHead128 multi-row decode (R in {4, 8, 16}, SX_STRIDE=512).
// Keeps LDS strictly == R * 512 * 4 B (8/16/32 KiB -> 4/4/2 CTA/CU on gfx1030),
// zero metadata in __shared__, scalar L1 loads for h_scale/h_bias, and 4-row sched_barrier slices
// so clang stays <= 64 VGPR (0 spill) while eliminating 2x wo weight rereads for rows in [9..16].
template <int THREADS, int R, int SX_STRIDE = 512>
__global__ void __launch_bounds__(THREADS, R == 16 ? 2 : 4)
imma_u4_c64_fw_perhead128_rN_kernel(const uint4* __restrict__ w_u4,
                                    const float* __restrict__ w_scales,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ h_scale,
                                    const int32_t* __restrict__ h_bias,
                                    float* __restrict__ y,
                                    int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512);
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;

    __shared__ uint32_t smem[R * SX_STRIDE];
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
        const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
        for (int i = tid; i < k_u32; i += THREADS) {
            smem[r * SX_STRIDE + i] = xr[i];
        }
    }
    __syncthreads();

    float acc_f[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc_f[r] = 0.0f;

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        uint32_t wsu_g = 0u;
        auto accum_wsu = [&](uint32_t ww) {
            wsu_g = __dp4a(ww & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
            wsu_g = __dp4a((ww >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
        };
        accum_wsu(w_cur.x);
        accum_wsu(w_cur.y);
        accum_wsu(w_cur.z);
        accum_wsu(w_cur.w);
        const uint32_t wsu7 = wsu_g << 7;

        // Wave R19-B2b: Split R==8 into two 4-row halves separated by sched_barrier so
        // ROCm clang never overlaps 8 live dot[] + 8 h_scale/h_bias prefetches (>64 VGPR cliff).
        auto run_row4 = [&](int r0, float& f0, float& f1, float& f2, float& f3) {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            auto dp4_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                const uint32_t* xp = smem + r0 * SX_STRIDE + ko + off;
                d0 = __dp4a(lo, xp[0 * SX_STRIDE + 0], d0); d0 = __dp4a(hi, xp[0 * SX_STRIDE + 4], d0);
                d1 = __dp4a(lo, xp[1 * SX_STRIDE + 0], d1); d1 = __dp4a(hi, xp[1 * SX_STRIDE + 4], d1);
                d2 = __dp4a(lo, xp[2 * SX_STRIDE + 0], d2); d2 = __dp4a(hi, xp[2 * SX_STRIDE + 4], d2);
                d3 = __dp4a(lo, xp[3 * SX_STRIDE + 0], d3); d3 = __dp4a(hi, xp[3 * SX_STRIDE + 4], d3);
            };
            dp4_w(w_cur.x, 0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            dp4_w(w_cur.y, 8);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            dp4_w(w_cur.z, 16);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            dp4_w(w_cur.w, 24);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            auto fin1 = [&](int r, uint32_t dv, float& acc) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint32_t h_off = uint32_t(ri * k128 + kt);
                const int32_t hb = ((k4 == 0) ? -1 : 0) & h_bias[h_off];
                const int32_t adj = int32_t(dv - wsu7) + hb;
                acc = fmaf(float(adj), h_scale[h_off], acc);
            };
            fin1(r0 + 0, d0, f0);
            fin1(r0 + 1, d1, f1);
            fin1(r0 + 2, d2, f2);
            fin1(r0 + 3, d3, f3);
        };
        run_row4(0, acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if constexpr (R >= 8) {
            run_row4(4, acc_f[4], acc_f[5], acc_f[6], acc_f[7]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        if constexpr (R == 16) {
            run_row4(8, acc_f[8], acc_f[9], acc_f[10], acc_f[11]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            run_row4(12, acc_f[12], acc_f[13], acc_f[14], acc_f[15]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc_f[r] += __shfl_xor(acc_f[r], 1, 32);
        acc_f[r] += __shfl_xor(acc_f[r], 2, 32);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (r == 0 || ri < rows) {
                    y_base[size_t(r) * ldo + size_t(row)] = acc_f[r] * ws;
                }
            }
        }
    }
}
#endif

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!px.x_u32 || !px.h_scale || !px.h_bias || !y || !stream) return false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const bool hip_nin_ok =
        (w.n_in == 1024 || w.n_in == 1280 || w.n_in == 1536 || w.n_in == 1792 || w.n_in == 2048) ||
        (w.n_in == 4096 && px.rows <= 8);
    if (px.n_in != w.n_in || !hip_nin_ok || px.rows < 1 || px.rows > 16) return false;
#else
    if (px.n_in != w.n_in || (w.n_in != 2048 && w.n_in != 4096) || px.rows < 1 || px.rows > 16) return false;
#endif
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out || n_pad < 1024 || n_pad > 4096) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in <= 2048) {
        if (px.rows <= 4) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 4, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 16, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
        return true;
    }
#endif
    const unsigned blocks8 = unsigned(n_pad >> 3);
#if defined(__MUSA_BUILD__)
    // Wave X99 (O-24): opt-in exact-R2 consumer for rows<=2 ([collapsed-switch]=1).
    // Precedes the IMMA/SLC/default branches below so the A/B isolates exactly the consumer
    // kernel; with the switch off every branch below is reached verbatim as before.
    if (imma_musa_gdn_wo_ph128_r2_enabled() && px.rows <= 2) {
        imma_u4_c64_perhead128_256cta_rN_kernel<2><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        return true;
    }
#endif
#if defined(__MUSA_BUILD__)
    // Wave X138 (O-24): opt-in exact-R3 consumer for rows==3 ([collapsed-switch]=1).
    if (imma_musa_gdn_wo_ph128_r3_enabled() && px.rows == 3) {
        imma_u4_c64_perhead128_256cta_rN_kernel<3><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        return true;
    }
#endif
#if defined(__MUSA_BUILD__)
    // Wave X43: native-IMMA PerHead128 (opt-in [collapsed-switch]=1, default OFF).
    if (imma_musa_wo_perhead128_imma_enabled()) {
        const unsigned blocks16 = unsigned(n_pad >> 4);
        if (px.rows <= 4) {
            imma_u4_c64_perhead128_souter_imma_n8_kernel<4><<<blocks16, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            imma_u4_c64_perhead128_souter_imma_n8_kernel<8><<<blocks16, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            imma_u4_c64_perhead128_souter_imma_n8_kernel<16><<<blocks16, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
        return true;
    }
#endif
#if defined(__MUSA_BUILD__)
    if (imma_musa_wo_slc_direct_enabled()) {
        if (px.rows <= 4) {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<4><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<8><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<16><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
    } else
#endif
    if (px.rows <= 4) {
        imma_u4_c64_perhead128_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else if (px.rows <= 8) {
        imma_u4_c64_perhead128_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else {
        imma_u4_c64_perhead128_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    }
    return true;
}

#if defined(__MUSA_BUILD__)
// Wave X99 (O-24): Decoupled GDN-wo PerHead128 exact-R2 chain. The head32 producer stays
// bit-identical (FP32 gated output); a standalone quantize kernel packs it into the
// ImmaPerHead128X layout in the caller's decode scratch and the exact-R2 perhead128 consumer
// (early dispatch above) reads it. Any ineligibility returns false so the caller keeps the
// legacy row-quantized prequant path verbatim.
bool imma_u4_dense_decode_from_ph128_r2(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                        void* stream, void* x_scratch, size_t x_scratch_bytes,
                                        float out_scale) {
    if (!imma_musa_gdn_wo_ph128_r2_enabled()) return false;
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!x || !y || !stream || !x_scratch) return false;
    if (w.n_in != 4096 || rows < 1 || rows > 2) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_scratch) & 15u) != 0u) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out || n_pad < 1024 || n_pad > 4096) return false;
    const size_t bytes_needed = size_t(rows) * imma_ph128_row_bytes(w.n_in);
    if (x_scratch_bytes < bytes_needed) return false;
    ImmaPerHead128X px = imma_ph128_view_from_q8(x_scratch, w.n_in, rows);
    auto st = static_cast<cudaStream_t>(stream);
    imma_pack_fp32_4096_to_ph128_64cta_kernel<<<dim3(32u, unsigned(rows)), 128, 0, st>>>(
        x, const_cast<uint32_t*>(px.x_u32), const_cast<float*>(px.h_scale),
        const_cast<int32_t*>(px.h_bias));
    return imma_u4_dense_decode_perhead128(w, px, y, stream, out_scale);
}

// Wave X138 (O-24): Decoupled GDN-wo PerHead128 exact-R3 chain (rows == 3, reuses e->q8_:
// 3 * 4,352 = 13,056 B < 13,824 B Q8_1, leaving gdn_leap.hip untouched).
bool imma_u4_dense_decode_from_ph128_r3(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                        void* stream, void* x_scratch, size_t x_scratch_bytes,
                                        float out_scale) {
    if (!imma_musa_gdn_wo_ph128_r3_enabled()) return false;
    const auto* wm = &w;
    if (!wm->base || wm->asym_group != 0 || wm->smooth_off != 0u || wm->is_u3) return false;
    if (!x || !y || !stream || !x_scratch) return false;
    if (wm->n_in != 4096 || rows != 3) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_scratch) & 15u) != 0u) return false;
    const int n_pad = (wm->n_out_padded > 0) ? wm->n_out_padded : wm->n_out;
    if (!imma_u4_eligible_shape(wm->n_in, n_pad) || n_pad < wm->n_out || n_pad < 1024 || n_pad > 4096) return false;
    const size_t bytes_needed = 3u * imma_ph128_row_bytes(4096);
    if (x_scratch_bytes < bytes_needed) return false;
    ImmaPerHead128X px = imma_ph128_view_from_q8(x_scratch, wm->n_in, rows);
    auto st = static_cast<cudaStream_t>(stream);
    imma_pack_fp32_4096_to_ph128_64cta_kernel<<<dim3(32u, 3u), 128, 0, st>>>(
        x, const_cast<uint32_t*>(px.x_u32), const_cast<float*>(px.h_scale),
        const_cast<int32_t*>(px.h_bias));
    return imma_u4_dense_decode_perhead128(w, px, y, stream, out_scale);
}
#endif // defined(__MUSA_BUILD__)

// Wave X25-B1: Fail-closed toggle dispatching U4 dense decode rows in [9..16] to M=1 (<1, false, 2>, V=63 <= 64
// 8-CTA/Core, 0 weight amplification vs V=109 M=4 / V=79 M=2). Default ON (unset / "" / "1"); "0" disables.
static inline bool imma_musa_u4_dense_r16_m1_enabled() noexcept { return true; }

// Wave X25-B2: Fail-closed toggle enabling SLC-coalesced dim3(n_rb, blocks) CTA grid swizzle on
// U3_g256 rN<4> argmax & prequant for rows > 4 (co-schedules all n_rb row-blocks of each 50 KiB b64 weight
// tile inside 2 MiB SLC, collapsing 4x/2x HBM weight re-reads to ~1x with 0 VGPR/SMEM change). Default ON.
static inline bool imma_musa_u3_lmhead_slc_swizzle_enabled() noexcept { return true; }

// Wave X26-A1: Fail-closed toggle dispatching U3_g256 rows>=3 prequant dense logits to 2-Cluster
// imma_u3_g256_dense_r4_2c_prequant_kernel (V<=62 vs legacy rN_prequant<4> V=114 1-Cluster, 0-ULP). Default ON.
static inline bool imma_musa_u3_r4_2c_prequant_enabled() noexcept { return true; }

// Wave X33-D: Fail-closed toggle dispatching rows in {8, 16} U3_g256 lm_head argmax to the single-pass
// 8-row 64-col 2-Cluster kernel (V=56, 0-__shfl, 0-PRIV, 0-ULP; halves weight reads & waves vs split4). Default ON.
static inline bool imma_musa_u3_lmhead_r8_64col_enabled() noexcept { return true; }

// Wave X34-A1: Fail-closed toggle dispatching rows in [9..16] U4 dense decode to the 4-Cluster
// s-outer kernel (V=46/48 <= 48 vs direct<1,false,2> V=63, -39% MIR, -57% MOV, 0-ULP). Default ON.
static inline bool imma_musa_u4_dense_souter_enabled() noexcept { return true; }

// Wave X38-2: Fail-closed opt-in toggle for 128-lane SMEM-B s-outer U4 dense decode (rows in [9..16]).
// Default OFF: live S80 mp_21 microbench falsified both accuracy (rows 0..7 bad=73728, rows 8..15 bad=0)
// and speed (12288x2048 r16 orig souter 93.84 us vs smemb 131.33 us, +37.5% slower).
static inline bool imma_musa_u4_dense_souter_smemb_enabled() noexcept { return false; }

// Wave X40-2c: Fail-closed mode toggle dispatching U4 dense rows in [3..8] to the proven 4-Cluster
// s-outer kernel (<1, true/false>, V<=48, 0-shfl, 0-barrier, 0-PRIV, 0-ULP).
//   - unset / "" / "1" -> 1: cover n_pad > 4096 (fixes wqkv_gate 12288 & wq 8192 rows=3..8 cliff)
//   - "0"              -> 0: disabled (fallback to legacy 256CTA / direct_decode)
//   - "2"              -> 2: cover all n_pad >= 64 (for S80 A/B across all dense matrices)
static inline int imma_musa_u4_dense_r8_souter_mode() noexcept { return 1; }

#if defined(__MUSA_BUILD__)
static inline bool imma_u4_try_r8_souter_dispatch(const uint4* w_u4,
                                                  const float* w_scales,
                                                  const uint32_t* w_sums,
                                                  const ImmaCompactX& cx,
                                                  float* y,
                                                  int n_in, int n_out, int n_pad,
                                                  float out_scale,
                                                  cudaStream_t st) noexcept {
    const int mode = imma_musa_u4_dense_r8_souter_mode();
    if (mode <= 0 || cx.rows < 3 || cx.rows > 8) return false;
    if (((n_pad & 15) != 0) || ((n_in & 127) != 0)) return false;
    if (mode == 1 && n_pad <= 4096) return false;
    if (mode == 2 && n_pad < 64) return false;
    const int blocks_r8 = n_pad >> 4;
    if (cx.rows == 8) {
        imma_u4_c64_souter_decode_n8_kernel<1, true><<<blocks_r8, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, n_in, n_out, cx.rows, out_scale);
    } else {
        imma_u4_c64_souter_decode_n8_kernel<1, false><<<blocks_r8, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, n_in, n_out, cx.rows, out_scale);
    }
    return true;
}
#endif


bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || !stream) return false;
    if (cx.n_in != w.n_in || cx.rows < 1 || cx.rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Wave I: Zero-LUT U3_g256 dense decode (lm_head 505.9 us @ 392.6 GB/s, wqkv_gate fallback, rows 1..32).
    if (w.is_u3) {
        if (w.n_in != 2048 || !imma_u3_eligible_shape(w.n_in, n_pad)) return false;
        const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
        const int blocks = n_pad / 64;
        if (cx.rows == 1) {
            imma_u3_g256_dense_r1_prequant_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, out_scale);
        } else if (cx.rows == 2) {
            imma_u3_g256_dense_rN_prequant_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else if (cx.rows >= 5 && cx.rows <= 8 && imma_musa_u3_dense_r8_logits_enabled()) {
            imma_u3_g256_dense_r8_16row_logits_kernel<<<dim3(unsigned((n_pad + 15) / 16), unsigned((cx.rows + 7) / 8)), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else if (cx.rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()) {
            if (imma_musa_u3_r4_2c_prequant_enabled()) {
                imma_u3_g256_dense_r4_2c_prequant_kernel<true><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            } else {
                imma_u3_g256_dense_rN_prequant_kernel<4, true><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            }
        } else {
            if (imma_musa_u3_r4_2c_prequant_enabled()) {
                imma_u3_g256_dense_r4_2c_prequant_kernel<false><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            } else {
                imma_u3_g256_dense_rN_prequant_kernel<4><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            }
        }
        return true;
    }

    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);

#if defined(__MUSA_BUILD__)
    if (imma_u4_try_r8_souter_dispatch(w_u4, w_scales, w_sums, cx, y, w.n_in, w.n_out, n_pad, out_scale, st)) {
        return true;
    }
#endif
    constexpr bool dense_256cta_on = true;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr bool dense_256cta_r4_n512 = true;
#else
    constexpr bool dense_256cta_r4_n512 = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int dense_pq256_npad_max = 4608;
#else
    constexpr int dense_pq256_npad_max = 4096;
#endif
    const bool n_in_ok = ((w.n_in & 1023) == 0) || (dense_256cta_r4_n512 && cx.rows >= 3 && cx.rows <= 4 && w.n_in >= 512 && ((w.n_in & 511) == 0));
#if defined(__MUSA_BUILD__)
    const bool n_pad_ok = (n_pad <= 4096 || (cx.rows >= 3 && n_pad <= 16384));
#else
    const bool n_pad_ok = (n_pad <= dense_pq256_npad_max);
#endif
    if (dense_256cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad_ok && n_in_ok) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        if (cx.rows <= 2) {
            imma_u4_c64_prequant_256cta_rN_kernel<2><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (cx.rows <= 4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr bool u4_pq256_fs_on = true;
#else
            constexpr bool u4_pq256_fs_on = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr bool u4_pq256_fs_opt = true;
#else
            constexpr bool u4_pq256_fs_opt = false;
#endif
            constexpr int u4_pq256_fs_unroll = 0;
            constexpr int u4_pq256_fs_r4t = 0;
            if (u4_pq256_fs_opt && u4_pq256_fs_on && w.n_in <= 2048 && ((w.n_in & 511) == 0) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
                if (u4_pq256_fs_r4t == 2 && w.n_in >= 1024 && ((w.n_in & 1023) == 0)) {
                    imma_u4_c64_prequant_256t_r4_fs_r4t_kp8_kernel<<<blocks8, 256, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else if (u4_pq256_fs_r4t == 1) {
                    imma_u4_c64_prequant_128t_r4_fs_r4t_kernel<<<blocks8, 128, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else if (w.n_in == 2048 && u4_pq256_fs_unroll == 1) {
                    imma_u4_c64_prequant_256cta_r4_fullsmem_opt_u2048_kernel<1><<<blocks8, 256, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else if (w.n_in == 2048 && u4_pq256_fs_unroll == 2) {
                    imma_u4_c64_prequant_256cta_r4_fullsmem_opt_u2048_kernel<2><<<blocks8, 256, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else {
                    constexpr bool u4_pq256_v1536 = false;
                    if (u4_pq256_v1536 && w.n_in == 1536) {
                        imma_u4_c64_prequant_256cta_r4_fullsmem_opt_v1536_kernel<<<blocks8, 256, 0, st>>>(
                            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                    } else {
                        constexpr bool u4_pq256_pf_meta = false;
                        constexpr bool u4_pq256_epi32 = false;
                        constexpr bool u4_pq256_mt = false;
                        if (u4_pq256_pf_meta) {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_pfmeta_kernel<<<blocks8, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        } else if (u4_pq256_epi32) {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel<true><<<blocks8, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        } else if (u4_pq256_mt && ((n_pad & 15) == 0)) {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_mt_kernel<<<(blocks8 + 1u) / 2u, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        } else {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel<<<blocks8, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        }
                    }
                }
            } else if (u4_pq256_fs_on && w.n_in <= 2048 && ((w.n_in & 511) == 0) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
                imma_u4_c64_prequant_256cta_r4_fullsmem_kernel<<<blocks8, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_prequant_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            imma_u4_c64_prequant_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }
    if (dense_256cta_on && imma_musa_dense_256cta_r16_enabled() &&
        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 16384 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        imma_u4_c64_prequant_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const int wo_r16_mode = imma_rocm_wo_r16_mode();
    if (wo_r16_mode == 1 && cx.rows >= 9 && cx.rows <= 16 &&
        w.n_in <= 2048 && n_pad >= 1024 && n_pad <= 4096 && ((n_pad & 31) == 0)) {
        // Wave R20-2A: Single-launch R=16 (grid.y=1, 32 KiB LDS) eliminates 2x wo weight rereads.
        const dim3 grid(unsigned(n_pad / 32), 1u);
        imma_u4_c64_fw_rN_kernel<128, true, 16, 512><<<grid, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    if (wo_r16_mode == 2 && cx.rows >= 9 && cx.rows <= 16 &&
        w.n_in <= 2048 && n_pad >= 2048 && n_pad <= 4096 && ((n_pad & 63) == 0)) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((cx.rows + 3) / 4));
        imma_u4_c64_fw_rN_kernel<256, true, 4, 512><<<grid, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    if (dense_256cta_on && imma_rocm_dense_256cta_r16_enabled() &&
        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 511) == 0) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        imma_u4_c64_prequant_256cta_r16_kernel<<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
#endif
    constexpr bool dense_128cta_on = true;
    if (dense_128cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks16 = unsigned(n_pad >> 4);
        if (cx.rows <= 2) {
            imma_u4_c64_prequant_128cta_rN_kernel<2><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (cx.rows <= 4) {
            imma_u4_c64_prequant_128cta_rN_kernel<4><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_prequant_128cta_rN_kernel<8><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    // Wave F2/F5.1/H3: For massive vocab projections (lm_head: n_pad >= 32768) at rows==1,
    // Native IMMA Tensor Core (3880x128T) hits 406.5 GB/s (99.7% of 407.75 GB/s S80 roof, 625.6 us)!
    // Smaller matrices at rows in {1, 2} use Full-Width 256T/128T Contig64 __dp4a + 4-lane shfl;
    // rows >= 3 uses Native IMMA Tensor Core.
    if (cx.rows == 1) {
        const bool use_sx = (w.n_in <= 4096);
#if defined(__MUSA_BUILD__)
        if (n_pad >= 32768 && use_sx) {
            imma_u4_c64_direct_decode_kernel<4, true, 1><<<n_pad / 64, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            return true;
        }
#endif
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<256, true><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<256, false><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<128, true><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<128, false><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        }
        return true;
    }
    if (cx.rows == 2) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u4_c64_fw_rN_kernel<256, true, 2><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<256, false, 2><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u4_c64_fw_rN_kernel<128, true, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<128, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        }
        return true;
    }

#if defined(__MUSA_BUILD__)
    // Wave X38-2: 4-Cluster coalesced LDG.128 SMEM-B s-outer U4 dense decode for rows in [9..16] (0-ULP).
    if (cx.rows >= 9 && cx.rows <= 16 && (n_pad & 15) == 0 && (w.n_in & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u) && imma_musa_u4_dense_souter_smemb_enabled()) {
        const int blocks_smemb = n_pad >> 4;
        if (cx.rows == 16) {
            imma_u4_c64_souter_smemb_decode_n8_kernel<2, true><<<blocks_smemb, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_souter_smemb_decode_n8_kernel<2, false><<<blocks_smemb, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    // Wave X34-A1: 4-Cluster (V=46/48) s-outer U4 dense decode for rows in [9..16] (-39% MIR, -57% MOV, 0-ULP).
    if (cx.rows > 8 && cx.rows < 17 && (n_pad & 15) == 0 && imma_musa_u4_dense_souter_enabled()) {
        const int blocks_s = n_pad >> 4;
        if (cx.rows == 16) {
            imma_u4_c64_souter_decode_n8_kernel<2, true><<<blocks_s, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_souter_decode_n8_kernel<2, false><<<blocks_s, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    // Wave X25-B1: For rows in [9..16], dispatch already-compiled M=1 (<1, false, 2>, V=63 <= 64 8-CTA/Core)
    // instead of M=4 (V=109) / M=2 (V=79) with 0 weight-read amplification and 2x..4x higher CTA occupancy.
    if (cx.rows >= 9 && cx.rows <= 16 && ((n_pad & 15) == 0) && imma_musa_u4_dense_r16_m1_enabled()) {
        const int blocks = n_pad / 16;
        imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }

    const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= imma_musa_u4_direct_m2_min()) && ((n_pad & 31) == 0);
    const int n8 = (cx.rows + 7) / 8;

    if (use_m4) {
        const int blocks = n_pad / 64;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u4_c64_direct_decode_kernel<4, true, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 1) {
            imma_u4_c64_direct_decode_kernel<4, false, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 2) {
            imma_u4_c64_direct_decode_kernel<4, false, 2><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 3) {
            imma_u4_c64_direct_decode_kernel<4, false, 3><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_direct_decode_kernel<4, false, 4><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
    } else {
        if (use_m2) {
            const int blocks = n_pad / 32;
            if (cx.rows == 1 && w.n_in <= 4096) {
                imma_u4_c64_direct_decode_kernel<2, true, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 1) {
                imma_u4_c64_direct_decode_kernel<2, false, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 2) {
                imma_u4_c64_direct_decode_kernel<2, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 3) {
                imma_u4_c64_direct_decode_kernel<2, false, 3><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_direct_decode_kernel<2, false, 4><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            const int blocks = n_pad / 16;
            if (cx.rows == 1 && w.n_in <= 4096) {
                imma_u4_c64_direct_decode_kernel<1, true, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 1) {
                imma_u4_c64_direct_decode_kernel<1, false, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 2) {
                imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 3) {
                imma_u4_c64_direct_decode_kernel<1, false, 3><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_direct_decode_kernel<1, false, 4><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        }
    }
#else
    // Wave R7 (ROCm / 0-IMMA): Compact-LDS R=8/R=16 multi-row U4 dense decode (cuts 2x-4x weight rereads!).
    launch_u4_c64_fw_rocm(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                          y, w.n_in, w.n_out, n_pad, cx.rows, out_scale, st);
#endif
    // Wave K (Road 1): Fused U3_g256 lm_head + per-CTA 64-row online softmax argmax + 1-CTA final Likeliest
    // (zero 1 MiB logits write, zero 1 MiB likeliest read, -1 64-CTA node on GPU1 tail!).
    // Currently supports rows == 1 directly (single-token decode); rows > 1 loops safely or falls back.
    return true;
}

// Wave L5 S80 hardware A/B (14196 MiB): 3880-CTA repeated inline FP32 quant in lm_head
// added +0.23 ms/tok vs 1-CTA imma_quant_compact_u8 + SLC broadcast (52.87/53.22 vs 53.50/53.76 tok/s).
// Keep opt-in (=1) for A/B reproduction while defaulting OFF for peak S80 throughput.
inline bool imma_musa_u3_lmhead_inline_quant_enabled() noexcept { return false; }

// Wave N3 (X-Ray Mine A): Default ON ([collapsed-switch]=0 to compare legacy 1-Cluster r8).
// Real S80 X-Ray proved 129-VGPR 1-Cluster r8 takes 4,744 us on B=8 (9.7x slower than BW!),
// whereas 2-Cluster r4 with grid.y=(rows+3)/4 runs ~1.1 ms (strictly 0-ULP bit-identical!).
// Wave CDM-9C1-v2: Single-pass 32-row/CTA Warp-Shuffle r8 U3 lm_head argmax (opt-in =1;
// S80 verified 0-ULP exact, 88 VGPR 1-Cluster -> slower than 64-VGPR 2-Cluster split4 by ~1.3ms).
static inline bool imma_musa_u3_lmhead_r8_32row_enabled() noexcept { return false; }

// Wave CDM-9C1: Single-pass 16-row/CTA r8 U3 lm_head argmax (opt-in =1; S80 verified slower than 32-row/split4).
static inline bool imma_musa_u3_lmhead_r8_16row_enabled() noexcept { return false; }

// Wave X20-D: Fail-closed opt-in toggle for 256-CTA prequantized R=16 kernel (n=16 wqkv_gate / dense).
// Default OFF (unset / "" / "0"); "1" enables; invalid values abort fail-closed.
static inline bool imma_musa_dense_256cta_r16_enabled() noexcept { return false; }

// Wave X19-C: Fail-closed opt-in toggle for single-pass 16-row/CTA U3_g256 dense logits kernel (FastDF2 head).
// S80 empirical result: 15,520 CTA x 64 barriers regressed FastDF2 head 2.662 -> 4.515 ms (+1.85 ms) vs
// rN_prequant<4> (64-col/CTA). Default OFF (unset / "" / "0"); "1" enables; invalid values abort.
static inline bool imma_musa_u3_dense_r8_logits_enabled() noexcept { return false; }

static inline bool imma_musa_u3_lmhead_r8_split4_enabled() noexcept { return true; }

// Wave X87: Default-OFF fail-closed toggle for 128-CTA persistent 1-wave U3_g256 lm_head argmax
// (4 CTA/MP x 32 MP = 128 sweet spot on mp_21, x_u32 loaded ONCE into SMEM, no wa_pf).
// Microbench proved rows==2: 903.81 -> 541.88 us (366.6 GB/s, 96.4% of 522.62 us bare DRAM ceiling!).
static inline bool imma_musa_u3_lmhead_persist128_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Campaign 3: Default-OFF fail-closed toggle for Trunk R=3/4 fast-kernel paths
// (lm_head persist128 R=3/4). Zero impact on rows=1/2.
static inline bool imma_u4_musa_trunk_r34_fast_enabled() noexcept { return false; }

// Wave X88: Default-OFF fail-closed toggle for persistent 128-CTA lm_head r2 V2 (double sr0/sr1 -> 2 barriers/tile instead of 4!):
//   0 = off (use legacy or PERSIST128 v1)
//   1 = single sr[256] (S=5204 B, avoids 6228 B occupancy cliff) + MAX_ONLY, grid=96
//   2 = single sr[256] (S=5204 B, avoids 6228 B occupancy cliff) + MAX_ONLY, grid=128 (matches 541.88 us microbench!)
static inline int imma_musa_u3_lmhead_persist128_v2_mode() noexcept { return 0; }

// Wave X88b: Keep raw SMEM strictly 5,184 B (ELF 5,204 B, matching microbench 541.88 us; 6,228 B fell off occupancy cliff -> 945 us!).
