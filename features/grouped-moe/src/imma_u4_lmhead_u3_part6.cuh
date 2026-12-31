// ============================================================================
// Wave X41-C2: 4-Cluster Routed-ONLY U3_g256 kSubR=4 MoE R=16 Kernels (0-shfl, 0-ULP)
//   - Leaves legacy kSubR=2 U3 kernels & imma_launch_u3_moe_dedup_rN untouched (protects 10 U3 test locks).
//   - GU: m_sub<=2 keeps 2-pass sx[2*260]; m_sub in {3,4} stages seg in {0,1} into sx[4*132] (2,112 B)
//         and accumulates exact 256-elem byte sums into sxs[16]. Raw SMEM = 2,176 + 64 = 2,240 B <= 2,240 B.
//   - DOWN: 1-pass pre-quantized h_u32_preq into sh[4*130] (2,080 B), 0 HBM reloads, retired sh 2-lane
//         reduction for all 4 rows in 1 round. Raw SMEM = 2,128 + 48 = 2,176 B <= 2,240 B.
// ============================================================================
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    float* __restrict__ h_buf,
    size_t gate_off, size_t up_off, uint32_t gu_meta_off,
    int n, int rr, float clamp_limit) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    constexpr int kHalfStride = 4 * 65; // 260 u32/row for m_sub <= 2
    constexpr int kSegStride = 4 * 33;  // 132 u32/row for m_sub in {3, 4} (4x132 = 528 u32 = 2,112 B)
    int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sx[kSubR * kSegStride];
            uint32_t sxs[kSubR * 4];
        } work;
        struct {
            float sfu[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        uint64_t x_u32_addr;
        uint64_t x_sc_addr;
        uint64_t h_buf_addr;
        uint64_t gate_base_addr;
        uint64_t up_base_addr;
        uint32_t gu_meta_off;
        uint32_t cnt;
        uint32_t dst[4];
    } s_park;
    static_assert(sizeof(sm) + sizeof(s_park) <= 2240u,
                  "U3 GU R16 SubR4 raw SMEM must stay <= 2,240 B");

    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if (cnt < 16) {
                        dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base0 = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base0) return;
    if (tid == 0) {
        s_park.x_u32_addr = reinterpret_cast<uintptr_t>(x_u32);
        s_park.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_park.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.gate_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + gate_off);
        s_park.up_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + up_off);
        s_park.gu_meta_off = gu_meta_off;
        s_park.cnt = uint32_t(cnt);
        s_park.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.dst[1] = uint32_t(dst_lo >> 32);
        s_park.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
        s_park.dst[3] = uint32_t(dst_hi >> 32);
    }
    __syncthreads();

    const volatile auto& pk = s_park;
    const int tot_cnt = int(pk.cnt);

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const int m_sub = min(kSubR, tot_cnt - off);
        if (m_sub <= 2) {
            float f0 = 0.0f, f1 = 0.0f;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(h) :: "memory");
                #endif
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(tid));
                asm volatile("" : "+R"(b32));
#endif
                const uint32_t d_sub_ld = pk.dst[off >> 2];
                const int load_row = tid >> 7;
                if (load_row < m_sub) {
                    const int l128_l = tid & 127;
                    const int group_l = l128_l >> 5;
                    const int l32_l = l128_l & 31;
                    const int dst_idx = int((d_sub_ld >> (load_row * 8)) & 0xFFu);
                    const int tk = dst_idx >> 3;
                    const uintptr_t xb = uintptr_t(pk.x_u32_addr);
                    const uint32_t word_off = uint32_t(tk) * 512u + uint32_t((h * 4 + group_l) * 64 + l32_l);
                    const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u);
                    const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u);
#if defined(__MUSA_ARCH__)
                    const uint32_t lo = __ldg(xp0), hi = __ldg(xp1);
#else
                    const uint32_t lo = *xp0, hi = *xp1;
#endif
                    const int to = load_row * kHalfStride + group_l * 65 + l32_l;
                    sm.work.sx[to] = lo;
                    sm.work.sx[to + 32] = hi;
                }
                __syncthreads();
                if (tid < m_sub * 4) {
                    const int lr = tid >> 2;
                    const int gr = tid & 3;
                    const uint32_t* xp_g = sm.work.sx + lr * kHalfStride + gr * 65;
                    uint32_t sum = 0u;
#pragma unroll 1
                    for (int k = 0; k < 32; ++k) {
                        sum = __dp4a(0x01010101u, xp_g[k], __dp4a(0x01010101u, xp_g[k + 32], sum));
                    }
                    sm.work.sxs[tid] = sum;
                }
                __syncthreads();

                const int proj_w = tid >> 7;
                const int l128 = tid & 127;
                const int k4 = l128 & 3;
                const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                    uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
                const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                                  size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
                uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
                for (int seg = 0; seg < 2; ++seg) {
                    #if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(seg) :: "memory");
                    #endif
                    const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                    if (m_sub >= 2) {
                        u3_stream128_u4_r2_lean<kHalfStride, true>(wseg, 128u, sm.work.sx,
                                                                   k4 * 65 + seg * 32, a0, a1);
                    } else {
                        u3_stream128_u4_r2_lean<kHalfStride, false>(wseg, 128u, sm.work.sx,
                                                                    k4 * 65 + seg * 32, a0, a1);
                    }
                }
                const uintptr_t mbase = uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr) + size_t(pk.gu_meta_off);
                const uint32_t midx = uint32_t(b32) * 256u + uint32_t(l128) + uint32_t(h) * 128u;
                const uint32_t* mp = reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);
#if defined(__MUSA_ARCH__)
                const uint32_t m = __ldg(mp);
#else
                const uint32_t m = *mp;
#endif
                const float v0 = u3_gu_half_sum(a0, m, sm.work.sxs[k4]);
                const float v1 = (m_sub >= 2) ? u3_gu_half_sum(a1, m, sm.work.sxs[4 + k4]) : 0.0f;
                __syncthreads();
                float* sf = reinterpret_cast<float*>(sm.work.sx);
                sf[tid] = v0;
                if (m_sub >= 2) sf[256 + tid] = v1;
                __syncthreads();
                if (k4 == 0) {
                    const float h0_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                    f0 = (h == 0) ? h0_sum : (f0 + h0_sum);
                    if (m_sub >= 2) {
                        const float h1_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                        f1 = (h == 0) ? h1_sum : (f1 + h1_sum);
                    }
                }
                if (h == 0) __syncthreads();
            }

            __syncthreads();
            const int proj_e = tid >> 7;
            const int l128_e = tid & 127;
            const int k4_e = l128_e & 3;
            const int r_e = l128_e >> 2;
            if (proj_e == 1 && k4_e == 0) {
                sm.sp.sfu[r_e] = f0;
                if (m_sub >= 2) sm.sp.sfu[32 + r_e] = f1;
            }
            __syncthreads();

            if (proj_e == 0 && k4_e == 0) {
                const int row = b32 * 32 + r_e;
                const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pk.x_sc_addr));
                float* h_out = reinterpret_cast<float*>(uintptr_t(pk.h_buf_addr));
                auto emit_u3 = [&](int dst_idx, float fg_sum, float fu_sum) {
                    const int tk = dst_idx >> 3;
                    const float xsc = xsc_ptr[tk];
                    float gv = fg_sum * xsc;
                    float uv = fu_sum * xsc;
                    if (clamp_limit > 0.0f) {
                        gv = fminf(gv, clamp_limit);
                        uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                    }
#if defined(__MUSA_ARCH__)
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
                };
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                emit_u3(int(d_sub_ep & 0xFFu), f0, sm.sp.sfu[r_e]);
                if (m_sub >= 2) emit_u3(int((d_sub_ep >> 8) & 0xFFu), f1, sm.sp.sfu[32 + r_e]);
            }
        } else {
            // CTA-uniform SubR=4 path (m_sub in {3, 4}): seg-split 528 u32 SMEM -> 2x weight bandwidth reduction!
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(h) :: "memory");
                #endif
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(tid));
                asm volatile("" : "+R"(b32));
#endif
                const int proj_w = tid >> 7;
                const int l128 = tid & 127;
                const int k4 = l128 & 3;
                const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                    uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
                const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                                  size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
                for (int seg = 0; seg < 2; ++seg) {
                    #if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(seg) :: "memory");
                    #endif
                    {
                        const uint32_t d_sub_ld = pk.dst[off >> 2];
                        const int half2 = tid >> 7;
                        const int group_l = (tid >> 5) & 3;
                        const int l32_l = tid & 31;
                        const uintptr_t xb = uintptr_t(pk.x_u32_addr);
                        const uint32_t seg_off = uint32_t((h * 4 + group_l) * 64 + seg * 32 + l32_l);
                        const int dst_a = int((d_sub_ld >> (half2 * 8)) & 0xFFu);
                        const uint32_t* xpa = reinterpret_cast<const uint32_t*>(
                            xb + size_t(uint32_t(dst_a >> 3) * 512u + seg_off) * 4u);
#if defined(__MUSA_ARCH__)
                        sm.work.sx[half2 * kSegStride + group_l * 33 + l32_l] = __ldg(xpa);
#else
                        sm.work.sx[half2 * kSegStride + group_l * 33 + l32_l] = *xpa;
#endif
                        const int rb = half2 + 2;
                        if (rb < m_sub) {
                            const int dst_b = int((d_sub_ld >> (rb * 8)) & 0xFFu);
                            const uint32_t* xpb = reinterpret_cast<const uint32_t*>(
                                xb + size_t(uint32_t(dst_b >> 3) * 512u + seg_off) * 4u);
#if defined(__MUSA_ARCH__)
                            sm.work.sx[rb * kSegStride + group_l * 33 + l32_l] = __ldg(xpb);
#else
                            sm.work.sx[rb * kSegStride + group_l * 33 + l32_l] = *xpb;
#endif
                        }
                    }
                    __syncthreads();
                    if (tid < m_sub * 4) {
                        const int lr = tid >> 2;
                        const int gr = tid & 3;
                        const uint32_t* xp_g = sm.work.sx + lr * kSegStride + gr * 33;
                        uint32_t sum = 0u;
#pragma unroll 1
                        for (int k = 0; k < 32; ++k) {
                            sum = __dp4a(0x01010101u, xp_g[k], sum);
                        }
                        sm.work.sxs[tid] = (seg == 0) ? sum : (sm.work.sxs[tid] + sum);
                    }
                    const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                    if (m_sub > 3) {
                        u3_stream128_u4_r4_lean<kSegStride, true>(wseg, 128u, sm.work.sx,
                                                                  k4 * 33, a0, a1, a2, a3);
                    } else {
                        u3_stream128_u4_r4_lean<kSegStride, false>(wseg, 128u, sm.work.sx,
                                                                   k4 * 33, a0, a1, a2, a3);
                    }
                    if (seg == 0) __syncthreads();
                }
                // Convergent RAW+WAR barrier: seg=1 finishes writing sm.work.sxs and reading sm.work.sx.
                __syncthreads();

                const uintptr_t mbase = uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr) + size_t(pk.gu_meta_off);
                const uint32_t midx = uint32_t(b32) * 256u + uint32_t(l128) + uint32_t(h) * 128u;
                const uint32_t* mp = reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);
#if defined(__MUSA_ARCH__)
                const uint32_t m = __ldg(mp);
#else
                const uint32_t m = *mp;
#endif
                const float v0 = u3_gu_half_sum(a0, m, sm.work.sxs[0 * 4 + k4]);
                const float v1 = u3_gu_half_sum(a1, m, sm.work.sxs[1 * 4 + k4]);
                const float v2 = u3_gu_half_sum(a2, m, sm.work.sxs[2 * 4 + k4]);
                const float v3 = (m_sub > 3) ? u3_gu_half_sum(a3, m, sm.work.sxs[3 * 4 + k4]) : 0.0f;

                // 2-round exact 0-ULP 4-lane reduction reusing retired sm.work.sx[0..511] (0-shfl, +0 B SMEM).
                float* sf = reinterpret_cast<float*>(sm.work.sx);
                sf[tid] = v0;
                sf[256 + tid] = v1;
                __syncthreads();
                if (k4 == 0) {
                    const float h0_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                    const float h1_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                    f0 = (h == 0) ? h0_sum : (f0 + h0_sum);
                    f1 = (h == 0) ? h1_sum : (f1 + h1_sum);
                }
                __syncthreads();
                sf[tid] = v2;
                if (m_sub > 3) sf[256 + tid] = v3;
                __syncthreads();
                if (k4 == 0) {
                    const float h2_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                    f2 = (h == 0) ? h2_sum : (f2 + h2_sum);
                    if (m_sub > 3) {
                        const float h3_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                        f3 = (h == 0) ? h3_sum : (f3 + h3_sum);
                    }
                }
                if (h == 0) __syncthreads();
            }

            __syncthreads();
            const int proj_e = tid >> 7;
            const int l128_e = tid & 127;
            const int k4_e = l128_e & 3;
            const int r_e = l128_e >> 2;
            if (proj_e == 1 && k4_e == 0) {
                sm.sp.sfu[0 * 32 + r_e] = f0;
                sm.sp.sfu[1 * 32 + r_e] = f1;
                sm.sp.sfu[2 * 32 + r_e] = f2;
                if (m_sub > 3) sm.sp.sfu[3 * 32 + r_e] = f3;
            }
            __syncthreads();

            if (proj_e == 0 && k4_e == 0) {
                const int row = b32 * 32 + r_e;
                const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pk.x_sc_addr));
                float* h_out = reinterpret_cast<float*>(uintptr_t(pk.h_buf_addr));
                auto emit_u3 = [&](int dst_idx, float fg_sum, float fu_sum) {
                    const int tk = dst_idx >> 3;
                    const float xsc = xsc_ptr[tk];
                    float gv = fg_sum * xsc;
                    float uv = fu_sum * xsc;
                    if (clamp_limit > 0.0f) {
                        gv = fminf(gv, clamp_limit);
                        uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                    }
#if defined(__MUSA_ARCH__)
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
                };
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                emit_u3(int(d_sub_ep & 0xFFu), f0, sm.sp.sfu[0 * 32 + r_e]);
                emit_u3(int((d_sub_ep >> 8) & 0xFFu), f1, sm.sp.sfu[1 * 32 + r_e]);
                emit_u3(int((d_sub_ep >> 16) & 0xFFu), f2, sm.sp.sfu[2 * 32 + r_e]);
                if (m_sub > 3) emit_u3(int((d_sub_ep >> 24) & 0xFFu), f3, sm.sp.sfu[3 * 32 + r_e]);
            }
        }
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    float* __restrict__ d_buf,
    uint32_t down_off, uint32_t d_meta_off,
    int n_embd, int n, int rr,
    const uint32_t* __restrict__ h_u32_preq,
    const float* __restrict__ h_sc_preq,
    const uint32_t* __restrict__ h_shs_preq) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130]; // 4 rows x 130 u32 = 2,080 B (1-pass!)
            float hsc[kSubR];         // 16 B
            uint32_t shs[kSubR * 2];  // 32 B
        } w;
    } sm;
    alignas(8) __shared__ struct {
        uint64_t d_ptr_addr;
        uint64_t d_buf_addr;
        uint32_t d_meta_off;
        int n_embd;
        uint32_t cnt;
        int bx;
        uint32_t dst[4];
    } s_park;
    static_assert(sizeof(sm) + sizeof(s_park) <= 2240u,
                  "U3 DOWN R16 SubR4 raw SMEM must stay <= 2,240 B");

    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if (cnt < 16) {
                        dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base_dn = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base_dn) return;
    if (tid == 0) {
        s_park.d_ptr_addr = reinterpret_cast<uintptr_t>(exp_base_dn + down_off);
        s_park.d_buf_addr = reinterpret_cast<uintptr_t>(d_buf);
        s_park.d_meta_off = d_meta_off;
        s_park.n_embd = n_embd;
        s_park.cnt = uint32_t(cnt);
        s_park.bx = bx;
        s_park.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.dst[1] = uint32_t(dst_lo >> 32);
        s_park.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
        s_park.dst[3] = uint32_t(dst_hi >> 32);
    }
    __syncthreads();

    const volatile auto& pk = s_park;
    const int tot_cnt = int(pk.cnt);

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(tid));
#endif
        const int sub = tid >> 7;
        const int l128 = tid & 127;
        const int k2 = l128 & 1;
        const int m_sub = min(kSubR, tot_cnt - off);
        const uint32_t d_sub = pk.dst[off >> 2];

        // 1-pass pre-quantized h_u32_preq load for all m_sub in [1..4] rows.
        if (sub < m_sub) {
            const int dst_mi = int((d_sub >> (sub * 8)) & 0xFFu);
            const int dst_off = sub * 130 + (l128 >> 6) * 65 + (l128 & 63);
            sm.w.sh[dst_off] = h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)];
            if (l128 == 0) {
                sm.w.hsc[sub] = h_sc_preq[dst_mi];
                sm.w.shs[sub * 2 + 0] = h_shs_preq[size_t(dst_mi) * 2u + 0u];
                sm.w.shs[sub * 2 + 1] = h_shs_preq[size_t(dst_mi) * 2u + 1u];
            }
        }
        if (sub + 2 < m_sub) {
            const int r23 = sub + 2;
            const int dst_mi = int((d_sub >> (r23 * 8)) & 0xFFu);
            const int dst_off = r23 * 130 + (l128 >> 6) * 65 + (l128 & 63);
            sm.w.sh[dst_off] = h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)];
            if (l128 == 0) {
                sm.w.hsc[r23] = h_sc_preq[dst_mi];
                sm.w.shs[r23 * 2 + 0] = h_shs_preq[size_t(dst_mi) * 2u + 0u];
                sm.w.shs[r23 * 2 + 1] = h_shs_preq[size_t(dst_mi) * 2u + 1u];
            }
        }
        __syncthreads();

        const int b64 = pk.bx * 2 + sub;
        const uint8_t* d_ptr0 = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * 6u * 128u + size_t(l128);

        if (m_sub <= 2) {
            uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(seg) :: "memory");
                #endif
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub >= 2) {
                    u3_stream128_u4_r2_lean<130, true, true>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
                } else {
                    u3_stream128_u4_r2_lean<130, false, true>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
                }
            }
            const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
            const uint32_t* mp_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + (uint32_t(b64) * 128u + uint32_t(l128));
#if defined(__MUSA_ARCH__)
            const uint32_t m_inv = __ldg(mp_inv);
#else
            const uint32_t m_inv = *mp_inv;
#endif
            const uint16_t hh = uint16_t(m_inv & 0xffffu);
            const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t w_bias = (m_inv >> 16) << 8;

            const float f0 = float(int32_t((a0 << 1) - w_bias - sm.w.shs[0 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f1 = (m_sub >= 2)
                ? (float(int32_t((a1 << 1) - w_bias - sm.w.shs[1 * 2 + k2] * 7u + 256u * 896u)) * wsc)
                : 0.0f;
            __syncthreads();
            float* rf = reinterpret_cast<float*>(sm.w.sh);
            if (k2 == 1) {
                rf[tid >> 1] = f0;
                if (m_sub >= 2) rf[128 + (tid >> 1)] = f1;
            }
            __syncthreads();
            if (k2 == 0) {
                const int r_ep = l128 >> 1;
                const int b64_ep = pk.bx * 2 + sub;
                const int out_col = b64_ep * 64 + r_ep;
                const int ne = pk.n_embd;
                float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                const int dst0 = int(d_sub_ep & 0xFFu);
                out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hsc[0];
                if (m_sub >= 2) {
                    const int dst1 = int((d_sub_ep >> 8) & 0xFFu);
                    out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] = (f1 + rf[128 + (tid >> 1)]) * sm.w.hsc[1];
                }
            }
        } else {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(seg) :: "memory");
                #endif
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub > 3) {
                    u3_stream128_u4_r4_lean<130, true>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1, a2, a3);
                } else {
                    u3_stream128_u4_r4_lean<130, false>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1, a2, a3);
                }
            }
            const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
            const uint32_t* mp_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + (uint32_t(b64) * 128u + uint32_t(l128));
#if defined(__MUSA_ARCH__)
            const uint32_t m_inv = __ldg(mp_inv);
#else
            const uint32_t m_inv = *mp_inv;
#endif
            const uint16_t hh = uint16_t(m_inv & 0xffffu);
            const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t w_bias = (m_inv >> 16) << 8;

            const float f0 = float(int32_t((a0 << 1) - w_bias - sm.w.shs[0 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f1 = float(int32_t((a1 << 1) - w_bias - sm.w.shs[1 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f2 = float(int32_t((a2 << 1) - w_bias - sm.w.shs[2 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f3 = (m_sub > 3)
                ? (float(int32_t((a3 << 1) - w_bias - sm.w.shs[3 * 2 + k2] * 7u + 256u * 896u)) * wsc)
                : 0.0f;

            // 1-round 0-shfl 2-lane reduction for all 4 rows reusing retired sm.w.sh[0..511] (512 <= 520 u32!).
            __syncthreads();
            float* rf = reinterpret_cast<float*>(sm.w.sh);
            if (k2 == 1) {
                rf[tid >> 1] = f0;
                rf[128 + (tid >> 1)] = f1;
                rf[256 + (tid >> 1)] = f2;
                if (m_sub > 3) rf[384 + (tid >> 1)] = f3;
            }
            __syncthreads();
            if (k2 == 0) {
                const int r_ep = l128 >> 1;
                const int b64_ep = pk.bx * 2 + sub;
                const int out_col = b64_ep * 64 + r_ep;
                const int ne = pk.n_embd;
                float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                const int dst0 = int(d_sub_ep & 0xFFu);
                const int dst1 = int((d_sub_ep >> 8) & 0xFFu);
                const int dst2 = int((d_sub_ep >> 16) & 0xFFu);
                out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hsc[0];
                out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] = (f1 + rf[128 + (tid >> 1)]) * sm.w.hsc[1];
                out_r[size_t(dst2) * size_t(ne) + size_t(out_col)] = (f2 + rf[256 + (tid >> 1)]) * sm.w.hsc[2];
                if (m_sub > 3) {
                    const int dst3 = int((d_sub_ep >> 24) & 0xFFu);
                    out_r[size_t(dst3) * size_t(ne) + size_t(out_col)] = (f3 + rf[384 + (tid >> 1)]) * sm.w.hsc[3];
                }
            }
        }
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

// Wave CDM-3 (O-03 + O-20): Dedicated <=48-VGPR Shared-ONLY GU & DOWN kernels so Routed
// <R, false> runs at full 4-CTA/MP (64 VGPR) residency instead of 2-CTA/MP (67-69 VGPR),
// and can execute as a concurrent O-03 no-edge MUSA Graph sibling branch!
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_gu_only_r2_kernel(const uint32_t* __restrict__ x_u32,
                                 const float* __restrict__ x_scales,
                                 const uint32_t* __restrict__ x_sums,
                                 int n,
                                 const uint8_t* __restrict__ sh_gate_base, uint32_t sh_g_sc_off, uint32_t sh_g_su_off,
                                 const uint8_t* __restrict__ sh_up_base, uint32_t sh_u_sc_off, uint32_t sh_u_su_off,
                                 float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int tk_base = by * 2;
    const int m_sub = min(2, n - tk_base);
    if (m_sub <= 0) return;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sp_u[64];
        } sp_u4;
    } sm;
    // Wave CDM-15D: 64 B scalar-only parking + SPLIT_PROJ (1 ptr + 2 accumulators -> <= 48 VGPR 4-Cluster!).
    __shared__ struct {
        uint64_t x_sc_addr;
        uint64_t x_su_addr;
        uint64_t sh_h_addr;
        uint64_t sh_gate_addr;
        uint64_t sh_up_addr;
        uint32_t sh_g_sc_off;
        uint32_t sh_g_su_off;
        uint32_t sh_u_sc_off;
        uint32_t sh_u_su_off;
        float sh_clamp;
        float sh_g_scale;
    } s_ep;

    if (tid == 0) {
        s_ep.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_ep.x_su_addr = reinterpret_cast<uintptr_t>(x_sums);
        s_ep.sh_h_addr = reinterpret_cast<uintptr_t>(sh_h_buf);
        s_ep.sh_gate_addr = reinterpret_cast<uintptr_t>(sh_gate_base);
        s_ep.sh_up_addr = reinterpret_cast<uintptr_t>(sh_up_base);
        s_ep.sh_g_sc_off = sh_g_sc_off;
        s_ep.sh_g_su_off = sh_g_su_off;
        s_ep.sh_u_sc_off = sh_u_sc_off;
        s_ep.sh_u_su_off = sh_u_su_off;
        s_ep.sh_clamp = sh_clamp;
        s_ep.sh_g_scale = sh_g_scale;
    }
    sm.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + tid];
    if (m_sub >= 2) sm.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + tid];
    __syncthreads();

    const int proj = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    HERD_MOE_SMEM_RO_REF(ep, s_ep);
    const uint4* wp = reinterpret_cast<const uint4*>(
        uintptr_t(proj ? ep.sh_up_addr : ep.sh_gate_addr)) +
        size_t(b64) * 16u * 256u + size_t(lane_off);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0, const uint32_t* xp1,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp1[off],     a1);
                a1 = __dp4a(hi, xp1[off + 4], a1);
            }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };

    unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        HERD_KEEP_REG_1(pass);
        const size_t p_off = size_t(pass) * 8u * 256u;
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            HERD_KEEP_REG_1(k);
            const int ko = k * 32 + k4;
            const uint4 w = wp[p_off + size_t(k) * 256u];
            dp_u4_r2(w, sm.sx + ko, sm.sx + 256 + ko, a0, a1, m_sub >= 2);
        }
        if (pass == 0) {
            __syncthreads();
            sm.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + 256u + tid];
            if (m_sub >= 2) sm.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + 256u + tid];
            __syncthreads();
        }
    }
    // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.sx[0..511].
    __syncthreads();
    sm.sx[tid] = a0;
    if (m_sub >= 2) sm.sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        a0 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        if (m_sub >= 2) {
            a1 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
        }
    }
    __syncthreads();
    if (proj == 1 && k4 == 0) {
        const int col = lt >> 2;
        sm.sp_u4.sp_u[0 * 32 + col] = a0;
        if (m_sub >= 2) sm.sp_u4.sp_u[1 * 32 + col] = a1;
    }
    __syncthreads();
    if (proj == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const uint8_t* sg_base = reinterpret_cast<const uint8_t*>(uintptr_t(ep.sh_gate_addr));
        const uint8_t* su_base = reinterpret_cast<const uint8_t*>(uintptr_t(ep.sh_up_addr));
        const float* wg_sc = reinterpret_cast<const float*>(sg_base + size_t(ep.sh_g_sc_off));
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sg_base + size_t(ep.sh_g_su_off));
        const float* wu_sc = reinterpret_cast<const float*>(su_base + size_t(ep.sh_u_sc_off));
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(su_base + size_t(ep.sh_u_su_off));
        const uint32_t* xsu_ptr = reinterpret_cast<const uint32_t*>(uintptr_t(ep.x_su_addr));
        const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(ep.x_sc_addr));
        float* sh_out_h = reinterpret_cast<float*>(uintptr_t(ep.sh_h_addr));
        const float cl = ep.sh_clamp;
        const uint32_t wgs7 = wg_sum[row] << 7;
        const uint32_t wus7 = wu_sum[row] << 7;
        const float wgs_c = wg_sc[row] * ep.sh_g_scale;
        const float wus_c = wu_sc[row] * sh_u_scale;
        auto emit_sh = [&](int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = xsu_ptr[tk];
            const float xs = xsc_ptr[tk];
            float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
            float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
            if (cl > 0.0f) { gv = fminf(gv, cl); uv = fminf(fmaxf(uv, -cl), cl); }
#if defined(__MUSA_ARCH__)
            sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
            sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
        };
        emit_sh(tk_base + 0, a0, sm.sp_u4.sp_u[0 * 32 + col]);
        if (m_sub >= 2) emit_sh(tk_base + 1, a1, sm.sp_u4.sp_u[1 * 32 + col]);
    }
}

template <bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_down_only_r2_kernel(int n_embd, int n,
                                   const uint8_t* __restrict__ sh_down_base,
                                   uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                   const float* __restrict__ sh_h_buf,
                                   float* __restrict__ sh_out, float sh_d_scale,
                                   const uint32_t* __restrict__ h_u32_preq = nullptr,
                                   const float* __restrict__ h_sc_preq = nullptr,
                                   const uint32_t* __restrict__ h_shs_preq = nullptr,
                                   int sh_preq_row_base = 0) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int tk_base = by * 2;
    const int m_sub = min(2, n - tk_base);
    if (m_sub <= 0) return;

    __shared__ struct {
        uint32_t sh[256];
        float s_wmax[8];
        uint32_t s_wsum[8];
        float hsc[2];
        uint32_t shs[2];
    } sm;

    if constexpr (PREQUANT_H) {
        const int mi = tid >> 7;
        const int l128 = tid & 127;
        if (mi < m_sub) {
            const int row = sh_preq_row_base + tk_base + mi;
            sm.sh[mi * 128 + l128] = h_u32_preq[size_t(row) * 128u + size_t(l128)];
            if (l128 == 0) {
                sm.hsc[mi] = h_sc_preq[row];
                sm.shs[mi] = h_shs_preq[size_t(row) * 2u + 0u] + h_shs_preq[size_t(row) * 2u + 1u];
            }
        }
    } else {
        for (int mi = 0; mi < m_sub; ++mi) {
            float hsc = 0.0f;
            uint32_t shs0 = 0u, shs1 = 0u;
            u3_quant_h512_256t(sh_h_buf + size_t(tk_base + mi) * 512u,
                               sm.sh + mi * 128, sm.s_wmax, sm.s_wsum,
                               tid, /*pad65=*/false, hsc, shs0, shs1);
            if (tid == 0) {
                sm.hsc[mi] = hsc;
                sm.shs[mi] = shs0 + shs1;
            }
        }
    }
    __syncthreads();

    const int k4 = tid & 3;
    const bool has1 = (m_sub >= 2);
    uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        HERD_KEEP_REG_1(tile);
        const int b64 = bx * 2 + tile;
        const auto* wp = reinterpret_cast<const uint4*>(sh_down_base) + size_t(b64) * 4u * 256u + size_t(tid);
        uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            HERD_KEEP_REG_1(kt);
            const uint4 w = wp[size_t(kt) * 256u];
            const uint32_t* xp = sm.sh + kt * 32 + k4;
            auto dot = [&](uint32_t word, int off) {
                const uint32_t lo = word & 0x0F0F0F0Fu;
                const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, xp[off], a0);
                a0 = __dp4a(hi, xp[off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, xp[128 + off], a1);
                    a1 = __dp4a(hi, xp[128 + off + 4], a1);
                }
            };
            dot(w.x, 0); dot(w.y, 8); dot(w.z, 16); dot(w.w, 24);
        }
        if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
        else { a0_t1 = a0; a1_t1 = a1; }
    }
    __syncthreads();
    auto reduce4_sh256 = [&](uint32_t& v) {
        sm.sh[tid] = v;
        __syncthreads();
        if (k4 == 0) v = (sm.sh[tid] + sm.sh[tid + 1]) + (sm.sh[tid + 2] + sm.sh[tid + 3]);
        __syncthreads();
    };
    reduce4_sh256(a0_t0);
    reduce4_sh256(a0_t1);
    if (has1) {
        reduce4_sh256(a1_t0);
        reduce4_sh256(a1_t1);
    }
    if (k4 == 0) {
        auto emit_tile = [&](int tile, uint32_t a0, uint32_t a1) {
            const int b64 = bx * 2 + tile;
            const int col = b64 * 64 + (tid >> 2);
            const float scale = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off)[col] * sh_d_scale;
            const uint32_t bias = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off)[col] << 7;
            float* out0 = sh_out + size_t(tk_base) * size_t(n_embd);
            out0[col] = float(int32_t(a0 - bias - (sm.shs[0] << 3) + (512u << 10))) * (scale * sm.hsc[0]);
            if (has1) {
                out0[size_t(n_embd) + col] = float(int32_t(a1 - bias - (sm.shs[1] << 3) + (512u << 10))) * (scale * sm.hsc[1]);
            }
        };
        emit_tile(0, a0_t0, a1_t0);
        emit_tile(1, a0_t1, a1_t1);
    }
}

struct U3SplitShStreamPool {
    cudaStream_t st_sh[8]{};
    cudaEvent_t ev_fork[8]{};
    cudaEvent_t ev_join[8]{};
    bool init[8]{};
    bool ready(cudaStream_t main_st, cudaStream_t& out_st, cudaEvent_t& out_fork, cudaEvent_t& out_join) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return false;
        if (!init[dev]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(main_st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
                return false;
            }
            if (cudaStreamCreateWithFlags(&st_sh[dev], cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_fork[dev], cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_join[dev], cudaEventDisableTiming) == cudaSuccess) {
                init[dev] = true;
            } else {
                (void)cudaGetLastError();
                return false;
            }
        }
        out_st = st_sh[dev];
        out_fork = ev_fork[dev];
        out_join = ev_join[dev];
        return true;
    }
};

static inline U3SplitShStreamPool& u3_split_sh_pool() {
    static U3SplitShStreamPool pool;
    return pool;
}

template <int R>
static inline void imma_launch_u3_moe_dedup_rN(const void* const* d_slots_layer,
                                               const ImmaU4ExpertLayer& info,
                                               const ImmaCompactX& cx,
                                               const int32_t* ids_use,
                                               const ImmaU4InlineRoute* inline_route,
                                               bool do_inline_route,
                                               const ImmaU4SharedAppend* shared_append,
                                               bool append_sh,
                                               bool run_sh_gu,
                                               float* h_buf,
                                               float* d_buf,
                                               int n,
                                               int rr,
                                               float clamp_limit,
                                               const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
                                               const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
                                               float* sh_h, float sh_cl, float sh_gs, float sh_us,
                                               cudaStream_t st) {
    // Wave N3 (Bomb 1): Shared-First LPT 2-row slots (matches U4 SUBR2: B=4 -> y=34=17.0 waves, B=8 -> y=68=34.0 waves!).
    const int sh_slots = (n + 1) >> 1;
    const int y_gu = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn = append_sh ? (rr + sh_slots) : rr;
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }
    // Wave X37-C: Default 0 (fused shared in 4-Cluster U3 <R,true> V=46/44) after dual-S80 A/B proved
    // deterministic 128/128 0-ULP parity, 22xRouted -0.91 ms, and +10.6..+11.5 tok/s over mode=1.
    constexpr int split_sh_mode = 0;
    if (split_sh_mode == 2 && run_sh_gu && append_sh) {
        cudaStream_t st_sh = nullptr;
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        if (u3_split_sh_pool().ready(st, st_sh, ev_fork, ev_join)) {
            // TRUE O-03 + O-20: Fork Shared GU+DOWN (<=48 VGPR) as concurrent no-edge Graph sibling
            // while Routed GU+DOWN (<R, false>, 64 VGPR = 4-CTA/MP!) runs at 2x hardware residency!
            (void)cudaEventRecord(ev_fork, st);
            (void)cudaStreamWaitEvent(st_sh, ev_fork, 0);
            imma_u4_shared_gu_only_r2_kernel<<<dim3(16, sh_slots), 256, 0, st_sh>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, n,
                sh_g, uint32_t(sh_g_sc), uint32_t(sh_g_su),
                sh_u, uint32_t(sh_u_sc), uint32_t(sh_u_su),
                sh_h, sh_cl, sh_gs, sh_us);
            imma_u4_shared_down_only_r2_kernel<false><<<dim3(info.n_embd / 128, sh_slots), 256, 0, st_sh>>>(
                info.n_embd, n,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            (void)cudaEventRecord(ev_join, st_sh);

            if (imma_musa_u3_gu_defer_load_enabled()) {
                imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            } else {
                imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
            int dev_preq_s2 = 0;
            uint8_t* sb_s2 = (imma_musa_u3_down_prequant_enabled() && size_t(rr) * 528u <= (size_t(128) << 10) &&
                              cudaGetDevice(&dev_preq_s2) == cudaSuccess)
                ? imma_moe_h_preq_scratch(dev_preq_s2, st) : nullptr;
            if (sb_s2) {
                const size_t u32_b = imma_align16(size_t(rr) * 512u);
                const size_t sc_b = imma_align16(size_t(rr) * sizeof(float));
                auto* h_u32_preq = reinterpret_cast<uint32_t*>(sb_s2);
                auto* h_sc_preq = reinterpret_cast<float*>(sb_s2 + u32_b);
                auto* h_shs_preq = reinterpret_cast<uint32_t*>(sb_s2 + u32_b + sc_b);
                imma_u3_quant_h512_batch_kernel<<<unsigned(rr), 128, 0, st>>>(
                    h_buf, nullptr, rr, 0, h_u32_preq, h_sc_preq, h_shs_preq);
                imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, true>
                    <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_shs_preq);
            } else {
                imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
                    <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f);
            }
            (void)cudaStreamWaitEvent(st, ev_join, 0);
            return;
        }
    }
    const bool split_gu = (split_sh_mode == 1 || split_sh_mode == 2) && run_sh_gu;
    const bool split_dn = (split_sh_mode >= 1) && append_sh;
    const bool gu_defer = imma_musa_u3_gu_defer_load_enabled();
    if (split_gu) {
        if (gu_defer) {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true><<<dim3(16, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        } else {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
        imma_u4_shared_gu_only_r2_kernel<<<dim3(16, sh_slots), 256, 0, st>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, n,
            sh_g, uint32_t(sh_g_sc), uint32_t(sh_g_su),
            sh_u, uint32_t(sh_u_sc), uint32_t(sh_u_su),
            sh_h, sh_cl, sh_gs, sh_us);
    } else if (run_sh_gu) {
        if (gu_defer) {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us);
        }
    } else {
        if (gu_defer) {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        } else {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    }
    const int tot_h = append_sh ? (rr + n) : rr;
    int dev_preq = 0;
    uint8_t* h_preq_sb = (imma_musa_u3_down_prequant_enabled() && size_t(tot_h) * 528u <= (size_t(128) << 10) &&
                          cudaGetDevice(&dev_preq) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_shs_preq = nullptr;
    if (h_preq_sb) {
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
        h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
        h_shs_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
        imma_u3_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
            h_u32_preq, h_sc_preq, h_shs_preq);
    }
    if (split_dn) {
        if (h_u32_preq) {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, true>
                <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    h_u32_preq, h_sc_preq, h_shs_preq);
            imma_u4_shared_down_only_r2_kernel<true><<<dim3(info.n_embd / 128, sh_slots), 256, 0, st>>>(
                info.n_embd, n,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                h_u32_preq, h_sc_preq, h_shs_preq, rr);
        } else {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
                <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f);
            imma_u4_shared_down_only_r2_kernel<false><<<dim3(info.n_embd / 128, sh_slots), 256, 0, st>>>(
                info.n_embd, n,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        }
    } else if (append_sh) {
        if (h_u32_preq) {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    h_u32_preq, h_sc_preq, h_shs_preq);
        } else {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        }
    } else {
        if (h_u32_preq) {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    h_u32_preq, h_sc_preq, h_shs_preq);
        } else {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f);
        }
    }
}

// Wave X41-C2: Fail-closed toggle for 4-Cluster kSubR=4 Routed-ONLY U3_g256 MoE R=16 + 1x IMMA Shared (default ON).
static inline bool imma_musa_u3_moe_r16_subr4_enabled() noexcept { return true; }

// Wave X41-C2: Dedicated R=16 U3_g256 SubR=4 Routed-ONLY + 1x-Weight-Read Native IMMA Shared launcher.
// Eliminates 2x hot-expert reread (kSubR=2 -> kSubR=4) AND 8x Shared Expert weight reread (246 MB/beat at B=16).
