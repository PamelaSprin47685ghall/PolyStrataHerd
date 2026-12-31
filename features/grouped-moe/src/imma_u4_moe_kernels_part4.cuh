// ============================================================================
// Wave X37-B: 4-Cluster kSubR=4 U4 MoE R=16 Backend (GU 4-pass + DOWN 2-pass K-half, strict 0-ULP)
//   - Uses 16-CTA parallel route_top8_batch (avoids 1-CTA serial route bottleneck) & halves sh_slots (8 -> 4).
//   - Halves weight reads for both shared experts (every batch) and cnt>=3 routed experts while keeping
//     V<=48 (4-Cluster), PRIV=0, 0 __shfl*, 0 local arrays, and strict 0-ULP parity vs subr2_r16.
// ============================================================================
template <bool HAS_SHARED, bool PREFETCH_W = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                     const int32_t* __restrict__ d_ids,
                                                     const uint32_t* __restrict__ x_u32,
                                                     const float* __restrict__ x_scales,
                                                     const uint32_t* __restrict__ x_sums,
                                                     float* __restrict__ h_buf,
                                                     size_t gate_off, size_t up_off,
                                                     size_t gu_scales_off, size_t gu_wsums_off,
                                                     int n, int rr, float clamp_limit,
                                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    constexpr int kSubR = 4;
    constexpr int kSxWords = 512; // 4 rows x 128 u32 (512 int8 elements per pass x 4 passes = 2048)
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        int32_t ids[kMaxSlots];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float* out_base;
        const uint32_t* x_u32;
        const float* x_scales;
        const uint32_t* x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
    } s_sel;
    static_assert(sizeof(sm) + sizeof(s_sel) <= 2240u,
                  "GU R16 SubR4 SMEM must stay <= 2240 B (<3072 B 4-Cluster cliff)");

    if (!is_sh) {
        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 4;
        cnt = min(4, n - r0);
        if (cnt <= 0) return;
        for (int j = 0; j < cnt; ++j) {
            u4_r16_pack_put(dst_lo, dst_hi, j, uint32_t(r0 + j));
            u4_r16_pack_put(tok_lo, tok_hi, j, uint32_t(r0 + j));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = sm.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sm.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sm.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sm.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        u4_r16_pack_put(tok_lo, tok_hi, cnt, uint32_t(tn));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    if (tid == 0) {
        s_sel.wg_sc = reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.out_base = is_sh ? sh_h_buf : h_buf;
        s_sel.x_u32 = x_u32;
        s_sel.x_scales = x_scales;
        s_sel.x_sums = x_sums;
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
    }
    __syncthreads();

    auto dp_u4_r1 = [](const uint4& w, const uint32_t* xp, unsigned int& a0) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 256 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 256 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 256 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 256 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r4 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1,
                       unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
            a2 = __dp4a(lo, xp[2 * 128 + off],     a2);
            a2 = __dp4a(hi, xp[2 * 128 + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * 128 + off],     a3);
            a3 = __dp4a(hi, xp[3 * 128 + off + 4], a3);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);

        if (m_sub <= 2) {
            // CTA-uniform fast path (m_sub in {1, 2}): 2 passes x 256 u32/row (2 barriers, 0 redundant dp4a).
            // Wave X38-1: Keep ag0/ag1 and wg_it branch-local so ag2/ag3 are never live across fast path (V<=48 4-Cluster).
            unsigned int ag0 = 0u, ag1 = 0u;
            const uint4* wg_it;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int bx_it = int(blockIdx.x);
                const int lane_it = (bx_it & 1) * 128 + (tid & 127);
                const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
                wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
            }
            auto load_sx_fast2 = [&](int pass_idx) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t t_sub = u4_r16_pack_get32(sel.tok_lo, sel.tok_hi, off);
                const uint32_t* x_cur = sel.x_u32;
                const uint32_t t0 = t_sub & 0xFFu;
                sm.sx[tid] = x_cur[size_t(t0) * 512u + size_t(pass_idx * 256 + tid)];
                if (m_sub == 2) {
                    const uint32_t t1 = (t_sub >> 8) & 0xFFu;
                    sm.sx[256 + tid] = x_cur[size_t(t1) * 512u + size_t(pass_idx * 256 + tid)];
                }
            };
            load_sx_fast2(0);
            __syncthreads();
            uint4 g = wg_it[0];
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
#if defined(__MUSA_ARCH__)
                // Wave X41-C1: Single-operand LICM fences cut subr4 GU VGPR from 52 -> <=48 (4-Cluster).
                asm volatile("" : "+R"(pass) :: "memory");
                asm volatile("" : "+R"(tid));
#endif
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(k) :: "memory");
#endif
                    const int ko = (tid & 3) + k * 32;
                    if constexpr (PREFETCH_W) {
                        uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                        if (k < 7 || pass == 0) {
                            wg_it += 256u;
                            g_next = wg_it[0];
                        }
                        if (m_sub == 1) dp_u4_r1(g, sm.sx + ko, ag0);
                        else dp_u4_r2(g, sm.sx + ko, ag0, ag1);
                        g = g_next;
                    } else {
                        if (m_sub == 1) dp_u4_r1(g, sm.sx + ko, ag0);
                        else dp_u4_r2(g, sm.sx + ko, ag0, ag1);
                        if (k < 7 || pass == 0) {
                            wg_it += 256u;
                            g = wg_it[0];
                        }
                    }
                }
                if (pass == 0) {
                    __syncthreads();
                    load_sx_fast2(1);
                    __syncthreads();
                }
            }
            __syncthreads();
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            {
                const int half = tid >> 7;
                const int lt = tid & 127;
                const int k4 = lt & 3;
                const int col = lt >> 2;
                if (k4 == 0) {
                    if (half == 0) {
                        sm.sp.sp_g[0 * 32 + col] = ag0;
                        if (m_sub == 2) sm.sp.sp_g[1 * 32 + col] = ag1;
                    } else {
                        sm.sp.sp_u[0 * 32 + col] = ag0;
                        if (m_sub == 2) sm.sp.sp_u[1 * 32 + col] = ag1;
                    }
                }
            }
        } else {
            // CTA-uniform SubR=4 path (m_sub in {3, 4}): 4 passes x 128 u32/row (2x weight bandwidth reduction).
            // Wave X41-C1: Single-buffered uint4 load (32x dp4a/step hides LDG.128 latency) + X32-A +R LICM fences
            // eliminate g_next 4-VGPR live range across m_sub in {3,4}, pulling subr4 GU to <=48 VGPR (4-Cluster).
            unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
            const uint4* wg_it;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int bx_it = int(blockIdx.x);
                const int lane_it = (bx_it & 1) * 128 + (tid & 127);
                const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
                wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
            }
            auto load_sx_pass = [&](int pass_idx) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t t_sub = u4_r16_pack_get32(sel.tok_lo, sel.tok_hi, off);
                const uint32_t* x_cur = sel.x_u32;
                const int ld_c = tid & 127;
                const int ld_r0 = (tid >> 7) * 2;
                const int ld_r1 = ld_r0 + 1;
                const uint32_t t0 = t_sub & 0xFFu;
                const uint32_t tr0 = (ld_r0 == 0) ? t0 : ((t_sub >> 16) & 0xFFu);
                const uint32_t tr1 = (ld_r0 == 0) ? ((t_sub >> 8) & 0xFFu)
                                                  : ((m_sub > 3) ? ((t_sub >> 24) & 0xFFu) : t0);
                sm.sx[ld_r0 * 128 + ld_c] = x_cur[size_t(tr0) * 512u + size_t(pass_idx * 128 + ld_c)];
                sm.sx[ld_r1 * 128 + ld_c] = x_cur[size_t(tr1) * 512u + size_t(pass_idx * 128 + ld_c)];
            };
            load_sx_pass(0);
            __syncthreads();
#pragma unroll 1
            for (int pass = 0; pass < 4; ++pass) {
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(pass) :: "memory");
                asm volatile("" : "+R"(tid));
#endif
#pragma unroll 1
                for (int k = 0; k < 4; ++k) {
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(k) :: "memory");
#endif
                    const int ko = (tid & 3) + k * 32;
                    const uint4 g = wg_it[0];
                    dp_u4_r4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                    if (k + 1 < 4 || pass < 3) {
                        wg_it += 256u;
                    }
                }
                if (pass < 3) {
                    __syncthreads();
                    load_sx_pass(pass + 1);
                    __syncthreads();
                }
            }
            __syncthreads();
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            u4_reduce4_u32_pair_smem(ag2, ag3, sm.sx);
            {
                const int half = tid >> 7;
                const int lt = tid & 127;
                const int k4 = lt & 3;
                const int col = lt >> 2;
                if (k4 == 0) {
                    if (half == 0) {
                        sm.sp.sp_g[0 * 32 + col] = ag0;
                        sm.sp.sp_g[1 * 32 + col] = ag1;
                        sm.sp.sp_g[2 * 32 + col] = ag2;
                        if (m_sub > 3) sm.sp.sp_g[3 * 32 + col] = ag3;
                    } else {
                        sm.sp.sp_u[0 * 32 + col] = ag0;
                        sm.sp.sp_u[1 * 32 + col] = ag1;
                        sm.sp.sp_u[2 * 32 + col] = ag2;
                        if (m_sub > 3) sm.sp.sp_u[3 * 32 + col] = ag3;
                    }
                }
            }
        }

        __syncthreads();

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            const int col = lt >> 2;
            if (half == 0 && k4 == 0) {
                const int row = int(blockIdx.x) * 32 + col;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep;
                const float* x_scales_ep;
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    ep_t = u4_r16_pack_get32(sel.tok_lo, sel.tok_hi, off);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                }

#pragma unroll 1
                for (int j = 0; j < m_sub; ++j) {
                    const int slot_idx = int((ep_d >> (j * 8)) & 0xFFu);
                    const int tk = int((ep_t >> (j * 8)) & 0xFFu);
                    const unsigned int dg = sm.sp.sp_g[j * 32 + col];
                    const unsigned int du = sm.sp.sp_u[j * 32 + col];
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] =
                        (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                }
            }
        }
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          float* __restrict__ d_buf,
                                                          size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          size_t sh_d_sc_off, size_t sh_d_su_off,
                                                          float* __restrict__ sh_out, float sh_d_scale,
                                                          const uint32_t* __restrict__ h_u32_preq,
                                                          const float* __restrict__ h_sc_preq,
                                                          const uint32_t* __restrict__ h_su_preq) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 64];       // 4 rows x 64 u32 = 1,024 B (2-pass K-half)
        int32_t ids[kMaxSlots];        // 512 B
        unsigned int ep_a[kSubR * 64]; // 4 rows x 64 cols = 1,024 B
    } sh_u;
    alignas(8) __shared__ struct {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        const uint32_t* h_u32_preq;
        const float* h_sc_preq;
        const uint32_t* h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
    } s_sel;
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh_u) + sizeof(s_sel) + sizeof(s_hsc) + sizeof(s_hsu) + sizeof(U4Red128Smem) <= 1800u,
                  "DOWN R16 SubR4 SMEM must stay <= 1800 B");

    if (!is_sh) {
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 4;
        cnt = min(4, n - r0);
        if (cnt <= 0) return;
        for (int j = 0; j < cnt; ++j) {
            u4_r16_pack_put(dst_lo, dst_hi, j, uint32_t(r0 + j));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = sh_u.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(tn * 8 + s));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    if (tid == 0) {
        s_sel.wd_sc = reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = is_sh ? sh_out : d_buf;
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = h_u32_preq;
        s_sel.h_sc_preq = h_sc_preq;
        s_sel.h_su_preq = h_su_preq;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
    }
    __syncthreads();

    auto dp_u4_r1 = [](const uint4& w, const uint32_t* xp, unsigned int& a0) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r4 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1,
                       unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 64 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 64 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 64 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 64 + off + 4], a1);
            a2 = __dp4a(lo, xp[2 * 64 + off],     a2);
            a2 = __dp4a(hi, xp[2 * 64 + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * 64 + off],     a3);
            a3 = __dp4a(hi, xp[3 * 64 + off + 4], a3);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);

        if (tid < m_sub) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int idx = sel.base_off + int((d_sub >> (tid * 8)) & 0xFFu);
            s_hsc[tid] = sel.h_sc_preq[idx];
            s_hsu[tid] = sel.h_su_preq[idx];
        }
        if (m_sub <= 2) {
            // CTA-uniform fast path (m_sub in {1, 2}): load full 512 int8 ONCE outside tile loop (0 HBM reloads!).
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int r_ld = tid >> 7;
            const int c_ld = tid & 127;
            if (r_ld == 0 || m_sub == 2) {
                const int row_idx = sel.base_off + int((d_sub >> (r_ld * 8)) & 0xFFu);
                sh_u.sh[tid] = sel.h_u32_preq[size_t(row_idx) * 128u + size_t(c_ld)];
            }
            __syncthreads();
        }

#pragma unroll 1
        for (int tile = 0; tile < 2; ++tile) {
            HERD_KEEP_REG_1(tile);
            const uint4* wp;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp = reinterpret_cast<const uint4*>(sel.d_ptr0)
                   + size_t(int(blockIdx.x) * 2 + tile) * 4u * 256u + size_t(tid);
            }
            const int k4_l = tid & 3;

            if (m_sub <= 2) {
                unsigned int a0 = 0u, a1 = 0u;
                uint4 w0 = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    const uint4 w0_next = (kt < 3) ? wp[size_t(kt + 1) * 256u]
                                                   : make_uint4(0u, 0u, 0u, 0u);
                    const int ko = kt * 32 + k4_l;
                    if (m_sub == 1) dp_u4_r1(w0, sh_u.sh + ko, a0);
                    else dp_u4_r2(w0, sh_u.sh + ko, a0, a1);
                    w0 = w0_next;
                }
                a0 = u4_reduce4_u32_smem128(a0, s_red);
                if (m_sub == 2) a1 = u4_reduce4_u32_smem128(a1, s_red);

                // Write directly from registers without clobbering sh_u.sh -> tile 1 reuses sh_u.sh with 0 barriers!
                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

                    const int dst0 = int(ep_d & 0xFFu);
                    const int32_t sd0 = int32_t(a0 - wds7_0 - (s_hsu[0] << 3) + (512u << 10));
                    out_base[size_t(dst0) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * s_hsc[0]);
                    if (m_sub == 2) {
                        const int dst1 = int((ep_d >> 8) & 0xFFu);
                        const int32_t sd1 = int32_t(a1 - wds7_0 - (s_hsu[1] << 3) + (512u << 10));
                        out_base[size_t(dst1) * size_t(ep_n_embd) + size_t(r0)] = float(sd1) * (wds_c0 * s_hsc[1]);
                    }
                }
            } else {
                unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
                for (int kp = 0; kp < 2; ++kp) {
                    {
                        HERD_MOE_R16_SEL_REF(s_sel);
                        const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                        const int r_ld = tid >> 6;
                        const int c_ld = tid & 63;
                        const int r_safe = (r_ld < m_sub) ? r_ld : 0;
                        const int row_idx = sel.base_off + int((d_sub >> (r_safe * 8)) & 0xFFu);
                        sh_u.sh[tid] = sel.h_u32_preq[size_t(row_idx) * 128u + size_t(kp * 64 + c_ld)];
                    }
                    __syncthreads();

                    uint4 w0 = wp[size_t(kp * 2) * 256u];
#pragma unroll 1
                    for (int kt = 0; kt < 2; ++kt) {
                        const uint4 w0_next = (kt == 0) ? wp[size_t(kp * 2 + 1) * 256u]
                                                        : make_uint4(0u, 0u, 0u, 0u);
                        const int ko = kt * 32 + k4_l;
                        dp_u4_r4(w0, sh_u.sh + ko, a0, a1, a2, a3);
                        w0 = w0_next;
                    }
                    if (kp == 0) __syncthreads();
                }

                a0 = u4_reduce4_u32_smem128(a0, s_red);
                a1 = u4_reduce4_u32_smem128(a1, s_red);
                a2 = u4_reduce4_u32_smem128(a2, s_red);
                if (m_sub > 3) a3 = u4_reduce4_u32_smem128(a3, s_red);

                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    sh_u.ep_a[0 * 64 + col64] = a0;
                    sh_u.ep_a[1 * 64 + col64] = a1;
                    sh_u.ep_a[2 * 64 + col64] = a2;
                    if (m_sub > 3) sh_u.ep_a[3 * 64 + col64] = a3;

                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

#pragma unroll 1
                    for (int j = 0; j < m_sub; ++j) {
                        const int dst_idx = int((ep_d >> (j * 8)) & 0xFFu);
                        const unsigned int acc = sh_u.ep_a[j * 64 + col64];
                        const uint32_t hsu = s_hsu[j];
                        const float hsc = s_hsc[j];
                        const int32_t sd0 = int32_t(acc - wds7_0 - (hsu << 3) + (512u << 10));
                        out_base[size_t(dst_idx) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
                    }
                }
                if (tile == 0) __syncthreads();
            }
        }
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu/ep_a before next chunk!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

// ============================================================================
// Wave X41-C1: Parallel 1-Pass R=16 SubR=4 Pre-Quantized U4 DOWN Kernel (0 HBM reloads, 2 barriers)
//   - Leaves legacy subr4 DOWN untouched to preserve x37b <=1800 B SMEM lock.
//   - Keeps sh_u.sh[4*128] (2,048 B) strictly disjoint from U4Red128Smem s_red (512 B);
//     total raw SMEM = 2,704 B <= 2,752 B (< 3,072 B 4-Cluster cliff), 0-shfl, 0-atomic, strict 0-ULP.
// ============================================================================
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel(const void* const* __restrict__ d_slots_layer,
                                                             const int32_t* __restrict__ d_ids,
                                                             float* __restrict__ d_buf,
                                                             size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                             int n_embd, int n, int rr,
                                                             const uint8_t* __restrict__ sh_down_base,
                                                             size_t sh_d_sc_off, size_t sh_d_su_off,
                                                             float* __restrict__ sh_out, float sh_d_scale,
                                                             const uint32_t* __restrict__ h_u32_preq,
                                                             const float* __restrict__ h_sc_preq,
                                                             const uint32_t* __restrict__ h_su_preq) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 128]; // 4 rows x 128 u32 = 2,048 B (1-pass full 512 int8!)
        int32_t ids[kMaxSlots];   // 512 B
    } sh_u;
    alignas(8) __shared__ struct {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        const uint32_t* h_u32_preq;
        const float* h_sc_preq;
        const uint32_t* h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
    } s_sel;
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh_u) + sizeof(s_sel) + sizeof(s_hsc) + sizeof(s_hsu) + sizeof(U4Red128Smem) <= 2752u,
                  "DOWN R16 SubR4 1-pass SMEM must stay <= 2752 B");

    if (!is_sh) {
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 4;
        cnt = min(4, n - r0);
        if (cnt <= 0) return;
        for (int j = 0; j < cnt; ++j) {
            u4_r16_pack_put(dst_lo, dst_hi, j, uint32_t(r0 + j));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = sh_u.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(tn * 8 + s));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    if (tid == 0) {
        s_sel.wd_sc = reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = is_sh ? sh_out : d_buf;
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = h_u32_preq;
        s_sel.h_sc_preq = h_sc_preq;
        s_sel.h_su_preq = h_su_preq;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
    }
    __syncthreads();

    auto dp_u4_r1 = [](const uint4& w, const uint32_t* xp, unsigned int& a0) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };
    auto dp_u4_r4_128 = [](const uint4& w, const uint32_t* xp,
                           unsigned int& a0, unsigned int& a1,
                           unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[0 * 128 + off],     a0);
            a0 = __dp4a(hi, xp[0 * 128 + off + 4], a0);
            a1 = __dp4a(lo, xp[1 * 128 + off],     a1);
            a1 = __dp4a(hi, xp[1 * 128 + off + 4], a1);
            a2 = __dp4a(lo, xp[2 * 128 + off],     a2);
            a2 = __dp4a(hi, xp[2 * 128 + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * 128 + off],     a3);
            a3 = __dp4a(hi, xp[3 * 128 + off + 4], a3);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);

        if (tid < m_sub) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int idx = sel.base_off + int((d_sub >> (tid * 8)) & 0xFFu);
            s_hsc[tid] = sel.h_sc_preq[idx];
            s_hsu[tid] = sel.h_su_preq[idx];
        }
        // 1-Pass full 512 int8 load ONCE outside tile loop for ALL m_sub in [1..4] (0 HBM reloads!).
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t d_sub = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
            const int r_ld = tid >> 7;
            const int c_ld = tid & 127;
            if (r_ld < m_sub) {
                const int row01 = sel.base_off + int((d_sub >> (r_ld * 8)) & 0xFFu);
                sh_u.sh[r_ld * 128 + c_ld] = sel.h_u32_preq[size_t(row01) * 128u + size_t(c_ld)];
            }
            if (r_ld + 2 < m_sub) {
                const int r23 = r_ld + 2;
                const int row23 = sel.base_off + int((d_sub >> (r23 * 8)) & 0xFFu);
                sh_u.sh[r23 * 128 + c_ld] = sel.h_u32_preq[size_t(row23) * 128u + size_t(c_ld)];
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
            HERD_KEEP_REG_1(tile);
            asm volatile("" : "+R"(tid));
#endif
            const uint4* wp;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp = reinterpret_cast<const uint4*>(sel.d_ptr0)
                   + size_t(int(blockIdx.x) * 2 + tile) * 4u * 256u + size_t(tid);
            }
            const int k4_l = tid & 3;

            if (m_sub <= 2) {
                unsigned int a0 = 0u, a1 = 0u;
                uint4 w0 = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    const uint4 w0_next = (kt < 3) ? wp[size_t(kt + 1) * 256u]
                                                   : make_uint4(0u, 0u, 0u, 0u);
                    const int ko = kt * 32 + k4_l;
                    if (m_sub == 1) dp_u4_r1(w0, sh_u.sh + ko, a0);
                    else dp_u4_r2(w0, sh_u.sh + ko, a0, a1);
                    w0 = w0_next;
                }
                a0 = u4_reduce4_u32_smem128(a0, s_red);
                if (m_sub == 2) a1 = u4_reduce4_u32_smem128(a1, s_red);

                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

                    const int dst0 = int(ep_d & 0xFFu);
                    const int32_t sd0 = int32_t(a0 - wds7_0 - (s_hsu[0] << 3) + (512u << 10));
                    out_base[size_t(dst0) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * s_hsc[0]);
                    if (m_sub == 2) {
                        const int dst1 = int((ep_d >> 8) & 0xFFu);
                        const int32_t sd1 = int32_t(a1 - wds7_0 - (s_hsu[1] << 3) + (512u << 10));
                        out_base[size_t(dst1) * size_t(ep_n_embd) + size_t(r0)] = float(sd1) * (wds_c0 * s_hsc[1]);
                    }
                }
            } else {
                unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(kt) :: "memory");
#endif
                    const uint4 w0 = wp[size_t(kt) * 256u];
                    const int ko = kt * 32 + k4_l;
                    dp_u4_r4_128(w0, sh_u.sh + ko, a0, a1, a2, a3);
                }

                a0 = u4_reduce4_u32_smem128(a0, s_red);
                a1 = u4_reduce4_u32_smem128(a1, s_red);
                a2 = u4_reduce4_u32_smem128(a2, s_red);
                if (m_sub > 3) a3 = u4_reduce4_u32_smem128(a3, s_red);

                // Direct register epilogue without touching sh_u.sh -> tile 1 reuses sh_u.sh with 0 reloads!
                if (k4_l == 0) {
                    const int col64 = tid >> 2;
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t ep_d = u4_r16_pack_get32(sel.dst_lo, sel.dst_hi, off);
                    float* out_base = sel.out_base;
                    const float d_oscale = sel.d_oscale;
                    const float* wd_sc = sel.wd_sc;
                    const uint32_t* wd_sum = sel.wd_sum;
                    const int ep_n_embd = sel.n_embd;
                    const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + col64;
                    const uint32_t wds7_0 = wd_sum[r0] << 7;
                    const float wds_c0 = wd_sc[r0] * d_oscale;

                    const int dst0 = int(ep_d & 0xFFu);
                    const int32_t sd0 = int32_t(a0 - wds7_0 - (s_hsu[0] << 3) + (512u << 10));
                    out_base[size_t(dst0) * size_t(ep_n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * s_hsc[0]);

                    const int dst1 = int((ep_d >> 8) & 0xFFu);
                    const int32_t sd1 = int32_t(a1 - wds7_0 - (s_hsu[1] << 3) + (512u << 10));
                    out_base[size_t(dst1) * size_t(ep_n_embd) + size_t(r0)] = float(sd1) * (wds_c0 * s_hsc[1]);

                    const int dst2 = int((ep_d >> 16) & 0xFFu);
                    const int32_t sd2 = int32_t(a2 - wds7_0 - (s_hsu[2] << 3) + (512u << 10));
                    out_base[size_t(dst2) * size_t(ep_n_embd) + size_t(r0)] = float(sd2) * (wds_c0 * s_hsc[2]);

                    if (m_sub > 3) {
                        const int dst3 = int((ep_d >> 24) & 0xFFu);
                        const int32_t sd3 = int32_t(a3 - wds7_0 - (s_hsu[3] << 3) + (512u << 10));
                        out_base[size_t(dst3) * size_t(ep_n_embd) + size_t(r0)] = float(sd3) * (wds_c0 * s_hsc[3]);
                    }
                }
            }
        }
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: finish reading sh_u.sh/s_hsc/s_hsu before next chunk loads!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

// ============================================================================
// Wave X36-B: Compact LPT Plan Consumers for R=16 SubR=2 Backend (n in [9..16], rr <= 128)
//   - Duplicate slots exit via `if (cnt <= 0) return;` BEFORE any SMEM write or __syncthreads().
//   - Active slots skip d_ids -> sm.ids copy + O(rr) scan + initial barrier; strict 0-ULP vs legacy R16.
// ============================================================================
template <bool HAS_SHARED, bool SPLIT_PROJ = true, bool PREFETCH_W = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const ImmaCompactDedupPlan128* __restrict__ plan,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        if (cnt <= 0) return;
        u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(r0));
        u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(r0));
        if (cnt >= 2) {
            u4_r16_pack_put(dst_lo, dst_hi, 1, uint32_t(r0 + 1));
            u4_r16_pack_put(tok_lo, tok_hi, 1, uint32_t(r0 + 1));
        }
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_lo = plan->dst_lo[a];
        dst_hi = plan->dst_hi[a];
        tok_lo = plan->tok_lo[a];
        tok_hi = plan->tok_hi[a];
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float* out_base;
        const uint32_t* x_u32;
        const float* x_scales;
        const uint32_t* x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
    } s_sel;
    static_assert(sizeof(sm) + sizeof(s_sel) <= 2240u,
                  "GU R16 Plan SMEM must stay <= 2240 B (<3072 B 4-Cluster cliff)");

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* const wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    const uint4* const wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    const int ko_base = kt_beg * 32 + k4_0;

    if (tid == 0) {
        s_sel.wg_sc = reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.out_base = is_sh ? sh_h_buf : h_buf;
        s_sel.x_u32 = x_u32;
        s_sel.x_scales = x_scales;
        s_sel.x_sums = x_sums;
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        if constexpr (PREFETCH_W && SPLIT_PROJ) {
            asm volatile("" ::: "memory");
        }
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&]() -> uint32_t {
            HERD_MOE_R16_SEL_REF(s_sel);
            return u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_sel);
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[tid];
                if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        const uint4* wg_it = wgp;
        const uint4* wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                if constexpr (PREFETCH_W && SPLIT_PROJ) {
                    uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                    if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }
                    else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }
                    dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                    g = g_next;
                } else {
                    dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                    if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                    else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                    if constexpr (!SPLIT_PROJ) {
                        asm volatile("" ::: "memory");
                        dp_u4_r2(u, sm.sx + ko, au.v0, au.v1, has1);
                        if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                        else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                    }
                }
            }
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    HERD_MOE_R16_SEL_REF(s_sel);
                    const uint32_t* x_cur = sel.x_u32;
                    const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                    sm.sx[tid] = x0[256 + tid];
                    if (has1) {
                        const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                        sm.sx[256 + tid] = x1[256 + tid];
                    }
                } else {
                    sm.sx[tid] = q0_hi;
                    if (has1) sm.sx[256 + tid] = q1_hi;
                }
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                    ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                                const ImmaCompactDedupPlan128* __restrict__ plan,
                                                                const float* __restrict__ h_buf,
                                                                float* __restrict__ d_buf,
                                                                size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                                int n_embd, int n, int rr,
                                                                const uint8_t* __restrict__ sh_down_base,
                                                                size_t sh_d_sc_off, size_t sh_d_su_off,
                                                                const float* __restrict__ sh_h_buf,
                                                                float* __restrict__ sh_out, float sh_d_scale,
                                                                const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                                const float* __restrict__ h_sc_preq = nullptr,
                                                                const uint32_t* __restrict__ h_su_preq = nullptr) {
    constexpr int kSubR = 2;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        if (cnt <= 0) return;
        u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(r0));
        if (cnt >= 2) u4_r16_pack_put(dst_lo, dst_hi, 1, uint32_t(r0 + 1));
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_lo = plan->dst_lo[a];
        dst_hi = plan->dst_hi[a];
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __shared__ uint32_t sh[kSubR * 128];
    alignas(8) __shared__ struct {
        const float* h_base;
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        const uint32_t* h_u32_preq;
        const float* h_sc_preq;
        const uint32_t* h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
    } s_sel;
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh) + sizeof(s_sel) + 80u + sizeof(U4Red128Smem) <= 1800u,
                  "DOWN R16 Plan SMEM must stay <= 1800 B");

    const int b64_0 = bx * 2;
    const uint4* const wp0 = SERIAL_TILE ? nullptr
                                         : (reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    const uint4* const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    if (tid == 0) {
        s_sel.h_base = is_sh ? sh_h_buf : h_buf;
        s_sel.wd_sc = reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = is_sh ? sh_out : d_buf;
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = h_u32_preq;
        s_sel.h_sc_preq = h_sc_preq;
        s_sel.h_su_preq = h_su_preq;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint32_t d_sub;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                d_sub = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
            }
            if constexpr (PREQUANT_H) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int base_off = sel.base_off;
                const uint32_t* hu_p = sel.h_u32_preq;
                const float* hs_p = sel.h_sc_preq;
                const uint32_t* hsu_p = sel.h_su_preq;
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if (tid == 0) {
                    s_hsc[0] = hs_p[idx0];
                    s_hsu[0] = hsu_p[idx0];
                    if (has1) {
                        s_hsc[1] = hs_p[idx1];
                        s_hsu[1] = hsu_p[idx1];
                    }
                }
            } else {
                HERD_MOE_R16_SEL_REF(s_sel);
                const float* h_base = sel.h_base;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t_smem128(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                    return PairAcc{};
                }
            }();
            const uint4* wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp_cur = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            const uint4* wp = wp_cur + size_t(tile) * 4u * 256u;
            const uint4* wp1_it = wp1;
            const int k4_l = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + k4_l;
                const uint4 w0_next = (kt + 1 < 4) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    const uint4 w1_next = (kt + 1 < 4) ? wp1_it[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1);
                    w1 = w1_next;
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    __syncthreads();
                    sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
            }

            if (k4_l == 0) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                float* out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                const float* wd_sc = sel.wd_sc;
                const uint32_t* wd_sum = sel.wd_sum;
                const int ep_n_embd = sel.n_embd;
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + (512u << 10));
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}


#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// ============================================================================
// Wave R16-B: HIP-Only R=16 PerGroup32 H Fused MoE Dedup Kernels (SUB_R in {2, 4}, sh_n_ff in {256, 512})
//   - GU R16 Per32 fuses Wave32 2-barrier per-32-dim quant directly into h_u32/h_sc/h_bi (0 extra LDS).
//   - Down R16 Per32 consumes per-32 quantized H with branchless Tag1/Tag2/Tag4 dp_u4_per32_exact<M>,
//     eliminating all 41x imma_u4_quant_h512_batch_kernel launches and 11.5 MiB/step h_buf FP32 traffic.
//   - Preserves Wave R15-B 0-LDS/0-barrier scalar eid<0 early-exit and HERD_GLOBAL_PTR 0-flat access.
// ============================================================================
template <bool HAS_SHARED, bool SPLIT_PROJ = false, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    uint32_t* __restrict__ h_u32_out,
    float* __restrict__ h_sc_out,
    int32_t* __restrict__ h_bi_out,
    size_t gate_off, size_t up_off,
    size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float sh_clamp, float sh_g_scale, float sh_u_scale,
    int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kSxWords = SUB_R * 256;
    constexpr int kMaxSlots = 128;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) >> ((sh_n_ff == 256) ? (kSubR == 4 ? 3 : 2) : (kSubR == 4 ? 2 : 1))) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = is_sh ? (sh_n_ff == 256 ? (b32 & 7) : b32) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        int32_t ids[kMaxSlots];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
            float hf[kSubR][32];
        } ep;
    } sm;
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wg_sc;
        HERD_GLOBAL_PTR(const uint32_t) wg_sum;
        HERD_GLOBAL_PTR(const float) wu_sc;
        HERD_GLOBAL_PTR(const uint32_t) wu_sum;
        HERD_GLOBAL_PTR(uint32_t) h_u32_out;
        HERD_GLOBAL_PTR(float) h_sc_out;
        HERD_GLOBAL_PTR(int32_t) h_bi_out;
        HERD_GLOBAL_PTR(const uint32_t) x_u32;
        HERD_GLOBAL_PTR(const float) x_scales;
        HERD_GLOBAL_PTR(const uint32_t) x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
        int base_off;
        int b32_eff;
    } s_sel;
    static_assert(sizeof(sm) + sizeof(s_sel) <= ((SUB_R == 2) ? 2304u : 4544u),
                  "GU R16 Per32 SMEM must stay <= 2304 B (SUB_R=2) / <= 4544 B (SUB_R=4)");

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier.
    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;

    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) {
            u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
            u4_r16_pack_put(tok_lo, tok_hi, i, uint32_t(r0 + i));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sm.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sm.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sm.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        u4_r16_pack_put(tok_lo, tok_hi, cnt, uint32_t(tn));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;

    __syncthreads();
    if (tid == 0) {
        s_sel.wg_sc = HERD_AS_GLOBAL(const float, g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = HERD_AS_GLOBAL(const uint32_t, g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = HERD_AS_GLOBAL(const float, u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = HERD_AS_GLOBAL(const uint32_t, u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.h_u32_out = HERD_AS_GLOBAL(uint32_t, h_u32_out);
        s_sel.h_sc_out = HERD_AS_GLOBAL(float, h_sc_out);
        s_sel.h_bi_out = HERD_AS_GLOBAL(int32_t, h_bi_out);
        s_sel.x_u32 = HERD_AS_GLOBAL(const uint32_t, x_u32);
        s_sel.x_scales = HERD_AS_GLOBAL(const float, x_scales);
        s_sel.x_sums = HERD_AS_GLOBAL(const uint32_t, x_sums);
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
        s_sel.base_off = is_sh ? rr : 0;
        s_sel.b32_eff = b32_eff;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        const bool has2 = (SUB_R == 4) && (m_sub >= 3);
        const bool has3 = (SUB_R == 4) && (m_sub >= 4);
        auto load_sx_half = [&](int x_off) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const uint32_t t_sub = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
            HERD_GLOBAL_PTR(const uint32_t) x_cur = sel.x_u32;
            HERD_GLOBAL_PTR(const uint32_t) x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[x_off + tid];
            if (has1) {
                HERD_GLOBAL_PTR(const uint32_t) x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[x_off + tid];
            }
            if constexpr (SUB_R == 4) {
                if (has2) {
                    const uint32_t t_sub2 = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2);
                    HERD_GLOBAL_PTR(const uint32_t) x2 = x_cur + size_t(t_sub2 & 0xFFu) * 512u;
                    sm.sx[512 + tid] = x2[x_off + tid];
                    if (has3) {
                        HERD_GLOBAL_PTR(const uint32_t) x3 = x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u;
                        sm.sx[768 + tid] = x3[x_off + tid];
                    }
                }
            }
        };
        load_sx_half(0);
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct QuadAcc { unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; };
                return QuadAcc{};
            }
        }();
        HERD_GLOBAL_PTR(const uint4) wg_it;
        HERD_GLOBAL_PTR(const uint4) wu_it = nullptr;
        const int half_k = tid >> 7;
        const int kt_beg = SPLIT_PROJ ? 0 : (half_k * 4);
        const int ko_base = kt_beg * 32 + (tid & 3);
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            const int bx_it = sel.b32_eff;
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it) + size_t(kt_beg) * 256u;
            wg_it = HERD_AS_GLOBAL(const uint4, (SPLIT_PROJ && half_k == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
            if constexpr (!SPLIT_PROJ) {
                wu_it = HERD_AS_GLOBAL(const uint4, sel.u_ptr0) + wb_it;
            }
        }
        uint4 g = wg_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            auto run_k = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                auto dp_u4 = [&](const uint4& w, const uint32_t* xp,
                                 unsigned int& a0, unsigned int& a1,
                                 unsigned int& a2, unsigned int& a3) {
                    if constexpr (M == 1) dp_u4_exact<1, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                    else if constexpr (M == 2) dp_u4_exact<2, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                    else dp_u4_exact<4, 256, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                };
#pragma unroll 1
                for (int k = 0; k < kTiles; ++k) {
                    const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                    const bool has_next_w = (k + 1 < kTiles) || (pass == 0);
                    const size_t w_step = (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                    if constexpr (SPLIT_PROJ) {
                        uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                        if (has_next_w) {
                            wg_it += w_step;
                            g_next = wg_it[0];
                        }
                        dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                        g = g_next;
                    } else {
                        // 1-deep G/U interleave: overlaps global_load_dwordx4 while keeping only 2 uint4s live.
                        const uint4 u = wu_it[0];
                        dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                        if (has_next_w) {
                            wg_it += w_step;
                            g = wg_it[0];
                            wu_it += w_step;
                        }
                        dp_u4(u, sm.sx + ko, au.v0, au.v1, au.v2, au.v3);
                    }
                }
            };
            if constexpr (SUB_R == 4) {
                if (has2) run_k(Tag4{});
                else if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            } else {
                if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            }
            if (pass == 0) {
                __syncthreads();
                load_sx_half(256);
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            if constexpr (SUB_R == 4) {
                if (has2) u4_reduce4_u32_pair_smem(ag2, ag3, sm.sx);
            }
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
            if constexpr (SUB_R == 4) {
                if (has2) u4_reduce4_u32_pair_smem(ag2, au.v2, sm.sx);
                if (has3) u4_reduce4_u32_pair_smem(ag3, au.v3, sm.sx);
            }
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.ep.sp_g[col] = ag0;
                    sm.ep.sp_u[col] = au.v0;
                } else {
                    sm.ep.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.ep.sp_g[32 + col] = ag1;
                        sm.ep.sp_u[32 + col] = au.v1;
                    } else {
                        sm.ep.sp_u[32 + col] = ag1;
                    }
                }
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.ep.sp_g[64 + col] = ag2;
                            sm.ep.sp_u[64 + col] = au.v2;
                        } else {
                            sm.ep.sp_u[64 + col] = ag2;
                        }
                    }
                    if (has3) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.ep.sp_g[96 + col] = ag3;
                            sm.ep.sp_u[96 + col] = au.v3;
                        } else {
                            sm.ep.sp_u[96 + col] = ag3;
                        }
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                uint32_t wgs7, wus7, ep_t;
                uint32_t ep_t2 = 0u;
                float wgs_c, wus_c, cl;
                int row;
                HERD_GLOBAL_PTR(const uint32_t) x_sums_ep;
                HERD_GLOBAL_PTR(const float) x_scales_ep;
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    row = sel.b32_eff * 32 + col;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
                    if constexpr (SUB_R == 4) {
                        if (has2) ep_t2 = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2);
                    }
                    cl = sel.cl;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                }

                auto eval_swiglu = [&](int tk, unsigned int dg, unsigned int du) -> float {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                // Disjoint sm.ep.hf write: 0 WAR vs sm.ep.sp_g/sp_u, saves 1 barrier & v0..v3 VGPRs.
                if constexpr (SPLIT_PROJ) {
                    sm.ep.hf[0][col] = eval_swiglu(int(ep_t & 0xFFu), ag0, sm.ep.sp_u[col]);
                    if (has1) sm.ep.hf[1][col] = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1, sm.ep.sp_u[32 + col]);
                    if constexpr (SUB_R == 4) {
                        if (has2) sm.ep.hf[2][col] = eval_swiglu(int(ep_t2 & 0xFFu), ag2, sm.ep.sp_u[64 + col]);
                        if (has3) sm.ep.hf[3][col] = eval_swiglu(int((ep_t2 >> 8) & 0xFFu), ag3, sm.ep.sp_u[96 + col]);
                    }
                } else {
                    sm.ep.hf[0][col] = eval_swiglu(int(ep_t & 0xFFu),
                                                   ag0 + sm.ep.sp_g[col], au.v0 + sm.ep.sp_u[col]);
                    if (has1) {
                        sm.ep.hf[1][col] = eval_swiglu(int((ep_t >> 8) & 0xFFu),
                                                       ag1 + sm.ep.sp_g[32 + col], au.v1 + sm.ep.sp_u[32 + col]);
                    }
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            sm.ep.hf[2][col] = eval_swiglu(int(ep_t2 & 0xFFu),
                                                           ag2 + sm.ep.sp_g[64 + col], au.v2 + sm.ep.sp_u[64 + col]);
                        }
                        if (has3) {
                            sm.ep.hf[3][col] = eval_swiglu(int((ep_t2 >> 8) & 0xFFu),
                                                           ag3 + sm.ep.sp_g[96 + col], au.v3 + sm.ep.sp_u[96 + col]);
                        }
                    }
                }
            }
            __syncthreads();

            if (tid < m_sub * 32) {
                const int mi = tid >> 5;
                const int lane = tid & 31;
                const float v = sm.ep.hf[mi][lane];
                float am = fabsf(v);
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

                uint32_t q = 128u;
                if (am > 0.0f) {
                    const int qi = max(-127, min(127, __float2int_rn(v * (127.0f / am))));
                    q = uint32_t(qi + 128);
                }
                const uint32_t b0 = q;
                const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
                const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
                const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b1, 2);

                uint32_t hsu_g = q;
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 1);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 2);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 4);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 8);
                hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 16);

                HERD_MOE_R16_SEL_REF(s_sel);
                const int idx_abs = off + mi;
                const uint32_t pair16 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, idx_abs & ~1);
                const int dst_idx = int((pair16 >> ((idx_abs & 1) * 8)) & 0xFFu);
                const int slot = sel.base_off + dst_idx;
                const int g_idx = sel.b32_eff;
                if ((lane & 3) == 0) {
                    const uint32_t qword = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    sel.h_u32_out[size_t(slot) * 128u + size_t(g_idx) * 8u + size_t(lane >> 2)] = qword;
                }
                if (lane == 0) {
                    sel.h_sc_out[size_t(slot) * 16u + size_t(g_idx)] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    sel.h_bi_out[size_t(slot) * 16u + size_t(g_idx)] = int32_t(32768u - (hsu_g << 3));
                }
            }
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading sm.ep before next chunk writes sm.sx!
        if (off + kSubR < cnt_cur) __syncthreads();
    }
}

// Wave R16-B: Compile-time branchless PerGroup32 U4 dot-product helper for R16 Down (0 memory clobbers).
// Branchless bi_mask avoids s_and_saveexec CFG splits; DUAL_TILE fuses w0/w1 per group (halving LDS reads)
// and __builtin_amdgcn_sched_barrier(0) recycles ds_read VGPRs immediately to hold <= 64 VGPR.
template <int M, int SUB_R, bool DUAL_TILE = false>
__device__ __forceinline__ void dp_u4_per32_exact(const uint4& w0, const uint4& w1,
                                                  const uint32_t* xp,
                                                  const float (&s_hsc)[SUB_R][16],
                                                  const int32_t (&s_hbi)[SUB_R][16],
                                                  int g_base, int lane_k4,
                                                  float& f0, float& f1, float& f2, float& f3,
                                                  float& g0, float& g1, float& g2, float& g3) {
    static_assert(M == 1 || M == 2 || M == 4);
    const uint32_t bi_mask = (lane_k4 == 0) ? 0xFFFFFFFFu : 0u;
    auto sched_fence = [&]() {
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    };
    auto step_w = [&](uint32_t ww0, uint32_t ww1, int off, int g) {
        const uint32_t lo0 = ww0 & 0x0F0F0F0Fu;
        const uint32_t hi0 = (ww0 >> 4) & 0x0F0F0F0Fu;
        uint32_t wsu_g0 = __dp4a(lo0, 0x01010101u, 0u);
        wsu_g0 = __dp4a(hi0, 0x01010101u, wsu_g0);
        const uint32_t wsu7_0 = wsu_g0 << 7;
        uint32_t lo1 = 0u, hi1 = 0u, wsu7_1 = 0u;
        if constexpr (DUAL_TILE) {
            lo1 = ww1 & 0x0F0F0F0Fu;
            hi1 = (ww1 >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g1 = __dp4a(lo1, 0x01010101u, 0u);
            wsu_g1 = __dp4a(hi1, 0x01010101u, wsu_g1);
            wsu7_1 = wsu_g1 << 7;
        }
        auto acc_row = [&](int row_idx, int row_off, float& dst0, float& dst1) {
            const uint32_t xlo = xp[row_off + off];
            const uint32_t xhi = xp[row_off + off + 4];
            const uint32_t bi = uint32_t(s_hbi[row_idx][g]) & bi_mask;
            const float hsc = s_hsc[row_idx][g];
            uint32_t d0 = __dp4a(lo0, xlo, 0u);
            d0 = __dp4a(hi0, xhi, d0);
            const int32_t c0 = int32_t((d0 - wsu7_0) + bi);
            dst0 = fmaf(float(c0), hsc, dst0);
            if constexpr (DUAL_TILE) {
                uint32_t d1 = __dp4a(lo1, xlo, 0u);
                d1 = __dp4a(hi1, xhi, d1);
                const int32_t c1 = int32_t((d1 - wsu7_1) + bi);
                dst1 = fmaf(float(c1), hsc, dst1);
            }
        };
        acc_row(0, 0, f0, g0);
        if constexpr (M >= 2) {
            acc_row(1, 128, f1, g1);
        }
        if constexpr (M >= 4) {
            sched_fence();
            acc_row(2, 256, f2, g2);
            acc_row(3, 384, f3, g3);
        }
        sched_fence();
    };
    if constexpr (DUAL_TILE) {
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const uint32_t ww0 = (s == 0) ? w0.x : ((s == 1) ? w0.y : ((s == 2) ? w0.z : w0.w));
            const uint32_t ww1 = (s == 0) ? w1.x : ((s == 1) ? w1.y : ((s == 2) ? w1.z : w1.w));
            step_w(ww0, ww1, s * 8, g_base + s);
        }
    } else {
        step_w(w0.x, 0u, 0, g_base + 0);
        step_w(w0.y, 0u, 8, g_base + 1);
        step_w(w0.z, 0u, 16, g_base + 2);
        step_w(w0.w, 0u, 24, g_base + 3);
    }
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ h_u32_in,
    const float* __restrict__ h_sc_in,
    const int32_t* __restrict__ h_bi_in,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base,
    size_t sh_d_sc_off,
    float* __restrict__ sh_out, float sh_d_scale,
    int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kMaxSlots = 128;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + kSubR - 1) / kSubR) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int k128_init = is_sh ? (sh_n_ff >> 7) : 4;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 128];
        int32_t ids[kMaxSlots];
    } sh_u;
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wd_sc;
        HERD_GLOBAL_PTR(float) out_base;
        const uint8_t* d_ptr0;
        HERD_GLOBAL_PTR(const uint32_t) h_u32_in;
        HERD_GLOBAL_PTR(const float) h_sc_in;
        HERD_GLOBAL_PTR(const int32_t) h_bi_in;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
        int k128;
    } s_sel;
    static_assert(sizeof(sh_u) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_sel) <= ((SUB_R == 2) ? 1408u : 2688u),
                  "DOWN R16 Per32 SMEM must stay <= 1408 B (SUB_R=2) / <= 2688 B (SUB_R=4)");

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier.
    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    if (is_sh) {
        const int r0 = by * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(da));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __syncthreads();
    if (tid == 0) {
        s_sel.wd_sc = HERD_AS_GLOBAL(const float, d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_out : d_buf);
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_in = HERD_AS_GLOBAL(const uint32_t, h_u32_in);
        s_sel.h_sc_in = HERD_AS_GLOBAL(const float, h_sc_in);
        s_sel.h_bi_in = HERD_AS_GLOBAL(const int32_t, h_bi_in);
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
        s_sel.k128 = k128_init;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };

    auto reduce4_f = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        int k128_cur = k128_init;
        {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
            k128_cur = sel.k128;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        const bool has2 = (SUB_R == 4) && (m_sub >= 3);
        const bool has3 = (SUB_R == 4) && (m_sub >= 4);
        {
            uint32_t d_sub = 0u, d_sub2 = 0u;
            HERD_MOE_R16_SEL_REF(s_sel);
            d_sub = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
            if constexpr (SUB_R == 4) {
                if (has2) d_sub2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
            }
            const int base_off = sel.base_off;
            HERD_GLOBAL_PTR(const uint32_t) hu_p = sel.h_u32_in;
            HERD_GLOBAL_PTR(const float) hs_p = sel.h_sc_in;
            HERD_GLOBAL_PTR(const int32_t) hb_p = sel.h_bi_in;
            const int w_words = k128_cur * 32;
            const int n_groups = k128_cur * 4;
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < w_words) {
                sh_u.sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1 && tid >= 128 && tid < 128 + w_words) {
                sh_u.sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < n_groups) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid >= 16 && tid < 16 + n_groups) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
            if constexpr (SUB_R == 4) {
                if (has2) {
                    const int idx2 = base_off + int(d_sub2 & 0xFFu);
                    const int idx3 = base_off + int((d_sub2 >> 8) & 0xFFu);
                    if (tid < w_words) {
                        sh_u.sh[256 + tid] = hu_p[size_t(idx2) * 128u + size_t(tid)];
                    } else if (has3 && tid >= 128 && tid < 128 + w_words) {
                        sh_u.sh[256 + tid] = hu_p[size_t(idx3) * 128u + size_t(tid - 128)];
                    }
                    if (tid < n_groups) {
                        s_hsc[2][tid] = hs_p[size_t(idx2) * 16u + size_t(tid)];
                        s_hbi[2][tid] = hb_p[size_t(idx2) * 16u + size_t(tid)];
                    } else if (tid >= 16 && tid < 16 + n_groups) {
                        const int g = tid - 16;
                        s_hsc[3][g] = has3 ? hs_p[size_t(idx3) * 16u + size_t(g)] : 0.0f;
                        s_hbi[3][g] = has3 ? hb_p[size_t(idx3) * 16u + size_t(g)] : 0;
                    }
                    if (!has3 && tid >= 128 && tid < 128 + w_words) {
                        sh_u.sh[256 + tid] = 0x80808080u;
                    }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
            float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
            HERD_GLOBAL_PTR(const uint4) wp_base;
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp_base = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                          size_t(int(blockIdx.x) * 2) * size_t(k128_cur) * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_base + size_t(tile) * size_t(k128_cur) * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = SERIAL_TILE ? nullptr : (wp_base + size_t(k128_cur) * 256u);
            const int lane_k4 = tid & 3;
            uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (SERIAL_TILE) w0 = wp[0];
            auto run_k = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                const uint4 zero_w = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
                for (int kt = 0; kt < k128_cur; ++kt) {
                    const int ko = kt * 32 + lane_k4;
                    const int g_base = kt * 4;
                    if constexpr (SERIAL_TILE) {
                        const int kt_next = (kt + 1 < k128_cur) ? (kt + 1) : kt;
                        const uint4 w0_next = wp[size_t(kt_next) * 256u];
                        dp_u4_per32_exact<M, SUB_R, false>(
                            w0, zero_w, sh_u.sh + ko, s_hsc, s_hbi, g_base, lane_k4,
                            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
                        w0 = w0_next;
                    } else {
                        const uint4 w0_c = wp[size_t(kt) * 256u];
                        const uint4 w1_c = wp1_it[size_t(kt) * 256u];
                        dp_u4_per32_exact<M, SUB_R, true>(
                            w0_c, w1_c, sh_u.sh + ko, s_hsc, s_hbi, g_base, lane_k4,
                            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
                    }
                }
            };
            if constexpr (SUB_R == 4) {
                if (has2) run_k(Tag4{});
                else if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            } else {
                if (has1) run_k(Tag2{});
                else run_k(Tag1{});
            }

            f0_0 = reduce4_f(f0_0);
            if (has1) f0_1 = reduce4_f(f0_1);
            if constexpr (SUB_R == 4) {
                if (has2) f0_2 = reduce4_f(f0_2);
                if (has3) f0_3 = reduce4_f(f0_3);
            }
            if constexpr (!SERIAL_TILE) {
                f1_0 = reduce4_f(f1_0);
                if (has1) f1_1 = reduce4_f(f1_1);
                if constexpr (SUB_R == 4) {
                    if (has2) f1_2 = reduce4_f(f1_2);
                    if (has3) f1_3 = reduce4_f(f1_3);
                }
            }

            if (lane_k4 == 0) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                uint32_t ep_d2 = 0u;
                if constexpr (SUB_R == 4) {
                    if (has2) ep_d2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                }
                HERD_GLOBAL_PTR(float) out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                HERD_GLOBAL_PTR(const float) wd_sc = sel.wd_sc;
                const int ep_n_embd = sel.n_embd;
                const int b64_ep = int(blockIdx.x) * 2;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, float acc0, float acc1) {
                    HERD_GLOBAL_PTR(float) out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = acc0 * wds_c0;
                    if constexpr (!SERIAL_TILE) {
                        out_r[r1] = acc1 * wds_c1;
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), f0_0, 0.0f);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), f0_1, 0.0f);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), f0_2, 0.0f);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), f0_3, 0.0f);
                    }
                } else {
                    emit_pair(int(ep_d & 0xFFu), f0_0, f1_0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), f0_1, f1_1);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), f0_2, f1_2);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), f0_3, f1_3);
                    }
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: K-loop finishes reading sh/s_hsc/s_hbi before next chunk!
        if (off + kSubR < cnt) __syncthreads();
    }
}
#endif // defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

