// ============================================================================
// Wave X12-B2: Compact LPT Plan Consumers for SubR=2 Backend (R in {4, 8})
//   - Empty duplicate slots exit via `if (cnt <= 0) return;` BEFORE any SMEM write or __syncthreads().
//   - Active slots skip d_ids -> s_ti copy + O(rr) scan + 2 initial barriers; 0-ULP vs legacy subr2.
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const ImmaCompactDedupPlan* __restrict__ plan,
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
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = plan->dst_pack[a];
        tok_pack = plan->tok_pack[a];
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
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
    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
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
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            int cnt;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 32u, "GU plan selected scratch must stay 128 B");
    auto& s_ti = s_ti_u.ids;

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp =
        HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup =
        SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                is_sh ? sh_h_buf : h_buf,
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                cnt,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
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
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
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
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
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
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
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
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = uint32_t((sel.dst_pack >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
#if defined(__MUSA_ARCH__)
                    HERD_KEEP_REG_2(ep_eid, ep_a);
#endif
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    out_base = ep_is_sh ? sh_h_buf : h_buf;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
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
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                               const ImmaCompactDedupPlan* __restrict__ plan,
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
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = plan->dst_pack[a];
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            const float* h_base;
            const float* wd_sc;
            const uint32_t* wd_sum;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_preq;
            const float* h_sc_preq;
            const uint32_t* h_su_preq;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 32u, "DOWN plan selected scratch must stay 128 B");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;

    const int b64_0 = bx * 2;
    HERD_GLOBAL_PTR(const uint4) const wp0 = SERIAL_TILE
        ? nullptr
        : (HERD_AS_GLOBAL(const uint4, d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    HERD_GLOBAL_PTR(const uint4) const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                is_sh ? sh_h_buf : h_buf,
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_preq,
                h_sc_preq,
                h_su_preq,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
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
        if constexpr (SERIAL_TILE) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint64_t dp_cur;
            const float* h_base;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                dp_cur = sel.dst_pack;
                h_base = sel.h_base;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                h_base = q_is_sh ? sh_h_buf : h_buf;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            if constexpr (PREQUANT_H) {
                int base_off;
                const uint32_t* hu_p;
                const float* hs_p;
                const uint32_t* hsu_p;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    base_off = sel.base_off;
                    hu_p = sel.h_u32_preq;
                    hs_p = sel.h_sc_preq;
                    hsu_p = sel.h_su_preq;
                } else {
                    base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                    hu_p = h_u32_preq;
                    hs_p = h_sc_preq;
                    hsu_p = h_su_preq;
                }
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
            HERD_GLOBAL_PTR(const uint4) wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_cur + size_t(tile) * 4u * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = wp1;
            const int k4 = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + k4;
                uint4 w0_next = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 1 < 4) w0_next = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    uint4 w1_next = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 1 < 4) w1_next = wp1_it[size_t(kt + 1) * 256u];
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

            if (k4 == 0) {
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                const uint32_t* wd_sum;
                int ep_n_embd = n_embd;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    wd_sum = sel.wd_sum;
                    ep_n_embd = sel.n_embd;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
#if defined(__MUSA_ARCH__)
                    HERD_KEEP_REG_2(ep_eid, ep_a);
#endif
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                    wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                }
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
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
#if defined(__MUSA_ARCH__)
                HERD_KEEP_REG_1(tile);
#endif
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave X10-B1: PerGroup32 MoE GU -> DOWN Fusion (R in {2, 4, 8}, 0 weight repack, 0 extra VRAM)
//   - GU emits 1 self-contained 32-elem group per CTA (b32 in [0..15]) directly into 64 KiB h_preq scratch:
//       h_u32[slot*128 + b32*8 + 0..7], h_sc[slot*16 + b32], h_bi[slot*16 + b32] = int32_t(32768 - (hsu_g << 3))
//     (+0 B SMEM via retired sm.p32 union, 0-shfl, 0-atomic, 0-LMEM, <=48 VGPR).
//   - DOWN aligns each step_w(w0.{x,y,z,w}) across k4 in [0..3] with exact 32-elem group g = kt*4 + {0..3},
//     computing on-the-fly wsu_g = __dp4a(lo/hi, 0x01010101u) without reading wd_sum, eliminating 40x/beat quant_h512_batch!
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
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
                                                    float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            float hf[kSubR][32];
            float hm[kSubR][8];
            uint32_t hsu[kSubR][8];
        } p32;
    } sm;
    static_assert(sizeof(sm) == kSxWords * sizeof(uint32_t), "GU per32 sm union must stay 2048 B");

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            const uint32_t* x_u32;
            const float* x_scales;
            const uint32_t* x_sums;
            const uint8_t* g_ptr0;
            const uint8_t* u_ptr0;
            uint32_t* h_u32_out;
            float* h_sc_out;
            int32_t* h_bi_out;
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            uint32_t cnt_base;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "GU per32 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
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

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* const wgp = SPLIT_PROJ ? nullptr : (reinterpret_cast<const uint4*>(g_ptr0) + w_base);
    const uint4* const wup = SPLIT_PROJ ? nullptr : (reinterpret_cast<const uint4*>(u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    __syncthreads();
    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                h_u32_out,
                h_sc_out,
                h_bi_out,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                uint32_t(cnt) | (uint32_t(is_sh ? rr : 0) << 16),
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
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
        asm volatile("" ::: "memory");
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        asm volatile("" ::: "memory");
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = int(sel.cnt_base & 0xFFFFu);
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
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
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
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
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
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

            float v0 = 0.0f;
            float v1 = 0.0f;
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_t;
                float wgs_c, wus_c, cl;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    const int ep_eid = s_ti[0];
                    const int ep_a = int(blockIdx.y);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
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

                if constexpr (SPLIT_PROJ) {
                    v0 = eval_swiglu(int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) v1 = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                } else {
                    v0 = eval_swiglu(int(ep_t & 0xFFu), ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) v1 = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                }
            }

            // Retire sm.sp reads before writing sm.p32 (same union, +0 B SMEM, 0 WAR!).
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                sm.p32.hf[0][col] = v0;
                if (has1) sm.p32.hf[1][col] = v1;
            }
            __syncthreads();

            const int n_q = has1 ? 16 : 8;
            if (tid < n_q) {
                const int mi = tid >> 3;
                const int w8 = tid & 7;
                const float* pf = &sm.p32.hf[mi][w8 * 4];
                sm.p32.hm[mi][w8] = fmaxf(fmaxf(fabsf(pf[0]), fabsf(pf[1])),
                                          fmaxf(fabsf(pf[2]), fabsf(pf[3])));
            }
            __syncthreads();

            if (tid < n_q) {
                const int mi = tid >> 3;
                const int w8 = tid & 7;
                const float* hm = sm.p32.hm[mi];
                const float amax = fmaxf(fmaxf(fmaxf(hm[0], hm[1]), fmaxf(hm[2], hm[3])),
                                         fmaxf(fmaxf(hm[4], hm[5]), fmaxf(hm[6], hm[7])));
                uint32_t qword = 0x80808080u;
                uint32_t lsum = 512u;
                if (amax > 0.0f) {
                    const float* pf = &sm.p32.hf[mi][w8 * 4];
                    lsum = 0u;
                    qword = u4_pack4_u8(float4{pf[0], pf[1], pf[2], pf[3]}, 127.0f / amax, lsum);
                }
                uint64_t dp_w;
                int base_w;
                uint32_t* hu_out = h_u32_out;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    dp_w = sel.dst_pack;
                    base_w = int(sel.cnt_base >> 16);
                    hu_out = sel.h_u32_out;
                } else {
                    dp_w = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    base_w = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                }
                const int slot = base_w + int((dp_w >> ((off + mi) * 8)) & 0xFFu);
                hu_out[size_t(slot) * 128u + size_t(int(blockIdx.x)) * 8u + size_t(w8)] = qword;
                sm.p32.hsu[mi][w8] = lsum;
            }
            __syncthreads();

            if (tid < (has1 ? 2 : 1)) {
                const int mi = tid;
                const float* hm = sm.p32.hm[mi];
                const float amax = fmaxf(fmaxf(fmaxf(hm[0], hm[1]), fmaxf(hm[2], hm[3])),
                                         fmaxf(fmaxf(hm[4], hm[5]), fmaxf(hm[6], hm[7])));
                const uint32_t* hs = sm.p32.hsu[mi];
                const uint32_t hsu_g = ((hs[0] + hs[1]) + (hs[2] + hs[3])) +
                                       ((hs[4] + hs[5]) + (hs[6] + hs[7]));
                uint64_t dp_w;
                int base_w;
                float* hsc_out = h_sc_out;
                int32_t* hbi_out = h_bi_out;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    dp_w = sel.dst_pack;
                    base_w = int(sel.cnt_base >> 16);
                    hsc_out = sel.h_sc_out;
                    hbi_out = sel.h_bi_out;
                } else {
                    dp_w = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    base_w = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                }
                const int slot = base_w + int((dp_w >> ((off + mi) * 8)) & 0xFFu);
                hsc_out[size_t(slot) * 16u + size_t(int(blockIdx.x))] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                hbi_out[size_t(slot) * 16u + size_t(int(blockIdx.x))] = int32_t(32768u - (hsu_g << 3));
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = int(sel.cnt_base & 0xFFFFu);
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading sm.p32 before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ h_u32_in,
                                                    const float* __restrict__ h_sc_in,
                                                    const int32_t* __restrict__ h_bi_in,
                                                    float* __restrict__ d_buf,
                                                    size_t down_off, size_t d_scales_off,
                                                    int n_embd, int n, int rr,
                                                    const uint8_t* __restrict__ sh_down_base,
                                                    size_t sh_d_sc_off,
                                                    float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wd_sc;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_in;
            const float* h_sc_in;
            const int32_t* h_bi_in;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "DOWN per32 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* const wp0 = SERIAL_TILE ? nullptr
                                         : (reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    const uint4* const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    __syncthreads();
    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_in,
                h_sc_in,
                h_bi_in,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_per32 = [&](const uint4& w, const uint32_t* xp, int g_base,
                           float& f0, float& f1, bool has1, int lane_k4) {
        auto step_w = [&](uint32_t ww, int off, int g) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g = __dp4a(lo, 0x01010101u, 0u);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t wsu7 = wsu_g << 7;
            uint32_t d0 = __dp4a(lo, xp[off], 0u);
            d0 = __dp4a(hi, xp[off + 4], d0);
            const int32_t c0 = int32_t(d0 - wsu7) + ((lane_k4 == 0) ? s_hbi[0][g] : 0);
            f0 = fmaf(float(c0), s_hsc[0][g], f0);
            if (has1) {
                uint32_t d1 = __dp4a(lo, xp[128 + off], 0u);
                d1 = __dp4a(hi, xp[128 + off + 4], d1);
                const int32_t c1 = int32_t(d1 - wsu7) + ((lane_k4 == 0) ? s_hbi[1][g] : 0);
                f1 = fmaf(float(c1), s_hsc[1][g], f1);
            }
        };
        step_w(w.x, 0, g_base + 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8, g_base + 1);
        asm volatile("" ::: "memory");
        step_w(w.z, 16, g_base + 2);
        asm volatile("" ::: "memory");
        step_w(w.w, 24, g_base + 3);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        {
            uint64_t dp_cur;
            int base_off;
            const uint32_t* hu_p;
            const float* hs_p;
            const int32_t* hb_p;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                dp_cur = sel.dst_pack;
                base_off = sel.base_off;
                hu_p = sel.h_u32_in;
                hs_p = sel.h_sc_in;
                hb_p = sel.h_bi_in;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                hu_p = h_u32_in;
                hs_p = h_sc_in;
                hb_p = h_bi_in;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1) {
                sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < 16) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid < 32) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            float a0_0 = 0.0f, a0_1 = 0.0f;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { float v0 = 0.0f, v1 = 0.0f; };
                    return PairAcc{};
                }
            }();
            const uint4* wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                wp_cur = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            const uint4* wp = wp_cur + size_t(tile) * 4u * 256u;
            const uint4* wp1_it = wp1;
            const int lane_k4 = tid & 3;
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + lane_k4;
                const int g_base = kt * 4;
                const uint4 w0 = wp[0];
                wp += 256u;
                dp_u4_per32(w0, sh + ko, g_base, a0_0, a0_1, has1, lane_k4);
                if constexpr (!SERIAL_TILE) {
                    const uint4 w1 = wp1_it[0];
                    wp1_it += 256u;
                    dp_u4_per32(w1, sh + ko, g_base, a1.v0, a1.v1, has1, lane_k4);
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    __syncthreads();
                    float* sh_f = reinterpret_cast<float*>(sh);
                    sh_f[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.f[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh_f[tid] + sh_f[tid + 1]) + (sh_f[tid + 2] + sh_f[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.f[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_f32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_f32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_f32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_f32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_f32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_f32_smem128(a1.v1, s_red);
            }

            if (lane_k4 == 0) {
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                int ep_n_embd = n_embd;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    ep_n_embd = sel.n_embd;
                } else {
                    const int ep_eid = s_ti[0];
                    const int ep_a = int(blockIdx.y);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                }
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, float acc0, float acc1) {
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = acc0 * wds_c0;
                    if constexpr (!SERIAL_TILE) {
                        out_r[r1] = acc1 * wds_c1;
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), a0_0, 0.0f);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), a0_1, 0.0f);
                } else {
                    emit_pair(int(ep_d & 0xFFu), a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
                HERD_KEEP_REG_1(tile);
#endif
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: K-loop/epilogue finishes reading sh/s_hsc/s_hbi before next chunk!
        if (off + kSubR < cnt) __syncthreads();
    }
}

// Wave X12-B1: 32-CTA/expert single-64-row-tile PerGroup32 MoE dedup Down kernel (0 SERIAL_TILE,
// 2 FP32 accumulators, 1,920/2,048 B SMEM, 0-shfl/0-atomic/0-LMEM, b2=544 CTAs=17.00 exact full waves).
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel(const void* const* __restrict__ d_slots_layer,
                                                  const int32_t* __restrict__ d_ids,
                                                  const uint32_t* __restrict__ h_u32_in,
                                                  const float* __restrict__ h_sc_in,
                                                  const int32_t* __restrict__ h_bi_in,
                                                  float* __restrict__ d_buf,
                                                  size_t down_off, size_t d_scales_off,
                                                  int n_embd, int n, int rr,
                                                  const uint8_t* __restrict__ sh_down_base,
                                                  size_t sh_d_sc_off,
                                                  float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int bx = int(blockIdx.x);
    const int b64 = bx;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wd_sc;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_in;
            const float* h_sc_in;
            const int32_t* h_bi_in;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "DOWN per32 r64 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __syncthreads();
    if (tid == 0) {
        s_ti_u.selected = {
            reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
            is_sh ? sh_out : d_buf,
            d_ptr0,
            h_u32_in,
            h_sc_in,
            h_bi_in,
            dst_pack,
            is_sh ? sh_d_scale : 1.0f,
            cnt,
            n_embd,
            is_sh ? rr : 0,
        };
    }
    __syncthreads();

    auto dp_u4_per32 = [&](const uint4& w, const uint32_t* xp, int g_base,
                           float& f0, float& f1, bool has1, int lane_k4) {
        auto step_w = [&](uint32_t ww, int off, int g) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g = __dp4a(lo, 0x01010101u, 0u);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t wsu7 = wsu_g << 7;
            uint32_t d0 = __dp4a(lo, xp[off], 0u);
            d0 = __dp4a(hi, xp[off + 4], d0);
            const int32_t c0 = int32_t(d0 - wsu7) + ((lane_k4 == 0) ? s_hbi[0][g] : 0);
            f0 = fmaf(float(c0), s_hsc[0][g], f0);
            if (has1) {
                uint32_t d1 = __dp4a(lo, xp[128 + off], 0u);
                d1 = __dp4a(hi, xp[128 + off + 4], d1);
                const int32_t c1 = int32_t(d1 - wsu7) + ((lane_k4 == 0) ? s_hbi[1][g] : 0);
                f1 = fmaf(float(c1), s_hsc[1][g], f1);
            }
        };
        step_w(w.x, 0, g_base + 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8, g_base + 1);
        asm volatile("" ::: "memory");
        step_w(w.z, 16, g_base + 2);
        asm volatile("" ::: "memory");
        step_w(w.w, 24, g_base + 3);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const uint64_t dp_cur = sel.dst_pack;
            const int base_off = sel.base_off;
            const uint32_t* hu_p = sel.h_u32_in;
            const float* hs_p = sel.h_sc_in;
            const int32_t* hb_p = sel.h_bi_in;
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1) {
                sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < 16) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid < 32) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
        }
        __syncthreads();

        float a0_0 = 0.0f, a0_1 = 0.0f;
        const uint4* wp;
        {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            wp = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                 size_t(b64) * 4u * 256u + size_t(tid);
        }
        const int lane_k4 = tid & 3;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int ko = kt * 32 + lane_k4;
            const int g_base = kt * 4;
            const uint4 w0 = wp[0];
            wp += 256u;
            dp_u4_per32(w0, sh + ko, g_base, a0_0, a0_1, has1, lane_k4);
        }

        __syncthreads();
        float* sh_f = reinterpret_cast<float*>(sh);
        sh_f[tid] = a0_0;
        if (has1 && (tid & 1) == 0) s_red.f[tid >> 1] = a0_1;
        __syncthreads();
        if ((tid & 3) == 0) a0_0 = (sh_f[tid] + sh_f[tid + 1]) + (sh_f[tid + 2] + sh_f[tid + 3]);
        if (has1) {
            if ((tid & 1) == 1) s_red.f[tid >> 1] += a0_1;
            __syncthreads();
            if ((tid & 3) == 0) a0_1 = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
        }

        if (lane_k4 == 0) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const uint64_t ep_dp = sel.dst_pack;
            float* const out_base = sel.out_base;
            const float d_oscale = sel.d_oscale;
            const float* const wd_sc = sel.wd_sc;
            const int ep_n_embd = sel.n_embd;
            const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
            const int r0 = b64 * 64 + (tid >> 2);
            const float wds_c0 = wd_sc[r0] * d_oscale;

            auto emit_row = [&](int dst_idx, float acc0) {
                float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                out_r[r0] = acc0 * wds_c0;
            };
            emit_row(int(ep_d & 0xFFu), a0_0);
            if (has1) emit_row(int((ep_d >> 8) & 0xFFu), a0_1);
        }
        // Note: When a next chunk exists (off + 2 < cnt_cur), has1 is strictly true and the convergent
        // __syncthreads() inside `if (has1)` already separates all sh/s_hsc/s_hbi reads from next chunk writes,
        // while s_red.f is separated by two syncs before its next write -> 0 WAR/RAW/WAW without an extra sync!
    }
}

// Wave M10-S3: Unified 64-row Full-Wave U4 MoE Dedup Down Kernel (R in {2, 4, 8}, 16 -> 32 CTAs/expert).
//   - Grid: (n_embd / 64, y_dn_r64) x 256T:
//       B=2 (n=2, rr=16, sh_slots=1): y=17 -> 32*17 =  544 CTAs = 17.00 exact waves (eliminates 17th-expert half-wave!)
//       B=4 (n=4, rr=32, sh_slots=2): y=34 -> 32*34 = 1088 CTAs = 34.00 exact waves
//       B=8 (n=8, rr=64, sh_slots=4): y=68 -> 32*68 = 2176 CTAs = 68.00 exact waves
//   - Single b64 = blockIdx.x (no wp1/a1_0/a1_1/r1), 2-deep weight ping-pong (w_cur/w_nxt),
//     Shared-First LPT + 2-row Shared split, kSubR=2, 0 B LMEM, 0 atomics, SMEM <= 1,360 B (+meta <= 1.9 KiB).
//   - R==2 takes single-pass fast path (targets <=48 VGPR, 4-Cluster full residency);
//     R==4/8 parks eid/cnt/dst_pack in retired s_ti[0..3] + "+R" anti-LICM barrier (targets <=64 VGPR).
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                        const int32_t* __restrict__ d_ids,
                                                        const float* __restrict__ h_buf,
                                                        float* __restrict__ d_buf,
                                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                        int n_embd, int n, int rr,
                                                        const uint8_t* __restrict__ sh_down_base,
                                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                                        const float* __restrict__ sh_h_buf,
                                                        float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0_sh = by * 2;
        cnt = min(2, n - r0_sh);
        if (cnt <= 0) return;
        dst_pack = uint64_t(r0_sh) | (uint64_t(r0_sh + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const uint4* const wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(bx) * 4u * 256u + size_t(tid);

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
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };

    if constexpr (R == 2) {
        const int m_sub = min(kSubR, cnt);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        {
            const float* h_base = is_sh ? sh_h_buf : h_buf;
            float hsc = 0.0f;
            uint32_t hsu = 0u;
            u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (has1) {
                u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        __syncthreads();

        unsigned int a0_0 = 0u, a0_1 = 0u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w_cur = w_nxt;
        }

        a0_0 = shfl4(a0_0);
        if (has1) a0_1 = shfl4(a0_1);

        if (k4 == 0) {
            const uint8_t* d_ptr = is_sh ? sh_down_base
                                         : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
            const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
            float* const out_base = is_sh ? sh_out : d_buf;
            const float d_oscale = is_sh ? sh_d_scale : 1.0f;
            const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
            const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
            const int r0 = bx * 64 + (tid >> 2);
            const uint32_t wds7_0 = wd_sum[r0] << 7;
            const float wds_c0 = wd_sc[r0] * d_oscale;

            auto emit_one = [&](int dst_idx, int mi, unsigned int acc0) {
                const uint32_t hsu = s_hsu[mi];
                const float hsc = s_hsc[mi];
                const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                out_base[size_t(dst_idx) * size_t(n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
            };

            emit_one(int(d_sub & 0xFFu), 0, a0_0);
            if (has1) emit_one(int((d_sub >> 8) & 0xFFu), 1, a0_1);
        }
    } else {
        // Park CTA-uniform eid/cnt/dst_pack into retired s_ti[0..3] across multi-chunk loop.
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
        __syncthreads();

#pragma unroll 1
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const bool has1 = (m_sub >= 2);
            {
                const uint64_t dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                const float* h_base = q_is_sh ? sh_h_buf : h_buf;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
            __syncthreads();

            unsigned int a0_0 = 0u, a0_1 = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 w_nxt{};
                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
                w_cur = w_nxt;
            }

            a0_0 = shfl4(a0_0);
            if (has1) a0_1 = shfl4(a0_1);

            if (k4 == 0) {
                int ep_eid = s_ti[0];
                int ep_a = int(blockIdx.y);
                HERD_KEEP_REG_2(ep_eid, ep_a);
                const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                float* const out_base = ep_is_sh ? sh_out : d_buf;
                const float d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                const int r0 = bx * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;

                auto emit_one = [&](int dst_idx, int mi, unsigned int acc0) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    out_base[size_t(dst_idx) * size_t(n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
                };

                emit_one(int(ep_d & 0xFFu), 0, a0_0);
                if (has1) emit_one(int((ep_d >> 8) & 0xFFu), 1, a0_1);
            }
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

// Wave M10-S3: Full-wave 64-row MoE dedup Down toggle.
// 2x MTT S80 verified A/B (wm10s3_verified_ab.json): splitting 16->32 CTAs/expert doubles L2=0 h_buf cold reads
// & inline q512 quant (-0.79%..-2.08% across all 8 cases despite -17..-18 VGPR). Default OFF (opt-in via =1).
static inline bool imma_musa_moe_dedup_down_r64_enabled() noexcept { return false; }

// Wave M10-S3: Standalone 64-row MoE dedup Down dispatcher (kept outside imma_launch_moe_dedup_rN
// so legacy launch-set audits stay 100% undisturbed).
template <int R>
static inline bool imma_launch_moe_dedup_down_r64(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    const float* h_buf,
    float* d_buf,
    int n,
    int rr,
    cudaStream_t st) {
    static_assert(R == 2 || R == 4 || R == 8);
    if ((info.n_embd & 63) != 0 || info.n_embd <= 0) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || shared_append->w_down->n_in != 512)) return false;
    const int sh_slots = (n + 1) >> 1;
    const int y_dn_r64 = append_sh ? (rr + sh_slots) : rr;
    if (append_sh) {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, true>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
    } else {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, false>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
    }
    return true;
}

// Wave M10-O2 + M10-P2: SubR=2 U4 MoE dedup default ON for B=4/8 (proven +6.0%/+6.1% & 12/12 0-ULP EXACT on 2x S80!).
// Set [collapsed-switch]=0 to fall back to legacy kSubR=4 path.
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept { return true; }
#else
static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept { return false; }
#endif


static inline unsigned imma_musa_moe_subr2_layout() noexcept { return 3u; }

static inline unsigned imma_musa_moe_r2_layout() noexcept { return 1u; }

// Wave M10-O2: Standalone SubR=2 compute dispatcher (intentionally kept outside imma_launch_moe_dedup_rN
// so legacy launch-set audits on imma_launch_moe_dedup_rN stay 100% undisturbed).
template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    int y_gu,
    int y_dn,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    static_assert(R == 3 || R == 4 || R == 8);
    (void)y_gu;
    (void)y_dn;
    // Wave M10-R1a: Split Shared into (n+1)>>1 2-row slots placed first (blockIdx.y in [0, sh_slots)):
    //   B=4 (n=4, rr=32): y=34 -> 544 CTAs = exact 17.00 waves (0 tail, 0 2-round Shared straggler!)
    //   B=8 (n=8, rr=64): y=68 -> 1,088 CTAs = exact 34.00 waves (0 tail, 0 4-round Shared straggler!)
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int sh_rows_gu = (sh_n_ff == 256) ? 4 : 2;
    const int sh_slots_gu = (n + sh_rows_gu - 1) / sh_rows_gu;
    const int sh_slots_dn = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots_gu) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots_dn) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();
    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});
    // R==3: down_r64 kernel supports only R in {2,4,8}; skip via compile-time guard.
    if constexpr (R != 3) {
        if ((!append_sh || sh_n_ff == 512) && imma_musa_moe_dedup_down_r64_enabled() &&
            imma_launch_moe_dedup_down_r64<R>(
                d_slots_layer, info, ids_use, shared_append, append_sh,
                h_buf, d_buf, n, rr, st)) {
            return;
        }
    }
    int dev_preq = 0;
    uint8_t* h_preq_sb = (imma_musa_moe_down_prequant_enabled() && cudaGetDevice(&dev_preq) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (h_preq_sb) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
        h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
        h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
        imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
            h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff);
    }
    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff);
            } else {
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq, 512);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr, sh_n_ff);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr, 512);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
}

// Wave M5-B2: Opt-in inline Top-8 inside dedup_gu<R=2> (0 B SMEM increase via sm.rt union + double-buffered wb[2][8]).
// Default OFF to preserve Wave L5 pre-router baseline until A/B proven faster on 2x MTT S80!
static inline int imma_musa_moe_topk() noexcept { return 8; }
static inline float imma_musa_moe_prob_thresh() noexcept { return 0.0f; }
// Wave X88: Default-OFF fail-closed toggle for true 128-CTA persistent single-wave MoE gu_sk2 + down_fw256
// (272 -> 128 CTAs = 4 CTA/MP x 32 MP, eliminates 16-CTA tail wave [-175.8 us/beat] & cuts INLINE_TOP8 272->128!).
static inline bool imma_musa_moe_persist128_enabled() noexcept { return false; }

// Wave X90: Default-OFF fail-closed toggle for 136-CTA (dim3(8, 17), 2x adjacent bx tiles/CTA) MoE R==2.
// Eliminates 16x17=272 CTA 16-CTA tail wave (-23.6 us/L = -0.52 ms/beat microbench) while keeping <=48-56V
// (same expert eid/sx/sh/INLINE_TOP8 loaded ONCE per CTA; cuts INLINE_TOP8 272->136 CTAs, strictly 0-ULP!).
//   0 = off (legacy 16x17=272 CTAs)
//   1 = gu_sk2 2x-bx 136 CTA (supports both SPLIT_PROJ=true and false!)
//   2 = down_fw256 2x-bx 136 CTA
//   3 = both gu_sk2 + down_fw256 136 CTA
static inline int imma_musa_moe_2bx_136_mode() noexcept { return 0; }

// Wave X90: Standalone dim3(8, 17) = 136-CTA gu_sk2 (R==2, HAS_SHARED=true, INLINE_TOP8=true, SPLIT_PROJ=true|false).
// Same expert (by_tile) runs 2 adjacent b32 tiles (b32_base = blockIdx.x*2, +1), sharing b64=blockIdx.x,
// running INLINE_TOP8 + eid dedup ONCE per CTA, and keeping s_ptrs in SMEM to preserve <=48-56 VGPR.
template <bool SPLIT_PROJ>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_2bx136_kernel(
    const void* const* __restrict__ d_slots_layer,
    const float* __restrict__ rl, int n_expert,
    int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    float* __restrict__ h_buf,
    size_t gate_off, size_t up_off,
    size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float* __restrict__ sh_h_buf, float sh_clamp,
    float sh_g_scale, float sh_u_scale,
    int sh_n_ff) {
    const int b64 = int(blockIdx.x);        // 0..7
    const int b32_base = b64 * 2;           // 0, 2, ..., 14
    const int by_tile = int(blockIdx.y);    // 0 = shared, 1..16 = routed a=0..15
    const int tid = int(threadIdx.x);
    const bool is_sh = (by_tile == 0);
    const int a = is_sh ? rr : (by_tile - 1);
    if (is_sh && b32_base >= (sh_n_ff >> 5)) return;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sp_g[64];
            unsigned int sp_u[64];
        } sp;
        struct {
            uint64_t kb[128];
            uint64_t wb8[16];
            float tv[16];
            float ew[16];
        } rt;
    } sm;
    struct Gu2bxSel {
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float* out_base;
        uint32_t dt;
        int count;
        float g_oscale;
        float u_oscale;
        float clamp;
    };
    alignas(8) __shared__ union {
        int32_t ids[16];
        Gu2bxSel selected;
    } s_ti_u;
    __shared__ const uint8_t* s_ptrs[2]; // [0]=g_ptr0, [1]=u_ptr0 (16 B SMEM -> avoids 4 live ptr VGPRs!)
    struct Gu2bxCfg {
        size_t w_tile_off;
        int32_t b32_base;
        int32_t n_ff_tiles;
        int32_t row_stride;
        int32_t is_sh;
    };
    alignas(8) __shared__ Gu2bxCfg s_cfg; // +24 B SMEM (aligned 32 B max)
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 16, "GU 2bx routing scratch must stay 64 B");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if (tid < 16) s_ti[tid] = -1;
        auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
        const int grp = tid >> 7;
        const int lt = tid & 127;
        float v0 = -3.4e38f, v1 = -3.4e38f;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (grp < n) {
            const float* lg = rl + size_t(grp) * size_t(n_expert);
            if (lt < n_expert) {
                v0 = lg[lt];
                k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - lt);
            }
            if (lt + 128 < n_expert) {
                v1 = lg[lt + 128];
                k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (lt + 128));
            }
        }
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const uint64_t best = mx2(k0, k1);
            if (lt < 64) sm.rt.kb[grp * 64 + lt] = best;
            __syncthreads();
            if (lt >= 64) {
                const int p = grp * 64 + (lt - 64);
                sm.rt.kb[p] = mx2(sm.rt.kb[p], best);
            }
            __syncthreads();
            if (lt < 8) {
                const int b = grp * 64 + lt * 8;
                uint64_t m = mx2(mx2(sm.rt.kb[b + 0], sm.rt.kb[b + 1]), mx2(sm.rt.kb[b + 2], sm.rt.kb[b + 3]));
                m = mx2(m, mx2(mx2(sm.rt.kb[b + 4], sm.rt.kb[b + 5]), mx2(sm.rt.kb[b + 6], sm.rt.kb[b + 7])));
                sm.rt.wb8[grp * 8 + lt] = m;
            }
            __syncthreads();
            if (grp < n) {
                const uint64_t* wb = sm.rt.wb8 + grp * 8;
                const uint64_t win = mx2(
                    mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3])),
                    mx2(mx2(wb[4], wb[5]), mx2(wb[6], wb[7])));
                const int win_id = 255 - int(win & 0xFFu);
                if (lt == 0) s_ti[grp * 8 + j] = win_id;
                if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
            }
            __syncthreads();
        }
        if (b32_base == 0 && a == 0) {
            if (grp < n && lt < 8) {
                sm.rt.ew[grp * 8 + lt] = herd::musa_math::expf_fast(
                    sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
            }
            __syncthreads();
            if (grp < n && lt < 8) {
                const float* ew = sm.rt.ew + grp * 8;
                const float s = ((ew[0] + ew[1]) + (ew[2] + ew[3])) +
                                ((ew[4] + ew[5]) + (ew[6] + ew[7]));
                const float denom = fmaxf(s, 6.103515625e-5f);
                d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                d_wts[grp * 8 + lt] = ew[lt] / denom;
            }
            __syncthreads();
        }
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
        tok_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool dup_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) { dup_prev = true; break; }
            }
            if (dup_prev) return;
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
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

    const int m_sub = min(2, cnt);
    const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
    __syncthreads(); // Retire all s_ti reads before publishing s_ti_u.selected + s_ptrs!
    if (tid == 0) {
        s_ptrs[0] = g_ptr0;
        s_ptrs[1] = u_ptr0;
        s_cfg = {
            size_t(b64) * 16u * 256u,
            b32_base,
            is_sh ? (sh_n_ff >> 5) : 16,
            is_sh ? sh_n_ff : 512,
            is_sh ? 1 : 0,
        };
        s_ti_u.selected = {
            reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
            reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
            reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
            reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
            is_sh ? sh_h_buf : h_buf, dt_sub, m_sub,
            is_sh ? sh_g_scale : 1.0f, is_sh ? sh_u_scale : 1.0f,
            is_sh ? sh_clamp : clamp_limit,
        };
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
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int kt_beg = SPLIT_PROJ ? 0 : (half * 4);
    constexpr int stripes = SPLIT_PROJ ? 8 : 4;

#pragma unroll 1
    for (int t2 = 0; t2 < 2; ++t2) {
        const int b32 = s_cfg.b32_base + t2;
        if (b32 >= s_cfg.n_ff_tiles) break;

        const int loc_m = s_ti_u.selected.count;
        const uint32_t loc_dt = s_ti_u.selected.dt;
        const uint32_t* x0 = x_u32 + size_t((loc_dt >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        if (loc_m >= 2) {
            const uint32_t* x1 = x_u32 + size_t((loc_dt >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
        }
        __syncthreads();

        const size_t w_base = s_cfg.w_tile_off + size_t(t2 * 128 + lt) + size_t(kt_beg) * 256u;
        const uint4* wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half == 1 ? s_ptrs[1] : s_ptrs[0]) + w_base;
        const uint4* wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(s_ptrs[1]) + w_base;

        unsigned int ag0 = 0u, ag1 = 0u;
        unsigned int au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < stripes; ++k) {
                const int ko = (SPLIT_PROJ ? k4 : (kt_beg * 32 + k4)) + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, loc_m >= 2);
                if (k + 1 < stripes) { wgp += 256u; g = wgp[0]; }
                else if (pass == 0) { wgp += (9u - stripes) * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                if constexpr (!SPLIT_PROJ) {
                    const uint4 u = wup[0];
                    dp_u4_r2(u, sm.sx + ko, au0, au1, loc_m >= 2);
                    if (k + 1 < 4) { wup += 256u; }
                    else if (pass == 0) { wup += 5u * 256u; }
                }
            }
            if (pass == 0) {
                const uint32_t hi_dt = s_ti_u.selected.dt;
                const uint32_t q0_hi = x_u32[size_t((hi_dt >> 16) & 0xFFu) * 512u + 256u + tid];
                uint32_t q1_hi = 0u;
                if (loc_m >= 2) {
                    q1_hi = x_u32[size_t((hi_dt >> 24) & 0xFFu) * 512u + 256u + tid];
                }
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (loc_m >= 2) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
            if (loc_m >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
        }

        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            if constexpr (!SPLIT_PROJ) sm.sp.sp_g[0 * 32 + col] = ag0;
            sm.sp.sp_u[0 * 32 + col] = SPLIT_PROJ ? ag0 : au0;
            if (loc_m >= 2) {
                if constexpr (!SPLIT_PROJ) sm.sp.sp_g[1 * 32 + col] = ag1;
                sm.sp.sp_u[1 * 32 + col] = SPLIT_PROJ ? ag1 : au1;
            }
        }
        __syncthreads();

        if (half == 0 && k4 == 0) {
            const int col = lt >> 2;
            const int row = (s_cfg.b32_base + t2) * 32 + col;
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const bool ep_has1 = sel.count >= 2;
            const uint32_t ep_dt = sel.dt;
            const uint32_t wgs7 = sel.wg_sum[row] << 7;
            const uint32_t wus7 = sel.wu_sum[row] << 7;
            const float wgs_c = sel.wg_sc[row] * sel.g_oscale;
            const float wus_c = sel.wu_sc[row] * sel.u_oscale;
            const float cl = sel.clamp;
            float* out_base = sel.out_base;
            const int row_stride = s_cfg.row_stride;

            auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                const uint32_t xsu = x_sums[tk];
                const float xs = x_scales[tk];
                const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (cl > 0.0f) {
                    gv = fminf(gv, cl);
                    uv = fminf(fmaxf(uv, -cl), cl);
                }
                out_base[size_t(slot_idx) * size_t(row_stride) + size_t(row)] =
                    (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
            };

            emit_row(int(ep_dt & 0xFFu), int((ep_dt >> 16) & 0xFFu),
                     ag0 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[0 * 32 + col]), au0 + sm.sp.sp_u[0 * 32 + col]);
            if (ep_has1) {
                emit_row(int((ep_dt >> 8) & 0xFFu), int((ep_dt >> 24) & 0xFFu),
                         ag1 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[1 * 32 + col]), au1 + sm.sp.sp_u[1 * 32 + col]);
            }
        }
        if (t2 == 0) __syncthreads();
    }
}

// Wave X90: Standalone dim3(8, 17) = 136-CTA down_fw256 (R==2, HAS_SHARED=true, PREQUANT_H=true, !SERIAL_TILE).
// Loads expert routing + h_u32[256] (1,024 B) ONCE per CTA, runs 2 adjacent bx tiles (bx_base = blockIdx.x*2, +1),
// keeps sh[256] intact across t2=0..1 using s_r0[256] (1,024 B) -> total SMEM ~2,140 B << 3,072 B, 0-ULP!
