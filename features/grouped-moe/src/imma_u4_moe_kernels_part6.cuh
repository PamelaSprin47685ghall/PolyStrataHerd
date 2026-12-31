__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_2bx136_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int n, int rr,
    const uint8_t* sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off,
    float* __restrict__ sh_out, float sh_d_scale,
    const uint32_t* __restrict__ h_u32_preq,
    const float* __restrict__ h_sc_preq,
    const uint32_t* __restrict__ h_su_preq,
    int sh_n_ff) {
    const int bx_base = int(blockIdx.x) * 2; // 0, 2, ..., 14 (covers 16 tiles of 128 cols = 2048)
    const int by_tile = int(blockIdx.y);     // 0 = shared, 1..16 = routed a=0..15
    const int tid = int(threadIdx.x);
    const bool is_sh = (by_tile == 0);
    const int a = is_sh ? rr : (by_tile - 1);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;
    const int k4 = tid & 3;

    struct Down2bxSel {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        uint32_t dst;
        bool has1;
        float d_oscale;
    };
    alignas(8) __shared__ union {
        int32_t ids[16];
        struct {
            Down2bxSel selected;
            float hsc[2];
            uint32_t hsu[2];
        } ep;
    } route;
    __shared__ uint32_t sh[256];    // 1,024 B: h_u32 preserved intact across t2=0..1!
    __shared__ uint32_t s_r0[256];  // 1,024 B: 4-lane reduction scratch (total raw SMEM ~2,120 B << 3,072 B!)
    struct Down2bxCfg {
        int32_t bx_base;
        int32_t k128;
        int32_t n_embd;
        int32_t has1;
    };
    __shared__ Down2bxCfg s_cfg; // +16 B SMEM

    if (!is_sh) {
        if (tid < 16) route.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = route.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (route.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool dup_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (route.ids[idx] == eid) { dup_prev = true; break; }
            }
            if (dup_prev) return;
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (route.ids[tn * 8 + s] == eid) {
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

    const int m_sub = min(2, cnt);
    const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
    const int base_off = is_sh ? rr : 0;
    const int idx0 = base_off + int(d_sub & 0xFFu);
    const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
    if (tid < 128) {
        sh[tid] = h_u32_preq[size_t(idx0) * 128u + size_t(tid)];
    } else if (m_sub >= 2) {
        sh[tid] = h_u32_preq[size_t(idx1) * 128u + size_t(tid - 128)];
    }
    __syncthreads(); // Retire route.ids reads before publishing route.ep!
    if (tid == 0) {
        s_cfg = { bx_base, k128, n_embd, (m_sub >= 2) ? 1 : 0 };
        route.ep.hsc[0] = h_sc_preq[idx0];
        route.ep.hsu[0] = h_su_preq[idx0];
        if (m_sub >= 2) {
            route.ep.hsc[1] = h_sc_preq[idx1];
            route.ep.hsu[1] = h_su_preq[idx1];
        }
        route.ep.selected = {
            reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
            reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
            is_sh ? sh_out : d_buf, d_ptr0, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
        };
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int t2 = 0; t2 < 2; ++t2) {
        HERD_MOE_R16_SEL_REF(route.ep.selected);
        const bool has1 = sel.has1;
        const int loc_k128 = s_cfg.k128;
        const int b64_0 = (s_cfg.bx_base + t2) * 2;
        const uint4* wp = reinterpret_cast<const uint4*>(sel.d_ptr0)
                        + size_t(b64_0) * size_t(loc_k128) * 256u + size_t(tid);
        unsigned int a0_0 = 0u, a0_1 = 0u;
        unsigned int a1_0 = 0u, a1_1 = 0u;
        uint4 w0 = wp[0];
        uint4 w1 = wp[size_t(loc_k128) * 256u];
#pragma unroll 1
        for (int step = 0; step < 2 * loc_k128; ++step) {
            const int kt = step >> 1;
            dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w0 = w1;
            if (kt + 1 < loc_k128) w1 = wp[(size_t(step & 1) * size_t(loc_k128) + size_t(kt + 1)) * 256u];
            const unsigned int sum0 = a0_0, sum1 = a0_1;
            a0_0 = a1_0; a0_1 = a1_1;
            a1_0 = sum0; a1_1 = sum1;
        }
        // On t2==0 keep sh[256] intact for t2==1 (reduce via s_r0[256]); on t2==1 pair sh+s_r0!
        if (t2 == 0) {
            s_r0[tid] = a0_0;
            __syncthreads();
            if (k4 == 0) a0_0 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            __syncthreads();
            s_r0[tid] = a1_0;
            __syncthreads();
            if (k4 == 0) a1_0 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            if (has1) {
                __syncthreads();
                s_r0[tid] = a0_1;
                __syncthreads();
                if (k4 == 0) a0_1 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
                __syncthreads();
                s_r0[tid] = a1_1;
                __syncthreads();
                if (k4 == 0) a1_1 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            }
        } else {
            __syncthreads();
            sh[tid] = a0_0;
            s_r0[tid] = a1_0;
            __syncthreads();
            if (k4 == 0) {
                a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                a1_0 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
            }
            if (has1) {
                __syncthreads();
                sh[tid] = a0_1;
                s_r0[tid] = a1_1;
                __syncthreads();
                if (k4 == 0) {
                    a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    a1_1 = (s_r0[tid] + s_r0[tid + 1]) + (s_r0[tid + 2] + s_r0[tid + 3]);
                }
            }
        }
        if (k4 == 0) {
            HERD_MOE_R16_SEL_REF(route.ep.selected);
            const float* wd_sc = sel.wd_sc;
            const uint32_t* wd_sum = sel.wd_sum;
            float* out_base = sel.out_base;
            const float d_oscale = sel.d_oscale;
            const uint32_t ep_d = sel.dst;
            const int ep_b64_0 = (s_cfg.bx_base + t2) * 2;
            const int ep_n_embd = s_cfg.n_embd;
            const uint32_t bias_k = uint32_t(s_cfg.k128) << 17;
#pragma unroll 1
            for (int i = 0; i < 2; ++i) {
                const int row = (ep_b64_0 + i) * 64 + (tid >> 2);
                const uint32_t bias = wd_sum[row] << 7;
                const float scale = wd_sc[row] * d_oscale;
                auto emit = [&](int mi, unsigned int acc) {
                    const int dst = int((ep_d >> (8 * mi)) & 0xFFu);
                    const int32_t dot = int32_t(acc - bias - (route.ep.hsu[mi] << 3) + bias_k);
                    out_base[size_t(dst) * size_t(ep_n_embd) + row] = float(dot) * (scale * route.ep.hsc[mi]);
                };
                emit(0, i == 0 ? a0_0 : a1_0);
                if (has1) emit(1, i == 0 ? a0_1 : a1_1);
            }
        }
        if (t2 == 0) __syncthreads();
    }
}

// Wave X88: Standalone 128-CTA persistent gu_sk2 (R==2, HAS_SHARED=true, INLINE_TOP8=true, y_total==17).
// Runs INLINE_TOP8 ONCE per CTA (128x instead of 272x!), caches Top-8 in s_ti_persist[16] (64 B),
// and loops tile_idx = blockIdx.x, +128 < 272 (b32 = tile_idx & 15, by_tile = tile_idx >> 4).
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_persist128_kernel(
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
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
    int sh_n_ff, int y_total) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = 16;
    const int tid = int(threadIdx.x);
    const int total_tiles = 16 * y_total;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            uint64_t kb[128];
            uint64_t wb8[16];
            float tv[kMaxSlots];
            float ew[kMaxSlots];
        } rt;
    } sm;
    __shared__ int32_t s_ti_persist[kMaxSlots]; // 64 B: preserved across ALL tiles!
    __shared__ int32_t s_ep[4];                 // 16 B: [0]=eid, [1]=dt_sub, [2]=m_sub

    // Run INLINE_TOP8 ONCE per CTA (128x vs 272x!); blockIdx.x == 16 handles tile_idx==16 (b32==0, a==0) writeback.
    {
        if (tid < kMaxSlots) s_ti_persist[tid] = -1;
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
                if (lt == 0) s_ti_persist[grp * 8 + j] = win_id;
                if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
            }
            __syncthreads();
        }
        if (int(blockIdx.x) == 16) {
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
                d_ids[grp * 8 + lt] = s_ti_persist[grp * 8 + lt];
                d_wts[grp * 8 + lt] = ew[lt] / denom;
            }
            __syncthreads();
        }
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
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
    for (int tile_idx = int(blockIdx.x); tile_idx < total_tiles; tile_idx += int(gridDim.x)) {
        const bool has_next_tile = (tile_idx + int(gridDim.x) < total_tiles);
        const int b32 = tile_idx & 15;
        const int by_tile = tile_idx >> 4;
        const bool is_sh = (by_tile == 0);
        const int a = is_sh ? rr : (by_tile - 1);
        if (is_sh && b32 >= (sh_n_ff >> 5)) {
            if (has_next_tile) __syncthreads();
            continue;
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
            eid = s_ti_persist[a];
            if (eid < 0) { if (has_next_tile) __syncthreads(); continue; }
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ti_persist[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool dup_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ti_persist[idx] == eid) { dup_prev = true; break; }
                }
                if (dup_prev) { if (has_next_tile) __syncthreads(); continue; }
                cnt = 1;
                dst_pack = uint64_t(a);
                tok_pack = uint64_t(tok);
                for (int tn = tok + 1; tn < n; ++tn) {
                    for (int s = 0; s < 8; ++s) {
                        if (s_ti_persist[tn * 8 + s] == eid) {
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
            if (!exp_base) { if (has_next_tile) __syncthreads(); continue; }
            g_ptr0 = exp_base + gate_off;
            u_ptr0 = exp_base + up_off;
        }
        const int b64 = b32 >> 1;
        const int lane_off = (b32 & 1) * 128 + lt;
        const int kt_beg = half * 4;
        const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
        const uint4* wgp = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
        const uint4* wup = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
        const int m_sub = cnt;
        const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
        const uint32_t* x0 = x_u32 + size_t((dt_sub >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        const uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (m_sub >= 2) {
            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();
        if (tid == 0) {
            s_ep[0] = eid;
            s_ep[1] = int32_t(dt_sub);
            s_ep[2] = m_sub;
        }
        const int ko_base = kt_beg * 32 + k4;
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int ko = ko_base + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, m_sub >= 2);
                if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }
                else if (pass == 0) { wgp += 5u * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                const uint4 u = wup[0];
                dp_u4_r2(u, sm.sx + ko, au0, au1, m_sub >= 2);
                if (k + 1 < 4) { wup += 256u; }
                else if (pass == 0) { wup += 5u * 256u; }
            }
            if (pass == 0) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (m_sub >= 2) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        __syncthreads();
        u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
        if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            sm.sp.sp_g[0 * 32 + col] = ag0;
            sm.sp.sp_u[0 * 32 + col] = au0;
            if (m_sub >= 2) {
                sm.sp.sp_g[1 * 32 + col] = ag1;
                sm.sp.sp_u[1 * 32 + col] = au1;
            }
        }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int col = lt >> 2;
            const int row = b32 * 32 + col;
            const bool ep_is_sh = (by_tile == 0);
            const bool ep_has1 = (s_ep[2] >= 2);
            int ep_eid = s_ep[0];
            HERD_KEEP_REG_1(ep_eid);
            const uint32_t ep_dt = uint32_t(s_ep[1]);
            const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
            const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
            const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
            const float* wg_sc = reinterpret_cast<const float*>(g_ptr + (ep_is_sh ? sh_g_sc_off : gu_scales_off));
            const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + (ep_is_sh ? sh_g_su_off : gu_wsums_off));
            const float* wu_sc = reinterpret_cast<const float*>(u_ptr + (ep_is_sh ? sh_u_sc_off : gu_scales_off));
            const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + (ep_is_sh ? sh_u_su_off : gu_wsums_off));
            const uint32_t wgs7 = wg_sum[row] << 7;
            const uint32_t wus7 = wu_sum[row] << 7;
            const float wgs_c = wg_sc[row] * (ep_is_sh ? sh_g_scale : 1.0f);
            const float wus_c = wu_sc[row] * (ep_is_sh ? sh_u_scale : 1.0f);
            const float cl = ep_is_sh ? sh_clamp : clamp_limit;
            float* out_base = ep_is_sh ? sh_h_buf : h_buf;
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
                out_base[size_t(slot_idx) * size_t(ep_is_sh ? sh_n_ff : 512) + size_t(row)] =
                    (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
            };
            emit_row(int(ep_dt & 0xFFu), int((ep_dt >> 16) & 0xFFu),
                     ag0 + sm.sp.sp_g[0 * 32 + col], au0 + sm.sp.sp_u[0 * 32 + col]);
            if (ep_has1) {
                emit_row(int((ep_dt >> 8) & 0xFFu), int((ep_dt >> 24) & 0xFFu),
                         ag1 + sm.sp.sp_g[1 * 32 + col], au1 + sm.sp.sp_u[1 * 32 + col]);
            }
        }
        if (has_next_tile) __syncthreads();
    }
}

// Wave X88: Standalone 128-CTA persistent down_fw256 (R==2, HAS_SHARED=true, !SERIAL_TILE, PREQUANT_H=true, BATCH_RED=true).
// Eliminates 16-CTA tail wave (272 -> 128 CTAs = 4 CTA/MP x 32 MP), keeps BATCH_RED sh2 paired reduction (strict 0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r2_sh_preq_persist128_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base,
    size_t sh_d_sc_off, size_t sh_d_su_off,
    float* __restrict__ sh_out, float sh_d_scale,
    const uint32_t* __restrict__ h_u32_preq,
    const float* __restrict__ h_sc_preq,
    const uint32_t* __restrict__ h_su_preq,
    int sh_n_ff, int y_total) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = 16;
    const int tid = int(threadIdx.x);
    const int grid_x = n_embd / 128; // 16
    const int total_tiles = grid_x * y_total;

    __shared__ int32_t s_ti_persist[kMaxSlots];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ uint32_t sh2[256];
    struct DownSelDesc {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        uint32_t dst;
        bool has1;
        float d_oscale;
    };
    __shared__ DownSelDesc sel;

    if (tid < kMaxSlots) s_ti_persist[tid] = (tid < rr) ? d_ids[tid] : -1;
    __syncthreads();

    const int k4 = tid & 3;
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int tile_idx = int(blockIdx.x); tile_idx < total_tiles; tile_idx += int(gridDim.x)) {
        const bool has_next_tile = (tile_idx + int(gridDim.x) < total_tiles);
        const int bx = tile_idx & (grid_x - 1);
        const int by_tile = tile_idx >> 4;
        const bool is_sh = (by_tile == 0);
        const int a = is_sh ? rr : (by_tile - 1);
        const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

        int cnt = 0;
        uint64_t dst_pack = 0ULL;
        int eid = 0;
        if (is_sh) {
            cnt = n;
            dst_pack = 0x0706050403020100ULL;
        } else {
            const int tok = a >> 3;
            const int slot = a & 7;
            eid = s_ti_persist[a];
            if (eid < 0) { if (has_next_tile) __syncthreads(); continue; }
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ti_persist[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool dup_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ti_persist[idx] == eid) { dup_prev = true; break; }
                }
                if (dup_prev) { if (has_next_tile) __syncthreads(); continue; }
                cnt = 1;
                dst_pack = uint64_t(a);
                for (int tn = tok + 1; tn < n; ++tn) {
                    for (int s = 0; s < 8; ++s) {
                        if (s_ti_persist[tn * 8 + s] == eid) {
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
            if (!exp_base) { if (has_next_tile) __syncthreads(); continue; }
            d_ptr0 = exp_base + down_off;
        }
        const int b64_0 = bx * 2;
        const uint4* wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);
        const int m_sub = cnt;
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        const int s0_idx = is_sh ? rr : int(d_sub & 0xFFu);
        if (tid < 128) {
            sh[tid] = h_u32_preq[size_t(s0_idx) * 128u + size_t(tid)];
        } else if (m_sub >= 2) {
            const int s1_idx = is_sh ? (rr + 1) : int((d_sub >> 8) & 0xFFu);
            sh[tid] = h_u32_preq[size_t(s1_idx) * 128u + size_t(tid - 128)];
        }
        if (tid == 0) {
            s_hsc[0] = h_sc_preq[s0_idx];
            s_hsu[0] = h_su_preq[s0_idx];
            if (m_sub >= 2) {
                const int s1_idx = is_sh ? (rr + 1) : int((d_sub >> 8) & 0xFFu);
                s_hsc[1] = h_sc_preq[s1_idx];
                s_hsu[1] = h_su_preq[s1_idx];
            }
            sel = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
            };
        }
        __syncthreads();
        const bool has1 = sel.has1;
        unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
        const uint4* wp = wp0;
        uint4 w0 = wp[0];
        uint4 w1 = wp[size_t(k128) * 256u];
#pragma unroll 1
        for (int step = 0; step < 2 * k128; ++step) {
            const int kt = step >> 1;
            dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w0 = w1;
            if (kt + 1 < k128) w1 = wp[(size_t(step & 1) * size_t(k128) + size_t(kt + 1)) * 256u];
            const unsigned int sum0 = a0_0, sum1 = a0_1;
            a0_0 = a1_0; a0_1 = a1_1;
            a1_0 = sum0; a1_1 = sum1;
        }
        __syncthreads();
        sh[tid] = a0_0;
        sh2[tid] = a1_0;
        __syncthreads();
        if ((tid & 3) == 0) {
            a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
            a1_0 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
        }
        if (has1) {
            __syncthreads();
            sh[tid] = a0_1;
            sh2[tid] = a1_1;
            __syncthreads();
            if ((tid & 3) == 0) {
                a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                a1_1 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
            }
        }
        if (k4 == 0) {
            const float* wd_sc = sel.wd_sc;
            const uint32_t* wd_sum = sel.wd_sum;
            float* out_base = sel.out_base;
            const float d_oscale = sel.d_oscale;
            const uint32_t ep_d = sel.dst;
            const uint32_t bias_k = uint32_t(k128) << 17;
#pragma unroll 1
            for (int i = 0; i < 2; ++i) {
                const int row = (b64_0 + i) * 64 + (tid >> 2);
                const uint32_t bias = wd_sum[row] << 7;
                const float scale = wd_sc[row] * d_oscale;
                const int dst0 = int(ep_d & 0xFFu);
                const int32_t dot0 = int32_t((i == 0 ? a0_0 : a1_0) - bias - (s_hsu[0] << 3) + bias_k);
                out_base[size_t(dst0) * size_t(n_embd) + row] = float(dot0) * (scale * s_hsc[0]);
                if (has1) {
                    const int dst1 = int((ep_d >> 8) & 0xFFu);
                    const int32_t dot1 = int32_t((i == 0 ? a0_1 : a1_1) - bias - (s_hsu[1] << 3) + bias_k);
                    out_base[size_t(dst1) * size_t(n_embd) + row] = float(dot1) * (scale * s_hsc[1]);
                }
            }
        }
        if (has_next_tile) __syncthreads();
    }
}


static inline bool imma_musa_moe_dedup_inline_route_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

static inline void imma_launch_moe_dedup_gu_inline_r2(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const ImmaU4InlineRoute* inline_route,
    bool run_sh_gu,
    float* h_buf,
    int n, int rr, int y_gu, float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st,
    bool split_proj = false,
    int sh_n_ff = 512) {
    if (run_sh_gu && y_gu == 17 && (imma_musa_moe_2bx_136_mode() & 1)) {
        if (split_proj) {
            imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_2bx136_kernel<true><<<dim3(8, 17), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_2bx136_kernel<false><<<dim3(8, 17), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, sh_n_ff);
        }
        return;
    }
    if (!split_proj && run_sh_gu && y_gu == 17 && imma_musa_moe_persist128_enabled()) {
        imma_u4_moe_decode_gu_sk2_dedup_r2_sh_inlinert_persist128_kernel<<<128u, 256, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, y_gu);
        return;
    }
    const bool use_256cta_lpt = imma_musa_moe_256cta_lpt_enabled();
    const int gy_gu = (use_256cta_lpt && run_sh_gu && y_gu == 17) ? 16 : y_gu;
    auto launch_inline = [&](auto tag) {
        constexpr bool sp = decltype(tag)::value;
        if (run_sh_gu) {
            if (gy_gu < y_gu) {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true, sp, true><<<dim3(16, gy_gu), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, y_gu);
            } else {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true, sp, false><<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, sh_n_ff, 0);
            }
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, sp><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512, y_gu);
        }
    };
    if (split_proj) launch_inline(std::true_type{});
    else launch_inline(std::false_type{});
}

static inline bool imma_musa_moe_down_fast_inline_r2_enabled() noexcept { return false; }

// Wave X107 (O-24): Standalone dual-half parallel 128T float4 self-quantizing MoE down kernel (R==2, HAS_SHARED=true).
// Eliminates the separate quant_h512_batch launch while matching its reduction tree bit-for-bit (0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r2_sh_fast_inline_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const float* __restrict__ h_buf,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base,
    size_t sh_d_sc_off, size_t sh_d_su_off,
    const float* __restrict__ sh_h_buf,
    float* __restrict__ sh_out, float sh_d_scale,
    int sh_n_ff) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = 16;
    const int bx = int(blockIdx.x);
    const int by_tile = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = (by_tile == 0);
    const int a = is_sh ? rr : (by_tile - 1);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ float s_hsc[kSubR];
    __shared__ float s_wmax[kSubR][4];
    __shared__ uint32_t s_wsum[kSubR][4];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ union {
        uint32_t sh2[256];
        float red_f[kSubR][128];
        uint32_t red_u[kSubR][128];
    } sm_aux;
    struct DownFastInlineSel {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        uint32_t dst;
        bool has1;
        float d_oscale;
    };
    __shared__ DownFastInlineSel sel;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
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

    const int m_sub = (cnt < 2) ? cnt : 2;
    const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const bool row_valid = (half < m_sub);
    const int row_elems = is_sh ? sh_n_ff : 512;
    const int active_v4 = row_elems >> 2;
    const int slot_idx = (half == 0) ? int(d_sub & 0xFFu) : int((d_sub >> 8) & 0xFFu);
    const float* src_base = is_sh
        ? (sh_h_buf + size_t(slot_idx) * size_t(row_elems))
        : (h_buf + size_t(slot_idx) * 512u);

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (row_valid && l128 < active_v4) {
        v = reinterpret_cast<const float4*>(src_base)[l128];
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    sm_aux.red_f[half][l128] = am;
    if (tid == 0) {
        sel = {
            reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
            reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
            is_sh ? sh_out : d_buf, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
        };
    }
    __syncthreads();
    if (l128 < 4) {
        const float* p = sm_aux.red_f[half] + l128 * 32;
        float m = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            const float mj = fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24]));
            m = fmaxf(m, mj);
        }
        s_wmax[half][l128] = m;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[half][0], s_wmax[half][1]),
                                 fmaxf(s_wmax[half][2], s_wmax[half][3]));
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_valid && l128 < active_v4) {
        if (row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            packed = u4_pack4_u8(v, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
    }
    sh[half * 128 + l128] = packed;
    sm_aux.red_u[half][l128] = lsum;
    __syncthreads();
    if (l128 < 4 && row_valid) {
        const uint32_t* p = sm_aux.red_u[half] + l128 * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        s_wsum[half][l128] = s;
        if (l128 == 0) {
            s_hsc[half] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        }
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);
    const bool has1 = sel.has1;
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool h1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (h1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int a0_0 = 0u, a0_1 = 0u;
    unsigned int a1_0 = 0u, a1_1 = 0u;
    uint4 w0 = wp[0];
    uint4 w1 = wp[size_t(k128) * 256u];
#pragma unroll 1
    for (int step = 0; step < 2 * k128; ++step) {
        const int kt = step >> 1;
        dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
        w0 = w1;
        if (kt + 1 < k128) w1 = wp[(size_t(step & 1) * size_t(k128) + size_t(kt + 1)) * 256u];
        const unsigned int sum0 = a0_0, sum1 = a0_1;
        a0_0 = a1_0; a0_1 = a1_1;
        a1_0 = sum0; a1_1 = sum1;
    }
    __syncthreads();
    sh[tid] = a0_0;
    sm_aux.sh2[tid] = a1_0;
    __syncthreads();
    if ((tid & 3) == 0) {
        a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
        a1_0 = (sm_aux.sh2[tid] + sm_aux.sh2[tid + 1]) + (sm_aux.sh2[tid + 2] + sm_aux.sh2[tid + 3]);
    }
    if (has1) {
        __syncthreads();
        sh[tid] = a0_1;
        sm_aux.sh2[tid] = a1_1;
        __syncthreads();
        if ((tid & 3) == 0) {
            a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
            a1_1 = (sm_aux.sh2[tid] + sm_aux.sh2[tid + 1]) + (sm_aux.sh2[tid + 2] + sm_aux.sh2[tid + 3]);
        }
    }
    if (k4 == 0) {
        const float* wd_sc = sel.wd_sc;
        const uint32_t* wd_sum = sel.wd_sum;
        float* out_base = sel.out_base;
        const float d_oscale = sel.d_oscale;
        const uint32_t ep_d = sel.dst;
        const uint32_t bias_k = uint32_t(k128) << 17;
        const uint32_t hsu0 = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
        const uint32_t hsu1 = has1 ? ((s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3])) : 0u;
#pragma unroll 1
        for (int i = 0; i < 2; ++i) {
            const int row = (b64_0 + i) * 64 + (tid >> 2);
            const uint32_t bias = wd_sum[row] << 7;
            const float scale = wd_sc[row] * d_oscale;
            const int dst0 = int(ep_d & 0xFFu);
            const int32_t dot0 = int32_t((i == 0 ? a0_0 : a1_0) - bias - (hsu0 << 3) + bias_k);
            out_base[size_t(dst0) * size_t(n_embd) + row] = float(dot0) * (scale * s_hsc[0]);
            if (has1) {
                const int dst1 = int((ep_d >> 8) & 0xFFu);
                const int32_t dot1 = int32_t((i == 0 ? a0_1 : a1_1) - bias - (hsu1 << 3) + bias_k);
                out_base[size_t(dst1) * size_t(n_embd) + row] = float(dot1) * (scale * s_hsc[1]);
            }
        }
    }
}

static inline bool imma_try_launch_moe_dedup_down_fast_inline_r2(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    const float* h_buf,
    float* d_buf,
    int n, int rr, int y_dn, int sh_n_ff, unsigned r2_layout,
    cudaStream_t st) {
    if (!imma_musa_moe_down_fast_inline_r2_enabled()) return false;
    if (!append_sh || !shared_append || !shared_append->w_down) return false;
    if (y_dn != 17 || info.n_embd != 2048 || (sh_n_ff != 256 && sh_n_ff != 512)) return false;
    if (imma_musa_moe_256cta_lpt_enabled() || (imma_musa_moe_2bx_136_mode() & 2) ||
        imma_musa_moe_persist128_enabled() || (r2_layout & 2u)) {
        return false;
    }
    imma_u4_moe_decode_down_fw256_dedup_r2_sh_fast_inline_kernel<<<dim3(16, 17), 256, 0, st>>>(
        d_slots_layer, ids_use, h_buf, d_buf,
        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
        static_cast<const uint8_t*>(shared_append->w_down->base),
        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
        sh_n_ff);
    return true;
}

static inline bool imma_rocm_moe_r4_prequant_enabled() noexcept { return false; }

static inline bool imma_maybe_prequant_h512_r2(const float* h_buf, const ImmaU4SharedAppend* shared_append,
                                               bool append_sh, int n, int rr, cudaStream_t st,
                                               uint32_t** out_u32, float** out_sc, uint32_t** out_su) noexcept {
    int dev_preq_r2 = 0;
    uint8_t* h_preq_sb_r2 = (imma_musa_moe_down_prequant_r2_enabled() && cudaGetDevice(&dev_preq_r2) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq_r2, st) : nullptr;
    if (!h_preq_sb_r2) return false;
    const int sh_n_ff = (append_sh && shared_append && shared_append->w_down) ? shared_append->w_down->n_in : 512;
    const int tot_h = rr + (append_sh ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    *out_u32 = reinterpret_cast<uint32_t*>(h_preq_sb_r2);
    *out_sc = reinterpret_cast<float*>(h_preq_sb_r2 + u32_b);
    *out_su = reinterpret_cast<uint32_t*>(h_preq_sb_r2 + u32_b + sc_b);
    imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
        h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
        *out_u32, *out_sc, *out_su, sh_n_ff);
    return true;
}

// Wave X93 Campaign 1: Standalone 4-Batch MoE 272 -> 256 || 16 overlap dispatcher (R == 2).
// Kept outside imma_launch_moe_dedup_rN so legacy launch-set audits stay 100% undisturbed.
//   Batch 1: router_128cta(128) || sh_gu_r2(16x128T) -> Fence #1 (fallback launches sh_gu_r2 here if !gu_already_done)
//   Batch 2: routed_gu<HAS_SHARED=false>(256) || sh_quant_h512(2x128T, slots 16..17) -> Fence #2
//   Batch 3: routed_quant_h512(16x128T, slots 0..15) || sh_down_r2(16x256T) -> Fence #3
//   Batch 4: routed_down<2, false, false, true, false, true>(256)
static inline bool imma_try_launch_moe_256_sh16_overlap_r2(
    const void* const* d_slots_layer,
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
    cudaStream_t st) noexcept {
    const int ov_mode = imma_musa_moe_256_sh16_overlap_mode();
    if (ov_mode <= 0) return false;
    if (n != 2 || rr != 16 || !append_sh || !shared_append ||
        !shared_append->w_gate || !shared_append->w_up || !shared_append->w_down ||
        !shared_append->sh_h_buf || !shared_append->sh_out) return false;
    if (info.n_embd != 2048 || info.n_ff != 512 ||
        shared_append->w_gate->n_in != 2048 || shared_append->w_gate->n_out != 512 ||
        shared_append->w_down->n_in != 512 || shared_append->w_down->n_out != 2048) return false;
    if (!imma_musa_moe_down_prequant_r2_enabled() || !imma_musa_moe_down_batch_red_enabled()) return false;
    if (imma_musa_moe_per32_h_enabled() || imma_musa_moe_dedup_down_r64_enabled()) return false;
    const uint32_t r2_layout = imma_musa_moe_r2_layout();
    if ((r2_layout & 2u) != 0u) return false;

    int dev = 0;
    uint8_t* h_preq_sb = (cudaGetDevice(&dev) == cudaSuccess) ? imma_moe_h_preq_scratch(dev, st) : nullptr;
    if (!h_preq_sb) return false;

    const int tot_h = rr + n;
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    auto* h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);

    // Wave X98c Campaign 1 Steelman: strictly separate ov_mode==2 (Small-First) vs ov_mode==1 (X93)
    // disjoint-pair registrations so Fence #2 (routed_gu -> routed_quant) and Fence #3 (routed_quant -> sh_down)
    // are NEVER falsely skipped in Small-First mode!
    if (ov_mode == 2) {
        static std::once_flag s_reg_disjoint_m2_once;
        std::call_once(s_reg_disjoint_m2_once, []() {
            const void* fn_q = reinterpret_cast<const void*>(&imma_u4_quant_h512_range_kernel);
            const void* fn_shd = reinterpret_cast<const void*>(&imma_u4_shared_down_fw256_r2_kernel);
            const void* fn_rd = reinterpret_cast<const void*>(&imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false, false, true, false, true>);
            // Pair 2 (Small-First): sh_quant_h512(2) -> [ZF #2] -> routed_gu(256)
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, true>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true>));
            // Pair 3 (Small-First): sh_down_r2(16, 31V) -> [ZF #3] -> routed_down(256)
            musa_cdm_overlap_register_disjoint_pair(fn_shd, fn_rd);
        });
    } else if (ov_mode == 3) {
        static std::once_flag s_reg_disjoint_m3_once;
        std::call_once(s_reg_disjoint_m3_once, []() {
            const void* fn_q = reinterpret_cast<const void*>(&imma_u4_quant_h512_range_kernel);
            const void* fn_shd = reinterpret_cast<const void*>(&imma_u4_shared_down_fw256_r2_kernel);
            // Pair 2 (Small-First): sh_quant_h512(2) -> [ZF #2] -> routed_gu(256) -> [Fence #2]
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, true>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false>));
            musa_cdm_overlap_register_disjoint_pair(
                fn_q, reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true>));
            // Pair 3 (Exact 32-CTA 1.0-wave): routed_quant_h512(16) -> [ZF #3] -> sh_down_r2(16) -> [Fence #3]
            // Strictly do NOT register (fn_shd -> fn_rd) so [Fence #3] protects routed_down reading h_preq[0..15]!
            musa_cdm_overlap_register_disjoint_pair(fn_q, fn_shd);
        });
    } else {
        static std::once_flag s_reg_disjoint_m1_once;
        std::call_once(s_reg_disjoint_m1_once, []() {
            const void* fn_q = reinterpret_cast<const void*>(&imma_u4_quant_h512_range_kernel);
            const void* fn_shd = reinterpret_cast<const void*>(&imma_u4_shared_down_fw256_r2_kernel);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, false>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, true>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(
                reinterpret_cast<const void*>(&imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true>), fn_q);
            musa_cdm_overlap_register_disjoint_pair(fn_q, fn_shd);
        });
    }

    // Batch 1 fallback: if seams.cpp did not overlap sh_gu_r2 with router_128cta, run it now before Fence #1.
    if (run_sh_gu) {
        const bool ok_sh = (ov_mode == 3)
            ? imma_launch_moe_shared_gu_only_r2(*shared_append, cx, n, st)
            : imma_launch_moe_shared_gu_r2(*shared_append, cx, n, st);
        if (!ok_sh) return false;
    }

    const bool split_proj = (r2_layout & 1u) != 0u;
    auto launch_routed_gu = [&]() {
        if (do_inline_route) {
            imma_launch_moe_dedup_gu_inline_r2(
                d_slots_layer, info, cx, inline_route, false, h_buf, n, rr, 16, clamp_limit,
                nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0.0f, 1.0f, 1.0f,
                st, split_proj, 512);
        } else if (split_proj) {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, true><<<dim3(16, 16), 256, 0, st>>>(
                d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_use), nullptr,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, (&info)->gu_scales_off, (&info)->gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0.0f, 1.0f, 1.0f, 512, 16);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, false, false><<<dim3(16, 16), 256, 0, st>>>(
                d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_use), nullptr,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, (&info)->gu_scales_off, (&info)->gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0.0f, 1.0f, 1.0f, 512, 16);
        }
    };

    const auto* sh_d = static_cast<const uint8_t*>(shared_append->w_down->base);
    if (ov_mode == 2 || ov_mode == 3) {
        // Wave X98c (ov_mode==2) / Wave X98d True Steelman (ov_mode==3):
        // Both share 4 fences total == baseline and Small-First Pair 2.
        // Pair 2: sh_quant_h512(2) -> [ZF #2] -> routed_gu(256) -> [Fence #2]
        imma_u4_quant_h512_range_kernel<<<2, 128, 0, st>>>(
            h_buf, shared_append->sh_h_buf, rr, rr, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        launch_routed_gu();
        // ov_mode==2: Batch 3 routed_quant(16) -> [Fence #3] -> Pair 3 sh_down(16) || routed_down(256) -> [Fence #4]
        // ov_mode==3: Pair 3 routed_quant(16) -> [ZF #3] -> sh_down(16) (32 CTA = 1.0 wave) -> [Fence #3]
        //             -> Batch 4 pure routed_down(256) (8.0 exact waves, zero 9th tail wave) -> [Fence #4]
        imma_u4_quant_h512_range_kernel<<<16, 128, 0, st>>>(
            h_buf, nullptr, rr, 0, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        imma_u4_shared_down_fw256_r2_kernel<<<16, 256, 0, st>>>(
            sh_d, shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            h_u32_preq, h_sc_preq, h_su_preq, shared_append->sh_out,
            rr, info.n_embd, 512, shared_append->down_scale);
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false, false, true, false, true><<<dim3(16, 16), 256, 0, st>>>(
            d_slots_layer, ids_use, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
            nullptr, 0u, 0u, nullptr, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 512, 0);
    } else {
        // X93 mode == 1: Batch 2 routed_gu || sh_quant -> Batch 3 routed_quant || sh_down -> Batch 4 routed_down.
        launch_routed_gu();
        musa_cdm_overlap_mark_disjoint_next(st);
        imma_u4_quant_h512_range_kernel<<<2, 128, 0, st>>>(
            h_buf, shared_append->sh_h_buf, rr, rr, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        imma_u4_quant_h512_range_kernel<<<16, 128, 0, st>>>(
            h_buf, nullptr, rr, 0, h_u32_preq, h_sc_preq, h_su_preq, 512, nullptr);
        musa_cdm_overlap_mark_disjoint_next(st);
        imma_u4_shared_down_fw256_r2_kernel<<<16, 256, 0, st>>>(
            sh_d, shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            h_u32_preq, h_sc_preq, h_su_preq, shared_append->sh_out,
            rr, info.n_embd, 512, shared_append->down_scale);
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false, false, true, false, true><<<dim3(16, 16), 256, 0, st>>>(
            d_slots_layer, ids_use, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
            nullptr, 0u, 0u, nullptr, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 512, 0);
    }
    return true;
}

// Wave X12-B2: Standalone compact LPT dedup dispatcher (R in {4, 8}, 0 extra VRAM, subr2 backend).
// Kept outside imma_launch_moe_dedup_rN so legacy launch-set audits stay 100% undisturbed.
template <int R>
static inline bool imma_try_launch_moe_compact_dedup(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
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
    cudaStream_t st,
    bool gu_only = false) {
    static_assert(R == 4 || R == 8);
    if (!imma_musa_moe_compact_dedup_enabled()) return false;
    if (imma_musa_moe_per32_h_enabled() || imma_musa_moe_dedup_down_r64_enabled() ||
        !imma_musa_moe_dedup_subr2_enabled()) return false;
    if (gu_only || !do_inline_route || !inline_route || !inline_route->rl ||
        !inline_route->d_ids || !inline_route->d_wts) return false;
    if (inline_route->n_expert <= 0 || inline_route->n_expert > 256) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 3 || n > R || rr != n * 8) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out || shared_append->w_down->n_in != 512)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* plan = reinterpret_cast<ImmaCompactDedupPlan*>(h_preq_sb + kImmaCompactDedupPlanOffset);
    imma_u4_route_top8_and_compact_dedup_kernel<<<1, 256, 0, st>>>(
        inline_route->rl, inline_route->n_expert, n,
        inline_route->d_ids, inline_route->d_wts, plan, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());

    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, true, split_proj>
                <<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                    d_slots_layer, plan,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, false, split_proj>
                <<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                    d_slots_layer, plan,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (imma_musa_moe_down_prequant_enabled()) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
        if (tot_h > 0 && (u32_b + sc_b + su_b) <= kImmaCompactDedupPlanOffset) {
            h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
            h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
            h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
            imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
                h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
                h_u32_preq, h_sc_preq, h_su_preq);
        }
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq);
            } else {
                imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr);
        } else {
            imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

// Wave X138 (O-24): Standalone pre-routed d_ids -> ImmaCompactDedupPlan builder for R=3
// (0-shfl, 0-atomic, descending LPT order so active slots [0..u-1] pack at the front).
__global__ void __launch_bounds__(256, 4)
imma_u4_build_compact_dedup_plan_from_ids_r3_kernel(const int32_t* __restrict__ d_ids,
                                                    int n,
                                                    ImmaCompactDedupPlan* __restrict__ plan) {
    const int tid = int(threadIdx.x);
    const int rr = n * 8;
    __shared__ int32_t s_ids[32];
    __shared__ int32_t s_u_eid[32];
    __shared__ int32_t s_u_cnt[32];
    __shared__ int32_t s_out_slot[64];
    __shared__ uint64_t s_dp[32];
    __shared__ uint64_t s_tp[32];

    if (tid < rr) s_ids[tid] = d_ids[tid];
    if (tid < 64) s_out_slot[tid] = -1;
    __syncthreads();

    if (tid < rr) {
        const int tok = tid >> 3;
        const int slot = tid & 7;
        const int eid = s_ids[tid];
        int c = 0;
        uint64_t dp = 0ULL;
        uint64_t tp = 0ULL;
        if (eid >= 0) {
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ids[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool seen_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ids[idx] == eid) {
                        seen_prev = true;
                        break;
                    }
                }
                if (!seen_prev) {
                    c = 1;
                    dp = uint64_t(tid);
                    tp = uint64_t(tok);
                    for (int tn = tok + 1; tn < n; ++tn) {
                        for (int s = 0; s < 8; ++s) {
                            if (s_ids[tn * 8 + s] == eid) {
                                const int da = tn * 8 + s;
                                dp |= uint64_t(da) << (c * 8);
                                tp |= uint64_t(tn) << (c * 8);
                                ++c;
                                break;
                            }
                        }
                    }
                }
            } else {
                c = 1;
                dp = uint64_t(tid);
                tp = uint64_t(tok);
            }
        }
        s_u_eid[tid] = (c > 0) ? eid : -1;
        s_u_cnt[tid] = c;
        s_dp[tid] = dp;
        s_tp[tid] = tp;
    }
    __syncthreads();

    if (tid < rr) {
        const int c = s_u_cnt[tid];
        if (c > 0) {
            int pos = 0;
#pragma unroll 1
            for (int b = 0; b < rr; ++b) {
                const int cb = s_u_cnt[b];
                if (cb > c || (cb == c && b < tid)) ++pos;
            }
            s_out_slot[pos] = tid;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int src = (tid < rr) ? s_out_slot[tid] : -1;
        if (src >= 0) {
            plan->eid[tid] = s_u_eid[src];
            plan->cnt[tid] = s_u_cnt[src];
            plan->dst_pack[tid] = s_dp[src];
            plan->tok_pack[tid] = s_tp[src];
        } else {
            plan->eid[tid] = -1;
            plan->cnt[tid] = 0;
            plan->dst_pack[tid] = 0ULL;
            plan->tok_pack[tid] = 0ULL;
        }
    }
}

// Wave X138 (O-24): Standalone 1-pass R=3 compact MoE GU kernel (V2_union_cnt_v4:
// 256-CTA full wave when u <= 15 / total_slots <= 16, union SMEM <= 2 KiB, on-demand cnt
// uint4 vectorized x load, #pragma unroll 1, zero outer tile loop, 0-shfl, 0-atomic, 0-ULP).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const ImmaCompactDedupPlan* __restrict__ plan,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base,
                                                   size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base,
                                                   size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf,
                                                   float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int slot_base) {
    const int by = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (by == 0);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint32_t dst_pack = 0u;
    uint32_t tok_pack = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = 3;
        dst_pack = 0u | (1u << 8) | (2u << 16);
        tok_pack = dst_pack;
    } else {
        const int a = slot_base + (HAS_SHARED ? (by - 1) : by);
        if (a >= rr) return;
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = uint32_t(plan->dst_pack[a] & 0xFFFFFFULL);
        tok_pack = uint32_t(plan->tok_pack[a] & 0xFFFFFFULL);
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    alignas(16) __shared__ union {
        uint32_t x_buf[3][128];
        uint32_t r_buf[256];
        uint32_t u_buf[3][32];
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
        uint32_t dst_pack;
        uint32_t tok_pack;
        float g_oscale;
        float u_oscale;
        float c_lim;
        int cnt;
    } sel_s;
    static_assert(sizeof(sm) + sizeof(sel_s) <= 2048u, "R3 compact GU SMEM must stay <= 2 KiB");

    if (tid == 0) {
        sel_s = {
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
            dst_pack,
            tok_pack,
            is_sh ? sh_g_scale : 1.0f,
            is_sh ? sh_u_scale : 1.0f,
            is_sh ? sh_clamp : clamp_limit,
            cnt,
        };
    }
    __syncthreads();

    auto* smp = &sm;
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* selp = &sel_s;
#else
    const volatile auto* selp = &sel_s;
#endif
    const int bx_it = int(blockIdx.x);
    const int lane_it = (bx_it & 1) * 128 + (tid & 127);
    const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
    HERD_GLOBAL_PTR(const uint4) wg_it =
        HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? selp->u_ptr0 : selp->g_ptr0) + wb_it;

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u;
#pragma unroll 1
    for (int chunk = 0; chunk < 4; ++chunk) {
        if (chunk > 0) __syncthreads();
        {
            const int c_cnt = selp->cnt;
            const uint32_t tp = selp->tok_pack;
            const uint32_t* x_cur = selp->x_u32;
            const int u4_off = chunk * 32;
            if (tid < 32) {
                reinterpret_cast<uint4*>(smp->x_buf[0])[tid] =
                    reinterpret_cast<const uint4*>(x_cur + size_t(tp & 0xFFu) * 512u)[u4_off + tid];
            } else if (tid < 64 && c_cnt > 1) {
                const int l = tid - 32;
                reinterpret_cast<uint4*>(smp->x_buf[1])[l] =
                    reinterpret_cast<const uint4*>(x_cur + size_t((tp >> 8) & 0xFFu) * 512u)[u4_off + l];
            } else if (tid >= 64 && tid < 96 && c_cnt > 2) {
                const int l = tid - 64;
                reinterpret_cast<uint4*>(smp->x_buf[2])[l] =
                    reinterpret_cast<const uint4*>(x_cur + size_t((tp >> 16) & 0xFFu) * 512u)[u4_off + l];
            }
        }
        __syncthreads();

        const int c_cnt = selp->cnt;
        const bool has1 = (c_cnt > 1);
        const bool has2 = (c_cnt > 2);
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const uint4 g = wg_it[0];
            wg_it += 256u;
            const int ko = k * 32 + (tid & 3);
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                ag0 = __dp4a(lo, smp->x_buf[0][ko + off],     ag0);
                ag0 = __dp4a(hi, smp->x_buf[0][ko + off + 4], ag0);
                if (has1) {
                    ag1 = __dp4a(lo, smp->x_buf[1][ko + off],     ag1);
                    ag1 = __dp4a(hi, smp->x_buf[1][ko + off + 4], ag1);
                }
                if (has2) {
                    ag2 = __dp4a(lo, smp->x_buf[2][ko + off],     ag2);
                    ag2 = __dp4a(hi, smp->x_buf[2][ko + off + 4], ag2);
                }
            };
            step_w(g.x, 0);
            step_w(g.y, 8);
            step_w(g.z, 16);
            step_w(g.w, 24);
        }
    }

    const int c_end = selp->cnt;
    __syncthreads();
    smp->r_buf[tid] = ag0;
    __syncthreads();
    if ((tid & 3) == 0) ag0 = (smp->r_buf[tid] + smp->r_buf[tid + 1]) + (smp->r_buf[tid + 2] + smp->r_buf[tid + 3]);
    if (c_end > 1) {
        __syncthreads();
        smp->r_buf[tid] = ag1;
        __syncthreads();
        if ((tid & 3) == 0) ag1 = (smp->r_buf[tid] + smp->r_buf[tid + 1]) + (smp->r_buf[tid + 2] + smp->r_buf[tid + 3]);
    }
    if (c_end > 2) {
        __syncthreads();
        smp->r_buf[tid] = ag2;
        __syncthreads();
        if ((tid & 3) == 0) ag2 = (smp->r_buf[tid] + smp->r_buf[tid + 1]) + (smp->r_buf[tid + 2] + smp->r_buf[tid + 3]);
    }
    __syncthreads();

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int col = lt >> 2;
    if (half == 1 && k4 == 0) {
        smp->u_buf[0][col] = ag0;
        if (c_end > 1) smp->u_buf[1][col] = ag1;
        if (c_end > 2) smp->u_buf[2][col] = ag2;
    }
    __syncthreads();

    if (half == 0 && k4 == 0) {
        const int row = int(blockIdx.x) * 32 + col;
        const uint32_t wgs7 = selp->wg_sum[row] << 7;
        const float wgs_c = selp->wg_sc[row] * selp->g_oscale;
        const uint32_t wus7 = selp->wu_sum[row] << 7;
        const float wus_c = selp->wu_sc[row] * selp->u_oscale;
        const uint32_t ep_d = selp->dst_pack;
        const uint32_t ep_t = selp->tok_pack;
        const float cl = selp->c_lim;
        float* out_base = selp->out_base;
        const uint32_t* x_sums_ep = selp->x_sums;
        const float* x_scales_ep = selp->x_scales;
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
        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, smp->u_buf[0][col]);
        if (c_end > 1) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, smp->u_buf[1][col]);
        }
        if (c_end > 2) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu), ag2, smp->u_buf[2][col]);
        }
    }
}

// Wave X138 (O-24): Standalone 1-pass R=3 compact MoE DOWN kernel (prequantized h_u32,
// 256-CTA full wave when u <= 15 / total_slots <= 16, on-demand cnt uint4 load,
// #pragma unroll 1, zero outer tile loop, 0-shfl, 0-atomic, 0-ULP).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_r3_compact_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const ImmaCompactDedupPlan* __restrict__ plan,
                                                    float* __restrict__ d_buf,
                                                    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                    int n_embd, int rr,
                                                    const uint8_t* __restrict__ sh_down_base,
                                                    size_t sh_d_sc_off, size_t sh_d_su_off,
                                                    float* __restrict__ sh_out, float sh_d_scale,
                                                    const uint32_t* __restrict__ h_u32_preq,
                                                    const float* __restrict__ h_sc_preq,
                                                    const uint32_t* __restrict__ h_su_preq,
                                                    int slot_base) {
    const int by = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (by == 0);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint32_t dst_pack = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = 3;
        dst_pack = 0u | (1u << 8) | (2u << 16);
    } else {
        const int a = slot_base + (HAS_SHARED ? (by - 1) : by);
        if (a >= rr) return;
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = uint32_t(plan->dst_pack[a] & 0xFFFFFFULL);
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    alignas(16) __shared__ uint32_t sh[3][128];
    __shared__ uint32_t s_red[256];
    __shared__ float s_hsc[3];
    __shared__ uint32_t s_hsu[3];
    alignas(8) __shared__ struct {
        const float* wd_sc;
        const uint32_t* wd_sum;
        float* out_base;
        const uint8_t* d_ptr0;
        uint32_t dst_pack;
        float d_oscale;
        int cnt;
        int n_embd;
    } sel_s;
    static_assert(sizeof(sh) + sizeof(s_red) + sizeof(s_hsc) + sizeof(s_hsu) + sizeof(sel_s) <= 2800u,
                  "R3 compact DOWN SMEM must stay <= 2,800 B (<< 3,072 B cliff)");

    {
        const int base_off = is_sh ? rr : 0;
        const int idx0 = base_off + int(dst_pack & 0xFFu);
        const int idx1 = base_off + int((dst_pack >> 8) & 0xFFu);
        const int idx2 = base_off + int((dst_pack >> 16) & 0xFFu);
        if (tid < 32) {
            reinterpret_cast<uint4*>(sh[0])[tid] =
                reinterpret_cast<const uint4*>(h_u32_preq + size_t(idx0) * 128u)[tid];
        } else if (tid < 64 && cnt > 1) {
            const int l = tid - 32;
            reinterpret_cast<uint4*>(sh[1])[l] =
                reinterpret_cast<const uint4*>(h_u32_preq + size_t(idx1) * 128u)[l];
        } else if (tid >= 64 && tid < 96 && cnt > 2) {
            const int l = tid - 64;
            reinterpret_cast<uint4*>(sh[2])[l] =
                reinterpret_cast<const uint4*>(h_u32_preq + size_t(idx2) * 128u)[l];
        }
        if (tid == 0) {
            s_hsc[0] = h_sc_preq[idx0];
            s_hsu[0] = h_su_preq[idx0];
            if (cnt > 1) {
                s_hsc[1] = h_sc_preq[idx1];
                s_hsu[1] = h_su_preq[idx1];
            }
            if (cnt > 2) {
                s_hsc[2] = h_sc_preq[idx2];
                s_hsu[2] = h_su_preq[idx2];
            }
            sel_s = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
            };
        }
    }
    __syncthreads();

#if defined(__HIP_DEVICE_COMPILE__)
    const auto* selp = &sel_s;
#else
    const volatile auto* selp = &sel_s;
#endif
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
        HERD_KEEP_REG_1(tile);
#endif
        const int c_cnt = selp->cnt;
        const bool has1 = (c_cnt > 1);
        const bool has2 = (c_cnt > 2);
        HERD_GLOBAL_PTR(const uint4) wp =
            HERD_AS_GLOBAL(const uint4, selp->d_ptr0) +
            size_t(int(blockIdx.x) * 2 + tile) * 4u * 256u + size_t(tid);
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const uint4 w0 = wp[size_t(kt) * 256u];
            const int ko = kt * 32 + (tid & 3);
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, sh[0][ko + off],     a0);
                a0 = __dp4a(hi, sh[0][ko + off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, sh[1][ko + off],     a1);
                    a1 = __dp4a(hi, sh[1][ko + off + 4], a1);
                }
                if (has2) {
                    a2 = __dp4a(lo, sh[2][ko + off],     a2);
                    a2 = __dp4a(hi, sh[2][ko + off + 4], a2);
                }
            };
            step_w(w0.x, 0);
            step_w(w0.y, 8);
            asm volatile("" ::: "memory");
            step_w(w0.z, 16);
            step_w(w0.w, 24);
        }

        __syncthreads();
        s_red[tid] = a0;
        __syncthreads();
        if ((tid & 3) == 0) a0 = (s_red[tid] + s_red[tid + 1]) + (s_red[tid + 2] + s_red[tid + 3]);
        if (has1) {
            __syncthreads();
            s_red[tid] = a1;
            __syncthreads();
            if ((tid & 3) == 0) a1 = (s_red[tid] + s_red[tid + 1]) + (s_red[tid + 2] + s_red[tid + 3]);
        }
        if (has2) {
            __syncthreads();
            s_red[tid] = a2;
            __syncthreads();
            if ((tid & 3) == 0) a2 = (s_red[tid] + s_red[tid + 1]) + (s_red[tid + 2] + s_red[tid + 3]);
        }

        if ((tid & 3) == 0) {
            const int r0 = (int(blockIdx.x) * 2 + tile) * 64 + (tid >> 2);
            const uint32_t wds7_0 = selp->wd_sum[r0] << 7;
            const float wds_c0 = selp->wd_sc[r0] * selp->d_oscale;
            const uint32_t ep_d = selp->dst_pack;
            float* out_base = selp->out_base;
            const int ep_n_embd = selp->n_embd;
            auto emit_one = [&](int dst_idx, int mi, unsigned int acc) {
                const int32_t sd = int32_t(acc - wds7_0 - (s_hsu[mi] << 3) + (512u << 10));
                out_base[size_t(dst_idx) * size_t(ep_n_embd) + size_t(r0)] = float(sd) * (wds_c0 * s_hsc[mi]);
            };
            emit_one(int(ep_d & 0xFFu), 0, a0);
            if (has1) emit_one(int((ep_d >> 8) & 0xFFu), 1, a1);
            if (has2) emit_one(int((ep_d >> 16) & 0xFFu), 2, a2);
        }
    }
}

static inline bool imma_try_launch_moe_r3_compact(
    const void* const* d_slots_layer,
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
    if (!imma_musa_moe_r3_compact_enabled()) return false;
    const auto* inf = &info;
    const auto* cxp = &cx;
    if (n != 3 || rr != 24 || inf->n_embd != 2048 || inf->n_ff != 512 || inf->is_u3) return false;
    if (!imma_musa_moe_dedup_subr2_enabled() || !imma_musa_moe_down_prequant_enabled()) return false;
    if (imma_musa_moe_per32_h_enabled() || imma_musa_moe_dedup_down_r64_enabled()) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out ||
                      !shared_append->sh_h_buf || shared_append->w_down->n_in != 512)) return false;
    if (((reinterpret_cast<uintptr_t>(cxp->x_u32) | reinterpret_cast<uintptr_t>(h_buf) |
          reinterpret_cast<uintptr_t>(d_buf)) & 15u) != 0u) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    const int tot_h = rr + (append_sh ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
    if (tot_h <= 0 || (u32_b + sc_b + su_b) > kImmaCompactDedupPlanOffset) return false;

    auto* plan = reinterpret_cast<ImmaCompactDedupPlan*>(h_preq_sb + kImmaCompactDedupPlanOffset);
    if (do_inline_route) {
        if (!inline_route || !inline_route->rl || !inline_route->d_ids || !inline_route->d_wts ||
            inline_route->n_expert < 8 || inline_route->n_expert > 256) return false;
        imma_u4_route_top8_and_compact_dedup_kernel<<<1, 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, 3,
            inline_route->d_ids, inline_route->d_wts, plan,
            imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    } else {
        if (!ids_use) return false;
        imma_u4_build_compact_dedup_plan_from_ids_r3_kernel<<<1, 256, 0, st>>>(ids_use, 3, plan);
    }

    // Full 256-CTA wave (dim3(16, 16)) handles u <= 15 (with 1-slot Shared => total_slots <= 16)
    // or u <= 16 (no Shared); overflow tail launch guards rare u > 15/16 beats in static Graphs.
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<true><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us, 0);
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<false><<<dim3(16u, 9u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 15);
    } else {
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<false><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 0);
        imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<false><<<dim3(16u, 8u), 256, 0, st>>>(
            d_slots_layer, plan, cxp->x_u32, cxp->x_scales, cxp->x_sums, h_buf,
            inf->gate_off, inf->up_off, inf->gu_scales_off, inf->gu_wsums_off,
            rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 16);
    }

    auto* h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
    imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
        h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
        h_u32_preq, h_sc_preq, h_su_preq, 512);

    if (append_sh) {
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<true><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            shared_append->sh_out, shared_append->down_scale,
            h_u32_preq, h_sc_preq, h_su_preq, 0);
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<false><<<dim3(16u, 9u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            nullptr, 0, 0, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 15);
    } else {
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<false><<<dim3(16u, 16u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            nullptr, 0, 0, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 0);
        imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<false><<<dim3(16u, 8u), 256, 0, st>>>(
            d_slots_layer, plan, d_buf,
            inf->down_off, inf->d_scales_off, inf->d_wsums_off, inf->n_embd, rr,
            nullptr, 0, 0, nullptr, 1.0f,
            h_u32_preq, h_sc_preq, h_su_preq, 16);
    }
    return true;
}

// Wave X10-B1: Standalone PerGroup32 MoE GU -> DOWN dispatcher (eliminates 40x/beat quant_h512_batch,
// reuses 64 KiB imma_moe_h_preq_scratch with 0 extra VRAM, returns false for lossless fallback).
template <int R>
static inline bool imma_try_launch_moe_dedup_per32(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float sh_cl, float sh_gs, float sh_us,
    unsigned r2_layout,
    bool gu_only,
    cudaStream_t st) {
    if (!imma_musa_moe_per32_h_enabled()) return false;
    if (gu_only || info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (imma_musa_moe_dedup_down_r64_enabled()) return false;
    if (append_sh && !run_sh_gu) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out || shared_append->w_down->n_in != 512)) return false;
    if (n <= 0 || n > R || rr <= 0 || rr > R * 8) return false;

    const int tot_h = rr + ((run_sh_gu || append_sh) ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 128u * sizeof(uint32_t));
    const size_t sc_b = imma_align16(size_t(tot_h) * 16u * sizeof(float));
    const size_t bi_b = imma_align16(size_t(tot_h) * 16u * sizeof(int32_t));
    if (tot_h <= 0 || u32_b + sc_b + bi_b > (size_t(64) << 10)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* h_u32_p = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_p = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_bi_p = reinterpret_cast<int32_t*>(h_preq_sb + u32_b + sc_b);

    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = (R == 2) ? r2_layout : imma_musa_moe_subr2_layout();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, true, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums,
                h_u32_p, h_sc_p, h_bi_p,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit,
                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, false, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums,
                h_u32_p, h_sc_p, h_bi_p,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit,
                nullptr, 0, 0, nullptr, 0, 0,
                0.0f, 1.0f, 1.0f);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    if (imma_musa_moe_per32_down_r64_enabled()) {
        if (append_sh) {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, true>
                <<<dim3(info.n_embd / 64, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off,
                    shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, false>
                <<<dim3(info.n_embd / 64, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    nullptr, 0, nullptr, 1.0f);
        }
        return true;
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, true, serial_tile>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off,
                    shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, false, serial_tile>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    nullptr, 0, nullptr, 1.0f);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

// Wave X26-B: Fail-closed toggle enabling 2-deep weight prefetch in GU R16 subr2 kernel (0-ULP, default ON).
static inline bool imma_musa_moe_gu_r16_prefetch_enabled() noexcept { return true; }

// Wave X36-B: Fail-closed opt-in toggle enabling 128-slot Compact LPT Dedup Plan for R=16 U4 MoE (0-ULP).
// Default OFF after S80 b16_288/b16_16uniq A/B showed +2.8..+4.2 ms/beat regression from 1-CTA serial 16-token
// routing (~190 us/layer vs 16-CTA parallel route_top8_batch); retained opt-in.
static inline bool imma_musa_moe_r16_compact_plan_enabled() noexcept { return false; }

static inline bool imma_try_launch_moe_dedup_plan_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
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
    if (!imma_musa_moe_r16_compact_plan_enabled()) return false;
    if (!do_inline_route || !inline_route || !inline_route->rl ||
        !inline_route->d_ids || !inline_route->d_wts) return false;
    if (inline_route->n_expert < 8 || inline_route->n_expert > 256) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 9 || n > 16 || rr != n * 8) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* plan = reinterpret_cast<ImmaCompactDedupPlan128*>(h_preq_sb + kImmaCompactDedupPlan128Offset);
    imma_u4_route_top8_and_compact_dedup_r16_kernel<<<1, 256, 0, st>>>(
        inline_route->rl, inline_route->n_expert, n,
        inline_route->d_ids, inline_route->d_wts, plan, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());

    const int sh_slots = (n + 1) >> 1;
    const int y_gu = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();
    const bool gu_prefetch_w = imma_musa_moe_gu_r16_prefetch_enabled();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (gu_prefetch_w) {
            if (run_sh_gu) {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<true, split_proj, true>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<false, split_proj, true>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        } else {
            if (run_sh_gu) {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<true, split_proj, false>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u4_moe_decode_gu_sk2_plan_subr2_r16_256_kernel<false, split_proj, false>
                    <<<dim3(16, y_gu), 256, 0, st>>>(
                        d_slots_layer, plan,
                        cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (imma_musa_moe_down_prequant_enabled()) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
        if (tot_h > 0 && (u32_b + sc_b + su_b) <= kImmaCompactDedupPlan128Offset) {
            h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
            h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
            h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
            imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
                h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
                h_u32_preq, h_sc_preq, h_su_preq);
        }
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq);
            } else {
                imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr);
        } else {
            imma_u4_moe_decode_down_fw256_plan_subr2_r16_inline_q512_kernel<false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

// Wave X37-B: Fail-closed toggle enabling 4-Cluster kSubR=4 U4 MoE R=16 path (0-ULP, default ON).
static inline bool imma_musa_moe_r16_subr4_enabled() noexcept { return true; }

// Wave X41-C1: Fail-closed opt-in toggle for 1-pass SubR=4 U4 DOWN kernel (0 reloads, 2 barriers, default OFF).
static inline bool imma_musa_moe_r16_subr4_dn1p_enabled() noexcept { return false; }

// Wave X41-C1: Fail-closed opt-in toggle for 1x-weight-read native IMMA Shared Expert on R=16 (default OFF).
static inline bool imma_musa_moe_r16_sh_imma1x_enabled() noexcept { return false; }

