template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false, class Route>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const Route* __restrict__ routes,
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
                                                   int sh_n_ff = 512) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sp_g_sep[128];
    __shared__ unsigned int sp_u_sep[128];
    __shared__ int32_t s_ti[32];

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
    } else if constexpr (std::is_same_v<Route, RocmRouteSlot>) {
        const RocmRouteSlot slot = routes[a];
        if (slot.count == 0 || slot.eid < 0) return;
        eid = slot.eid;
        cnt = slot.count;
        d_sub = slot.dst_pack;
        t_sub = slot.tok_pack;
    } else {
        if (tid < 32) s_ti[tid] = (tid < rr) ? routes[tid] : -1;
        __syncthreads();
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
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();
    if (tid == 0) {
        s_ti[0] = eid;
        s_ti[1] = int32_t(d_sub);
        s_ti[2] = int32_t(t_sub);
        s_ti[3] = m_sub;
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + lt) + size_t(half * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (half == 0 && k4 == 0) {
            const int row_pf = b32 * 32 + (lt >> 2);
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    u4_reduce4_u32_pair_smem(ag0, au0, sx);
    if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sx);
    if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sx);
    if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sx);

    if (half == 1 && k4 == 0) {
        const int col = lt >> 2;
        sp_g_sep[0 * 32 + col] = ag0; sp_u_sep[0 * 32 + col] = au0;
        if (m_sub >= 2) { sp_g_sep[1 * 32 + col] = ag1; sp_u_sep[1 * 32 + col] = au1; }
        if (m_sub >= 3) { sp_g_sep[2 * 32 + col] = ag2; sp_u_sep[2 * 32 + col] = au2; }
        if (m_sub >= 4) { sp_g_sep[3 * 32 + col] = ag3; sp_u_sep[3 * 32 + col] = au3; }
    }
    __syncthreads();

    if (half == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = s_ti[0];
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = uint32_t(s_ti[1]);
        const uint32_t ep_t = uint32_t(s_ti[2]);
        const int ep_m = s_ti[3];
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const uint32_t wgs7 = PF_META ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = PF_META ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = PF_META ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = PF_META ? wus_c_pf : (wu_sc[row] * u_oscale);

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

        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                 ag0 + sp_g_sep[0 * 32 + col], au0 + sp_u_sep[0 * 32 + col]);
        if (ep_m >= 2) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                     ag1 + sp_g_sep[1 * 32 + col], au1 + sp_u_sep[1 * 32 + col]);
        }
        if (ep_m >= 3) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                     ag2 + sp_g_sep[2 * 32 + col], au2 + sp_u_sep[2 * 32 + col]);
        }
        if (ep_m >= 4) {
            emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                     ag3 + sp_g_sep[3 * 32 + col], au3 + sp_u_sep[3 * 32 + col]);
        }
    }
}

// [collapsed-switch]: two adjacent 32-row output blocks share one
// route/dedup pass and one sx activation load. Each tile recalculates its
// weight pointers and PF_META registers, clears accumulators, and executes
// the original main loop, shuffle reduction, split-K exchange, tail
// barrier, and float epilogue verbatim (strictly 0-ULP on HIP).
template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_mt2_kernel(const void* const* __restrict__ d_slots_layer,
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
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int sh_n_ff = 512) {
    const int b32_base = int(blockIdx.x) * 2;
    const int b32 = b32_base;
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= 16) return;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sp_g_sep[128];
    __shared__ unsigned int sp_u_sep[128];
    __shared__ int32_t s_ti[32];

    if (!is_sh) {
        if (tid < 32) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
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
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();
    if (tid == 0) {
        s_ti[0] = eid;
        s_ti[1] = int32_t(d_sub);
        s_ti[2] = int32_t(t_sub);
        s_ti[3] = m_sub;
    }

#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
    const int b32 = b32_base + tile;
    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + lt) + size_t(half * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (half == 0 && k4 == 0) {
            const int row_pf = b32 * 32 + (lt >> 2);
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    u4_reduce4_u32_pair_smem(ag0, au0, sx);
    if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sx);
    if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sx);
    if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sx);

    if (half == 1 && k4 == 0) {
        const int col = lt >> 2;
        sp_g_sep[0 * 32 + col] = ag0; sp_u_sep[0 * 32 + col] = au0;
        if (m_sub >= 2) { sp_g_sep[1 * 32 + col] = ag1; sp_u_sep[1 * 32 + col] = au1; }
        if (m_sub >= 3) { sp_g_sep[2 * 32 + col] = ag2; sp_u_sep[2 * 32 + col] = au2; }
        if (m_sub >= 4) { sp_g_sep[3 * 32 + col] = ag3; sp_u_sep[3 * 32 + col] = au3; }
    }
    __syncthreads();

    if (half == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = s_ti[0];
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = uint32_t(s_ti[1]);
        const uint32_t ep_t = uint32_t(s_ti[2]);
        const int ep_m = s_ti[3];
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const uint32_t wgs7 = PF_META ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = PF_META ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = PF_META ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = PF_META ? wus_c_pf : (wu_sc[row] * u_oscale);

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

        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                 ag0 + sp_g_sep[0 * 32 + col], au0 + sp_u_sep[0 * 32 + col]);
        if (ep_m >= 2) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                     ag1 + sp_g_sep[1 * 32 + col], au1 + sp_u_sep[1 * 32 + col]);
        }
        if (ep_m >= 3) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                     ag2 + sp_g_sep[2 * 32 + col], au2 + sp_u_sep[2 * 32 + col]);
        }
        if (ep_m >= 4) {
            emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                     ag3 + sp_g_sep[3 * 32 + col], au3 + sp_u_sep[3 * 32 + col]);
        }
    }
    __syncthreads();
    }
}

// [collapsed-switch]: dual-lane epilogue for the LV64 GU kernel.
// On HIP, k4=0 and k4=1 both hold the complete shuffled half partials,
// so they emit even/odd routed rows in parallel. Non-HIP falls back to
// the single k4==0 lane. All arithmetic and output indices are verbatim.
template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_epi2_kernel(const void* const* __restrict__ d_slots_layer,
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
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int sh_n_ff = 512) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sp_g_sep[128];
    __shared__ unsigned int sp_u_sep[128];
    __shared__ int32_t s_ti[32];

    if (!is_sh) {
        if (tid < 32) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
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
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();
    if (tid == 0) {
        s_ti[0] = eid;
        s_ti[1] = int32_t(d_sub);
        s_ti[2] = int32_t(t_sub);
        s_ti[3] = m_sub;
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + lt) + size_t(half * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (half == 0 && k4 == 0) {
            const int row_pf = b32 * 32 + (lt >> 2);
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + half * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    u4_reduce4_u32_pair_smem(ag0, au0, sx);
    if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sx);
    if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sx);
    if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sx);

    if (half == 1 && k4 == 0) {
        const int col = lt >> 2;
        sp_g_sep[0 * 32 + col] = ag0; sp_u_sep[0 * 32 + col] = au0;
        if (m_sub >= 2) { sp_g_sep[1 * 32 + col] = ag1; sp_u_sep[1 * 32 + col] = au1; }
        if (m_sub >= 3) { sp_g_sep[2 * 32 + col] = ag2; sp_u_sep[2 * 32 + col] = au2; }
        if (m_sub >= 4) { sp_g_sep[3 * 32 + col] = ag3; sp_u_sep[3 * 32 + col] = au3; }
    }
    __syncthreads();

#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kEpiLanes = 2;
#else
    constexpr int kEpiLanes = 1;
#endif
    if (half == 0 && k4 < kEpiLanes) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = s_ti[0];
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = uint32_t(s_ti[1]);
        const uint32_t ep_t = uint32_t(s_ti[2]);
        const int ep_m = s_ti[3];
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const bool use_pf = PF_META && (k4 == 0);
        const uint32_t wgs7 = use_pf ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = use_pf ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = use_pf ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = use_pf ? wus_c_pf : (wu_sc[row] * u_oscale);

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

        if (k4 == 0) {
            emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                     ag0 + sp_g_sep[0 * 32 + col], au0 + sp_u_sep[0 * 32 + col]);
            if (ep_m >= 3) {
                emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                         ag2 + sp_g_sep[2 * 32 + col], au2 + sp_u_sep[2 * 32 + col]);
            }
        } else {
            if (ep_m >= 2) {
                emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                         ag1 + sp_g_sep[1 * 32 + col], au1 + sp_u_sep[1 * 32 + col]);
            }
            if (ep_m >= 4) {
                emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                         ag3 + sp_g_sep[3 * 32 + col], au3 + sp_u_sep[3 * 32 + col]);
            }
        }
    }
}

// [collapsed-switch]: row-repartitioned LV64 GU kernel. Each 128-thread
// half owns 16 disjoint output rows over the full K (8 lanes/row), eliminating
// the split-K sp_g_sep/sp_u_sep SMEM exchange and the tail __syncthreads.
// Strictly 0-ULP: identical __dp4a product set per output element, uint32
// modulo addition is associative/commutative, float epilogue verbatim.
template <bool HAS_SHARED, bool PREFETCH, bool PAIR_LOAD = false, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_r4_fs_lv64_ser_kernel(const void* const* __restrict__ d_slots_layer,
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
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                   int sh_n_ff = 512) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;

    __shared__ uint32_t sx[2048];
    __shared__ int32_t s_ti[32];

    if (!is_sh) {
        if (tid < 32) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    uint32_t t_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
        t_sub = 0x03020100u;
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
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        t_sub |= uint32_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
            t_sub = uint32_t(tok);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (exp_base + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (exp_base + up_off);

    const int m_sub = min(4, cnt);
    const int qg = tid >> 6;
    const int l64 = tid & 63;
    const int pq = qg * 64 + l64;
    uint32_t* const sx_w = sx + qg * 512;
    {
        const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sx_w[0 * 64 + l64] = xr0[pq];
        sx_w[256 + 0 * 64 + l64] = xr0[256 + pq];
    }
    if (m_sub >= 2) {
        const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
        sx_w[1 * 64 + l64] = xr1[pq];
        sx_w[256 + 1 * 64 + l64] = xr1[256 + pq];
    }
    if (m_sub >= 3) {
        const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
        sx_w[2 * 64 + l64] = xr2[pq];
        sx_w[256 + 2 * 64 + l64] = xr2[256 + pq];
    }
    if (m_sub >= 4) {
        const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
        sx_w[3 * 64 + l64] = xr3[pq];
        sx_w[256 + 3 * 64 + l64] = xr3[256 + pq];
    }
    __syncthreads();

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int lr = lt >> 3;
    const int lane8 = lt & 7;
    const int k4 = lane8 & 3;
    const int kh = lane8 >> 2;
    const int col = half * 16 + lr;
    const size_t w_base = size_t(b32 >> 1) * 4096u + size_t((b32 & 1) * 128 + col * 4 + k4) + size_t(kh * 8) * 256u;
    const uint4* wg_it = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wu_it = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    uint32_t wgs7_pf = 0u, wus7_pf = 0u;
    float wgs_c_pf = 0.0f, wus_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (lane8 == 0) {
            const int row_pf = b32 * 32 + col;
            const size_t g_sc_o = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_o = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_o = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_o = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_os = is_sh ? sh_g_scale : 1.0f;
            const float u_os = is_sh ? sh_u_scale : 1.0f;
            wgs7_pf = reinterpret_cast<const uint32_t*>(g_ptr0 + g_su_o)[row_pf] << 7;
            wus7_pf = reinterpret_cast<const uint32_t*>(u_ptr0 + u_su_o)[row_pf] << 7;
            wgs_c_pf = reinterpret_cast<const float*>(g_ptr0 + g_sc_o)[row_pf] * g_os;
            wus_c_pf = reinterpret_cast<const float*>(u_ptr0 + u_sc_o)[row_pf] * u_os;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (PREFETCH) {
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + kh * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
            }
        }
    } else if constexpr (PAIR_LOAD) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + kh * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                const uint4 u = wu_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* const sx_ph = sx + p * 512 + kh * 256;
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const int ko = k * 32 + k4;
                const uint4 g = wg_it[0];
                dp_u4_r4(g, sx_ph, ko, m_sub, ag0, ag1, ag2, ag3);
                if (k + 1 < 2 || p < 3) wg_it += 256u;
                asm volatile("" ::: "memory");
                const uint4 u = wu_it[0];
                dp_u4_r4(u, sx_ph, ko, m_sub, au0, au1, au2, au3);
                if (k + 1 < 2 || p < 3) wu_it += 256u;
            }
        }
    }

    auto reduce8_pair = [&](unsigned int& a, unsigned int& b, uint32_t* s) {
#if defined(__HIP_DEVICE_COMPILE__)
        (void)s;
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        b += __shfl_xor_sync(0xffffffffu, b, 1);
        b += __shfl_xor_sync(0xffffffffu, b, 2);
        b += __shfl_xor_sync(0xffffffffu, b, 4);
#else
        s[tid] = a;
        s[256 + tid] = b;
        __syncthreads();
        if (lane8 == 0) {
            unsigned int sa = 0u, sb = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) { sa += s[tid + i]; sb += s[256 + tid + i]; }
            a = sa; b = sb;
        }
        __syncthreads();
#endif
    };
    reduce8_pair(ag0, au0, sx);
    if (m_sub >= 2) reduce8_pair(ag1, au1, sx);
    if (m_sub >= 3) reduce8_pair(ag2, au2, sx);
    if (m_sub >= 4) reduce8_pair(ag3, au3, sx);

    if (lane8 == 0) {
        const int row = b32 * 32 + col;
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = eid;
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = d_sub;
        const uint32_t ep_t = t_sub;
        const int ep_m = m_sub;
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
        const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
        const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
        const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
        const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
        const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
        const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
        const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
        const float cl = ep_is_sh ? sh_clamp : clamp_limit;
        float* const out_base = ep_is_sh ? sh_h_buf : h_buf;
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
        const uint32_t wgs7 = PF_META ? wgs7_pf : (wg_sum[row] << 7);
        const uint32_t wus7 = PF_META ? wus7_pf : (wu_sum[row] << 7);
        const float wgs_c = PF_META ? wgs_c_pf : (wg_sc[row] * g_oscale);
        const float wus_c = PF_META ? wus_c_pf : (wu_sc[row] * u_oscale);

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

        emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                 ag0, au0);
        if (ep_m >= 2) {
            emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                     ag1, au1);
        }
        if (ep_m >= 3) {
            emit_row(int((ep_d >> 16) & 0xFFu), int((ep_t >> 16) & 0xFFu),
                     ag2, au2);
        }
        if (ep_m >= 4) {
            emit_row(int((ep_d >> 24) & 0xFFu), int((ep_t >> 24) & 0xFFu),
                     ag3, au3);
        }
    }
}

// Wave CDM-8A + Wave X8-B1: 1-CTA-per-row (128T float4, 0-shfl) batch pre-quantizer for MoE h_buf + sh_h_buf.
// 128-bit coalesced float4 load + direct linear u4_pack4_u8 writeback eliminates sh_tmp[128], cuts 9 -> 4
// barriers, and removes 36-CTA tail wave via __launch_bounds__(128, 8) (0-ULP bit-identical!).
__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_batch_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int n_sh,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out,
                                int sh_n_ff = 512,
                                const int32_t* __restrict__ d_ids = nullptr) {
    (void)n_sh;
    const int b = int(blockIdx.x);
    if (b < rr && d_ids && HERD_AS_GLOBAL(const int32_t, d_ids)[b] < 0) return;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const int row_elems = is_sh ? sh_n_ff : 512;
    const int active_v4 = row_elems >> 2;
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * size_t(row_elems)) : (h_buf + size_t(b) * 512u);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (tid < active_v4) {
        v = reinterpret_cast<const float4*>(src)[tid];
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (tid < active_v4) {
        if (row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            packed = u4_pack4_u8(v, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    const uint32_t hsu = u4_block_sum_128_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_su_out[b] = hsu;
    }
}

// Wave X93 Campaign 1: Standalone O-24 slot-range h512 pre-quantizer (b = b_offset + blockIdx.x).
// Strictly 0-ULP replica of imma_u4_quant_h512_batch_kernel so Shared slots [16..17] (2x128T) and
// Routed slots [0..15] (16x128T) can run in separate CDM-overlapped batches without touching the
// legacy batch kernel.
__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_range_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int b_offset,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out,
                                int sh_n_ff = 512,
                                const int32_t* __restrict__ d_ids = nullptr) {
    const int b = b_offset + int(blockIdx.x);
    if (b < rr && d_ids && HERD_AS_GLOBAL(const int32_t, d_ids)[b] < 0) return;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const int row_elems = is_sh ? sh_n_ff : 512;
    const int active_v4 = row_elems >> 2;
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * size_t(row_elems)) : (h_buf + size_t(b) * 512u);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (tid < active_v4) {
        v = reinterpret_cast<const float4*>(src)[tid];
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (tid < active_v4) {
        if (row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            packed = u4_pack4_u8(v, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    const uint32_t hsu = u4_block_sum_128_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_su_out[b] = hsu;
    }
}

// Wave X30-A: 1-CTA-per-row (128T float4, 0-shfl) batch pre-quantizer for U3_g256 MoE DOWN + Shared U4 DOWN.
// Emits flat128 packed uint32_t + row scale + two g256 half-row sums (shs0 = [0..255], shs1 = [256..511]),
// matching u3_quant_h512_256t bit-for-bit (0-ULP) while eliminating 16x redundant 10-barrier in-kernel quant.
__global__ void __launch_bounds__(128, 8)
imma_u3_quant_h512_batch_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int n_sh,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_shs_out) {
    (void)n_sh;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * 512u) : (h_buf + size_t(b) * 512u);
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_amax > 0.0f) {
        const float hinv = 127.0f / row_amax;
        packed = u4_pack4_u8(v, hinv, lsum);
    } else {
        lsum = 4u * 128u;
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    s_red.u[tid] = lsum;
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = s_red.u + tid * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        s_wsum[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_shs_out[size_t(b) * 2u + 0u] = s_wsum[0] + s_wsum[1];
        h_shs_out[size_t(b) * 2u + 1u] = s_wsum[2] + s_wsum[3];
    }
}

static void* g_moe_h_preq_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static void* g_gdn_scale_cx_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static void* g_u3_r8_16row_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
constexpr size_t kU3R8_16RowScratchBytes = size_t(2) << 20;

static uint8_t* imma_moe_h_preq_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_moe_h_preq_buf[dev]) return static_cast<uint8_t*>(g_moe_h_preq_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    // Wave X18-A + Wave R5-B: 128 KiB scratch (was 64 KiB) so R=16 dedup prequant (tot_h=144 -> 74,880 B) fits safely;
    // kImmaCompactDedupPlanOffset (64,000 B, tail 1,536 B for R=4/8 compact LUT) remains inside the allocation.
    if (cudaMalloc(&p, size_t(128) << 10) == cudaSuccess && p) {
        g_moe_h_preq_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static uint8_t* imma_u3_r8_16row_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_u3_r8_16row_buf[dev]) return static_cast<uint8_t*>(g_u3_r8_16row_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, kU3R8_16RowScratchBytes) == cudaSuccess && p) {
        g_u3_r8_16row_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static inline bool imma_musa_moe_down_prequant_enabled() noexcept { return true; }

static inline bool imma_musa_moe_down_prequant_r2_enabled() noexcept { return true; }

// Wave X30-A: Fail-closed toggle enabling external 128T batch h512 pre-quantization for U3_g256 MoE DOWN
// (+ Shared U4 DOWN), eliminating 16x redundant 10-barrier u3_quant_h512_256t calls per expert (0-ULP, default ON).
static inline bool imma_musa_u3_down_prequant_enabled() noexcept { return true; }

// Wave X65-D1: Fail-closed toggle enabling DEFER_LOAD=true in U3_g256 MoE GU dedup kernel
// (single live uint4 weight vector at a time, targeting <=48 VGPR for 4-CTA/MP). Default OFF until S80 A/B verified.
static inline bool imma_musa_u3_gu_defer_load_enabled() noexcept { return false; }

// Wave X10-B1: Fail-closed toggle for PerGroup32 MoE gu -> down fusion (eliminates 40x/beat quant_h512_batch,
// 0 weight repack, 0 extra VRAM via 64 KiB imma_moe_h_preq_scratch). Default OFF until S80 A/B verified.
static inline bool imma_musa_moe_per32_h_enabled() noexcept { return false; }

// Wave X12-B1: Fail-closed toggle for 32-CTA/expert single-64-row-tile PerGroup32 MoE down kernel
// (eliminates SERIAL_TILE 2-tile loop, halves epilogue barriers, drops VGPR <= 44-48V, eliminates b2 272-CTA half-wave).
static inline bool imma_musa_moe_per32_down_r64_enabled() noexcept { return false; }

// Wave X12-B2: Fail-closed toggle for compact LPT deduplication plan (subr2 backend, R in {4, 8}).
static inline bool imma_musa_moe_compact_dedup_enabled() noexcept { return false; }

// Wave X67: Fail-closed toggle to route n == 3 through the R=4 MoE dedup path
// (unlocks compact_dedup<4>, per32<4>, and down_r64<4> for wlen=3 beats). Default OFF.
static inline bool imma_musa_moe_r3_use_r4_enabled() noexcept { return false; }

// Wave X68: Fail-closed toggle to compact B=2 (y_total == 17) MoE GU/DOWN grids
// from dim3(16, 17) (272 CTAs, 8.5-wave tail on 32-MP S80) to dim3(16, 16) (256 CTAs,
// 8 full waves) via a static 2-tile LPT loop on blockIdx.y == 0 covering Shared + slot 15.
// Default OFF; invalid values abort.
static inline bool imma_musa_moe_256cta_lpt_enabled() noexcept { return false; }

// Wave X138 (O-24): Fail-closed default-OFF toggle for R=3 256-CTA full-wave compact MoE
// (V2_union_cnt_v4 standalone GU/DOWN kernels when u <= 15 / total_slots <= 16, 0-ULP).
static inline bool imma_musa_moe_r3_compact_enabled() noexcept { return false; }

// Wave X84: Default-OFF fail-closed toggle for paired 4-lane epilogue reduction in MoE down
// (R==2, !SERIAL_TILE, PREQUANT_H, HAS_SHARED): adds 1,024 B SMEM (~2,136 B << 3,072 B cliff)
// to cut MUSA epilogue barriers from 8->4 (has1=true) / 4->2 (has1=false), strictly 0-ULP.
static inline bool imma_musa_moe_down_batch_red_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

template <bool ENABLED>
struct ImmaMoeDownSh2Buf {
    uint32_t a[1];
};
template <>
struct ImmaMoeDownSh2Buf<true> {
    uint32_t a[256];
};

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false, bool LPT_2TILE = false, bool BATCH_RED = false, bool PAR_Q4 = false, bool PF4 = false>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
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
                                                          const uint32_t* __restrict__ h_su_preq = nullptr,
                                                          int sh_n_ff = 512, int y_total = 0) {
    // Grid: (n_embd / 128, HAS_SHARED ? rr + 1 : rr), Block: 256.
    // Wave L5 + Wave M4-E2 + Wave M7-A: Ping-pong 2-deep (strictly 2x uint4 = 8 VGPR: w0/w1 across b64_0 & b64_1) +
    //   SMEM s_hsc/s_hsu + uint64_t dst_pack + 4-row chunking + epilogue pointer/scalar sinking +
    //   per-uint32 in-place nibble unpack + R==2 single-iteration path + __launch_bounds__(256, R==2 ? 4 : 3)!
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    static_assert(!SERIAL_TILE || R == 2);
    constexpr int kSubR = (R <= 3) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int y_eff = (LPT_2TILE && R == 2 && HAS_SHARED && y_total > 0) ? y_total : (int(blockIdx.y) + 1);
    const int by_step = LPT_2TILE ? int(gridDim.y) : 1;

    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            struct {
                const float* wd_sc;
                const uint32_t* wd_sum;
                float* out_base;
                uint32_t dst;
                bool has1;
                float d_oscale;
            } selected;
            float hsc[kSubR];
            uint32_t hsu[kSubR];
        } ep;
    } route;
    static_assert(sizeof(route) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    auto& s_ti = route.ids;
    // The first quantizer barrier retires the IDs before lane zero publishes
    // scales and sums. Keep them outside selected so its assignment preserves them.
    auto& s_ti_u = route.ep;
    auto& s_hsc = route.ep.hsc;
    auto& s_hsu = route.ep.hsu;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ ImmaMoeDownSh2Buf<BATCH_RED> sh2;
    __shared__ U4Red128Smem s_red;

    // Wave X68: When LPT_2TILE && y_eff > gridDim.y (e.g., 17 logical tiles on 16-row grid = 256 CTAs),
    // blockIdx.y == 0 handles Shared (by_tile == 0) first then Routed slot 15 (by_tile == 16).
    for (int by_tile = int(blockIdx.y); by_tile < y_eff; by_tile += by_step) {
        const bool has_next_tile = LPT_2TILE && (by_tile + int(gridDim.y) < y_eff);
        const int a = HAS_SHARED ? ((by_tile == 0) ? rr : (by_tile - 1)) : by_tile;
        const bool is_sh = HAS_SHARED && (by_tile == 0);
        const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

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
        if (eid < 0) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            bool dup_prev = false;
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) { dup_prev = true; break; }
            }
            if (dup_prev) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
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
        if (!exp_base) { if constexpr (!LPT_2TILE) return; if (has_next_tile) __syncthreads(); continue; }
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);

    // Both rows share the same K index in the 128-word activation slabs.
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

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sh_base, int ko, int m_sub,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sh_base[0 * 128 + ko + off],     a0);
            a0 = __dp4a(hi, sh_base[0 * 128 + ko + off + 4], a0);
            if (m_sub >= 2) {
                a1 = __dp4a(lo, sh_base[1 * 128 + ko + off],     a1);
                a1 = __dp4a(hi, sh_base[1 * 128 + ko + off + 4], a1);
            }
            if (m_sub >= 3) {
                a2 = __dp4a(lo, sh_base[2 * 128 + ko + off],     a2);
                a2 = __dp4a(hi, sh_base[2 * 128 + ko + off + 4], a2);
            }
            if (m_sub >= 4) {
                a3 = __dp4a(lo, sh_base[3 * 128 + ko + off],     a3);
                a3 = __dp4a(hi, sh_base[3 * 128 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        if constexpr (PREQUANT_H) {
            const int base_off = is_sh ? rr : 0;
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = h_u32_preq[size_t(idx0) * 128u + size_t(tid)];
            } else if (m_sub >= 2) {
                sh[tid] = h_u32_preq[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            // Retire s_ti reads before tid0 publishes s_hsc/s_hsu below: route.ep
            // (hsc/hsu right after selected) overlaps ids[] in the route union, so
            // publishing scales before this barrier would clobber ids yet to be read
            // by the cnt scan (token0 CTAs still scanning token1 slots 2..5).
            __syncthreads();
            if (tid == 0) {
                s_hsc[0] = h_sc_preq[idx0];
                s_hsu[0] = h_su_preq[idx0];
                if (m_sub >= 2) {
                    s_hsc[1] = h_sc_preq[idx1];
                    s_hsu[1] = h_su_preq[idx1];
                }
            }
            // The barrier above already retired s_ti; this barrier publishes
            // s_hsc/s_hsu before the s_ti_u.selected write below reuses ids[].
            __syncthreads(); // Retire s_ti reads before s_ti_u.selected write below!
        } else {
            const float* h_base = is_sh ? sh_h_buf : h_buf;
            const size_t h_stride = size_t(k128) << 7;
            float hsc = 0.0f;
            uint32_t hsu = 0u;
            const float* p0 = h_base + size_t(d_sub & 0xFFu) * h_stride;
            if (k128 == 2) u4_quant_h256_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            else u4_quant_h512_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (m_sub >= 2) {
                const float* p1 = h_base + size_t((d_sub >> 8) & 0xFFu) * h_stride;
                if (k128 == 2) u4_quant_h256_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                else u4_quant_h512_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        // Resolve the epilogue once. The quantizer's reduction barrier retires
        // the routing table before it is reused, in both tile schedules.
        if (tid == 0) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
            };
        }
        __syncthreads();

        auto project = [&](int tile) {
            const bool has1 = s_ti_u.selected.has1;
            unsigned int a0_0 = 0u, a0_1 = 0u;
            unsigned int a1_0 = 0u, a1_1 = 0u;
            const uint4* wp = wp0 + size_t(tile) * size_t(k128) * 256u;
            uint4 w0 = wp[0];
            uint4 w1 = SERIAL_TILE ? uint4{} : wp[size_t(k128) * 256u];
#pragma unroll 1
            for (int step = 0; step < (SERIAL_TILE ? k128 : (2 * k128)); ++step) {
                const int kt = SERIAL_TILE ? step : (step >> 1);
                dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
                if constexpr (SERIAL_TILE) {
                    if (kt + 1 < k128) w0 = wp[size_t(kt + 1) * 256u];
                } else {
                    // Rotate weights and sums together. Even swap count (2*k128) restores
                    // column order. The last two stripes require no refill.
                    w0 = w1;
                    if (kt + 1 < k128) w1 = wp[(size_t(step & 1) * size_t(k128) + size_t(kt + 1)) * 256u];
                    const unsigned int sum0 = a0_0, sum1 = a0_1;
                    a0_0 = a1_0; a0_1 = a1_1;
                    a1_0 = sum0; a1_1 = sum1;
                }
            }

            if constexpr (!SERIAL_TILE) {
#if defined(__HIP_DEVICE_COMPILE__)
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                a1_0 = u4_reduce4_u32_smem128(a1_0, s_red);
                if (has1) {
                    a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                    a1_1 = u4_reduce4_u32_smem128(a1_1, s_red);
                }
#else
                if constexpr (BATCH_RED) {
                    // Wave X84: Paired 4-lane reduction into sh[256]+sh2.a[256] (0-ULP, 8->4 / 4->2 barriers).
                    __syncthreads();
                    sh[tid] = a0_0;
                    sh2.a[tid] = a1_0;
                    __syncthreads();
                    if ((tid & 3) == 0) {
                        a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                        a1_0 = (sh2.a[tid] + sh2.a[tid + 1]) + (sh2.a[tid + 2] + sh2.a[tid + 3]);
                    }
                    if (has1) {
                        __syncthreads();
                        sh[tid] = a0_1;
                        sh2.a[tid] = a1_1;
                        __syncthreads();
                        if ((tid & 3) == 0) {
                            a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                            a1_1 = (sh2.a[tid] + sh2.a[tid + 1]) + (sh2.a[tid + 2] + sh2.a[tid + 3]);
                        }
                    }
                } else {
                    // Single-pass project(0): sh[256] is retired after K-loop -> reuse 256-slot sh
                    // to cut 4-lane reductions from 6/12 barriers down to 3/7 barriers (0 extra SMEM, 0-ULP!).
                    __syncthreads();
                    sh[tid] = a0_0;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    __syncthreads();
                    sh[tid] = a1_0;
                    __syncthreads();
                    if ((tid & 3) == 0) a1_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        __syncthreads();
                        sh[tid] = a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                        __syncthreads();
                        sh[tid] = a1_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a1_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    }
                }
#endif
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
            }

            if (k4 == 0) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                const float* wd_sc = sel.wd_sc;
                const uint32_t* wd_sum = sel.wd_sum;
                float* out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                const uint32_t ep_d = sel.dst;
                const uint32_t bias_k = uint32_t(k128) << 17;
                // Stream one column's metadata at a time. Both weight tiles
                // remain in flight together in the dot-product loop above.
#pragma unroll 1
                for (int i = 0; i < (SERIAL_TILE ? 1 : 2); ++i) {
                    const int row = (b64_0 + tile + i) * 64 + (tid >> 2);
                    const uint32_t bias = wd_sum[row] << 7;
                    const float scale = wd_sc[row] * d_oscale;
                    auto emit = [&](int mi, unsigned int acc) {
                        const int dst = int((ep_d >> (8 * mi)) & 0xFFu);
                        const int32_t dot = int32_t(acc - bias - (s_hsu[mi] << 3) + bias_k);
                        out_base[size_t(dst) * size_t(n_embd) + row] = float(dot) * (scale * s_hsc[mi]);
                    };
                    emit(0, i == 0 ? a0_0 : a1_0);
                    if (has1) emit(1, i == 0 ? a0_1 : a1_1);
                }
            }
        };
        project(0);
        if constexpr (SERIAL_TILE) project(1);
    } else {
        const uint4* wp1 = wp0 + size_t(k128) * 256u;
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const uint64_t d_sub = dst_pack >> (off * 8);
            if constexpr (PAR_Q4 && R == 4) {
                const float* h_base = is_sh ? sh_h_buf : h_buf;
                if (k128 == 4) {
                    const int q_row = tid >> 6; // 0..3
                    const int q_lt  = tid & 63; // 0..63
                    const int lane  = tid & 31;
                    const int warp  = tid >> 5;
                    float4 v0{}, v1{};
                    float am = 0.0f;
                    if (q_row < m_sub) {
                        const int row_idx = int((d_sub >> (q_row * 8)) & 0xFFu);
                        const float4* h4 = reinterpret_cast<const float4*>(h_base + size_t(row_idx) * 512u);
                        v0 = h4[q_lt];
                        v1 = h4[64 + q_lt];
                        am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                    }
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    if (lane == 0) s_wmax[warp] = am;
                    __syncthreads();
                    const float row_amax = fmaxf(s_wmax[q_row * 2], s_wmax[q_row * 2 + 1]);
                    auto pack4 = [](const float4& v, float inv, uint32_t& acc_s) -> uint32_t {
                        int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                        int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                        int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
                        int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
                        uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
                        uint32_t u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
                        acc_s += u0 + u1 + u2 + u3;
                        return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                    };
                    uint32_t lsum = 0u;
                    if (q_row < m_sub && row_amax > 0.0f) {
                        const float hinv = 127.0f / row_amax;
                        sh[q_row * 128 + q_lt]      = pack4(v0, hinv, lsum);
                        sh[q_row * 128 + 64 + q_lt] = pack4(v1, hinv, lsum);
                    } else {
                        sh[q_row * 128 + q_lt]      = 0x80808080u;
                        sh[q_row * 128 + 64 + q_lt] = 0x80808080u;
                        lsum = (q_row < m_sub) ? (8u * 128u) : 0u;
                    }
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                    if (lane == 0) s_wsum[warp] = lsum;
                    __syncthreads();
                    if (q_lt == 0 && q_row < m_sub) {
                        s_hsc[q_row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
                        s_hsu[q_row] = s_wsum[q_row * 2] + s_wsum[q_row * 2 + 1];
                    }
                } else {
                    const size_t h_stride = size_t(k128) << 7;
                    auto quant_one = [&](int slot_local, int row_idx) {
                        float hsc = 0.0f; uint32_t hsu = 0u;
                        u4_quant_h256_256t_smem128(h_base + size_t(row_idx) * h_stride, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                        if (tid == 0) { s_hsc[slot_local] = hsc; s_hsu[slot_local] = hsu; }
                    };
                    quant_one(0, int(d_sub & 0xFFu));
                    if (m_sub >= 2) quant_one(1, int((d_sub >> 8) & 0xFFu));
                    if (m_sub >= 3) quant_one(2, int((d_sub >> 16) & 0xFFu));
                    if (m_sub >= 4) quant_one(3, int((d_sub >> 24) & 0xFFu));
                }
            } else {
                const float* h_base = is_sh ? sh_h_buf : h_buf;
                const size_t h_stride = size_t(k128) << 7;
                auto quant_one = [&](int slot_local, int row_idx) {
                    float hsc = 0.0f;
                    uint32_t hsu = 0u;
                    const float* ptr = h_base + size_t(row_idx) * h_stride;
                    if (k128 == 2) u4_quant_h256_256t_smem128(ptr, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    else u4_quant_h512_256t_smem128(ptr, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[slot_local] = hsc; s_hsu[slot_local] = hsu; }
                };
                quant_one(0, int(d_sub & 0xFFu));
                if (m_sub >= 2) quant_one(1, int((d_sub >> 8) & 0xFFu));
                if (m_sub >= 3) quant_one(2, int((d_sub >> 16) & 0xFFu));
                if (m_sub >= 4) quant_one(3, int((d_sub >> 24) & 0xFFu));
            }
            __syncthreads();

            unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
            unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            if constexpr (PF4 && R == 4) {
                if (k128 == 4) {
                    const uint4 w0_0 = wp0[0 * 256u];
                    const uint4 w0_1 = wp0[1 * 256u];
                    const uint4 w0_2 = wp0[2 * 256u];
                    const uint4 w0_3 = wp0[3 * 256u];
                    const uint4 w1_0 = wp1[0 * 256u];
                    const uint4 w1_1 = wp1[1 * 256u];
                    const uint4 w1_2 = wp1[2 * 256u];
                    const uint4 w1_3 = wp1[3 * 256u];
                    dp_u4_r4(w0_0, sh, 0 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_0, sh, 0 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                    dp_u4_r4(w0_1, sh, 1 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_1, sh, 1 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                    dp_u4_r4(w0_2, sh, 2 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_2, sh, 2 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                    dp_u4_r4(w0_3, sh, 3 * 32 + k4, m_sub, a0_0, a0_1, a0_2, a0_3);
                    dp_u4_r4(w1_3, sh, 3 * 32 + k4, m_sub, a1_0, a1_1, a1_2, a1_3);
                } else {
                    uint4 w0 = wp0[0];
                    uint4 w1 = wp1[0];
#pragma unroll 1
                    for (int kt = 0; kt < k128; ++kt) {
                        const int ko = kt * 32 + k4;
                        dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
                        if (kt + 1 < k128) w0 = wp0[size_t(kt + 1) * 256u];
                        dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
                        if (kt + 1 < k128) w1 = wp1[size_t(kt + 1) * 256u];
                    }
                }
            } else {
            uint4 w0 = wp0[0];
            uint4 w1 = wp1[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const int ko = kt * 32 + k4;
                dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
                if (kt + 1 < k128) w0 = wp0[size_t(kt + 1) * 256u];

                dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
                if (kt + 1 < k128) w1 = wp1[size_t(kt + 1) * 256u];
            }
            }

            a0_0 = u4_reduce4_u32_smem128(a0_0, s_red); a1_0 = u4_reduce4_u32_smem128(a1_0, s_red);
            if (m_sub >= 2) { a0_1 = u4_reduce4_u32_smem128(a0_1, s_red); a1_1 = u4_reduce4_u32_smem128(a1_1, s_red); }
            if (m_sub >= 3) { a0_2 = u4_reduce4_u32_smem128(a0_2, s_red); a1_2 = u4_reduce4_u32_smem128(a1_2, s_red); }
            if (m_sub >= 4) { a0_3 = u4_reduce4_u32_smem128(a0_3, s_red); a1_3 = u4_reduce4_u32_smem128(a1_3, s_red); }

            if (k4 == 0) {
                const uint8_t* d_ptr = is_sh ? sh_down_base
                                             : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
                const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
                const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
                float* const out_base = is_sh ? sh_out : d_buf;
                const float d_oscale = is_sh ? sh_d_scale : 1.0f;
                const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                const uint32_t bias_k = uint32_t(k128) << 17;
                const int r0 = b64_0 * 64 + (tid >> 2);
                const int r1 = (b64_0 + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
                    const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
                    float* out_r = out_base + size_t(dst_idx) * size_t(n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    out_r[r1] = float(sd1) * (wds_c1 * hsc);
                };

                emit_pair(int(d_sub & 0xFFu), 0, a0_0, a1_0);
                if (m_sub >= 2) emit_pair(int((d_sub >> 8) & 0xFFu), 1, a0_1, a1_1);
                if (m_sub >= 3) emit_pair(int((d_sub >> 16) & 0xFFu), 2, a0_2, a1_2);
                if (m_sub >= 4) emit_pair(int((d_sub >> 24) & 0xFFu), 3, a0_3, a1_3);
            }
            // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
            if (off + kSubR < cnt) __syncthreads();
        }
    }
        if constexpr (LPT_2TILE) { if (has_next_tile) __syncthreads(); }
    }
}

// Wave X93 Campaign 1: Standalone O-24 16x256T Shared Expert Down Projection for rows == 2.
// Reads pre-quantized Shared slots h_preq[rr..rr+1] and emits sh_out[0..1] with identical
// BATCH_RED 4-lane SMEM reduction and float scale order to down_fw256 (0-ULP, <=48V, priv=0, atom=0).
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_down_fw256_r2_kernel(const uint8_t* __restrict__ sh_down_base,
                                    size_t sh_d_sc_off, size_t sh_d_su_off,
                                    const uint32_t* __restrict__ h_u32_preq,
                                    const float* __restrict__ h_sc_preq,
                                    const uint32_t* __restrict__ h_su_preq,
                                    float* __restrict__ sh_out,
                                    int rr, int n_embd, int sh_n_ff, float sh_d_scale) {
    const int tid = int(threadIdx.x);
    const int bx = int(blockIdx.x);
    const int k128 = sh_n_ff >> 7;
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;

    __shared__ uint32_t sh[256];
    __shared__ uint32_t sh2[256];
    __shared__ float s_hsc[2];
    __shared__ uint32_t s_hsu[2];

    if (tid < 128) {
        sh[tid] = h_u32_preq[size_t(rr) * 128u + size_t(tid)];
    } else {
        sh[tid] = h_u32_preq[size_t(rr + 1) * 128u + size_t(tid - 128)];
    }
    if (tid < 2) {
        s_hsc[tid] = h_sc_preq[rr + tid];
        s_hsu[tid] = h_su_preq[rr + tid];
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            a1 = __dp4a(lo, xp0[128 + off],     a1);
            a1 = __dp4a(hi, xp0[128 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    const auto* wd_sc = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off);
    const auto* wd_sum = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off);
    const uint32_t bias_k = uint32_t(k128) << 17;

    // Wave X98 Campaign 1 Steelman: sequential 2x b64 with 1x uint4 w + 2 accumulators
    // keeps VGPR <= 48 (4-Cluster cliff) while preserving 0-ULP identical accumulation order.
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        const uint4* wp = reinterpret_cast<const uint4*>(sh_down_base) +
                          size_t(b64_0 + i) * size_t(k128) * 256u + size_t(tid);
        unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const uint4 w = wp[size_t(kt) * 256u];
            dp_u4_r2(w, sh + kt * 32 + k4, a0, a1);
        }
        sh2[tid] = a0;
        __syncthreads();
        if (k4 == 0) {
            a0 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
        }
        __syncthreads();
        sh2[tid] = a1;
        __syncthreads();
        if (k4 == 0) {
            a1 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
            const int row = (b64_0 + i) * 64 + (tid >> 2);
            const uint32_t bias = wd_sum[row] << 7;
            const float scale = wd_sc[row] * sh_d_scale;
            const int32_t dot0 = int32_t(a0 - bias - (s_hsu[0] << 3) + bias_k);
            const int32_t dot1 = int32_t(a1 - bias - (s_hsu[1] << 3) + bias_k);
            sh_out[size_t(row)] = float(dot0) * (scale * s_hsc[0]);
            sh_out[size_t(n_embd) + size_t(row)] = float(dot1) * (scale * s_hsc[1]);
        }
        __syncthreads();
    }
}

// ============================================================================
template <bool HAS_SHARED, bool PREFETCH, bool PF_META = false, class Route>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const Route* __restrict__ routes,
                                                   const float* __restrict__ h_buf,
                                                   float* __restrict__ d_buf,
                                                   size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                   int n_embd, int n, int rr,
                                                   const uint8_t* __restrict__ sh_down_base,
                                                   size_t sh_d_sc_off, size_t sh_d_su_off,
                                                   const float* __restrict__ sh_h_buf,
                                                   float* __restrict__ sh_out, float sh_d_scale,
                                                   int sh_n_ff = 512) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    const int k128 = is_sh ? (sh_n_ff >> 7) : 4;

    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            int32_t eid;
            uint32_t d_sub;
            int32_t m_sub;
            float hsc[4];
            uint32_t hsu[4];
        } ep;
    } route;
    __shared__ uint32_t sh[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ U4Red128Smem s_red;

    int cnt = 0;
    uint32_t d_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
    } else if constexpr (std::is_same_v<Route, RocmRouteSlot>) {
        const RocmRouteSlot slot = routes[a];
        if (slot.count == 0 || slot.eid < 0) return;
        eid = slot.eid;
        cnt = slot.count;
        d_sub = slot.dst_pack;
    } else {
        if (tid < 32) route.ids[tid] = (tid < rr) ? routes[tid] : -1;
        __syncthreads();
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = route.ids[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (route.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (route.ids[idx] == eid) return;
            }
            cnt = 1;
            d_sub = uint32_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (route.ids[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        d_sub |= uint32_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            d_sub = uint32_t(a);
        }
    }

    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    const uint8_t* d_ptr0 = is_sh ? sh_down_base : (exp_base + down_off);
    const int m_sub = min(4, cnt);

    // Quantize activations into sh[0..511]
    const float* h_base = is_sh ? sh_h_buf : h_buf;
    if (k128 == 4) {
        const int q_row = tid >> 6;
        const int q_lt  = tid & 63;
        const int lane  = tid & 31;
        const int warp  = tid >> 5;
        float4 v0{}, v1{};
        float am = 0.0f;
        if (q_row < m_sub) {
            const int row_idx = int((d_sub >> (q_row * 8)) & 0xFFu);
            const float4* h4 = reinterpret_cast<const float4*>(h_base + size_t(row_idx) * 512u);
            v0 = h4[q_lt];
            v1 = h4[64 + q_lt];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        if (tid == 0) {
            route.ep.eid = eid;
            route.ep.d_sub = d_sub;
            route.ep.m_sub = m_sub;
        }
        const float row_amax = fmaxf(s_wmax[q_row * 2], s_wmax[q_row * 2 + 1]);
        auto pack4 = [](const float4& v, float inv, uint32_t& acc_s) -> uint32_t {
            int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
            int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
            int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
            int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
            uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
            uint32_t u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
            acc_s += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        uint32_t lsum = 0u;
        if (q_row < m_sub && row_amax > 0.0f) {
            const float hinv = 127.0f / row_amax;
            sh[q_row * 128 + q_lt]      = pack4(v0, hinv, lsum);
            sh[q_row * 128 + 64 + q_lt] = pack4(v1, hinv, lsum);
        } else {
            sh[q_row * 128 + q_lt]      = 0x80808080u;
            sh[q_row * 128 + 64 + q_lt] = 0x80808080u;
            lsum = (q_row < m_sub) ? (8u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_wsum[warp] = lsum;
        __syncthreads();
        if (q_lt == 0 && q_row < m_sub) {
            route.ep.hsc[q_row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            route.ep.hsu[q_row] = s_wsum[q_row * 2] + s_wsum[q_row * 2 + 1];
        }
    } else {
        const size_t h_stride = size_t(k128) << 7;
        auto quant_one = [&](int slot_local, int row_idx) {
            float hsc = 0.0f; uint32_t hsu = 0u;
            u4_quant_h256_256t_smem128(h_base + size_t(row_idx) * h_stride, sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            if (tid == 0) { route.ep.hsc[slot_local] = hsc; route.ep.hsu[slot_local] = hsu; }
        };
        quant_one(0, int(d_sub & 0xFFu));
        if (m_sub >= 2) quant_one(1, int((d_sub >> 8) & 0xFFu));
        if (m_sub >= 3) quant_one(2, int((d_sub >> 16) & 0xFFu));
        if (m_sub >= 4) quant_one(3, int((d_sub >> 24) & 0xFFu));
        if (tid == 0) {
            route.ep.eid = eid;
            route.ep.d_sub = d_sub;
            route.ep.m_sub = m_sub;
        }
    }
    __syncthreads();

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * size_t(k128) * 256u + size_t(tid);
    const uint4* wp1 = wp0 + size_t(k128) * 256u;
    uint32_t wds7_0_pf = 0u, wds7_1_pf = 0u;
    float wds_c0_pf = 0.0f, wds_c1_pf = 0.0f;
    if constexpr (PF_META) {
        if (k4 == 0) {
            const size_t sc_off_pf = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off_pf = is_sh ? sh_d_su_off : d_wsums_off;
            const float d_oscale_pf = is_sh ? sh_d_scale : 1.0f;
            const float* wd_sc_pf = reinterpret_cast<const float*>(d_ptr0 + sc_off_pf);
            const uint32_t* wd_sum_pf = reinterpret_cast<const uint32_t*>(d_ptr0 + su_off_pf);
            const int r0_pf = b64_0 * 64 + (tid >> 2);
            const int r1_pf = (b64_0 + 1) * 64 + (tid >> 2);
            wds7_0_pf = wd_sum_pf[r0_pf] << 7;
            wds7_1_pf = wd_sum_pf[r1_pf] << 7;
            wds_c0_pf = wd_sc_pf[r0_pf] * d_oscale_pf;
            wds_c1_pf = wd_sc_pf[r1_pf] * d_oscale_pf;
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sh_base, int ko, int ms,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sh_base[0 * 128 + ko + off],     a0);
            a0 = __dp4a(hi, sh_base[0 * 128 + ko + off + 4], a0);
            if (ms >= 2) {
                a1 = __dp4a(lo, sh_base[1 * 128 + ko + off],     a1);
                a1 = __dp4a(hi, sh_base[1 * 128 + ko + off + 4], a1);
            }
            if (ms >= 3) {
                a2 = __dp4a(lo, sh_base[2 * 128 + ko + off],     a2);
                a2 = __dp4a(hi, sh_base[2 * 128 + ko + off + 4], a2);
            }
            if (ms >= 4) {
                a3 = __dp4a(lo, sh_base[3 * 128 + ko + off],     a3);
                a3 = __dp4a(hi, sh_base[3 * 128 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    if constexpr (PREFETCH) {
        uint4 w0 = wp0[0];
        uint4 w1 = wp1[0];
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
            if (kt + 1 < k128) w0 = wp0[size_t(kt + 1) * 256u];
            dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
            if (kt + 1 < k128) w1 = wp1[size_t(kt + 1) * 256u];
        }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            const uint4 w0 = wp0[size_t(kt) * 256u];
            dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
            asm volatile("" ::: "memory");
            const uint4 w1 = wp1[size_t(kt) * 256u];
            dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
        }
    }

    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red); a1_0 = u4_reduce4_u32_smem128(a1_0, s_red);
    if (m_sub >= 2) { a0_1 = u4_reduce4_u32_smem128(a0_1, s_red); a1_1 = u4_reduce4_u32_smem128(a1_1, s_red); }
    if (m_sub >= 3) { a0_2 = u4_reduce4_u32_smem128(a0_2, s_red); a1_2 = u4_reduce4_u32_smem128(a1_2, s_red); }
    if (m_sub >= 4) { a0_3 = u4_reduce4_u32_smem128(a0_3, s_red); a1_3 = u4_reduce4_u32_smem128(a1_3, s_red); }

    if (k4 == 0) {
        const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
        int ep_eid = route.ep.eid;
        HERD_KEEP_REG_1(ep_eid);
        const uint32_t ep_d = route.ep.d_sub;
        const int ep_m = route.ep.m_sub;
        const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                        : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
        const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
        const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
        float* const out_base = ep_is_sh ? sh_out : d_buf;
        const float d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
        const uint32_t bias_k = uint32_t(ep_is_sh ? (sh_n_ff >> 7) : 4) << 17;
        const int r0 = b64_0 * 64 + (tid >> 2);
        const int r1 = (b64_0 + 1) * 64 + (tid >> 2);
        const uint32_t wds7_0 = PF_META ? wds7_0_pf : (wd_sum[r0] << 7);
        const uint32_t wds7_1 = PF_META ? wds7_1_pf : (wd_sum[r1] << 7);
        const float wds_c0 = PF_META ? wds_c0_pf : (wd_sc[r0] * d_oscale);
        const float wds_c1 = PF_META ? wds_c1_pf : (wd_sc[r1] * d_oscale);

        auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
            const uint32_t hsu = route.ep.hsu[mi];
            const float hsc = route.ep.hsc[mi];
            const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
            const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
            float* out_r = out_base + size_t(dst_idx) * size_t(n_embd);
            out_r[r0] = float(sd0) * (wds_c0 * hsc);
            out_r[r1] = float(sd1) * (wds_c1 * hsc);
        };

        emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1_0);
        if (ep_m >= 2) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1_1);
        if (ep_m >= 3) emit_pair(int((ep_d >> 16) & 0xFFu), 2, a0_2, a1_2);
        if (ep_m >= 4) emit_pair(int((ep_d >> 24) & 0xFFu), 3, a0_3, a1_3);
    }
}

// [collapsed-switch]: single-column LV64 down kernel. Each CTA owns one
// of the two independent 64-row blocks in the dual-column kernel; quantization,
// the dp4a product sequence, the integer reduction, and the float epilogue are
// verbatim, so every output remains strictly 0-ULP.
