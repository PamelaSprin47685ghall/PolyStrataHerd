template <bool HAS_SHARED, bool PREFETCH, bool PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_r4_lv64_sc_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const int32_t* __restrict__ d_ids,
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

    if (!is_sh) {
        if (tid < 32) route.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint32_t d_sub = 0u;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        d_sub = 0x03020100u;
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
    const int b64 = bx;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    uint32_t wds7_pf = 0u;
    float wds_c_pf = 0.0f;
    if constexpr (PF_META) {
        if (k4 == 0) {
            const size_t sc_off_pf = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off_pf = is_sh ? sh_d_su_off : d_wsums_off;
            const float d_oscale_pf = is_sh ? sh_d_scale : 1.0f;
            const float* wd_sc_pf = reinterpret_cast<const float*>(d_ptr0 + sc_off_pf);
            const uint32_t* wd_sum_pf = reinterpret_cast<const uint32_t*>(d_ptr0 + su_off_pf);
            const int r_pf = b64 * 64 + (tid >> 2);
            wds7_pf = wd_sum_pf[r_pf] << 7;
            wds_c_pf = wd_sc_pf[r_pf] * d_oscale_pf;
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
    if constexpr (PREFETCH) {
        uint4 w = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            dp_u4_r4(w, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
            if (kt + 1 < k128) w = wp[size_t(kt + 1) * 256u];
        }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const int ko = kt * 32 + k4;
            const uint4 w = wp[size_t(kt) * 256u];
            dp_u4_r4(w, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
        }
    }

    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
    if (m_sub >= 2) { a0_1 = u4_reduce4_u32_smem128(a0_1, s_red); }
    if (m_sub >= 3) { a0_2 = u4_reduce4_u32_smem128(a0_2, s_red); }
    if (m_sub >= 4) { a0_3 = u4_reduce4_u32_smem128(a0_3, s_red); }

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
        const int r = b64 * 64 + (tid >> 2);
        const uint32_t wds7 = PF_META ? wds7_pf : (wd_sum[r] << 7);
        const float wds_c = PF_META ? wds_c_pf : (wd_sc[r] * d_oscale);

        auto emit = [&](int dst_idx, int mi, unsigned int acc) {
            const uint32_t hsu = route.ep.hsu[mi];
            const float hsc = route.ep.hsc[mi];
            const int32_t sd = int32_t(acc - wds7 - (hsu << 3) + bias_k);
            float* out_r = out_base + size_t(dst_idx) * size_t(n_embd);
            out_r[r] = float(sd) * (wds_c * hsc);
        };

        emit(int(ep_d & 0xFFu), 0, a0_0);
        if (ep_m >= 2) emit(int((ep_d >> 8) & 0xFFu), 1, a0_1);
        if (ep_m >= 3) emit(int((ep_d >> 16) & 0xFFu), 2, a0_2);
        if (ep_m >= 4) emit(int((ep_d >> 24) & 0xFFu), 3, a0_3);
    }
}

// Wave M10-O2: Standalone SubR=2 U4 MoE Dedup Kernels for B=4/8 (R in {4, 8})
//   - On Qwen4 (256 experts, top-8), B=4/8 routed experts have mean cnt ~= 1.07..1.14
//     (>98% of routed CTAs have cnt <= 2). The kSubR=4 kernels hold 8 accumulators +
//     8 K-quarter staging VGPRs -> ~80+ VGPRs (1-Cluster on mp_21!).
//   - Keeping kSubR=2 strictly halves live accumulators & staging to <= 62 VGPR (2-Cluster!)
//     with <= 2,304 B static SMEM (<= 3 KiB 4-Cluster cliff), 0 LMEM, 0 atomics, and
//     0-ULP exact multi-chunk support for arbitrary cnt in 1..R via local wg_it/wu_it pointers!
//   - Zero changes to existing kSubR=4 kernels; opt-in via [collapsed-switch]=1 for S80 A/B.
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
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
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kSubR = 2;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R19-B2b: 1-pass 4 KiB LDS (512 u32/row x 2 rows) eliminates 2x swap barriers per chunk on gfx1030.
    constexpr int kSxWords = 1024;
#else
    constexpr int kSxWords = 512;
#endif
    constexpr int kRowStride = kSxWords >> 1;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (b32 & 7) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R19-B2b: 0-LDS / 0-barrier scalar early exit for Sym-TP2 filtered slots (eid < 0).
    if (!is_sh && (a >= rr || d_ids[a] < 0)) return;
#endif

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    // R==3: selected is 120 B > ids[24] (96 B); pad ids to 30 words so union size stays exact.
    constexpr int kTiWords = (kMaxSlots > 30) ? kMaxSlots : 30;
    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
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
            int out_stride;
            int b32_eff;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "GU routing scratch must not grow");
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
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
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
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32_eff >> 1;
    const int lane_off = (b32_eff & 1) * 128 + lt0;
    // In the split layout each half owns one projection, not half of K.
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp =
        HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup =
        SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    // Wait for all dedup reads before reusing the routing scratch.
    __syncthreads();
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
                is_sh ? sh_n_ff : 512,
                b32_eff,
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
                a1 = __dp4a(lo, xp[kRowStride + off],     a1);
                a1 = __dp4a(hi, xp[kRowStride + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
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
        // Wave X9-A: In SPLIT_PROJ, defer high-half x_u32 loads until pass==0 swap (-2 VGPR: 49V -> <=46V, 0-ULP!).
        // Wave R19-B2b: On HIP (kSxWords==1024), load full 512 u32/row upfront to eliminate both swap barriers.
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
            if constexpr (kSxWords == 1024) {
                sm.sx[256 + tid] = x0[256 + tid];
            } else if constexpr (!SPLIT_PROJ) {
                q0_hi = x0[256 + tid];
            }
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[kRowStride + tid] = x1[tid];
                if constexpr (kSxWords == 1024) {
                    sm.sx[kRowStride + 256 + tid] = x1[256 + tid];
                } else if constexpr (!SPLIT_PROJ) {
                    q1_hi = x1[256 + tid];
                }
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
        // Start each chunk at the same weights.
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const int bx_it = sel.b32_eff;
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int pass_off = (kSxWords == 1024) ? (pass * 256) : 0;
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                const bool has_next_w = (k + 1 < kTiles) || (pass == 0);
                uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                if (has_next_w) {
                    wg_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                    g_next = wg_it[0];
                }
                dp_u4_r2(g, sm.sx + pass_off + ko, ag0, ag1, has1);
                g = g_next;
                if constexpr (!SPLIT_PROJ) {
                    uint4 u_next = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next_w) {
                        wu_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                        u_next = wu_it[0];
                    }
                    asm volatile("" ::: "memory");
                    dp_u4_r2(u, sm.sx + pass_off + ko, au.v0, au.v1, has1);
                    u = u_next;
                }
            }
            if constexpr (kSxWords == 512) {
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
        }

        // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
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
                int row = 0;
                int out_stride = 512;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    row = sel.b32_eff * 32 + col;
                    out_stride = sel.out_stride;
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
                    // Keep the legacy metadata loads out of the K loop.
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
                    HERD_KEEP_REG_2(ep_eid, ep_a);
                    const int ep_sh_rps = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + ep_sh_rps - 1) / ep_sh_rps));
                    row = ((ep_is_sh && sh_n_ff == 256) ? (b32 & 7) : b32) * 32 + col;
                    out_stride = ep_is_sh ? sh_n_ff : 512;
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
                    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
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
        // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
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
                                                                int sh_n_ff = 512) {
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    // Wave M10-R1a (Shared-First LPT + 2-row Shared split): map Shared onto blockIdx.y in [0..sh_slots-1],
    // each owning <=2 rows [r0, r0+cnt) (<=1 chunk = identical work to 2-row routed dedup!); routed shifts by -sh_slots.
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int k128_init = is_sh ? (sh_n_ff >> 7) : 4;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R19-B2b: 0-LDS / 0-barrier scalar early exit for Sym-TP2 filtered slots (eid < 0).
    if (!is_sh && (a >= rr || d_ids[a] < 0)) return;
#endif

    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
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
            int k128;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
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
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    HERD_GLOBAL_PTR(const uint4) const wp0 = SERIAL_TILE
        ? nullptr
        : (HERD_AS_GLOBAL(const uint4, d_ptr0) + size_t(b64_0) * size_t(k128_init) * 256u + size_t(tid));
    HERD_GLOBAL_PTR(const uint4) const wp1 = SERIAL_TILE ? nullptr : (wp0 + size_t(k128_init) * 256u);

    // Wait for all dedup reads before reusing the routing scratch.
    __syncthreads();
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
                k128_init,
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
                const int q_k128 = SERIAL_TILE ? s_ti_u.selected.k128 : k128_init;
                const size_t h_stride = size_t(q_k128) << 7;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                const float* p0 = h_base + size_t(d_sub & 0xFFu) * h_stride;
                if (q_k128 == 2) u4_quant_h256_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                else u4_quant_h512_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    const float* p1 = h_base + size_t((d_sub >> 8) & 0xFFu) * h_stride;
                    if (q_k128 == 2) u4_quant_h256_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    else u4_quant_h512_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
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
            int k128_cur = k128_init;
            HERD_GLOBAL_PTR(const uint4) wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                k128_cur = sel.k128;
                wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * size_t(k128_cur) * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_cur + size_t(tile) * size_t(k128_cur) * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = wp1;
            const int k4 = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < k128_cur; ++kt) {
                const int ko = kt * 32 + k4;
                uint4 w0_next = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 1 < k128_cur) w0_next = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    uint4 w1_next = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 1 < k128_cur) w1_next = wp1_it[size_t(kt + 1) * 256u];
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1);
                    w1 = w1_next;
                }
            }

            if constexpr (SERIAL_TILE) {
#if defined(__HIP_DEVICE_COMPILE__)
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
#else
                if (tile == 1) {
                    // Wave X8-B1 + Wave X9-A: tile==1 is the final consumer of sh[256] in this kSubR chunk;
                    // retire sh[256] immediately after barrier #2 before completing s_red (a0_1) to cut
                    // concurrent sh/s_red live-range (49V -> <=46V, 6->3 / 3->2 barriers, +0 B SMEM, 0-ULP!).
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
#endif
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
            }

            if (k4 == 0) {
                // Load the tile's scales and destination after its dot product.
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                const uint32_t* wd_sum;
                int ep_n_embd = n_embd;
                int ep_k128 = k128_cur;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    wd_sum = sel.wd_sum;
                    ep_n_embd = sel.n_embd;
                    ep_k128 = sel.k128;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
                    HERD_KEEP_REG_2(ep_eid, ep_a);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_k128 = ep_is_sh ? (sh_n_ff >> 7) : 4;
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = SERIAL_TILE ? d_ptr0 : (ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off));
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                    wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                }
                const uint32_t bias_k = uint32_t(ep_k128) << 17;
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
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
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
            // Both tiles reuse the already-quantized rows.
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                project(tile);
            }
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
        if (off + kSubR < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave X18-A + Wave R5-B: Dedicated R=16 SubR=2 U4 MoE Dedup Kernels (n in [9..16], 128 routing slots)
//   - Zero modification to R=4/8 kernels (preserves VGPR=48 4-Cluster & existing audits).
//   - UB-free 128-bit (dst_lo/dst_hi, tok_lo/tok_hi) packing for up to 16 rows per expert.
//   - Sym-TP2 safe: explicitly skips eid < 0 before indexing d_slots_layer.
//   - ROCm gfx1030 safe: uses HERD_GLOBAL_PTR / HERD_AS_GLOBAL (0 flat_load_dwordx4) and HERD_KEEP_REG_1.
// ============================================================================
__device__ __forceinline__ void u4_r16_pack_put(uint64_t& lo, uint64_t& hi, int pos, uint32_t val) noexcept {
    if (pos < 8) lo |= uint64_t(val & 0xFFu) << (pos * 8);
    else hi |= uint64_t(val & 0xFFu) << ((pos - 8) * 8);
}

__device__ __forceinline__ uint32_t u4_r16_pack_get16(uint64_t lo, uint64_t hi, int off) noexcept {
    // off is always even (kSubR == 2), so the (off, off+1) pair never straddles the 64-bit split.
    if (off < 8) return uint32_t((lo >> (off * 8)) & 0xFFFFu);
    return uint32_t((hi >> ((off - 8) * 8)) & 0xFFFFu);
}

__device__ __forceinline__ uint32_t u4_r16_pack_get32(uint64_t lo, uint64_t hi, int off) noexcept {
    // off is always a multiple of 4 (kSubR == 4), so the 4-byte lane never straddles the 64-bit split.
    if (off < 8) return uint32_t((lo >> (off * 8)) & 0xFFFFFFFFu);
    return uint32_t((hi >> ((off - 8) * 8)) & 0xFFFFFFFFu);
}

// ============================================================================
// Wave X36-B: R=16 Fused Top-8 + 128-Slot Compact LPT Deduplication Plan (0 extra VRAM, 0 extra launch)
//   - Placed at tail 5,120 B (offset 125,952 B) of 128 KiB imma_moe_h_preq_scratch (disjoint from
//     74,880 B R=16 h512 prequant scratch, leaving 51,072 B safety margin; legacy 64-slot plan untouched).
//   - Compacts active unique experts descending by cnt into [0..n_u-1] and zeroes [n_u..127] with
//     eid=-1, cnt=0 so duplicate CTAs early-exit before any SMEM write or __syncthreads() (0-ULP).
// ============================================================================
struct alignas(16) ImmaCompactDedupPlan128 {
    int32_t  eid[128];
    int32_t  cnt[128];
    uint64_t dst_lo[128];
    uint64_t dst_hi[128];
    uint64_t tok_lo[128];
    uint64_t tok_hi[128];
};
static_assert(sizeof(ImmaCompactDedupPlan128) == 5120u,
              "ImmaCompactDedupPlan128 must stay exact 5120 B");
static constexpr size_t kImmaCompactDedupPlan128Offset =
    (size_t(128) << 10) - sizeof(ImmaCompactDedupPlan128); // 125,952 B

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_and_compact_dedup_r16_kernel(const float* __restrict__ rl,
                                                int n_expert, int n,
                                                int32_t* __restrict__ d_ids,
                                                float* __restrict__ d_wts,
                                                ImmaCompactDedupPlan128* __restrict__ plan, int max_k = 8, float prob_thresh = 0.0f) {
    const int tid = int(threadIdx.x);
    const int rr = n * 8;

    alignas(8) __shared__ struct {
        uint32_t s_u[256];
        int32_t  s_top_id[8];
        float    s_top_val[8];
        float    s_e[8];
    } sm;
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_u_cnt[128];
    static_assert(sizeof(sm) + sizeof(s_ids) + sizeof(s_u_cnt) <= 2560u,
                  "R16 compact dedup route SMEM must stay <= 2560 B (<3072 B 4-Cluster cliff)");

    // Phase 1: Exact 0-ULP Top-8 + SFU softmax for tok in [0..n-1], caching ids in s_ids[0..rr-1].
#pragma unroll 1
    for (int tok = 0; tok < n; ++tok) {
        const float* lg = rl + size_t(tok) * size_t(n_expert);
        float v0 = -3.4e38f;
        uint32_t u0 = 0u;
        if (tid < n_expert) {
            v0 = lg[tid];
            u0 = u4_route_float_to_sortable_u32(v0);
        }
        sm.s_u[tid] = u0;
        __syncthreads();

        int rank = 0;
        if (tid < n_expert) {
            const int warp_base = tid & ~31;
#pragma unroll 1
            for (int b = 0; b < 256; b += 32) {
                if (rank >= 8) break;
                if (b < warp_base) {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        rank += int(sm.s_u[b + k + 0] >= u0)
                              + int(sm.s_u[b + k + 1] >= u0)
                              + int(sm.s_u[b + k + 2] >= u0)
                              + int(sm.s_u[b + k + 3] >= u0);
                    }
                } else if (b > warp_base) {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        rank += int(sm.s_u[b + k + 0] > u0)
                              + int(sm.s_u[b + k + 1] > u0)
                              + int(sm.s_u[b + k + 2] > u0)
                              + int(sm.s_u[b + k + 3] > u0);
                    }
                } else {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        const uint32_t a0 = sm.s_u[b + k + 0];
                        const uint32_t a1 = sm.s_u[b + k + 1];
                        const uint32_t a2 = sm.s_u[b + k + 2];
                        const uint32_t a3 = sm.s_u[b + k + 3];
                        rank += int((a0 > u0) || (a0 == u0 && (b + k + 0) < tid))
                              + int((a1 > u0) || (a1 == u0 && (b + k + 1) < tid))
                              + int((a2 > u0) || (a2 == u0 && (b + k + 2) < tid))
                              + int((a3 > u0) || (a3 == u0 && (b + k + 3) < tid));
                    }
                }
            }
            if (rank < 8) {
                sm.s_top_id[rank] = tid;
                sm.s_top_val[rank] = v0;
            }
        } else if (tid < 8) {
            sm.s_top_id[tid] = 255;
            sm.s_top_val[tid] = -3.4e38f;
        }
        __syncthreads();

        if (tid < 8) {
#if defined(__MUSA_ARCH__)
            sm.s_e[tid] = herd::musa_math::expf_fast(sm.s_top_val[tid] - sm.s_top_val[0]);
#else
            sm.s_e[tid] = expf(sm.s_top_val[tid] - sm.s_top_val[0]);
#endif
        }
        __syncthreads();

        const bool do_prune = (max_k < 8 || prob_thresh > 0.0f);
        if (tid < 8) {
            const float denom = fmaxf(((sm.s_e[0] + sm.s_e[1]) + (sm.s_e[2] + sm.s_e[3])) + ((sm.s_e[4] + sm.s_e[5]) + (sm.s_e[6] + sm.s_e[7])), 6.103515625e-5f);
            const size_t base_out = size_t(tok) * 8u;
            const int32_t chosen_id = sm.s_top_id[tid];
            if (!do_prune) { d_ids[base_out + size_t(tid)] = chosen_id; d_wts[base_out + size_t(tid)] = sm.s_e[tid] / denom; s_ids[tok * 8 + tid] = chosen_id; }
            else { const bool keep = (tid == 0) || (tid < max_k && (sm.s_e[tid] / denom) >= prob_thresh); sm.s_e[tid] = keep ? sm.s_e[tid] : 0.0f; sm.s_top_id[tid] = keep ? chosen_id : -1; }
        }
        if (do_prune) { __syncthreads(); if (tid < 8) { const float kd = fmaxf(((sm.s_e[0] + sm.s_e[1]) + (sm.s_e[2] + sm.s_e[3])) + ((sm.s_e[4] + sm.s_e[5]) + (sm.s_e[6] + sm.s_e[7])), 6.103515625e-5f); const size_t bo = size_t(tok) * 8u; const int32_t oid = sm.s_top_id[tid]; d_ids[bo + size_t(tid)] = oid; d_wts[bo + size_t(tid)] = (oid >= 0) ? (sm.s_e[tid] / kd) : 0.0f; s_ids[tok * 8 + tid] = oid; } }

        __syncthreads();
    }

    // Phase 2A: Parallel deduplication preserving exact first_in_tok semantics (cnt up to 16 in registers).
    int32_t eid = -1;
    int c = 0;
    uint64_t dp_lo = 0ULL, dp_hi = 0ULL;
    uint64_t tp_lo = 0ULL, tp_hi = 0ULL;
    if (tid < rr) {
        const int tok = tid >> 3;
        const int slot = tid & 7;
        eid = s_ids[tid];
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
                    u4_r16_pack_put(dp_lo, dp_hi, 0, uint32_t(tid));
                    u4_r16_pack_put(tp_lo, tp_hi, 0, uint32_t(tok));
                    for (int tn = tok + 1; tn < n; ++tn) {
                        for (int s = 0; s < 8; ++s) {
                            if (s_ids[tn * 8 + s] == eid) {
                                const int da = tn * 8 + s;
                                u4_r16_pack_put(dp_lo, dp_hi, c, uint32_t(da));
                                u4_r16_pack_put(tp_lo, tp_hi, c, uint32_t(tn));
                                ++c;
                                break;
                            }
                        }
                    }
                }
            } else {
                c = 1;
                u4_r16_pack_put(dp_lo, dp_hi, 0, uint32_t(tid));
                u4_r16_pack_put(tp_lo, tp_hi, 0, uint32_t(tok));
            }
        }
        s_u_cnt[tid] = c;
    }
    __syncthreads();

    // Phase 2B: Lock-free descending LPT rank-count bijection [0..n_u-1] + disjoint tail zeroing [n_u..127].
    if (tid < 128) {
        int n_u = 0;
        int pos = 0;
        const bool active = (tid < rr && c > 0);
#pragma unroll 1
        for (int b = 0; b < rr; ++b) {
            const int cb = s_u_cnt[b];
            if (cb > 0) {
                ++n_u;
                if (active && (cb > c || (cb == c && b < tid))) ++pos;
            }
        }
        if (active) {
            plan->eid[pos] = eid;
            plan->cnt[pos] = c;
            plan->dst_lo[pos] = dp_lo;
            plan->dst_hi[pos] = dp_hi;
            plan->tok_lo[pos] = tp_lo;
            plan->tok_hi[pos] = tp_hi;
        }
        if (tid >= n_u) {
            plan->eid[tid] = -1;
            plan->cnt[tid] = 0;
            plan->dst_lo[tid] = 0ULL;
            plan->dst_hi[tid] = 0ULL;
            plan->tok_lo[tid] = 0ULL;
            plan->tok_hi[tid] = 0ULL;
        }
    }
}

// Wave R13-B: Compile-time branchless U4 dot-product helper shared by R16 MoE GU (ROW_STRIDE=256)
// and Down (ROW_STRIDE=128). Specializing M in {1, 2, 4} outside the K-loop eliminates per-word
// has1/has2/has3 branches so AMDGCN schedules ds_read + v_dot4_u32_u8 without fragmenting blocks.
// FENCE_TAIL isolates back-to-back calls (!SPLIT_PROJ / !SERIAL_TILE) so ds_read VGPRs recycle.
template <int M, int ROW_STRIDE, bool FENCE_TAIL = false>
__device__ __forceinline__ void dp_u4_exact(const uint4& w, const uint32_t* xp,
                                            unsigned int& a0, unsigned int& a1,
                                            unsigned int& a2, unsigned int& a3) {
    static_assert(M == 1 || M == 2 || M == 4);
    auto fence_acc = [&]() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if constexpr (M == 1) {
            asm volatile("" : "+v"(a0) :: "memory");
        } else if constexpr (M == 2) {
            asm volatile("" : "+v"(a0), "+v"(a1) :: "memory");
        } else {
            asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3) :: "memory");
        }
#else
        asm volatile("" ::: "memory");
#endif
    };
    auto step_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        a0 = __dp4a(lo, xp[off], a0);
        a0 = __dp4a(hi, xp[off + 4], a0);
        if constexpr (M >= 2) {
            a1 = __dp4a(lo, xp[ROW_STRIDE + off], a1);
            a1 = __dp4a(hi, xp[ROW_STRIDE + off + 4], a1);
        }
        if constexpr (M >= 4) {
            a2 = __dp4a(lo, xp[2 * ROW_STRIDE + off], a2);
            a2 = __dp4a(hi, xp[2 * ROW_STRIDE + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * ROW_STRIDE + off], a3);
            a3 = __dp4a(hi, xp[3 * ROW_STRIDE + off + 4], a3);
        }
    };
    step_w(w.x, 0);
    step_w(w.y, 8);
    fence_acc();
    step_w(w.z, 16);
    step_w(w.w, 24);
    if constexpr (FENCE_TAIL) fence_acc();
}

template <bool HAS_SHARED, bool SPLIT_PROJ = true, int SUB_R = 2, bool PREFETCH_W = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel(const void* const* __restrict__ d_slots_layer,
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
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    // Wave R20 hardware A/B on 2x RX 6800 (gfx1030): 1-pass 8 KiB sx for GU R16 SUB_R==4 regressed
    // B=8 verify by +358 us/beat (15.72 -> 16.07 ms, 799 -> 782 tok/s) due to lower CU concurrency &
    // full-unroll I-cache pressure; keep the faster 4 KiB 2-pass layout on both HIP and MUSA.
    constexpr bool kHipOnePass = false;
    constexpr int kSxRowStride = kHipOnePass ? 512 : 256;
    constexpr int kSxWords = SUB_R * kSxRowStride;
    constexpr int kMaxSlots = 128;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (b32 & 7) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        int32_t ids[kMaxSlots];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wg_sc;
        HERD_GLOBAL_PTR(const uint32_t) wg_sum;
        HERD_GLOBAL_PTR(const float) wu_sc;
        HERD_GLOBAL_PTR(const uint32_t) wu_sum;
        HERD_GLOBAL_PTR(float) out_base;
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
        int out_stride;
        int b32_eff;
    } s_sel;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static_assert(sizeof(sm) + sizeof(s_sel) <= (kHipOnePass ? 8704u : ((SUB_R == 2) ? 2240u : 4480u)),
                  "GU R16 SMEM must stay <= 2240 B (SUB_R=2) / <= 4480 B (SUB_R=4) / <= 8704 B (HIP 1-pass)");
#else
    static_assert(sizeof(sm) + sizeof(s_sel) <= ((SUB_R == 2) ? 2240u : 4480u),
                  "GU R16 SMEM must stay <= 2240 B (SUB_R=2) / <= 4480 B (SUB_R=4)");
#endif

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier (cuts 50%
    // eid < 0 empty Sym-TP2 CTAs at 0 LDS / 0 barrier, 100% 0-ULP bit-identical).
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

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32_eff >> 1;
    const int lane_off = (b32_eff & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp =
        HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup =
        SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    // Wait for all dedup reads before reusing sm.ids as sm.sx and publishing s_sel.
    __syncthreads();
    if (tid == 0) {
        s_sel.wg_sc = HERD_AS_GLOBAL(const float, g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = HERD_AS_GLOBAL(const uint32_t, g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = HERD_AS_GLOBAL(const float, u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = HERD_AS_GLOBAL(const uint32_t, u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_h_buf : h_buf);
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
        s_sel.out_stride = is_sh ? sh_n_ff : 512;
        s_sel.b32_eff = b32_eff;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        const bool has2 = (SUB_R == 4) && (off + 2 < cnt_cur);
        const bool has3 = (SUB_R == 4) && (off + 3 < cnt_cur);
        auto token_pair = [&](int sub_off) -> uint32_t {
            HERD_MOE_R16_SEL_REF(s_sel);
            return u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, sub_off);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u, q2_hi = 0u, q3_hi = 0u;
        {
            const uint32_t t_sub = token_pair(off);
            HERD_GLOBAL_PTR(const uint32_t) x_cur = HERD_AS_GLOBAL(const uint32_t, x_u32);
            if constexpr (SPLIT_PROJ) {
                HERD_MOE_R16_SEL_REF(s_sel);
                x_cur = sel.x_u32;
            }
            HERD_GLOBAL_PTR(const uint32_t) x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[0 * kSxRowStride + tid] = x0[tid];
            if constexpr (kHipOnePass) sm.sx[0 * kSxRowStride + 256 + tid] = x0[256 + tid];
            else if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                HERD_GLOBAL_PTR(const uint32_t) x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[1 * kSxRowStride + tid] = x1[tid];
                if constexpr (kHipOnePass) sm.sx[1 * kSxRowStride + 256 + tid] = x1[256 + tid];
                else if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
            if constexpr (SUB_R == 4) {
                if (has2) {
                    const uint32_t t_sub2 = token_pair(off + 2);
                    HERD_GLOBAL_PTR(const uint32_t) x2 = x_cur + size_t(t_sub2 & 0xFFu) * 512u;
                    sm.sx[2 * kSxRowStride + tid] = x2[tid];
                    if constexpr (kHipOnePass) sm.sx[2 * kSxRowStride + 256 + tid] = x2[256 + tid];
                    else if constexpr (!SPLIT_PROJ) q2_hi = x2[256 + tid];
                    if (has3) {
                        HERD_GLOBAL_PTR(const uint32_t) x3 = x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u;
                        sm.sx[3 * kSxRowStride + tid] = x3[tid];
                        if constexpr (kHipOnePass) sm.sx[3 * kSxRowStride + 256 + tid] = x3[256 + tid];
                        else if constexpr (!SPLIT_PROJ) q3_hi = x3[256 + tid];
                    }
                }
            }
        }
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
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            const int bx_it = sel.b32_eff;
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
        if constexpr (kHipOnePass) {
            auto run_k_1pass = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                auto dp_u4 = [&](const uint4& w, const uint32_t* xp,
                                 unsigned int& a0, unsigned int& a1,
                                 unsigned int& a2, unsigned int& a3) {
                    if constexpr (M == 1) dp_u4_exact<1, 512, false>(w, xp, a0, a1, a2, a3);
                    else if constexpr (M == 2) dp_u4_exact<2, 512, false>(w, xp, a0, a1, a2, a3);
                    else dp_u4_exact<4, 512, false>(w, xp, a0, a1, a2, a3);
                };
#pragma unroll 1
                for (int k = 0; k < 16; ++k) {
                    const int ko = (tid & 3) + k * 32;
                    uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                    if (k + 1 < 16) {
                        wg_it += 256u;
                        g_next = wg_it[0];
                    }
                    dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                    g = g_next;
                }
            };
            if (has2) run_k_1pass(Tag4{});
            else if (has1) run_k_1pass(Tag2{});
            else run_k_1pass(Tag1{});
        } else {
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
                        if constexpr (PREFETCH_W) {
                            uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                            if (has_next_w) {
                                wg_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                                g_next = wg_it[0];
                            }
                            dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                            g = g_next;
                            if constexpr (!SPLIT_PROJ) {
                                uint4 u_next = make_uint4(0u, 0u, 0u, 0u);
                                if (has_next_w) {
                                    wu_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                                    u_next = wu_it[0];
                                }
                                dp_u4(u, sm.sx + ko, au.v0, au.v1, au.v2, au.v3);
                                u = u_next;
                            }
                        } else {
                            dp_u4(g, sm.sx + ko, ag0, ag1, ag2, ag3);
                            if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                            else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                            if constexpr (!SPLIT_PROJ) {
                                dp_u4(u, sm.sx + ko, au.v0, au.v1, au.v2, au.v3);
                                if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                                else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                            }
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
                    if constexpr (SPLIT_PROJ) {
                        const uint32_t t_sub = token_pair(off);
                        HERD_MOE_R16_SEL_REF(s_sel);
                        HERD_GLOBAL_PTR(const uint32_t) x_cur = sel.x_u32;
                        HERD_GLOBAL_PTR(const uint32_t) x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                        sm.sx[tid] = x0[256 + tid];
                        if (has1) {
                            HERD_GLOBAL_PTR(const uint32_t) x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                            sm.sx[256 + tid] = x1[256 + tid];
                        }
                        if constexpr (SUB_R == 4) {
                            if (has2) {
                                const uint32_t t_sub2 = token_pair(off + 2);
                                HERD_GLOBAL_PTR(const uint32_t) x2 = x_cur + size_t(t_sub2 & 0xFFu) * 512u;
                                sm.sx[512 + tid] = x2[256 + tid];
                                if (has3) {
                                    HERD_GLOBAL_PTR(const uint32_t) x3 = x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u;
                                    sm.sx[768 + tid] = x3[256 + tid];
                                }
                            }
                        }
                    } else {
                        sm.sx[tid] = q0_hi;
                        if (has1) sm.sx[256 + tid] = q1_hi;
                        if constexpr (SUB_R == 4) {
                            if (has2) sm.sx[512 + tid] = q2_hi;
                            if (has3) sm.sx[768 + tid] = q3_hi;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Retire K-loop sm.sx reads before reusing sm.sx as 4-lane reduction / sm.sp scratch.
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
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.sp.sp_g[64 + col] = ag2;
                            sm.sp.sp_u[64 + col] = au.v2;
                        } else {
                            sm.sp.sp_u[64 + col] = ag2;
                        }
                    }
                    if (has3) {
                        if constexpr (!SPLIT_PROJ) {
                            sm.sp.sp_g[96 + col] = ag3;
                            sm.sp.sp_u[96 + col] = au.v3;
                        } else {
                            sm.sp.sp_u[96 + col] = ag3;
                        }
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                uint32_t wgs7, wus7, ep_d, ep_t;
                uint32_t ep_d2 = 0u, ep_t2 = 0u;
                float wgs_c, wus_c, cl;
                HERD_GLOBAL_PTR(float) out_base;
                int out_stride;
                int row;
                HERD_GLOBAL_PTR(const uint32_t) x_sums_ep = HERD_AS_GLOBAL(const uint32_t, x_sums);
                HERD_GLOBAL_PTR(const float) x_scales_ep = HERD_AS_GLOBAL(const float, x_scales);
                {
                    HERD_MOE_R16_SEL_REF(s_sel);
                    row = sel.b32_eff * 32 + col;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                    ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            ep_d2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                            ep_t2 = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2);
                        }
                    }
                    cl = sel.cl;
                    out_base = sel.out_base;
                    out_stride = sel.out_stride;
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
                    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] =
                        (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            emit_row(int(ep_d2 & 0xFFu), int(ep_t2 & 0xFFu), ag2, sm.sp.sp_u[64 + col]);
                        }
                        if (has3) {
                            emit_row(int((ep_d2 >> 8) & 0xFFu), int((ep_t2 >> 8) & 0xFFu), ag3, sm.sp.sp_u[96 + col]);
                        }
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                    if constexpr (SUB_R == 4) {
                        if (has2) {
                            emit_row(int(ep_d2 & 0xFFu), int(ep_t2 & 0xFFu),
                                     ag2 + sm.sp.sp_g[64 + col], au.v2 + sm.sp.sp_u[64 + col]);
                        }
                        if (has3) {
                            emit_row(int((ep_d2 >> 8) & 0xFFu), int((ep_t2 >> 8) & 0xFFu),
                                     ag3 + sm.sp.sp_g[96 + col], au.v3 + sm.sp.sp_u[96 + col]);
                        }
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_sel);
            cnt = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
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
                                                                 int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kMaxSlots = 128;
    const int bx = int(blockIdx.x);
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
    alignas(8) __shared__ struct {
        const float* h_base;
        HERD_GLOBAL_PTR(const float) wd_sc;
        HERD_GLOBAL_PTR(const uint32_t) wd_sum;
        HERD_GLOBAL_PTR(float) out_base;
        const uint8_t* d_ptr0;
        HERD_GLOBAL_PTR(const uint32_t) h_u32_preq;
        HERD_GLOBAL_PTR(const float) h_sc_preq;
        HERD_GLOBAL_PTR(const uint32_t) h_su_preq;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
        int k128;
    } s_sel;
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    static_assert(sizeof(sh_u) + sizeof(s_sel) + 96u + sizeof(U4Red128Smem) <= ((SUB_R == 2) ? 1824u : 2880u),
                  "DOWN R16 SMEM must stay <= 1824 B (SUB_R=2) / <= 2880 B (SUB_R=4)");

    // Wave R15-B: CTA-uniform scalar early-exit before SMEM d_ids load & barrier (cuts 50%
    // eid < 0 empty Sym-TP2 CTAs at 0 LDS / 0 barrier, 100% 0-ULP bit-identical).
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

    const int b64_0 = bx * 2;
    HERD_GLOBAL_PTR(const uint4) const wp0 = SERIAL_TILE
        ? nullptr
        : (HERD_AS_GLOBAL(const uint4, d_ptr0) + size_t(b64_0) * size_t(k128_init) * 256u + size_t(tid));
    HERD_GLOBAL_PTR(const uint4) const wp1 = SERIAL_TILE ? nullptr : (wp0 + size_t(k128_init) * 256u);

    // Wait for all dedup reads before reusing sh_u.ids as sh_u.sh and publishing s_sel.
    __syncthreads();
    if (tid == 0) {
        s_sel.h_base = is_sh ? sh_h_buf : h_buf;
        s_sel.wd_sc = HERD_AS_GLOBAL(const float, d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.wd_sum = HERD_AS_GLOBAL(const uint32_t, d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_out : d_buf);
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_preq = HERD_AS_GLOBAL(const uint32_t, h_u32_preq);
        s_sel.h_sc_preq = HERD_AS_GLOBAL(const float, h_sc_preq);
        s_sel.h_su_preq = HERD_AS_GLOBAL(const uint32_t, h_su_preq);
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
            {
                HERD_MOE_R16_SEL_REF(s_sel);
                d_sub = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                if constexpr (SUB_R == 4) {
                    if (has2) d_sub2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                }
            }
            if constexpr (PREQUANT_H) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const int base_off = sel.base_off;
                HERD_GLOBAL_PTR(const uint32_t) hu_p = sel.h_u32_preq;
                HERD_GLOBAL_PTR(const float) hs_p = sel.h_sc_preq;
                HERD_GLOBAL_PTR(const uint32_t) hsu_p = sel.h_su_preq;
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh_u.sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh_u.sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        const int idx2 = base_off + int(d_sub2 & 0xFFu);
                        const int idx3 = base_off + int((d_sub2 >> 8) & 0xFFu);
                        if (tid < 128) {
                            sh_u.sh[256 + tid] = hu_p[size_t(idx2) * 128u + size_t(tid)];
                        } else if (has3) {
                            sh_u.sh[256 + tid] = hu_p[size_t(idx3) * 128u + size_t(tid - 128)];
                        }
                        if (tid == 0) {
                            s_hsc[2] = hs_p[idx2];
                            s_hsu[2] = hsu_p[idx2];
                            if (has3) {
                                s_hsc[3] = hs_p[idx3];
                                s_hsu[3] = hsu_p[idx3];
                            }
                        }
                    }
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
                const size_t h_stride = size_t(k128_cur) << 7;
                auto quant_one = [&](int slot_local, int row_idx) {
                    float hsc = 0.0f;
                    uint32_t hsu = 0u;
                    const float* ptr = h_base + size_t(row_idx) * h_stride;
                    if (k128_cur == 2) {
                        u4_quant_h256_256t_smem128(ptr, sh_u.sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    } else {
                        u4_quant_h512_256t_smem128(ptr, sh_u.sh + slot_local * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    }
                    if (tid == 0) { s_hsc[slot_local] = hsc; s_hsu[slot_local] = hsu; }
                };
                quant_one(0, int(d_sub & 0xFFu));
                if (has1) quant_one(1, int((d_sub >> 8) & 0xFFu));
                if constexpr (SUB_R == 4) {
                    if (has2) quant_one(2, int(d_sub2 & 0xFFu));
                    if (has3) quant_one(3, int((d_sub2 >> 8) & 0xFFu));
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct QuadAcc { unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; };
                    return QuadAcc{};
                }
            }();
            HERD_GLOBAL_PTR(const uint4) wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_sel);
                wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * size_t(k128_cur) * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_cur + size_t(tile) * size_t(k128_cur) * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = wp1;
            const int k4_l = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
            auto run_k = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                auto dp_u4 = [&](const uint4& w, const uint32_t* xp,
                                 unsigned int& a0, unsigned int& a1,
                                 unsigned int& a2, unsigned int& a3) {
                    if constexpr (M == 1) dp_u4_exact<1, 128, !SERIAL_TILE>(w, xp, a0, a1, a2, a3);
                    else if constexpr (M == 2) dp_u4_exact<2, 128, !SERIAL_TILE>(w, xp, a0, a1, a2, a3);
                    else dp_u4_exact<4, 128, !SERIAL_TILE>(w, xp, a0, a1, a2, a3);
                };
#pragma unroll 1
                for (int kt = 0; kt + 1 < k128_cur; ++kt) {
                    const int ko = kt * 32 + k4_l;
                    const uint4 w0_next = wp[size_t(kt + 1) * 256u];
                    uint4 w1_next;
                    if constexpr (!SERIAL_TILE) w1_next = wp1_it[size_t(kt + 1) * 256u];
                    dp_u4(w0, sh_u.sh + ko, a0_0, a0_1, a0_2, a0_3);
                    w0 = w0_next;
                    if constexpr (!SERIAL_TILE) {
                        dp_u4(w1, sh_u.sh + ko, a1.v0, a1.v1, a1.v2, a1.v3);
                        w1 = w1_next;
                    }
                }
                {
                    const int ko = (k128_cur - 1) * 32 + k4_l;
                    dp_u4(w0, sh_u.sh + ko, a0_0, a0_1, a0_2, a0_3);
                    if constexpr (!SERIAL_TILE) {
                        dp_u4(w1, sh_u.sh + ko, a1.v0, a1.v1, a1.v2, a1.v3);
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

            if constexpr (SERIAL_TILE) {
#if defined(__HIP_DEVICE_COMPILE__)
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                if constexpr (SUB_R == 4) {
                    if (has2) a0_2 = u4_reduce4_u32_smem128(a0_2, s_red);
                    if (has3) a0_3 = u4_reduce4_u32_smem128(a0_3, s_red);
                }
#else
                if (tile == 1 && SUB_R == 2) {
                    __syncthreads();
                    sh_u.sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh_u.sh[tid] + sh_u.sh[tid + 1]) + (sh_u.sh[tid + 2] + sh_u.sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                    if constexpr (SUB_R == 4) {
                        if (has2) a0_2 = u4_reduce4_u32_smem128(a0_2, s_red);
                        if (has3) a0_3 = u4_reduce4_u32_smem128(a0_3, s_red);
                    }
                }
#endif
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
                if constexpr (SUB_R == 4) {
                    if (has2) {
                        a0_2 = u4_reduce4_u32_smem128(a0_2, s_red);
                        a1.v2 = u4_reduce4_u32_smem128(a1.v2, s_red);
                    }
                    if (has3) {
                        a0_3 = u4_reduce4_u32_smem128(a0_3, s_red);
                        a1.v3 = u4_reduce4_u32_smem128(a1.v3, s_red);
                    }
                }
            }

            if (k4_l == 0) {
                HERD_MOE_R16_SEL_REF(s_sel);
                const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                uint32_t ep_d2 = 0u;
                if constexpr (SUB_R == 4) {
                    if (has2) ep_d2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2);
                }
                HERD_GLOBAL_PTR(float) out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                HERD_GLOBAL_PTR(const float) wd_sc = sel.wd_sc;
                HERD_GLOBAL_PTR(const uint32_t) wd_sum = sel.wd_sum;
                const int ep_n_embd = sel.n_embd;
                const uint32_t bias_k = uint32_t(sel.k128) << 17;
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
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k);
                    HERD_GLOBAL_PTR(float) out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k);
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), 2, a0_2, 0u);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), 3, a0_3, 0u);
                    }
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_pair(int(ep_d2 & 0xFFu), 2, a0_2, a1.v2);
                        if (has3) emit_pair(int((ep_d2 >> 8) & 0xFFu), 3, a0_3, a1.v3);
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
        // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
        if (off + kSubR < cnt) __syncthreads();
    }
}

