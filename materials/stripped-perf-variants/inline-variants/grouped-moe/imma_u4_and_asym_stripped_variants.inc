// Auto-archived verbatim stripped performance variants from grouped-moe IMMA U4/Asym refactor (Wave 3B).
// Owned files: imma_u4_experts.hip, imma_gr_u4_asym.hip, imma_gr_u4_asym.hpp,
//              grouped.hip, rocm_u4_pf_tile64.hpp, inkling_prefill_i8.cu.
// Do NOT #include in production builds; kept strictly for provenance & audit.

// === STRATA_I8M_RAW (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/inkling_prefill_i8.cu:110-113) ===
    static const bool raw_on = [] {
        const char* v = std::getenv("STRATA_I8M_RAW");
        return v == nullptr || v[0] != '0';
    }();

// === HERD_ROCM_U4_PF_TILE64 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/rocm_u4_pf_tile64.hpp:10-24) ===
inline bool rocm_u4_pf_tile64_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_ROCM_U4_PF_TILE64");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (!v || !*v) return true;
#else
        if (!v || !*v) return false;
#endif
        if (v[0] == '0' && !v[1]) return false;
        if (v[0] == '1' && !v[1]) return true;
        std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_U4_PF_TILE64='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_MOE_COMBINE_128CTA (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/grouped.hip:3946-3955) ===
static inline bool q4_moe_combine_128cta_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("HERD_MUSA_MOE_COMBINE_128CTA");
        if (!s || s[0] == '\0' || (s[0] == '0' && s[1] == '\0')) return false;
        if (s[0] == '1' && s[1] == '\0') return true;
        std::fprintf(stderr, "grouped-moe: invalid HERD_MUSA_MOE_COMBINE_128CTA='%s' (expected unset, empty, 0, or 1)\n", s);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_MOE_TOPK / HERD_MUSA_MOE_PROB_THRESH (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/grouped.hip:4666-4681) ===
    static const int max_k = []() {
        const char* s = std::getenv("HERD_MUSA_MOE_TOPK");
        if (!s || !s[0]) return 8;
        char* end = nullptr;
        const long k = std::strtol(s, &end, 10);
        if (end == s || *end != '\0') return 8;
        return int(k < 1 ? 1 : (k > 8 ? 8 : k));
    }();
    static const float prob_thresh = []() {
        const char* s = std::getenv("HERD_MUSA_MOE_PROB_THRESH");
        if (!s || !s[0]) return 0.0f;
        char* end = nullptr;
        const float t = std::strtof(s, &end);
        if (end == s || *end != '\0' || !std::isfinite(t) || t <= 0.0f) return 0.0f;
        return (t >= 1.0f) ? std::nextafter(1.0f, 0.0f) : t;
    }();

// === HERD_MUSA_GR_U4_ASYM_FUSED2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_gr_u4_asym.hpp:515-522) ===
inline bool imma_gr_u4_asym_fused2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_FUSED2");
        if (!v || !*v) return false;
        return (v[0] == '1' && v[1] == '\0');
    }();
    return enabled;
}

// === HERD_ROCM_GR_FINISH_64CTA (STRIP_LOSER_OFF, features/grouped-moe/src/imma_gr_u4_asym.hip:2315) ===
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// ============================================================================
// Kernel 4c (Wave R17-D, HIP-only): 64-CTA Single-Pass w_up with Inline Finish + Lo-Quant
// Processes 32 output columns per CTA (2 x 16-col sub-tiles) on grid = 64u, halving
// Phase 1 redundant partials reads & SiLU/quant work by 50% (1.07 waves on 60 CUs) while
// remaining bit-for-bit 0-ULP identical to the 128-CTA kernel.
// Uses dedicated s_lo[R*64] (read-only across both sub-tiles) + 8-row sliding s_mix[512]
// (2,048 B) -> max LDS = 6,720 B <= 8,192 B (4 CTA/CU on gfx1030).
// O-12 (0-shfl SMEM finish_up): R=2 G=128 SMEM=2,616 B <= 3,072 B, target <= 48 VGPR (4-Cluster).
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)
#define HERD_GR_64CTA_VGPR64 __attribute__((amdgpu_num_vgpr(64)))
#else
#define HERD_GR_64CTA_VGPR64
#endif
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4) HERD_GR_64CTA_VGPR64
imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj,
    bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    const float* __restrict__ w_up_bias,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int cta = int(blockIdx.x); // 0..63
    const int tid = int(threadIdx.x);

    __shared__ uint32_t s_lo[R * 64];
    __shared__ float s_mix[512]; // 8-row sliding gate buffer (2,048 B); also host fallback reduce4 scratch
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[UPDATE_R ? (R * 4) : 1];

    // Phase 1: Executed strictly once per CTA (64 CTAs total instead of 128).
    // Only CTA 0 writes optional out_inj / gr_lo so CTAs 1..63 never race-write.
    {
        const int wave = tid >> 5;   // 0..7
        const int lane = tid & 31;   // 0..31
        const int col0 = lane * 8;
        const size_t ps = size_t(part_stride);
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) && ((part_stride & 3) == 0);
        constexpr int kPasses = R >> 3;
        float* const s_red_f = s_mix + wave * 32;
        int* const s_red_i = reinterpret_cast<int*>(s_mix) + wave * 32;
#pragma unroll 1
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r = pass * 8 + wave;
            const bool active_row = (r < rows);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            float am = 0.0f;
            if (active_row) {
                const float* pbase = partials + size_t(r) * 4u * ps;
                auto finish_dot = [&](int col) -> float {
                    const float sum4 = pbase[0u * ps + size_t(col)]
                                     + pbase[1u * ps + size_t(col)]
                                     + pbase[2u * ps + size_t(col)]
                                     + pbase[3u * ps + size_t(col)];
                    return sum4 * down_out_scale;
                };
                if (cta == 0 && fused_inj && out_inj && lane < 4) {
                    out_inj[size_t(r) * 4u + size_t(lane)] = finish_dot(hc_lr + lane);
                }
                if (col0 + 7 < hc_lr) {
                    float4 s0, s1;
                    if (vec4_ok) {
                        const size_t ps4 = ps >> 2;
                        const float4* p4 = reinterpret_cast<const float4*>(pbase);
                        const float4 a0 = p4[0u * ps4 + size_t(lane * 2 + 0)];
                        const float4 a1 = p4[0u * ps4 + size_t(lane * 2 + 1)];
                        const float4 b0 = p4[1u * ps4 + size_t(lane * 2 + 0)];
                        const float4 b1 = p4[1u * ps4 + size_t(lane * 2 + 1)];
                        const float4 c0 = p4[2u * ps4 + size_t(lane * 2 + 0)];
                        const float4 c1 = p4[2u * ps4 + size_t(lane * 2 + 1)];
                        const float4 d0 = p4[3u * ps4 + size_t(lane * 2 + 0)];
                        const float4 d1 = p4[3u * ps4 + size_t(lane * 2 + 1)];
                        s0 = make_float4(((a0.x + b0.x) + c0.x) + d0.x,
                                         ((a0.y + b0.y) + c0.y) + d0.y,
                                         ((a0.z + b0.z) + c0.z) + d0.z,
                                         ((a0.w + b0.w) + c0.w) + d0.w);
                        s1 = make_float4(((a1.x + b1.x) + c1.x) + d1.x,
                                         ((a1.y + b1.y) + c1.y) + d1.y,
                                         ((a1.z + b1.z) + c1.z) + d1.z,
                                         ((a1.w + b1.w) + c1.w) + d1.w);
                    } else {
                        auto sum4_at = [&](int c_i) -> float {
                            return ((pbase[0u * ps + size_t(c_i)] + pbase[1u * ps + size_t(c_i)])
                                  + pbase[2u * ps + size_t(c_i)]) + pbase[3u * ps + size_t(c_i)];
                        };
                        s0 = make_float4(sum4_at(col0 + 0), sum4_at(col0 + 1), sum4_at(col0 + 2), sum4_at(col0 + 3));
                        s1 = make_float4(sum4_at(col0 + 4), sum4_at(col0 + 5), sum4_at(col0 + 6), sum4_at(col0 + 7));
                    }
                    y0 = gr_asym_siluf((s0.x * down_out_scale) * 0.25f);
                    y1 = gr_asym_siluf((s0.y * down_out_scale) * 0.25f);
                    y2 = gr_asym_siluf((s0.z * down_out_scale) * 0.25f);
                    y3 = gr_asym_siluf((s0.w * down_out_scale) * 0.25f);
                    y4 = gr_asym_siluf((s1.x * down_out_scale) * 0.25f);
                    y5 = gr_asym_siluf((s1.y * down_out_scale) * 0.25f);
                    y6 = gr_asym_siluf((s1.z * down_out_scale) * 0.25f);
                    y7 = gr_asym_siluf((s1.w * down_out_scale) * 0.25f);
                    if (cta == 0 && gr_lo) {
                        const size_t go = size_t(r) * size_t(hc_lr) + size_t(col0);
                        gr_lo[go + 0u] = y0; gr_lo[go + 1u] = y1;
                        gr_lo[go + 2u] = y2; gr_lo[go + 3u] = y3;
                        gr_lo[go + 4u] = y4; gr_lo[go + 5u] = y5;
                        gr_lo[go + 6u] = y6; gr_lo[go + 7u] = y7;
                    }
                } else if (col0 < hc_lr) {
                    float ys[8] = {};
                    for (int j = 0; j < 8; ++j) {
                        if (col0 + j < hc_lr) {
                            ys[j] = gr_asym_siluf(finish_dot(col0 + j) * 0.25f);
                            if (cta == 0 && gr_lo) {
                                gr_lo[size_t(r) * size_t(hc_lr) + size_t(col0 + j)] = ys[j];
                            }
                        }
                    }
                    y0 = ys[0]; y1 = ys[1]; y2 = ys[2]; y3 = ys[3];
                    y4 = ys[4]; y5 = ys[5]; y6 = ys[6]; y7 = ys[7];
                }
                am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                           fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
            }
            // O-12 0-shfl SMEM tree max reduction per wave (reuses idle Phase 1 s_mix, 0 extra SMEM)
            s_red_f[lane] = am;
            __syncthreads();
            if (lane < 16) s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 16]);
            __syncthreads();
            if (lane < 8)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 8]);
            __syncthreads();
            if (lane < 4)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 4]);
            __syncthreads();
            if (lane < 2)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 2]);
            __syncthreads();
            const float am_max = fmaxf(s_red_f[0], s_red_f[1]);
            int qs = 0;
            if (active_row) {
                const float lo_sc = ((am_max > 0.0f) ? (am_max * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const float lo_inv = (am_max > 0.0f) ? (127.0f / am_max) : 0.0f;
                if (col0 < hc_lr && am_max > 0.0f) {
                    auto q1 = [&](float yv) -> int { return max(-127, min(127, __float2int_rn(yv * lo_inv))); };
                    const int q0 = q1(y0), q1v = q1(y1), q2 = q1(y2), q3 = q1(y3);
                    const int q4 = q1(y4), q5 = q1(y5), q6 = q1(y6), q7 = q1(y7);
                    const uint32_t w0 = uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                                      | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
                    const uint32_t w1 = uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                                      | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
                    s_lo[r * 64 + lane * 2 + 0] = w0;
                    s_lo[r * 64 + lane * 2 + 1] = w1;
                    qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
                } else {
                    s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                    s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                }
                if (lane == 0) s_lo_sc[r] = lo_sc;
            } else {
                s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                if (lane < kUpGroups) s_lo_gsum[r * kUpGroups + lane] = 0.0f;
                if (lane == 0) s_lo_sc[r] = 0.0f;
            }
            // Ensure all lanes finished reading am_max from s_red_f before reusing for qs.
            __syncthreads();
            s_red_i[lane] = qs;
            __syncthreads();
            if (active_row) {
                if constexpr (G == 64) {
                    if ((lane & 7) == 0) {
                        const int gsum = ((s_red_i[lane + 0] + s_red_i[lane + 1])
                                        + (s_red_i[lane + 2] + s_red_i[lane + 3]))
                                       + ((s_red_i[lane + 4] + s_red_i[lane + 5])
                                        + (s_red_i[lane + 6] + s_red_i[lane + 7]));
                        s_lo_gsum[r * kUpGroups + (lane >> 3)] = float(gsum) * 0.25f;
                    }
                } else {
                    if ((lane & 15) == 0) {
                        int gsum = 0;
#pragma unroll
                        for (int k = 0; k < 16; ++k) gsum += s_red_i[lane + k];
                        s_lo_gsum[r * kUpGroups + (lane >> 4)] = float(gsum) * 0.25f;
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
            s_gw[tid] = (r < rows) ? (2.0f * gr_asym_sigmoidf(prev_inj[tid] * 0.25f)) : 0.0f;
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
#pragma unroll 1
        for (int sub_u = 0; sub_u < 2; ++sub_u) {
            const int u_d = (cta * 2 + sub_u) * 16 + u_col;
#pragma unroll 1
            for (int base = 0; base < R; base += 4) {
                const int rr = base + u_r;
                if (rr < rows) {
                    const float gw = s_gw[rr * 4 + u_c];
                    const float ao = prev_ao[size_t(rr) * 2048u + size_t(u_d)];
                    const size_t r_off = (size_t(rr) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
        }
    }

    // Phase 2: 2 x 16-col sub-tiles reusing read-only s_lo[R*64] and 8-row sliding s_mix[512].
    const int k128 = hc_lr >> 7;
    const int b64 = cta >> 1; // Wave-uniform invariant across both sub-tiles
    auto sched_fence = []() {
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    };
    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
        d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
        sched_fence();
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
        d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
    };

#pragma unroll 1
    for (int sub_tile = 0; sub_tile < 2; ++sub_tile) {
        const int b16 = cta * 2 + sub_tile; // 0..127 (wave-uniform)
        const int sub16 = b16 & 3;          // 0..3 (wave-uniform)
        const int c = int(threadIdx.x) >> 6;
        const int l64 = int(threadIdx.x) & 63;
        const int row16 = l64 >> 2;
        const int k4 = l64 & 3;
        const int mr = c * 2048 + b16 * 16 + row16; // 0..8191

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float a_hi[(R == 16) ? 8 : 1] = {};

        auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            auto quad4 = [&](int r_base, float& o0, float& o1, float& o2, float& o3) {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_quad(w0, s_lo + r_base * 64 + off,     d0, d1, d2, d3);
                accum_word_quad(w1, s_lo + r_base * 64 + off + 8, d0, d1, d2, d3);
                o0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 0) * kUpGroups + g], o0));
                o1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 1) * kUpGroups + g], o1));
                o2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 2) * kUpGroups + g], o2));
                o3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 3) * kUpGroups + g], o3));
                gr_asym_pin_f4(o0, o1, o2, o3);
                sched_fence();
            };
            quad4(0, a0, a1, a2, a3);
            quad4(4, a4, a5, a6, a7);
            if constexpr (R == 16) {
                quad4(8,  a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                quad4(12, a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        };

        auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            auto quad4 = [&](int r_base, float& o0, float& o1, float& o2, float& o3) {
                if (r_base > 0) gr_asym_pin_u4(wv.x, wv.y, wv.z, wv.w);
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_quad(wv.x, s_lo + r_base * 64 + off + 0,  d0, d1, d2, d3);
                sched_fence();
                accum_word_quad(wv.y, s_lo + r_base * 64 + off + 8,  d0, d1, d2, d3);
                sched_fence();
                accum_word_quad(wv.z, s_lo + r_base * 64 + off + 16, d0, d1, d2, d3);
                sched_fence();
                accum_word_quad(wv.w, s_lo + r_base * 64 + off + 24, d0, d1, d2, d3);
                o0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 0) * kUpGroups + g], o0));
                o1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 1) * kUpGroups + g], o1));
                o2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 2) * kUpGroups + g], o2));
                o3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 3) * kUpGroups + g], o3));
                gr_asym_pin_f4(o0, o1, o2, o3);
                sched_fence();
            };
            quad4(0, a0, a1, a2, a3);
            quad4(4, a4, a5, a6, a7);
            if constexpr (R == 16) {
                quad4(8,  a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                quad4(12, a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        };

        {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(sub16 * 64 + l64);
            // (c * 32 + b64) * 64 + sub16 * 16 + row16 == c * 2048 + b16 * 16 + row16 == mr,
            // so meta index is uniformly mr * k128 + t for both hc_lr=128 (k128=1) and hc_lr=256 (k128=2).
            const size_t meta_base = size_t(mr) * size_t(k128);
#pragma unroll 1
            for (int t = 0; t < k128; ++t) {
                const uint4 wt = wp[size_t(t) * 256u];
                if constexpr (G == 64) {
                    const uint2 mt = reinterpret_cast<const uint2*>(w_up_meta)[meta_base + size_t(t)];
                    accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4,  t * 2 + 0);
                    accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
                } else {
                    const uint32_t mt = reinterpret_cast<const uint32_t*>(w_up_meta)[meta_base + size_t(t)];
                    accum_group128(wt, mt, t * 32 + k4, t);
                }
            }
        }

        gr_asym_reduce4_f_pair_smem(a0, a1, s_mix);
        gr_asym_reduce4_f_pair_smem(a2, a3, s_mix);
        sched_fence();
        gr_asym_reduce4_f_pair_smem(a4, a5, s_mix);
        gr_asym_reduce4_f_pair_smem(a6, a7, s_mix);
        if constexpr (R == 16) {
            sched_fence();
            gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], s_mix);
            gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], s_mix);
            sched_fence();
            gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], s_mix);
            gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], s_mix);
        }

        // 8-row sliding writeout reusing compact s_mix[512] (2,048 B)
        auto writeout_8rows = [&](int r_base,
                                  float v0, float v1, float v2, float v3,
                                  float v4, float v5, float v6, float v7) {
            if (k4 == 0) {
                const float b_u4 = w_up_bias[mr];
                auto store_sig = [&](int ri, float acc) {
                    const int r = r_base + ri;
                    if (r >= rows) return;
                    s_mix[(ri * 4 + c) * 16 + row16] = gr_asym_sigmoidf((acc - b_u4) * s_lo_sc[r]);
                };
                store_sig(0, v0); store_sig(1, v1); store_sig(2, v2); store_sig(3, v3);
                store_sig(4, v4); store_sig(5, v5); store_sig(6, v6); store_sig(7, v7);
            }
            __syncthreads();
            if (int(threadIdx.x) < 8 * 16) {
                const int ri = int(threadIdx.x) >> 4;
                const int r = r_base + ri;
                const int col16 = int(threadIdx.x) & 15;
                if (r < rows) {
                    const int dd = b16 * 16 + col16;
                    const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
                    const float* sm_r = &s_mix[ri * 64 + col16];
                    const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
                    const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
                    out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
                }
            }
        };
        writeout_8rows(0, a0, a1, a2, a3, a4, a5, a6, a7);
        if constexpr (R == 16) {
            __syncthreads(); // WAR barrier before reusing s_mix[512] for rows 8..15
            writeout_8rows(8, a_hi[0], a_hi[1], a_hi[2], a_hi[3],
                              a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
        }
        if (sub_tile == 0) {
            __syncthreads(); // WAR barrier before sub_tile == 1 reuses s_mix[512]
        }
    }
}
#endif

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int G, int R>
void launch_gr_finish_up_64cta_kernel(const float* partials, float down_out_scale, int part_stride,
                                      float* gr_lo, float* out_inj, bool fused_inj,
                                      const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                      const float* gr_xn, float* out_mixed, float* r_io,
                                      const float* upd_ao, const float* upd_inj,
                                      float up_out_scale, int hc_lr, int rows,
                                      bool update_r, cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel<G, R, true><<<64u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel<G, R, false><<<64u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, nullptr, nullptr, nullptr,
            up_out_scale, hc_lr, rows);
    }
}
#endif

// Wave R17-D: Fail-closed opt-in HIP toggle for 64-CTA 32-col/CTA fused finish+up on rows in [5..16]:
//   unset/""/"0" -> false (default on RX 6800: 128-CTA avoids 2x Phase-2 serial tail on 60 CUs, +19 tok/s);
//   "1"          -> true  (opt-in 64-CTA halves Phase 1 partials/SiLU/quant work by 50%);
//   invalid      -> abort.
inline bool imma_gr_rocm_finish_64cta_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_GR_FINISH_64CTA");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_FINISH_64CTA='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows >= 5 && imma_gr_rocm_finish_64cta_enabled()) {
            if (rows >= 9) {
                launch_gr_finish_up_64cta_kernel<G_UP, 16>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            } else {
                launch_gr_finish_up_64cta_kernel<G_UP, 8>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            }
            return true;
        }
#endif

// === HERD_MUSA_GR_U4_ASYM_FUSED2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_gr_u4_asym.hip:3391) ===
// Fused rows==2 norm+down: 256T, 2-deep weight prefetch, single pair of float
// accumulators plus s_park/s_proj/s_ep parking -- source-level budget is
// <= 48 VGPR (4-Cluster) with raw SMEM 2,344 B (see s_proj note below); the
// exact VGPR count is settled by post-link ELF audit, not by this comment.
template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r2_kernel(const uint4* __restrict__ w_u4,
                                          const void* __restrict__ w_meta,
                                          const uint4* __restrict__ w_tail,
                                          const float* __restrict__ w_tail_scales,
                                          const float* __restrict__ w_u4_bias,
                                          const uint32_t* __restrict__ w_tail_bias,
                                          const float* __restrict__ r_io,
                                          const float* __restrict__ block_out,
                                          const float* __restrict__ fo,
                                          const float* __restrict__ sg,
                                          const float* __restrict__ d_exp,
                                          const float* __restrict__ w_moe,
                                          const float* __restrict__ prev_inj,
                                          const float* __restrict__ w_norm,
                                          float* __restrict__ gr_xn,
                                          float* __restrict__ comb_out,
                                          float* __restrict__ partials,
                                          int n_used, int u4_rows, int tail_rows,
                                          int part_stride, float eps) {
    static_assert(G == 64 || G == 128);
    (void)block_out; (void)fo; (void)sg; (void)d_exp;
    (void)w_moe; (void)prev_inj; (void)comb_out; (void)n_used;

    constexpr int kHalfGroups = 1024 / G; // 16 (G=64) or 8 (G=128)
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // Pass 0: [0..255]=r0_lo, [256..511]=r1_lo; Pass 1: r0_hi/r1_hi
        float sf[512];    // Reduction scratch: ri loop strictly uses upper half [+256] (preserves row-0 sx[0..255])!
        uint32_t su[512];
        int si[512];
        struct {
            float sr_f[2][64];
            uint32_t sr_tail[2][64];
        } red;
    } sm; // 2,048 B (+0 B SMEM)
    __shared__ float s_gsum[2 * kHalfGroups]; // 128 B (G=64) or 64 B (G=128)
    __shared__ union {
        float wm[16];
        float wrms[16];
        float wmax[8];
        int wsum[8];
    } rbuf; // 64 B
    __shared__ uint32_t s_ep[6]; // [0..1]=xsc bits, [2]=ks, [3]=sub_g, [4..5]=xsum_s32 bits (24 B)
    __shared__ float s_gw[2];    // 8 B
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        const float* w_u4_bias;
        const uint32_t* w_tail_bias;
        float* partials;
        int u4_rows;
        int tail_rows;
        int part_stride;
    } s_proj; // 72 B -> Total raw SMEM = 2,344 B (<= 2,500 B budget, ELF <= 3,072 B)

    if (tid == 0) {
        s_proj.w_u4 = w_u4;
        s_proj.w_meta = w_meta;
        s_proj.w_tail = w_tail;
        s_proj.w_tail_scales = w_tail_scales;
        s_proj.w_u4_bias = w_u4_bias;
        s_proj.w_tail_bias = w_tail_bias;
        s_proj.partials = partials;
        s_proj.u4_rows = u4_rows;
        s_proj.tail_rows = tail_rows;
        s_proj.part_stride = part_stride;
        s_ep[2] = uint32_t(ks);
        s_ep[3] = uint32_t(sub_g);
    }
    if constexpr (DO_MOE || WRITE_PREV) {
        if (tid < 2) {
            s_gw[tid] = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(tid) * 4u + size_t(ks)] * 0.25f);
        }
        __syncthreads();
    }

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
    float g0_hi = 0.0f, g1_hi = 0.0f;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        HERD_KEEP_REG_1(ri);
        const size_t stream_off = (size_t(ri) * 4u + size_t(ks)) * 2048u;
        float4 f0, f1;
        if constexpr (DO_MOE) {
            const size_t first = size_t(ri) * size_t(n_used);
            if (tid < n_used) rbuf.wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();
            const uint32_t row_off = uint32_t(ri) * 2048u;
            const float sgv = gr_asym_sigmoidf(sg[ri]);
            f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
            f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
            f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
            f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
            const uint32_t first_u = uint32_t(first);
#pragma unroll 1
            for (int e_i = 0; e_i < n_used; ++e_i) {
                const float wk = rbuf.wm[e_i];
                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(e_i)) * 2048u);
                const float4 d0 = d4[tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                const float4 d1 = d4[256 + tid];
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
            if (sub_g == 0 && ks == 0 && comb_out) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(ri) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }
            const float gw = s_gw[ri];
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4 r0 = r4[tid];
            const float4 r1 = r4[256 + tid];
            f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
            f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
            __syncthreads(); // WAR barrier: retire rbuf.wm before rbuf.wrms
        } else if constexpr (WRITE_PREV) {
            const float gw = s_gw[ri];
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(ri) * 2048u);
            const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
            const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
            f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
            f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        } else {
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            f0 = r4[tid];
            f1 = r4[256 + tid];
        }

        // 0-shfl RMSNorm strictly in upper half sm.sf[256..511] (never clobbers row-0 sm.sx[0..255]!)
        const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
        const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
        sm.sf[256 + tid] = ss0;
        __syncthreads();
        if (tid < 8) rbuf.wrms[tid] = gr_asym_tree32_sum_f(sm.sf + 256 + tid * 32);
        __syncthreads();
        sm.sf[256 + tid] = ss1;
        __syncthreads();
        if (tid < 8) rbuf.wrms[8 + tid] = gr_asym_tree32_sum_f(sm.sf + 256 + tid * 32);
        __syncthreads();
        float ss_tot = rbuf.wrms[0];
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += rbuf.wrms[i];
        __syncthreads(); // WAR barrier: retire rbuf.wrms before rbuf.wmax
        const float inv = gr_asym_rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
        {
            const float4 w0 = wn4[tid];
            f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
        }

        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        const float amax = gr_asym_block_max_256_smem(am, sm.sf + 256, rbuf.wmax);
        __syncthreads(); // WAR barrier: retire rbuf.wmax before rbuf.wsum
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
        if (ri == 0) q0_hi = v_hi;
        else         q1_hi = v_hi;

        // 0-shfl group sums strictly in upper half sm.si[256..511] BEFORE writing sm.sx[ri*256+tid]!
        sm.si[256 + tid] = s0;
        __syncthreads();
        if constexpr (G == 64) {
            if (tid < 16) s_gsum[ri * 16 + tid] = float(gr_asym_tree16_sum_i(sm.si + 256 + tid * 16)) * 0.25f;
        } else {
            if (tid < 8) s_gsum[ri * 8 + tid] = float(gr_asym_tree32_sum_i(sm.si + 256 + tid * 32)) * 0.25f;
        }
        if (tid < 8) rbuf.wsum[tid] = gr_asym_tree32_sum_i(sm.si + 256 + tid * 32);
        __syncthreads();

        sm.si[256 + tid] = s1;
        __syncthreads();
        if constexpr (G == 64) {
            if ((tid & 15) == 0) {
                const float gh = float(gr_asym_tree16_sum_i(sm.si + 256 + tid)) * 0.25f;
                if (ri == 0) g0_hi = gh;
                else         g1_hi = gh;
            }
        } else {
            if ((tid & 31) == 0) {
                const float gh = float(gr_asym_tree32_sum_i(sm.si + 256 + tid)) * 0.25f;
                if (ri == 0) g0_hi = gh;
                else         g1_hi = gh;
            }
        }
        if (tid < 8) rbuf.wsum[tid] += gr_asym_tree32_sum_i(sm.si + 256 + tid * 32);
        __syncthreads();
        if (tid == 0) {
            int seg_tot = rbuf.wsum[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) seg_tot += rbuf.wsum[i];
            s_ep[ri] = __float_as_uint(xsc);
            s_ep[4 + ri] = uint32_t(seg_tot);
        }
        // Deferred v_lo write after upper-half sm.si[256..511] is retired!
        sm.sx[ri * 256 + tid] = v_lo;
        __syncthreads();
        asm volatile("" ::: "memory");
    }

    imma_gr_down_u4_asym_project_r2<G>(s_proj, sm, s_gsum, s_ep, q0_hi, q1_hi, g0_hi, g1_hi, tid);
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r1_kernel(const uint4* __restrict__ w_u4,
                                          const void* __restrict__ w_meta,
                                          const uint4* __restrict__ w_tail,
                                          const float* __restrict__ w_tail_scales,
                                          const float* __restrict__ w_u4_bias,
                                          const uint32_t* __restrict__ w_tail_bias,
                                          const float* __restrict__ r_io,
                                          const float* __restrict__ block_out,
                                          const float* __restrict__ fo,
                                          const float* __restrict__ sg,
                                          const float* __restrict__ d_exp,
                                          const float* __restrict__ w_moe,
                                          const float* __restrict__ prev_inj,
                                          const float* __restrict__ w_norm,
                                          float* __restrict__ gr_xn,
                                          float* __restrict__ comb_out,
                                          float* __restrict__ partials,
                                          int n_used, int u4_rows, int tail_rows,
                                          int part_stride, float eps) {
    static_assert(G == 64 || G == 128);
    (void)block_out; (void)fo; (void)sg; (void)d_exp;
    (void)w_moe; (void)prev_inj; (void)comb_out; (void)n_used;

    constexpr int kSegGroups = 2048 / G; // 32 (G=64) or 16 (G=128)
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        uint32_t su[512];
        int si[512];
        struct {
            float sr_f[64];
            uint32_t sr_tail[64];
        } red;
    } sm; // 2,048 B (+0 B SMEM)
    __shared__ float s_gsum[kSegGroups]; // 128 B (G=64) or 64 B (G=128)
    __shared__ union {
        float wm[16];
        float wrms[16];
        float wmax[8];
        int wsum[8];
    } rbuf; // 64 B
    __shared__ uint32_t s_ep[4]; // [0]=xsc bits, [1]=ks, [2]=sub_g, [3]=xsum_s32 bits (16 B)
    __shared__ float s_gw;       // 4 B
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        const float* w_u4_bias;
        const uint32_t* w_tail_bias;
        float* partials;
        int u4_rows;
        int tail_rows;
        int part_stride;
    } s_proj; // 72 B -> Total raw SMEM = 2,336 B (<= 2,500 B)

    if (tid == 0) {
        s_proj.w_u4 = w_u4;
        s_proj.w_meta = w_meta;
        s_proj.w_tail = w_tail;
        s_proj.w_tail_scales = w_tail_scales;
        s_proj.w_u4_bias = w_u4_bias;
        s_proj.w_tail_bias = w_tail_bias;
        s_proj.partials = partials;
        s_proj.u4_rows = u4_rows;
        s_proj.tail_rows = tail_rows;
        s_proj.part_stride = part_stride;
        s_ep[1] = uint32_t(ks);
        s_ep[2] = uint32_t(sub_g);
        if constexpr (DO_MOE || WRITE_PREV) {
            s_gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(ks)] * 0.25f);
        }
    }
    if constexpr (DO_MOE || WRITE_PREV) {
        __syncthreads();
    }

    const size_t stream_off = size_t(ks) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        if (tid < n_used) rbuf.wm[tid] = w_moe[tid];
        __syncthreads();
        const float sgv = gr_asym_sigmoidf(sg[0]);
        f0 = reinterpret_cast<const float4*>(fo)[tid];
        f1 = reinterpret_cast<const float4*>(fo)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
#pragma unroll 1
        for (int e_i = 0; e_i < n_used; ++e_i) {
            const float wk = rbuf.wm[e_i];
            const float4* d4 = reinterpret_cast<const float4*>(d_exp + uint32_t(e_i) * 2048u);
            const float4 d0 = d4[tid];
            f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
            f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            const float4 d1 = d4[256 + tid];
            f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
            f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
        }
        if (sub_g == 0 && ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
        const float gw = s_gw;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        __syncthreads();
    } else if constexpr (WRITE_PREV) {
        const float gw = s_gw;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    sm.sf[tid] = ss0;
    sm.sf[256 + tid] = ss1;
    __syncthreads();
    if (tid < 8) {
        rbuf.wrms[tid] = gr_asym_tree32_sum_f(sm.sf + tid * 32);
        rbuf.wrms[8 + tid] = gr_asym_tree32_sum_f(sm.sf + 256 + tid * 32);
    }
    __syncthreads();
    float ss_tot = rbuf.wrms[0];
#pragma unroll 5
    for (int i = 1; i < 16; ++i) ss_tot += rbuf.wrms[i];
    __syncthreads();
    const float inv = gr_asym_rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + stream_off);
    {
        const float4 w0 = wn4[tid];
        f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
        if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
        if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    const float amax = gr_asym_block_max_256_smem(am, sm.sf, rbuf.wmax);
    __syncthreads(); // WAR barrier: retire rbuf.wmax before rbuf.wsum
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

    // 0-shfl group sum & segment sum in sm.si[0..511] BEFORE publishing v_lo/v_hi to sm.sx!
    sm.si[tid] = s0;
    sm.si[256 + tid] = s1;
    __syncthreads();
    if constexpr (G == 64) {
        if (tid < 16) {
            s_gsum[tid] = float(gr_asym_tree16_sum_i(sm.si + tid * 16)) * 0.25f;
            s_gsum[16 + tid] = float(gr_asym_tree16_sum_i(sm.si + 256 + tid * 16)) * 0.25f;
        }
    } else {
        if (tid < 8) {
            s_gsum[tid] = float(gr_asym_tree32_sum_i(sm.si + tid * 32)) * 0.25f;
            s_gsum[8 + tid] = float(gr_asym_tree32_sum_i(sm.si + 256 + tid * 32)) * 0.25f;
        }
    }
    if (tid < 8) {
        rbuf.wsum[tid] = gr_asym_tree32_sum_i(sm.si + tid * 32)
                       + gr_asym_tree32_sum_i(sm.si + 256 + tid * 32);
    }
    __syncthreads();
    if (tid == 0) {
        int seg_tot = rbuf.wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) seg_tot += rbuf.wsum[i];
        s_ep[0] = __float_as_uint(xsc);
        s_ep[3] = uint32_t(seg_tot);
    }
    sm.sx[tid] = v_lo;
    sm.sx[256 + tid] = v_hi;
    __syncthreads();
    asm volatile("" ::: "memory");

    imma_gr_down_u4_asym_project_r1<G>(s_proj, sm, s_gsum, s_ep, tid);
}

    // Wave CDM-12B Fast Path: strictly 2 launches for rows in {1, 2} (opt-in via HERD_MUSA_GR_U4_ASYM_FUSED2=1)
    // rows==2 with an inject tail stays on the Launch-2 route below (its R==2
    // kernel piggybacks the tail); the fused r2 kernel has no tail piggyback.
    if (!skip_prep && fused2_on && (rows == 1 || (rows == 2 && w_down.tail_rows == 0)) && w_down.n_in == 8192) {
        const size_t need_b = part_b + comb_b;
        if (need_b > work_bytes) return false;
        auto* sb = static_cast<uint8_t*>(work_scratch);
        auto* partials = reinterpret_cast<float*>(sb);
        auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;

        const float* upd_ao = nullptr;
        const float* upd_inj = nullptr;
        bool update_r = false;

        if (rows == 2) {
            if (do_moe) {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G_DOWN, true, false><<<down_grid_r2, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, moe_combine->inject,
                    w_norm, gr_xn, comb_buf, partials, moe_combine->n_used,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            } else if (write_prev) {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G_DOWN, false, true><<<down_grid_r2, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, block_out,
                    nullptr, nullptr, nullptr, nullptr, prev_inj,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            } else {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G_DOWN, false, false><<<down_grid_r2, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
            }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (imma_gr_rocm_finish_up_r() == 0 && imma_gr_rocm_fuse_finish_128cta_enabled()) {
                launch_gr_finish_up_128cta_kernel<G_UP, 2>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            } else
#endif
            launch_gr_finish_up_32x256_kernel<G_UP, 2>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else {
            if (do_moe) {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G_DOWN, true, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, moe_combine->inject,
                    w_norm, gr_xn, comb_buf, partials, moe_combine->n_used,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            } else if (write_prev) {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G_DOWN, false, true><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, block_out,
                    nullptr, nullptr, nullptr, nullptr, prev_inj,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            } else {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G_DOWN, false, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
            }
            launch_gr_finish_up_32x256_kernel<G_UP, 1>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        }
        return true;
    }

    // Wave R15-A + R19-B2a1: Keep rows in {1, 2} at 2 launches (down -> finish_up) when skip_prep && fused2_on
    // (HIP routes rows == 2 through Wave32 128-CTA when use_fused_up_128cta is active).
    if (skip_prep && fused2_on && (rows == 1 || (rows == 2 && !use_fused_up_128cta))) {
        if (rows == 2) {
            launch_gr_finish_up_32x256_kernel<G_UP, 2>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, nullptr, nullptr,
                w_up.out_scale, hc_lr, rows, false, s);
        } else {
            launch_gr_finish_up_32x256_kernel<G_UP, 1>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, nullptr, nullptr,
                w_up.out_scale, hc_lr, rows, false, s);
        }
        return true;
    }

// === HERD_ROCM_GR_FINISH_UP_R (STRIP_LOSER_OFF, features/grouped-moe/src/imma_gr_u4_asym.hip:3962) ===
// Fused Launch 2: 64-CTA Finish 4-Stream Partial Reduce + Inject Out + SiLU +
//                 Unsigned-Offset Lo-Quant + Asymmetric Group-U4 Up + Gate + Mean + Deferred r_io
// Grid: (64, (rows + R - 1) / R), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM (G=64): R=1 -> 452 B, R=2 -> 728 B, R=4 -> 1,280 B (<= 2,500 B).
// All __syncthreads() are strictly convergent outside `if (r < m_rows)`.
// ============================================================================
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel(const float* __restrict__ partials,
                                                     float down_out_scale, int part_stride,
                                                     float* __restrict__ gr_lo,
                                                     float* __restrict__ out_inj,
                                                     bool fused_inj,
                                                     const uint4* __restrict__ w_up,
                                                     const void* __restrict__ w_up_meta,
                                                     const float* __restrict__ w_up_bias,
                                                     const float* __restrict__ gr_xn,
                                                     float* __restrict__ out_mixed,
                                                     float* __restrict__ r_io,
                                                     const float* __restrict__ prev_ao,
                                                     const float* __restrict__ prev_inj,
                                                     float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8);
    (void)r_io; (void)prev_ao; (void)prev_inj;

    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;
    const int b32 = int(blockIdx.x);   // 0..63
    const int b64 = b32 >> 1;          // 0..31
    const int sub32 = b32 & 1;         // 0..1
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    const int tid = int(threadIdx.x);

    __shared__ union {
        float s_wmax[8];
        int s_wsum[8];
    } rw; // 32 B
    __shared__ float s_gw[4];  // 16 B
    __shared__ float s_ao[32]; // 128 B
    __shared__ union {
        uint32_t s_lo[R * 64]; // R=1: 256 B, R=2: 512 B, R=4: 1,024 B, R=8: 2,048 B
        float s_mix[R * 32];   // R=1: 128 B, R=2: 256 B, R=4: 512 B, R=8: 1,024 B
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ union {
        float f[256];
        int i[256];
        alignas(4) uint8_t b[256];
    } s_red; // 1,024 B -> R=4,G=64 total 2,304 B (reclaims 512 B implicit shfl SMEM)

    // Phase 1: Per-row 4-stream partial reduce + out_inj + SiLU + r_io update + unsigned lo-quant + lo_gsum.
    // Every __syncthreads() is strictly convergent outside `if (r < m_rows)` and never touches buf.s_lo as scratch.
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float y = 0.0f;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 4) {
                    s_gw[tid] = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f);
                }
                if (tid < 32) {
                    s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
                }
            }
            const float* pbase = partials + size_t(row) * 4u * size_t(part_stride);
            auto finish_dot = [&](int mr) -> float {
                const float sum4 = pbase[0u * size_t(part_stride) + size_t(mr)]
                                 + pbase[1u * size_t(part_stride) + size_t(mr)]
                                 + pbase[2u * size_t(part_stride) + size_t(mr)]
                                 + pbase[3u * size_t(part_stride) + size_t(mr)];
                return sum4 * down_out_scale;
            };
            if (b32 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
            }
            if (tid < hc_lr) {
                const float v = finish_dot(tid) * 0.25f;
                y = gr_asym_siluf(v);
                if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
            }
        }
        // Strictly convergent block max outside `if (r < m_rows)` (also orders s_gw/s_ao writes).
        const float row_amax = gr_asym_block_max_256_smem(fabsf(y), s_red.f, rw.s_wmax);
        __syncthreads(); // Convergent WAR barrier: retire rw.s_wmax before rw.s_wsum

        float lo_sc = 0.0f;
        int q = 0;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 128) {
                    const int c = tid >> 5;
                    const int col = tid & 31;
                    const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
                    r_io[r_off] = fmaf(s_ao[col], s_gw[c], r_io[r_off]);
                }
            }
            lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            if (tid < hc_lr && row_amax > 0.0f) {
                q = max(-127, min(127, __float2int_rn(y * lo_inv)));
            }
        }
        s_red.b[tid] = static_cast<uint8_t>(q + 128);
        __syncthreads();
        if (r < m_rows) {
            if ((tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] =
                    uint32_t(s_red.b[tid])
                    | (uint32_t(s_red.b[tid + 1]) << 8)
                    | (uint32_t(s_red.b[tid + 2]) << 16)
                    | (uint32_t(s_red.b[tid + 3]) << 24);
            }
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        __syncthreads();
        s_red.i[tid] = (r < m_rows) ? q : 0;
        __syncthreads();
        if (tid < 8) rw.s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32);
        __syncthreads();

        if (r < m_rows) {
            if constexpr (G == 64) {
                if (tid < 4) {
                    s_lo_gsum[r * 4 + tid] = float(rw.s_wsum[tid * 2] + rw.s_wsum[tid * 2 + 1]) * 0.25f;
                }
            } else {
                if (tid < 2) {
                    s_lo_gsum[r * 2 + tid] = float(rw.s_wsum[tid * 4 + 0] + rw.s_wsum[tid * 4 + 1] +
                                                   rw.s_wsum[tid * 4 + 2] + rw.s_wsum[tid * 4 + 3]) * 0.25f;
                }
            }
            if (tid == 0) s_lo_sc[r] = lo_sc;
        } else {
            if (tid < kUpGroups) s_lo_gsum[r * kUpGroups + tid] = 0.0f;
            if (tid == 0) s_lo_sc[r] = 0.0f;
        }
        __syncthreads();
    }

    // Phase 2: 1-Pass 2-stream shared-weight asymmetric U4 GEMV (1-cycle unsigned __dp4a!).
    const int half = tid >> 7;      // 0 -> streams 0,1; 1 -> streams 2,3
    const int l128 = tid & 127;     // 0..127
    const int row32 = l128 >> 2;    // 0..31
    const int k4 = l128 & 3;        // 0..3
    const int loff = sub32 * 128 + l128;
    const int d = b32 * 32 + row32; // 0..2047
    const int cA = half * 2;
    const int cB = cA + 1;
    const int k128 = hc_lr >> 7;    // 2 (standard hc_lr=256) or 1 (hc_lr=128)

    auto accum_word_rN = [&](uint32_t ww, const uint32_t* xp_base,
                             uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        if constexpr (R >= 4) {
            d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
            d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
            gr_asym_pin_u4(d0, d1, d2, d3);
        }
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        if constexpr (R >= 4) {
            d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
            d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
            gr_asym_pin_u4(d0, d1, d2, d3);
        }
    };

    auto accum_stream = [&](int c,
                            float& acc0, float& acc1, float& acc2, float& acc3,
                            float& acc4, float& acc5, float& acc6, float& acc7) {
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto run_g64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_rN(w0, buf.s_lo + off,     d0, d1, d2, d3);
                accum_word_rN(w1, buf.s_lo + off + 8, d0, d1, d2, d3);
                acc0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], acc0));
                if constexpr (R >= 2) acc1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], acc1));
                if constexpr (R >= 4) {
                    acc2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], acc2));
                    acc3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], acc3));
                    gr_asym_pin_f4(acc0, acc1, acc2, acc3);
                }
            }
            if constexpr (R == 8) {
                uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
                accum_word_rN(w0, buf.s_lo + 4 * 64 + off,     d4, d5, d6, d7);
                accum_word_rN(w1, buf.s_lo + 4 * 64 + off + 8, d4, d5, d6, d7);
                acc4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], acc4));
                acc5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], acc5));
                acc6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], acc6));
                acc7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], acc7));
                gr_asym_pin_f4(acc4, acc5, acc6, acc7);
            }
        };
        auto run_g128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_rN(wv.x, buf.s_lo + off + 0,  d0, d1, d2, d3);
                accum_word_rN(wv.y, buf.s_lo + off + 8,  d0, d1, d2, d3);
                accum_word_rN(wv.z, buf.s_lo + off + 16, d0, d1, d2, d3);
                accum_word_rN(wv.w, buf.s_lo + off + 24, d0, d1, d2, d3);
                acc0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], acc0));
                if constexpr (R >= 2) acc1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], acc1));
                if constexpr (R >= 4) {
                    acc2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], acc2));
                    acc3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], acc3));
                    gr_asym_pin_f4(acc0, acc1, acc2, acc3);
                }
            }
            if constexpr (R == 8) {
                uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
                accum_word_rN(wv.x, buf.s_lo + 4 * 64 + off + 0,  d4, d5, d6, d7);
                accum_word_rN(wv.y, buf.s_lo + 4 * 64 + off + 8,  d4, d5, d6, d7);
                accum_word_rN(wv.z, buf.s_lo + 4 * 64 + off + 16, d4, d5, d6, d7);
                accum_word_rN(wv.w, buf.s_lo + 4 * 64 + off + 24, d4, d5, d6, d7);
                acc4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], acc4));
                acc5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], acc5));
                acc6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], acc6));
                acc7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], acc7));
                gr_asym_pin_f4(acc4, acc5, acc6, acc7);
            }
        };

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const int mr = c * 2048 + d;
        const int sub16 = sub32 * 2 + (row32 >> 4);
        const int r16 = row32 & 15;
        const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(r16);
#pragma unroll 1
        for (int t = 0; t < k128; ++t) {
            const uint4 wt = wp[size_t(t) * 256u];
            if constexpr (G == 64) {
                const uint2 mt = (k128 == 2)
                    ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                    : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
                run_g64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
                run_g64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
            } else {
                const uint32_t mt = (k128 == 2)
                    ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                    : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
                run_g128(wt, mt, t * 32 + k4, t);
            }
        }
#else
        if (k128 == 2) {
            const uint4 w0 = wp[0];
            const uint4 w1 = wp[256];
            const int mr = c * 2048 + d;
            if constexpr (G == 64) {
                const uint4 m4 = reinterpret_cast<const uint4*>(w_up_meta)[mr];
                run_g64(w0.x, w0.y, m4.x, 0 + k4, 0);
                run_g64(w0.z, w0.w, m4.y, 16 + k4, 1);
                run_g64(w1.x, w1.y, m4.z, 32 + k4, 2);
                run_g64(w1.z, w1.w, m4.w, 48 + k4, 3);
            } else {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[mr];
                run_g128(w0, m2.x, 0 + k4, 0);
                run_g128(w1, m2.y, 32 + k4, 1);
            }
        } else if (k128 == 1) {
            const uint4 w0 = wp[0];
            const int sub16 = sub32 * 2 + (row32 >> 4);
            const int r16 = row32 & 15;
            const size_t m_idx = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(r16);
            if constexpr (G == 64) {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[m_idx];
                run_g64(w0.x, w0.y, m2.x, 0 + k4, 0);
                run_g64(w0.z, w0.w, m2.y, 16 + k4, 1);
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx];
                run_g128(w0, mb, 0 + k4, 0);
            }
        }
#endif
    };

    if constexpr (R == 8) {
        // Wave R10-B1: Zero local arrays + single 8-acc sequential cA -> cB flow (<= 64 VGPR, 0 spill!).
        float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;
        float mh4 = 0.0f, mh5 = 0.0f, mh6 = 0.0f, mh7 = 0.0f;
        {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            accum_stream(cA, a0, a1, a2, a3, a4, a5, a6, a7);
            gr_asym_reduce4_f_smem(a0, s_red.f); gr_asym_reduce4_f_smem(a1, s_red.f);
            gr_asym_reduce4_f_smem(a2, s_red.f); gr_asym_reduce4_f_smem(a3, s_red.f);
            gr_asym_reduce4_f_smem(a4, s_red.f); gr_asym_reduce4_f_smem(a5, s_red.f);
            gr_asym_reduce4_f_smem(a6, s_red.f); gr_asym_reduce4_f_smem(a7, s_red.f);
            if (k4 == 0) {
                const float bA = w_up_bias[cA * 2048 + d];
                auto eval_A = [&](int r, float accA, float& dst_mh) {
                    if (r >= m_rows) return;
                    const int row = row_base + r;
                    const float sigA = gr_asym_sigmoidf((accA - bA) * s_lo_sc[r]);
                    const float xvA = gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)];
                    dst_mh = fmaf(xvA, sigA, 0.0f);
                };
                eval_A(0, a0, mh0); eval_A(1, a1, mh1); eval_A(2, a2, mh2); eval_A(3, a3, mh3);
                eval_A(4, a4, mh4); eval_A(5, a5, mh5); eval_A(6, a6, mh6); eval_A(7, a7, mh7);
            }
        }
        gr_asym_pin_f4(mh0, mh1, mh2, mh3);
        gr_asym_pin_f4(mh4, mh5, mh6, mh7);
        {
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
            accum_stream(cB, b0, b1, b2, b3, b4, b5, b6, b7);
            gr_asym_reduce4_f_smem(b0, s_red.f); gr_asym_reduce4_f_smem(b1, s_red.f);
            gr_asym_reduce4_f_smem(b2, s_red.f); gr_asym_reduce4_f_smem(b3, s_red.f);
            gr_asym_reduce4_f_smem(b4, s_red.f); gr_asym_reduce4_f_smem(b5, s_red.f);
            gr_asym_reduce4_f_smem(b6, s_red.f); gr_asym_reduce4_f_smem(b7, s_red.f);
            // Mandatory convergent WAR barrier: on HIP gr_asym_reduce4_f_smem uses 0-barrier __shfl_xor_sync,
            // so all buf.s_lo reads must retire before half==1 writes union-aliased buf.s_mix!
            __syncthreads();
            if (k4 == 0) {
                const float bB = w_up_bias[cB * 2048 + d];
                auto eval_B = [&](int r, float accB, float& slot_mh) {
                    if (r >= m_rows) return;
                    const int row = row_base + r;
                    const float sigB = gr_asym_sigmoidf((accB - bB) * s_lo_sc[r]);
                    const float xvB = gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)];
                    const float mix_h = fmaf(xvB, sigB, slot_mh);
                    if (half == 1) {
                        buf.s_mix[r * 32 + row32] = mix_h;
                    } else {
                        slot_mh = mix_h;
                    }
                };
                eval_B(0, b0, mh0); eval_B(1, b1, mh1); eval_B(2, b2, mh2); eval_B(3, b3, mh3);
                eval_B(4, b4, mh4); eval_B(5, b5, mh5); eval_B(6, b6, mh6); eval_B(7, b7, mh7);
            }
        }
        __syncthreads();

        if (half == 0 && k4 == 0) {
            if (0 < m_rows) out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
            if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
            if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
            if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
            if (4 < m_rows) out_mixed[size_t(row_base + 4) * 2048u + size_t(d)] = (mh4 + buf.s_mix[4 * 32 + row32]) * 0.25f;
            if (5 < m_rows) out_mixed[size_t(row_base + 5) * 2048u + size_t(d)] = (mh5 + buf.s_mix[5 * 32 + row32]) * 0.25f;
            if (6 < m_rows) out_mixed[size_t(row_base + 6) * 2048u + size_t(d)] = (mh6 + buf.s_mix[6 * 32 + row32]) * 0.25f;
            if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)] = (mh7 + buf.s_mix[7 * 32 + row32]) * 0.25f;
        }
    } else {
        float aA0 = 0.0f, aA1 = 0.0f, aA2 = 0.0f, aA3 = 0.0f;
        float aB0 = 0.0f, aB1 = 0.0f, aB2 = 0.0f, aB3 = 0.0f;
        float dummy4 = 0.0f, dummy5 = 0.0f, dummy6 = 0.0f, dummy7 = 0.0f;

        accum_stream(cA, aA0, aA1, aA2, aA3, dummy4, dummy5, dummy6, dummy7);
        asm volatile("" ::: "memory");
        accum_stream(cB, aB0, aB1, aB2, aB3, dummy4, dummy5, dummy6, dummy7);

        gr_asym_reduce4_f_smem(aA0, s_red.f); gr_asym_reduce4_f_smem(aB0, s_red.f);
        if constexpr (R >= 2) { gr_asym_reduce4_f_smem(aA1, s_red.f); gr_asym_reduce4_f_smem(aB1, s_red.f); }
        if constexpr (R >= 4) {
            gr_asym_reduce4_f_smem(aA2, s_red.f); gr_asym_reduce4_f_smem(aB2, s_red.f);
            gr_asym_reduce4_f_smem(aA3, s_red.f); gr_asym_reduce4_f_smem(aB3, s_red.f);
        }

        // Mandatory convergent WAR barrier: on HIP gr_asym_reduce4_f_smem uses 0-barrier __shfl_xor_sync,
        // so all buf.s_lo reads must retire before half==1 writes union-aliased buf.s_mix!
        __syncthreads();

        float mh0_0 = 0.0f, mh0_1 = 0.0f, mh0_2 = 0.0f, mh0_3 = 0.0f;
        if (k4 == 0) {
            const float bA = w_up_bias[cA * 2048 + d];
            const float bB = w_up_bias[cB * 2048 + d];
            auto eval_half = [&](int r, float accA, float accB, float& mh0_slot) {
                if (r >= m_rows) return;
                const int row = row_base + r;
                const float sc = s_lo_sc[r];
                const float sigA = gr_asym_sigmoidf((accA - bA) * sc);
                const float sigB = gr_asym_sigmoidf((accB - bB) * sc);
                const float xvA = gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)];
                const float xvB = gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)];
                const float mix_h = fmaf(xvB, sigB, fmaf(xvA, sigA, 0.0f));
                if (half == 1) {
                    buf.s_mix[r * 32 + row32] = mix_h;
                } else {
                    mh0_slot = mix_h;
                }
            };
            eval_half(0, aA0, aB0, mh0_0);
            if constexpr (R >= 2) eval_half(1, aA1, aB1, mh0_1);
            if constexpr (R >= 4) {
                eval_half(2, aA2, aB2, mh0_2);
                eval_half(3, aA3, aB3, mh0_3);
            }
        }
        __syncthreads();

        if (half == 0 && k4 == 0) {
            if (0 < m_rows) out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0_0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
            if constexpr (R >= 2) {
                if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh0_1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
            }
            if constexpr (R >= 4) {
                if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh0_2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
                if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh0_3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
            }
        }
    }
}

template <int G, int R>
void launch_gr_finish_up_32x256_kernel(const float* partials, float down_out_scale, int part_stride,
                                       float* gr_lo, float* out_inj, bool fused_inj,
                                       const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                       const float* gr_xn, float* out_mixed, float* r_io,
                                       const float* upd_ao, const float* upd_inj,
                                       float up_out_scale, int hc_lr, int rows,
                                       bool update_r, cudaStream_t s) noexcept {
    const dim3 ugrid(64u, unsigned((rows + R - 1) / R), 1u);
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, R, true><<<ugrid, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj, up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, R, false><<<ugrid, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, nullptr, nullptr, nullptr, up_out_scale, hc_lr, rows);
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R10-B1: Fail-closed HIP selector for 3-launch fused finish+lo_quant+up on rows in [3..16].
//   - Respects explicit HERD_MUSA_GR_U4_ASYM_FUSED2=0 to force 4-launch fallback (fail-closed on invalid).
//   - HERD_ROCM_GR_FINISH_UP_R: unset/"" -> 8 (R=8 for rows>=5, R=4 for rows in {3,4});
//                               "0"      -> 0 (disable 3-launch finish+up, fallback to 4-launch);
//                               "4"      -> 4 (force 64-CTA R=4 grid.y=(rows+3)/4);
//                               "8"      -> 8 (force 64-CTA R=8 for rows>=5, R=4 for rows in {3,4});
//                               invalid  -> abort.
inline int imma_gr_rocm_finish_up_r() noexcept {
    static const int mode = []() noexcept -> int {
        const char* f2 = std::getenv("HERD_MUSA_GR_U4_ASYM_FUSED2");
        if (f2 && *f2) {
            if (f2[0] == '0' && f2[1] == '\0') return 0;
            if (!(f2[0] == '1' && f2[1] == '\0')) {
                std::fprintf(stderr,
                             "FATAL: invalid HERD_MUSA_GR_U4_ASYM_FUSED2='%s' "
                             "(expected unset, \"\", '0', or '1')\n",
                             f2);
                std::abort();
            }
        }
        const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_R");
        // Verified on 2x RX 6800 (Wave R10): 53-VGPR 4-launch up_128cta<128,16> (1x w_up read)
        // beats multi-yblock 3-launch finish_up by +21..+30 tok/s on rows>=5, while rows in {3,4}
        // keep single-yblock 3-launch via fused2_on. Explicit =4|=8 opts into multi-yblock 3-launch.
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '4' && v[1] == '\0') return 4;
        if (v[0] == '8' && v[1] == '\0') return 8;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_FINISH_UP_R='%s' "
                     "(expected unset, \"\", '0', '4', or '8')\n",
                     v);
        std::abort();
    }();
    return mode;
}

    // 3-launch fused finish+up: rows in {3, 4} on MUSA when fused2_on; legacy fallback on HIP
    if (use_fused_up_r4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows >= 5 && rocm_fu_r == 8) {
            launch_gr_finish_up_32x256_kernel<G_UP, 8>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
            return true;
        }
#endif
        launch_gr_finish_up_32x256_kernel<G_UP, 4>(
            partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            w_up.out_scale, hc_lr, rows, update_r, s);
        return true;
    }

// === HERD_MUSA_GR_U4_ASYM_F32MAGIC (STRIP_LOSER_OFF, features/grouped-moe/src/imma_gr_u4_asym.hip:4478) ===
// Wave X19-E: Fail-closed toggle for in-place r_io residual writeback inside GR prep
// (HERD_MUSA_GR_U4_ASYM_INPLACE_R: unset/""/"1" -> true; "0" -> false; invalid -> abort).
// Wave X64 D1-A: Fail-closed opt-in toggle for MUSA 0-shfl 3-launch GR path
// (prep -> down -> finish_up_gate_mean_128cta, skipping grid=2 finish_lo_quant_s8).
// HERD_MUSA_GR_U4_ASYM_3LAUNCH: unset/""/"0" -> false (default OFF); "1" -> true; invalid -> abort.
inline bool imma_gr_u4_asym_f32magic_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_F32MAGIC");
        if (!v || !*v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_U4_ASYM_F32MAGIC='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

__device__ __forceinline__ float gr_asym_u4_f32_magic(uint32_t nib) {
    // Asymmetric Group-U4 contract: w_i = m_g + s_g * u_i with raw u_i in [0, 15] (NOT centered at 8!).
    return __uint_as_float(0x4B000000u | (nib & 0xFu)) - 8388608.0f;
}

__device__ __forceinline__ float gr_asym_u8_f32_magic(uint32_t b) {
    return __uint_as_float(0x4B000000u | (b & 0xFFu)) - 8388736.0f;
}

// Wave X78: Isolated 64-CTA U4_ASYM Down (rows<=2, 0 tail piggyback -> target <=47V 4-Cluster!).
// Strips the +6V U8 inject tail piggyback (moved to up f32magic bid<4) and disables 2-deep prefetch.
// Strictly 0 __shfl*, 0 atomic*, raw SMEM = 2048 + 128 + 64 = 2240 B (G=64) / 2176 B (G=128).
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_notail_r2_kernel(const uint4* __restrict__ w_u4,
                                      const void* __restrict__ w_meta,
                                      const float* __restrict__ w_u4_bias,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const float* __restrict__ seg_gsum,
                                      float* __restrict__ partials,
                                      int n_in, int u4_rows, int part_stride, int rows) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    constexpr int kPasses = 2;
    constexpr int kStride = 256;
    constexpr int kPassGroups = kSegGroups / kPasses;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int sub_g = int(blockIdx.x); // 0..15 (64 CTAs total, zero tail wave!)
    const int ks = int(blockIdx.y);    // 0..3
    const int tid = int(threadIdx.x);  // 0..255
    if (sub_g >= (u4_rows >> 4)) return;

    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        float sr_f[2][64];
    } sm;
    __shared__ float s_gsum[kSegGroups];
    __shared__ struct {
        uint64_t sc_base_addr;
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
        s_park.sc_base_addr = reinterpret_cast<uintptr_t>(seg_sc + seg_row_base0);
        s_park.seg_base_addr = reinterpret_cast<uintptr_t>(seg_u32 + seg_row_base0 * 512u);
        s_park.gsum_base_addr = reinterpret_cast<uintptr_t>(seg_gsum + seg_row_base0 * size_t(kSegGroups));
        s_park.u4_rows = u4_rows;
        s_park.part_stride = part_stride;
        s_park.rows = uint32_t(rows);
        s_park.ks = uint32_t(ks);
        s_park.sub_g = uint32_t(sub_g);
    }
    __syncthreads();

    auto load_chunk = [&](int p) {
        const volatile auto& pk_l = s_park;
        const uint32_t* const seg_b = reinterpret_cast<const uint32_t*>(uintptr_t(pk_l.seg_base_addr));
        const float* const gsum_b = reinterpret_cast<const float*>(uintptr_t(pk_l.gsum_base_addr));
        const int rows_l = int(pk_l.rows);
        const int off = p * 256 + tid;
        sm.sx[tid] = seg_b[size_t(off)];
        sm.sx[256 + tid] = (1 < rows_l) ? seg_b[512u + size_t(off)] : 0x80808080u;
        if (tid < 2 * kPassGroups) {
            const int ri = tid / kPassGroups;
            const int gi = tid & (kPassGroups - 1);
            s_gsum[tid] = (ri < rows_l) ? gsum_b[size_t(ri) * size_t(kSegGroups) + size_t(p * kPassGroups + gi)]
                                        : 0.0f;
        }
    };

    load_chunk(0);
    __syncthreads();

    const volatile auto& pk = s_park;
    const int b64 = int(pk.sub_g) >> 2;
    const int sub = int(pk.sub_g) & 3;
    const int lane64 = tid & 63;
    const int r16 = lane64 >> 2;
    const int k4 = lane64 & 3;
    const int k_sub = tid >> 6;
    const int k128 = n_in >> 7;
    const int k128_seg = k128 >> 2;
    const int k_p = k128_seg / kPasses;
    const int kt_beg = int(pk.ks) * k128_seg;

    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                    + size_t(kt_beg + k_sub) * 256u;
    const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                        + size_t(kt_beg + k_sub) * 64u;
    const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
    const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;

    auto accum_2rows_g64 = [](uint32_t w0, uint32_t w1, const uint32_t* xp0, int xoff,
                              float s, float z, float gs0, float gs1, float& fa0, float& fa1) {
        uint32_t d0 = 0u, d1 = 0u;
        const uint32_t lo0 = w0 & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo0, xp0[xoff + 0], d0);
        d1 = gr_asym_dp4a_u8(lo0, xp0[xoff + kStride + 0], d1);
        const uint32_t hi0 = (w0 >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi0, xp0[xoff + 4], d0);
        d1 = gr_asym_dp4a_u8(hi0, xp0[xoff + kStride + 4], d1);
        const uint32_t lo1 = w1 & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo1, xp0[xoff + 8], d0);
        d1 = gr_asym_dp4a_u8(lo1, xp0[xoff + kStride + 8], d1);
        const uint32_t hi1 = (w1 >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi1, xp0[xoff + 12], d0);
        d1 = gr_asym_dp4a_u8(hi1, xp0[xoff + kStride + 12], d1);
        fa0 = fmaf(s, float(int32_t(d0) - kCenter), fmaf(z, gs0, fa0));
        fa1 = fmaf(s, float(int32_t(d1) - kCenter), fmaf(z, gs1, fa1));
    };
    auto accum_2rows_g128 = [](uint4 wv, const uint32_t* xp0,
                               float s, float z, float gs0, float gs1, float& fa0, float& fa1) {
        uint32_t d0 = 0u, d1 = 0u;
        auto dw = [&](uint32_t ww, int o) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(lo, xp0[o], d0);
            d1 = gr_asym_dp4a_u8(lo, xp0[o + kStride], d1);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(hi, xp0[o + 4], d0);
            d1 = gr_asym_dp4a_u8(hi, xp0[o + kStride + 4], d1);
        };
        dw(wv.x, 0); dw(wv.y, 8); dw(wv.z, 16); dw(wv.w, 24);
        fa0 = fmaf(s, float(int32_t(d0) - kCenter), fmaf(z, gs0, fa0));
        fa1 = fmaf(s, float(int32_t(d1) - kCenter), fmaf(z, gs1, fa1));
    };

    float facc0 = 0.0f, facc1 = 0.0f;
#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 4) {
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            if constexpr (G == 64) {
                const uint2 m2 = mp64[0];
                mp64 += 256u;
                float s0, z0;
                gr_asym_unpack_h2(m2.x, s0, z0);
                const int g0 = kt * 2;
                accum_2rows_g64(wv.x, wv.y, xp0, 0, s0, z0,
                                s_gsum[0 * kPassGroups + g0], s_gsum[1 * kPassGroups + g0], facc0, facc1);
                gr_asym_pin_f2(facc0, facc1);
                asm volatile("" ::: "memory");
                gr_asym_unpack_h2(m2.y, s0, z0);
                const int g1 = kt * 2 + 1;
                accum_2rows_g64(wv.z, wv.w, xp0, 16, s0, z0,
                                s_gsum[0 * kPassGroups + g1], s_gsum[1 * kPassGroups + g1], facc0, facc1);
                gr_asym_pin_f2(facc0, facc1);
            } else {
                const uint32_t mb = mp128[0];
                mp128 += 256u;
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                const int g0 = kt;
                accum_2rows_g128(wv, xp0, s0, z0,
                                 s_gsum[0 * kPassGroups + g0], s_gsum[1 * kPassGroups + g0], facc0, facc1);
                gr_asym_pin_f2(facc0, facc1);
            }
            asm volatile("" ::: "memory");
            if ((kt + 4 < k_p) || (p + 1 < kPasses)) wp += 1024u;
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
    gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
    if (k4 == 0) {
        const int rslot = k_sub * 16 + r16;
        sm.sr_f[0][rslot] = facc0;
        sm.sr_f[1][rslot] = facc1;
    }
    __syncthreads();
    if (tid < 16) {
        const int col = int(pk.sub_g) * 16 + tid;
        const int ks_e = int(pk.ks);
        const int u4r_e = int(pk.u4_rows);
        const int ps_e = int(pk.part_stride);
        const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
        const float b_u4 = w_u4_bias[size_t(ks_e) * size_t(u4r_e) + size_t(col)];
        const float d0 = sm.sr_f[0][tid] + sm.sr_f[0][16 + tid] + sm.sr_f[0][32 + tid] + sm.sr_f[0][48 + tid];
        partials[size_t(ks_e) * size_t(ps_e) + size_t(col)] = (d0 - b_u4) * sc_base[0];
        if (int(pk.rows) > 1) {
            const float d1 = sm.sr_f[1][tid] + sm.sr_f[1][16 + tid] + sm.sr_f[1][32 + tid] + sm.sr_f[1][48 + tid];
            partials[(4u + size_t(ks_e)) * size_t(ps_e) + size_t(col)] = (d1 - b_u4) * sc_base[1];
        }
    }
}

// Wave X78: Isolated 4-CTA U8 inject tail kernel (only launched when tail_rows > 0).
// Wait: to save the extra launch, we inline U8 tail inside up_f32magic bid < 4 ONLY if ELF stays <= 48V.
// Here we inline it cleanly in bid < 4 inside imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel!
template <int G, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj, bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    float up_out_scale,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    int hc_lr, int rows,
    const uint4* __restrict__ w_tail,
    const float* __restrict__ w_tail_scales,
    const uint32_t* __restrict__ w_tail_bias,
    const uint32_t* __restrict__ seg_u32,
    const float* __restrict__ seg_sc,
    const int32_t* __restrict__ seg_xsum,
    int n_in, int tail_rows) {
    static_assert(G == 64 || G == 128);
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const size_t mr = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);

    __shared__ union {
        float s_lo[512];  // 2,048 B
        float s_mix[128]; // 512 B
        uint32_t sx[512]; // 2,048 B (for bid < 4 U8 tail)
    } buf;
    __shared__ float s_gw_and_tail[16];
    static_assert(sizeof(buf) + sizeof(s_gw_and_tail) <= 2560u, "u4_asym f32magic SMEM must stay <= 2,560 B");

    // Optional U8 inject tail for fused_inj && out_inj && tail_rows > 0:
    // Strictly CTA-uniform on b16 == 0 (computes all 4 streams x 4 tail rows sequentially, 1 acc, 0 atomics, 0 extra launch!).
    // Wait: b16 < 4 computes 1 tail row each (4x parallel!), then writes out_inj[r*4 + b16]!
    if (fused_inj && out_inj && tail_rows > 0 && b16 < tail_rows) {
        const int tr = b16;
        const int ks_t = tid >> 6;     // 0..3 (4 streams in parallel!)
        const int l64_t = tid & 63;    // 0..63
        const int k_sub16 = l64_t >> 2; // 0..15
        const int k4_t = l64_t & 3;     // 0..3
        const int k64_seg = (n_in >> 6) >> 2; // 32
        const int kt64_beg = ks_t * k64_seg;
        for (int r = 0; r < rows; ++r) {
            const uint32_t* seg_r = seg_u32 + (size_t(ks_t) * size_t(rows) + size_t(r)) * 512u;
            uint32_t acc = 0u;
            for (int kt = k_sub16; kt < k64_seg; kt += 16) {
                const uint4 wv = w_tail[(size_t(kt64_beg + kt) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4_t)];
                const uint32_t* xp = seg_r + kt * 16 + k4_t;
                acc = gr_asym_dp4a_u8(wv.x, xp[0], acc);
                acc = gr_asym_dp4a_u8(wv.y, xp[4], acc);
                acc = gr_asym_dp4a_u8(wv.z, xp[8], acc);
                acc = gr_asym_dp4a_u8(wv.w, xp[12], acc);
            }
            buf.sx[tid] = acc;
            __syncthreads();
            if ((tid & 3) == 0) {
                buf.sx[tid] = (buf.sx[tid] + buf.sx[tid + 1]) + (buf.sx[tid + 2] + buf.sx[tid + 3]);
            }
            __syncthreads();
            if (l64_t == 0) {
                const uint32_t* qb = buf.sx + ks_t * 64;
                uint32_t udot = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) udot += qb[s * 4];
                const uint32_t t_sum = w_tail_bias[size_t(ks_t) * size_t(tail_rows) + size_t(tr)];
                const int32_t xsum = seg_xsum[size_t(ks_t) * size_t(rows) + size_t(r)];
                const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum) << 7));
                s_gw_and_tail[r * 4 + ks_t] = float(sdot) * (w_tail_scales[tr] * seg_sc[size_t(ks_t) * size_t(rows) + size_t(r)]);
            }
            __syncthreads();
        }
        if (tid < rows) {
            const int r = tid;
            const float sum4 = (s_gw_and_tail[r * 4 + 0] + s_gw_and_tail[r * 4 + 1])
                             + (s_gw_and_tail[r * 4 + 2] + s_gw_and_tail[r * 4 + 3]);
            out_inj[size_t(r) * 4u + size_t(tr)] = sum4 * down_out_scale;
        }
        __syncthreads();
    }

    // Phase 1: 1 thread/elem over hc_lr==256: reads 2 rows x 4 ks x 256 floats = 8 KiB/CTA (0 amax, 0 quant!).
    {
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[part_stride + tid])
                        + (p0[2 * part_stride + tid] + p0[3 * part_stride + tid])) * (down_out_scale * 0.25f);
        const float y0 = gr_asym_siluf(s0);
        buf.s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(part_stride);
            const float s1 = ((p1[tid] + p1[part_stride + tid])
                            + (p1[2 * part_stride + tid] + p1[3 * part_stride + tid])) * (down_out_scale * 0.25f);
            y1 = gr_asym_siluf(s1);
        }
        buf.s_lo[256 + tid] = y1;
        if (b16 == 0 && gr_lo) {
            gr_lo[tid] = y0;
            if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
        }
    }
    if constexpr (UPDATE_R) {
        if (tid < 8) {
            const int r = tid >> 2;
            s_gw_and_tail[8 + tid] = (r < rows) ? (2.0f * gr_asym_sigmoidf(prev_inj[tid] * 0.25f)) : 0.0f;
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
        if (u_r < rows) {
            const int u_d = b16 * 16 + u_col;
            const float gw = s_gw_and_tail[8 + u_r * 4 + u_c];
            const float ao = prev_ao[size_t(u_r) * 2048u + size_t(u_d)];
            const size_t r_off = (size_t(u_r) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }

    // Phase 2: w_up Asymmetric Group-U4 via IEEE-754 FP32 Magic Unpack!
    // Asymmetric Group-U4 contract: w_i = mg + sg * u_i, u_i in [0, 15] (no centering, no w_up_bias needed).
    const int k128 = hc_lr >> 7; // 2
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
    float a0 = 0.0f, a1 = 0.0f;
    auto f32_u4_4 = [&](uint32_t ww, const float* x0, const float* x1, float sg, float mg) {
        const float w0 = fmaf(sg, gr_asym_u4_f32_magic(ww),       mg);
        const float w1 = fmaf(sg, gr_asym_u4_f32_magic(ww >> 8),  mg);
        const float w2 = fmaf(sg, gr_asym_u4_f32_magic(ww >> 16), mg);
        const float w3 = fmaf(sg, gr_asym_u4_f32_magic(ww >> 24), mg);
        a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
        a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
        a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
        a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
    };
    if (k128 == 2) {
        if constexpr (G == 64) {
            const uint4 m4 = reinterpret_cast<const uint4*>(w_up_meta)[mr];
            float sg, mg;
            {
                const uint4 w0 = wp[0];
                const float* x0 = buf.s_lo + k4 * 4;
                const float* x1 = buf.s_lo + 256 + k4 * 4;
                gr_asym_unpack_h2(m4.x, sg, mg);
                f32_u4_4(w0.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w0.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w0.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w0.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                gr_asym_unpack_h2(m4.y, sg, mg);
                f32_u4_4(w0.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w0.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w0.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w0.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
            {
                const uint4 w1 = wp[256];
                const float* x0 = buf.s_lo + 128 + k4 * 4;
                const float* x1 = buf.s_lo + 384 + k4 * 4;
                gr_asym_unpack_h2(m4.z, sg, mg);
                f32_u4_4(w1.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w1.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w1.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w1.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                gr_asym_unpack_h2(m4.w, sg, mg);
                f32_u4_4(w1.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w1.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w1.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w1.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
        } else {
            const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[mr];
            float sg, mg;
            {
                const uint4 w0 = wp[0];
                const float* x0 = buf.s_lo + k4 * 4;
                const float* x1 = buf.s_lo + 256 + k4 * 4;
                gr_asym_unpack_h2(m2.x, sg, mg);
                f32_u4_4(w0.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w0.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w0.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w0.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                f32_u4_4(w0.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w0.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w0.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w0.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
            {
                const uint4 w1 = wp[256];
                const float* x0 = buf.s_lo + 128 + k4 * 4;
                const float* x1 = buf.s_lo + 384 + k4 * 4;
                gr_asym_unpack_h2(m2.y, sg, mg);
                f32_u4_4(w1.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w1.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w1.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w1.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                f32_u4_4(w1.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w1.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w1.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w1.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
        }
    }
    __syncthreads(); // WAR: retire buf.s_lo reads
    buf.s_lo[tid] = a0;
    buf.s_lo[256 + tid] = a1;
    __syncthreads();
    float s0_r = 0.0f, s1_r = 0.0f;
    if (k4 == 0) {
        s0_r = (buf.s_lo[tid] + buf.s_lo[tid + 1]) + (buf.s_lo[tid + 2] + buf.s_lo[tid + 3]);
        s1_r = (buf.s_lo[256 + tid] + buf.s_lo[256 + tid + 1]) + (buf.s_lo[256 + tid + 2] + buf.s_lo[256 + tid + 3]);
    }
    __syncthreads(); // WAR: all warps finish reading buf.s_lo before any writes buf.s_mix (union alias!)
    if (k4 == 0) {
        buf.s_mix[c * 16 + row16] = gr_asym_sigmoidf(s0_r * up_out_scale);
        if (rows > 1) buf.s_mix[(4 + c) * 16 + row16] = gr_asym_sigmoidf(s1_r * up_out_scale);
    }
    __syncthreads();
    if (tid < 32) {
        const int r = tid >> 4;
        const int col16 = tid & 15;
        if (r < rows) {
            const int dd = b16 * 16 + col16;
            const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
            const float* sm_r = &buf.s_mix[r * 64 + col16];
            const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
            const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
            out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
        }
    }
}

    // Wave X78: Default-OFF fail-closed 3-launch f32magic path (rows<=2, 64-CTA <=47V down + 128-CTA f32magic up w/ inline tail).
#if defined(__MUSA_BUILD__)
    const bool use_musa_x78_f32m = !skip_prep && !fused2_on && imma_gr_u4_asym_f32magic_enabled()
        && rows >= 1 && rows <= 2 && hc_lr == 256 && w_down.n_in == 8192 && (w_down.u4_rows == 256)
        && (!fused_inj || !out_inj || (w_down.tail_rows > 0 && w_down.tail_rows <= 4 && wd_tail && wd_tail_sc && wd_tail_bias));
    if (use_musa_x78_f32m) {
        imma_gr_down_u4_asym_notail_r2_kernel<G_DOWN><<<down_grid_r2, 256, 0, s>>>(
            wd_u4, wd_meta, wd_u4_bias, seg_u32, seg_sc, seg_gsum,
            partials, w_down.n_in, w_down.u4_rows, part_stride, rows);
        if (update_r) {
            imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel<G_UP, true><<<128u, 256, 0, s>>>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows,
                wd_tail, wd_tail_sc, wd_tail_bias, seg_u32, seg_sc, seg_xsum, w_down.n_in, w_down.tail_rows);
        } else {
            imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel<G_UP, false><<<128u, 256, 0, s>>>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows,
                wd_tail, wd_tail_sc, wd_tail_bias, seg_u32, seg_sc, seg_xsum, w_down.n_in, w_down.tail_rows);
        }
        return true;
    }
#endif

// === HERD_MUSA_GR_U4_ASYM_3LAUNCH (STRIP_LOSER_OFF, features/grouped-moe/src/imma_gr_u4_asym.hip:4947) ===
inline bool imma_gr_u4_asym_3launch_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_3LAUNCH");
        if (!v || !*v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_U4_ASYM_3LAUNCH='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_U4_ASYM_INPLACE_R (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_gr_u4_asym.hip:4962) ===
inline bool imma_gr_u4_asym_inplace_r_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_INPLACE_R");
        if (!v || !*v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_U4_ASYM_INPLACE_R='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

    if (!skip_prep) {
        if (do_moe) {
            if (use_inplace_r) {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, true, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, gr_xn, nullptr,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, moe_combine->n_used, rows, eps);
            } else {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, true, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, gr_xn, comb_buf,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, moe_combine->n_used, rows, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            }
        } else if (write_prev) {
            if (use_inplace_r) {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, gr_xn, nullptr,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
            } else {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, gr_xn, nullptr,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            }
        } else {
            imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, gr_xn, nullptr,
                seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
        }
    }

// === HERD_ROCM_GR_DOWN_R16_MODE (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_gr_u4_asym.hip:5014) ===
// Wave R10-B2: Fail-closed HIP toggle for GR Down R=16 dispatch (rows in [9..16]):
//   unset/""/"1" -> 1 (default on RX 6800: 136-CTA grid.z=2 R=8 kernel, 2.1 KiB LDS, +26.8 tok/s!);
//   "0"          -> 0 (68-CTA 2-pass R=16 kernel);
//   invalid      -> abort.
inline int imma_gr_rocm_down_r16_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_ROCM_GR_DOWN_R16_MODE");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_DOWN_R16_MODE='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return mode;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 16><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else
#endif

// === HERD_ROCM_GR_FUSE_FINISH_128CTA (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_gr_u4_asym.hip:5032) ===
// Wave R13-C + R19-B2a1: Fail-closed HIP toggle for 128-CTA single-pass w_up with inline finish+lo_quant
// on rows in [2..16]:
//   unset/""/"1" -> true  (default: 3-launch 128-CTA fused finish+up, 1x w_up read);
//   "0"          -> false (fallback to 4-launch standalone finish + 128-CTA up);
//   invalid      -> abort.
inline bool imma_gr_rocm_fuse_finish_128cta_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_GR_FUSE_FINISH_128CTA");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_FUSE_FINISH_128CTA='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_ROCM_U4_C64_R8_2048 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:1656) ===
    static const int r8_npad_min = []() noexcept -> int {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const char* v = std::getenv("HERD_ROCM_U4_C64_R8_2048");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return 2048;
        if (v[0] == '0' && v[1] == '\0') return 6144;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_C64_R8_2048='%s' (expected 0 or 1)\n", v);
        std::abort();
#else
        return 6144;
#endif
    }();

// === HERD_ROCM_U4_C64_FW_VEC_LOAD (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:1686) ===
            static const bool u4_fw_vecload = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U4_C64_FW_VEC_LOAD");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_C64_FW_VEC_LOAD=%s (expected 0 or 1)\n", v);
                std::abort();
            }();

// === HERD_MUSA_WO_R4_SK4 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:2628) ===
static inline bool imma_musa_wo_r4_sk4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");
        return v && v[0] == '1';
    }();
    return on;
}

// === HERD_MUSA_MOE_DOWN_MODE (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:4956) ===
inline int imma_musa_moe_down_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_MODE");
        if (!v || !v[0]) return 1; // default: 144-CTA fw256_r128 ping-pong 2-deep
        if (v[0] == '0') return 0; // legacy 72-CTA fw512_r256
        if (v[0] == '2') return 2; // 288-CTA fw256_r64 A/B
        return 1;
    }();
    return mode;
}

// === HERD_MUSA_MOE_DEDUP (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:4967) ===
inline bool imma_musa_moe_dedup_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP");
        return !v || v[0] != '0';
    }();
    return enabled;
}

// === HERD_MUSA_WO_SLC_DIRECT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:4979) ===
inline bool imma_musa_wo_slc_direct_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO_SLC_DIRECT");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_WO_SLC_DIRECT='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_WO_PERHEAD128_IMMA (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:4998) ===
inline bool imma_musa_wo_perhead128_imma_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO_PERHEAD128_IMMA");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_WO_PERHEAD128_IMMA='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GDN_WO_PH128_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:5018) ===
inline bool imma_musa_gdn_wo_ph128_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_WO_PH128_R2");
        if (!v || !v[0]) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_WO_PH128_R2='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GDN_WO_PH128_R3 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:5035) ===
inline bool imma_musa_gdn_wo_ph128_r3_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_WO_PH128_R3");
        if (!v || !v[0]) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_WO_PH128_R3='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_MOE_DOWN_PREQUANT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:8093) ===
static inline bool imma_musa_moe_down_prequant_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_PREQUANT");
        return !(v && v[0] == '0');
    }();
    return on;
}

// === HERD_MUSA_MOE_DOWN_PREQUANT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:8101) ===
static inline bool imma_musa_moe_down_prequant_r2_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_PREQUANT");
        // Wave X8: Default ON (=2/unset); X8 11-arm S80 ablation: b2_288 -135 us, b2_2200 -133 us, g1 +3.88 tok/s!
        return !(v && (v[0] == '0' || v[0] == '1'));
    }();
    return on;
}

// === HERD_MUSA_U3_DOWN_PREQUANT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:8112) ===
static inline bool imma_musa_u3_down_prequant_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_DOWN_PREQUANT");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_U3_DOWN_PREQUANT='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_GU_DEFER_LOAD (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:8127) ===
static inline bool imma_musa_u3_gu_defer_load_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_GU_DEFER_LOAD");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_U3_GU_DEFER_LOAD='%s' (expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_PER32_H (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:8142) ===
static inline bool imma_musa_moe_per32_h_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_PER32_H");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_PER32_H='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_PER32_DOWN_R64 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:8157) ===
static inline bool imma_musa_moe_per32_down_r64_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_PER32_DOWN_R64");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_PER32_DOWN_R64='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_COMPACT_DEDUP (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:8171) ===
static inline bool imma_musa_moe_compact_dedup_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_COMPACT_DEDUP");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_COMPACT_DEDUP='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_R3_USE_R4 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:8186) ===
static inline bool imma_musa_moe_r3_use_r4_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_R3_USE_R4");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_R3_USE_R4='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_256CTA_LPT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:8203) ===
static inline bool imma_musa_moe_256cta_lpt_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_256CTA_LPT");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_256CTA_LPT='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_R3_COMPACT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:8218) ===
static inline bool imma_musa_moe_r3_compact_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_R3_COMPACT");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_R3_COMPACT='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_DOWN_BATCH_RED (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:8234) ===
static inline bool imma_musa_moe_down_batch_red_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_BATCH_RED");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_DOWN_BATCH_RED='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_DEDUP_DOWN_R64 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:15943) ===
static inline bool imma_musa_moe_dedup_down_r64_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_DOWN_R64");
        return v && v[0] == '1';
    }();
    return on;
}

// === HERD_MUSA_MOE_DEDUP_SUBR2 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:15991) ===
static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_SUBR2");
        return !(v && v[0] == '0');
    }();
    return on;
}

// === HERD_MUSA_MOE_DEDUP_SUBR2 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:15999) ===
static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_SUBR2");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// === HERD_MUSA_MOE_SUBR2_LAYOUT (DEAD_PARSER imma_musa_moe_layout_value, features/grouped-moe/src/imma_u4_experts.hip:16008) ===
static inline unsigned imma_musa_moe_layout_value(const char* v) noexcept {
    if (!v || !*v) return 0;
    if (std::strcmp(v, "gu") == 0) return 1;
    if (std::strcmp(v, "down") == 0) return 2;
    if (std::strcmp(v, "both") == 0) return 3;
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0 || std::strcmp(v, "1") == 0) return 0;
    std::fprintf(stderr,
                 "[herd-musa] invalid MoE layout value '%s' "
                 "(expected gu|down|both|off|0); refusing to guess\n",
                 v);
    std::abort();
}

// === HERD_MUSA_MOE_SUBR2_LAYOUT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:16021) ===
static inline unsigned imma_musa_moe_subr2_layout() noexcept {
    static const unsigned layout = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_SUBR2_LAYOUT");
        return v ? imma_musa_moe_layout_value(v) : 3u; // Wave CDM-6C: GU split_proj (52 VGPR) + DOWN serial_tile (55-64 VGPR, 4-CTA/MP!)
    }();
    return layout;
}

// === HERD_MUSA_MOE_R2_LAYOUT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:16029) ===
static inline unsigned imma_musa_moe_r2_layout() noexcept {
    // Split gate/up across half CTAs. Keep DOWN interleaved unless explicitly requested.
    static const unsigned layout = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_R2_LAYOUT");
        return v ? imma_musa_moe_layout_value(v) : 1u;
    }();
    return layout;
}

// === HERD_MUSA_MOE_TOPK (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:16162) ===
static inline int imma_musa_moe_topk() noexcept { static const int v = [](){ const char* s = std::getenv("HERD_MUSA_MOE_TOPK"); if (!s || !s[0]) return 8; char* e = nullptr; const long k = std::strtol(s, &e, 10); if (e == s || *e != '\0') return 8; return int(k < 1 ? 1 : (k > 8 ? 8 : k)); }(); return v; }

// === HERD_MUSA_MOE_PROB_THRESH (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:16163) ===
static inline float imma_musa_moe_prob_thresh() noexcept { static const float v = [](){ const char* s = std::getenv("HERD_MUSA_MOE_PROB_THRESH"); if (!s || !s[0]) return 0.0f; char* e = nullptr; const float t = std::strtof(s, &e); if (e == s || *e != '\0' || !std::isfinite(t) || t <= 0.0f) return 0.0f; return (t >= 1.0f) ? std::nextafter(1.0f, 0.0f) : t; }(); return v; }

// === HERD_MUSA_MOE_PERSIST128 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:16166) ===
static inline bool imma_musa_moe_persist128_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_PERSIST128");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_PERSIST128='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_2BX_136 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:16186) ===
static inline int imma_musa_moe_2bx_136_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MOE_2BX_136");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_2BX_136='%s' (expected 0|1|2|3)\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_MOE_DEDUP_INLINE_ROUTE (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:17278) ===
static inline bool imma_musa_moe_dedup_inline_route_enabled() noexcept {
    if (imma_musa_moe_topk() < 8 || imma_musa_moe_prob_thresh() > 0.0f) return false;
    static const bool on = [] { const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE"); return v && v[0] == '1'; }();
    return on;
}

// === HERD_MUSA_MOE_DOWN_FAST_INLINE_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:17363) ===
static inline bool imma_musa_moe_down_fast_inline_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_FAST_INLINE_R2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_MOE_DOWN_FAST_INLINE_R2='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_ROCM_MOE_R4_PREQUANT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:17640) ===
static inline bool imma_rocm_moe_r4_prequant_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_MOE_R4_PREQUANT");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_R4_PREQUANT=\"%s\" (expected 0 or 1)\n", v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_GU_R16_PREFETCH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:18714) ===
static inline bool imma_musa_moe_gu_r16_prefetch_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_GU_R16_PREFETCH");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_MOE_GU_R16_PREFETCH='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_R16_COMPACT_PLAN (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:18732) ===
static inline bool imma_musa_moe_r16_compact_plan_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_R16_COMPACT_PLAN");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_MOE_R16_COMPACT_PLAN='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_R16_SUBR4 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:18891) ===
static inline bool imma_musa_moe_r16_subr4_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_R16_SUBR4");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_MOE_R16_SUBR4='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_R16_SUBR4_DN1P (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:18906) ===
static inline bool imma_musa_moe_r16_subr4_dn1p_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_R16_SUBR4_DN1P");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_MOE_R16_SUBR4_DN1P='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_MOE_R16_SH_IMMA1X (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:18921) ===
static inline bool imma_musa_moe_r16_sh_imma1x_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_R16_SH_IMMA1X");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_MOE_R16_SH_IMMA1X='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_ROCM_MOE_R16_SUBR (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:19112) ===
static inline int imma_rocm_moe_r16_subr() noexcept {
    static const int subr = []() noexcept -> int {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const char* v = std::getenv("HERD_ROCM_MOE_R16_SUBR");
        if (!v || !*v) return 4;
        if (v[0] == '4' && v[1] == '\0') return 4;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr, "grouped-moe: invalid HERD_ROCM_MOE_R16_SUBR='%s' (expected 2|4)\n", v);
        std::abort();
#else
        return 2;
#endif
    }();
    return subr;
}

// === HERD_ROCM_MOE_R16_PER32_H (DEAD_PARSER imma_rocm_moe_r16_per32_h_parse_env, features/grouped-moe/src/imma_u4_experts.hip:19132) ===
static inline bool imma_rocm_moe_r16_per32_h_parse_env(const char* v) noexcept {
    if (!v || !*v) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "grouped-moe: invalid HERD_ROCM_MOE_R16_PER32_H='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

// === HERD_ROCM_MOE_R16_PER32_H (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19143) ===
static inline bool imma_rocm_moe_r16_per32_h_enabled() noexcept {
    static const bool enabled =
        imma_rocm_moe_r16_per32_h_parse_env(std::getenv("HERD_ROCM_MOE_R16_PER32_H"));
    return enabled;
}

// === HERD_ROCM_MOE_GU_R4_LOWVGPR (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19448) ===
        static const bool gu_r4_lowvgpr_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_LOWVGPR");
            if (!v || (v[0] == '0' && v[1] == '\0')) return false;
            if (v[0] == '1' && v[1] == '\0') return true;
            std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_LOWVGPR=%s (expected 0 or 1)\n", v);
            std::abort();
        }();

// === HERD_ROCM_MOE_GU_R4_FULLSMEM (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:19458) ===
                static const bool gu_r4_fullsmem_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_FULLSMEM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_FULLSMEM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_MOE_GU_R4_SPLITSP (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:19470) ===
                static const bool gu_r4_splitsp_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_SPLITSP");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_SPLITSP=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_MOE_GU_R4_FS_LV64 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:19482) ===
                static const int gu_r4_fs_lv64 = []() noexcept -> int {
                    const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_FS_LV64");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return 2;
#else
                    if (!v || v[0] == 0) return 0;
#endif
                    if (v[1] == 0 && (v[0] == 48 || v[0] == 49 || v[0] == 50)) return v[0] - 48;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_FS_LV64=%s (expected 0, 1, or 2)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_MOE_GU_R4_SERIAL (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19493) ===
                static const bool gu_r4_serial_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_SERIAL");
                    if (!v || v[0] == 0) return false;
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_SERIAL=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_MOE_GU_R4_EPI2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19501) ===
                static const bool gu_r4_epi2_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_EPI2");
                    if (!v || v[0] == 0) return false;
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_EPI2=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_MOE_GU_R4_MT2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19509) ===
                static const bool gu_r4_mt2_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_MT2");
                    if (!v || v[0] == 0) return false;
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_MT2=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_MOE_GU_R4_FS_PF_GU (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19544) ===
                            static const bool gu_r4_fs_pf_gu = []() noexcept -> bool {
                                const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_FS_PF_GU");
                                if (!v || v[0] == 0) return false;
                                if (v[0] == 48 && v[1] == 0) return false;
                                if (v[0] == 49 && v[1] == 0) return true;
                                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_FS_PF_GU=%s (expected 0 or 1)\n", v);
                                std::abort();
                            }();

// === HERD_ROCM_MOE_GU_R4_PF_META (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:19577) ===
                                static const bool gu_r4_pf_meta = []() noexcept -> bool {
                                    const char* v = std::getenv("HERD_ROCM_MOE_GU_R4_PF_META");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                    if (!v || v[0] == 0) return true;
#else
                                    if (!v || v[0] == 0) return false;
#endif
                                    if (v[0] == 48 && v[1] == 0) return false;
                                    if (v[0] == 49 && v[1] == 0) return true;
                                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_GU_R4_PF_META=%s (expected 0 or 1)\n", v);
                                    std::abort();
                                }();

// === HERD_ROCM_MOE_DOWN_R4_PARQ (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:19856) ===
            static const bool down_r4_parq_on = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_MOE_DOWN_R4_PARQ");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_DOWN_R4_PARQ=%s (expected 0 or 1)\n", v);
                std::abort();
            }();

// === HERD_ROCM_MOE_DOWN_R4_PF4 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19868) ===
            static const bool down_r4_pf4_on = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_MOE_DOWN_R4_PF4");
                if (!v || (v[0] == 48 && v[1] == 0)) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_DOWN_R4_PF4=%s (expected 0 or 1)\n", v);
                std::abort();
            }();

// === HERD_ROCM_MOE_DOWN_R4_LV64 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:19875) ===
            static const int down_r4_lv64 = []() noexcept -> int {
                const char* v = std::getenv("HERD_ROCM_MOE_DOWN_R4_LV64");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return 1;
#else
                if (!v || v[0] == 0) return 0;
#endif
                if (v[1] == 0 && (v[0] == 48 || v[0] == 49 || v[0] == 50)) return v[0] - 48;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_DOWN_R4_LV64=%s (expected 0, 1, or 2)\n", v);
                std::abort();
            }();

// === HERD_ROCM_MOE_DOWN_R4_PF_META (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19888) ===
                    static const bool down_r4_pf_meta = []() noexcept -> bool {
                        const char* v = std::getenv("HERD_ROCM_MOE_DOWN_R4_PF_META");
                        if (!v || v[0] == 0) return false;
                        if (v[0] == 48 && v[1] == 0) return false;
                        if (v[0] == 49 && v[1] == 0) return true;
                        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_DOWN_R4_PF_META=%s (expected 0 or 1)\n", v);
                        std::abort();
                    }();

// === HERD_ROCM_MOE_DOWN_R4_SC (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:19896) ===
                    static const bool down_r4_sc_on = []() noexcept -> bool {
                        const char* v = std::getenv("HERD_ROCM_MOE_DOWN_R4_SC");
                        if (!v || v[0] == 0) return false;
                        if (v[0] == 48 && v[1] == 0) return false;
                        if (v[0] == 49 && v[1] == 0) return true;
                        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_DOWN_R4_SC=%s (expected 0 or 1)\n", v);
                        std::abort();
                    }();

// === HERD_ROCM_LMHEAD_R4_1PASS (DEAD_PARSER imma_rocm_lmhead_r4_1pass_parse_env, features/grouped-moe/src/imma_u4_experts.hip:23052) ===
static inline bool imma_rocm_lmhead_r4_1pass_parse_env(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma-u4] FATAL: invalid HERD_ROCM_LMHEAD_R4_1PASS='%s' (expected '0' or '1')\n",
                 v);
    std::abort();
}

// === HERD_ROCM_LMHEAD_R4_1PASS (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:23062) ===
static inline bool imma_rocm_lmhead_r4_1pass_enabled() noexcept {
    static const bool enabled = imma_rocm_lmhead_r4_1pass_parse_env(std::getenv("HERD_ROCM_LMHEAD_R4_1PASS"));
    return enabled;
}

// === HERD_ROCM_LMHEAD_R4_OPT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:23473) ===
    static const bool kLmheadR4Opt = []() {
        const char* v = std::getenv("HERD_ROCM_LMHEAD_R4_OPT");
        if (!v || v[0] == 0 || (v[0] == 48 && v[1] == 0)) return false;
        if (v[0] == 49 && v[1] == 0) return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_LMHEAD_R4_OPT=%s (expected 0 or 1)\n", v);
        std::abort();
    }();

// === HERD_MUSA_U3_SPLIT_SH (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:26842) ===
    static const int split_sh_mode = []() {
        const char* v = std::getenv("HERD_MUSA_U3_SPLIT_SH");
        if (!v || !v[0]) return 0;
        if (v[1] == '\0' && v[0] >= '0' && v[0] <= '3') return int(v[0] - '0');
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_U3_SPLIT_SH='%s' (expected '0', '1', '2', or '3')\n", v);
        std::abort();
    }();

// === HERD_MUSA_U3_MOE_R16_SUBR4 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:27038) ===
static inline bool imma_musa_u3_moe_r16_subr4_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_MOE_R16_SUBR4");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_MOE_R16_SUBR4='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_ROCM_MOE_PF_R8 (DEAD_PARSER imma_rocm_parse_toggle_01_env, features/grouped-moe/src/imma_u4_experts.hip:27748) ===
static inline bool imma_rocm_parse_toggle_01_env(const char* name, const char* v, bool default_on = false) noexcept {
    if (!v || !*v) return default_on;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid %s=%s (expected unset, \"\", '0', or '1')\n",
                 name, v);
    std::abort();
}

// === HERD_ROCM_MOE_PF_R8 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:27758) ===
static inline bool imma_rocm_moe_pf_r8_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_R8", std::getenv("HERD_ROCM_MOE_PF_R8"), true);
    return enabled;
}

// === HERD_ROCM_MOE_PF_LOCAL_Q (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:27764) ===
static inline bool imma_rocm_moe_pf_local_q_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_LOCAL_Q", std::getenv("HERD_ROCM_MOE_PF_LOCAL_Q"), true);
    return enabled;
}

// === HERD_ROCM_MOE_PF_FAST_EXP (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:27770) ===
static inline bool imma_rocm_moe_pf_fast_exp_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_FAST_EXP", std::getenv("HERD_ROCM_MOE_PF_FAST_EXP"));
    return enabled;
}

// === HERD_ROCM_MOE_PF_VEC_SX (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:27776) ===
static inline bool imma_rocm_moe_pf_vec_sx_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_VEC_SX", std::getenv("HERD_ROCM_MOE_PF_VEC_SX"), true);
    return enabled;
}

// === HERD_ROCM_MOE_PF_COMPACT_GRID (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:27782) ===
static inline bool imma_rocm_moe_pf_compact_grid_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_COMPACT_GRID", std::getenv("HERD_ROCM_MOE_PF_COMPACT_GRID"), true);
    return enabled;
}

// === HERD_ROCM_MOE_PF_GU_FAST128 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:27788) ===
static inline bool imma_rocm_moe_pf_gu_fast128_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_GU_FAST128", std::getenv("HERD_ROCM_MOE_PF_GU_FAST128"), true);
    return enabled;
}

// === HERD_ROCM_MOE_PF_DOWN_FAST128 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:27794) ===
static inline bool imma_rocm_moe_pf_down_fast128_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_DOWN_FAST128", std::getenv("HERD_ROCM_MOE_PF_DOWN_FAST128"));
    return enabled;
}

// === HERD_ROCM_MOE_PF_DOWN_PREFETCH_WCUR (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:27800) ===
static inline bool imma_rocm_moe_pf_down_prefetch_wcur_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_DOWN_PREFETCH_WCUR", std::getenv("HERD_ROCM_MOE_PF_DOWN_PREFETCH_WCUR"));
    return enabled;
}

// === HERD_ROCM_MOE_PF_LOCAL_Q_DB (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:27806) ===
static inline bool imma_rocm_moe_pf_local_q_db_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_LOCAL_Q_DB", std::getenv("HERD_ROCM_MOE_PF_LOCAL_Q_DB"));
    return enabled;
}

// === HERD_ROCM_MOE_PF_R8_SLICE128 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:27813) ===
static inline bool imma_rocm_moe_pf_r8_slice128_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_toggle_01_env("HERD_ROCM_MOE_PF_R8_SLICE128", std::getenv("HERD_ROCM_MOE_PF_R8_SLICE128"), true);
    return enabled;
}

// === HERD_ROCM_DENSE_256CTA_R16 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:30488) ===
static inline bool imma_rocm_dense_256cta_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_DENSE_256CTA_R16");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-rocm] FATAL: invalid HERD_ROCM_DENSE_256CTA_R16='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_ROCM_WO_R16_MODE (DEAD_PARSER imma_parse_rocm_wo_r16_mode_env_value, features/grouped-moe/src/imma_u4_experts.hip:30508) ===
static inline int imma_parse_rocm_wo_r16_mode_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '2' && v[1] == '\0')) return 2;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    std::fprintf(stderr,
                 "[herd-imma-u4] FATAL: invalid HERD_ROCM_WO_R16_MODE='%s' "
                 "(expected unset, \"\", \"0\", \"1\", or \"2\")\n",
                 v);
    std::abort();
}

// === HERD_ROCM_WO_R16_MODE (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:30519) ===
static inline int imma_rocm_wo_r16_mode() noexcept {
    static const int mode =
        imma_parse_rocm_wo_r16_mode_env_value(std::getenv("HERD_ROCM_WO_R16_MODE"));
    return mode;
}

// === HERD_MUSA_U4_DENSE_R16_M1 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:31709) ===
static inline bool imma_musa_u4_dense_r16_m1_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U4_DENSE_R16_M1");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U4_DENSE_R16_M1='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:31727) ===
static inline bool imma_musa_u3_lmhead_slc_swizzle_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_R4_2C_PREQUANT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:31744) ===
static inline bool imma_musa_u3_r4_2c_prequant_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_R4_2C_PREQUANT");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_R4_2C_PREQUANT='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_LMHEAD_R8_64COL (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:31761) ===
static inline bool imma_musa_u3_lmhead_r8_64col_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_R8_64COL");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_R8_64COL='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U4_DENSE_SOUTER (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:31778) ===
static inline bool imma_musa_u4_dense_souter_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U4_DENSE_SOUTER");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U4_DENSE_SOUTER='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U4_DENSE_SOUTER_SMEMB (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:31796) ===
static inline bool imma_musa_u4_dense_souter_smemb_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U4_DENSE_SOUTER_SMEMB");
        if (!v || v[0] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U4_DENSE_SOUTER_SMEMB='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U4_DENSE_R8_SOUTER (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:31816) ===
static inline int imma_musa_u4_dense_r8_souter_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_U4_DENSE_R8_SOUTER");
        if (!v || v[0] == '\0') return 1;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U4_DENSE_R8_SOUTER='%s' "
                     "(expected unset, 0, 1, or 2); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_DENSE_256CTA (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:31912) ===
    static const bool dense_256cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_256CTA");
        return !(v && v[0] == '0');
    }();

// === HERD_ROCM_DENSE_256CTA_R4_N512 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:31916) ===
    static const bool dense_256cta_r4_n512 = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_DENSE_256CTA_R4_N512");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (!v || v[0] == '\0') return true;
#else
        if (!v || v[0] == '\0') return false;
#endif
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_DENSE_256CTA_R4_N512=%s (expected 0 or 1)\n", v);
        std::abort();
    }();

// === HERD_ROCM_DENSE_PQ256_NPAD4608 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:31928) ===
    static const int dense_pq256_npad_max = []() noexcept -> int {
        const char* v = std::getenv("HERD_ROCM_DENSE_PQ256_NPAD4608");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (!v || v[0] == '\0') return 4608;
#else
        if (!v || v[0] == '\0') return 4096;
#endif
        if (v[0] == '0' && v[1] == '\0') return 4096;
        if (v[0] == '1' && v[1] == '\0') return 4608;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_DENSE_PQ256_NPAD4608=%s (expected 0 or 1)\n", v);
        std::abort();
    }();

// === HERD_ROCM_U4_PQ256_R4_FULLSMEM (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:31952) ===
            static const bool u4_pq256_fs_on = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U4_PQ256_R4_FULLSMEM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_R4_FULLSMEM=%s (expected 0 or 1)\n", v);
                std::abort();
            }();

// === HERD_ROCM_U4_PQ256_FS_OPT (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:31964) ===
            static const bool u4_pq256_fs_opt = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U4_PQ256_FS_OPT");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_FS_OPT=%s (expected 0 or 1)\n", v);
                std::abort();
            }();

// === HERD_ROCM_U4_PQ256_FS_UNROLL (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:31976) ===
            static const int u4_pq256_fs_unroll = []() noexcept -> int {
                const char* v = std::getenv("HERD_ROCM_U4_PQ256_FS_UNROLL");
                if (!v || (v[0] == 48 && v[1] == 0)) return 0;
                if (v[0] == 49 && v[1] == 0) return 1;
                if (v[0] == 50 && v[1] == 0) return 2;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_FS_UNROLL=%s (expected 0, 1, or 2)\n", v);
                std::abort();
            }();

// === HERD_ROCM_U4_PQ256_FS_R4T (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:31984) ===
            static const int u4_pq256_fs_r4t = []() noexcept -> int {
                const char* v = std::getenv("HERD_ROCM_U4_PQ256_FS_R4T");
                if (!v || (v[0] == 48 && v[1] == 0)) return 0;
                if (v[0] == 49 && v[1] == 0) return 1;
                if (v[0] == 50 && v[1] == 0) return 2;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_FS_R4T=%s (expected 0, 1, or 2)\n", v);
                std::abort();
            }();

// === HERD_ROCM_U4_PQ256_V1536 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32006) ===
                    static const bool u4_pq256_v1536 = []() noexcept -> bool {
                        const char* v = std::getenv("HERD_ROCM_U4_PQ256_V1536");
                        if (!v || (v[0] == 48 && v[1] == 0)) return false;
                        if (v[0] == 49 && v[1] == 0) return true;
                        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_V1536=%s (expected 0 or 1)\n", v);
                        std::abort();
                    }();

// === HERD_ROCM_U4_PQ256_PF_META (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32017) ===
                        static const bool u4_pq256_pf_meta = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_U4_PQ256_PF_META");
                            if (!v || (v[0] == 48 && v[1] == 0)) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_PF_META=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();

// === HERD_ROCM_U4_PQ256_EPI32 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32024) ===
                        static const bool u4_pq256_epi32 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_U4_PQ256_EPI32");
                            if (!v || (v[0] == 48 && v[1] == 0)) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_EPI32=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();

// === HERD_ROCM_U4_PQ256_MT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32031) ===
                        static const bool u4_pq256_mt = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_U4_PQ256_MT");
                            if (!v || v[0] == 0 || (v[0] == 48 && v[1] == 0)) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U4_PQ256_MT=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();

// === HERD_MUSA_DENSE_128CTA (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:32104) ===
    static const bool dense_128cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_128CTA");
        return !(v && v[0] == '0');
    }();

// === HERD_MUSA_U3_LMHEAD_INLINE_QUANT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32294) ===
inline bool imma_musa_u3_lmhead_inline_quant_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_INLINE_QUANT");
        return v && v[0] == '1';
    }();
    return enabled;
}

// === HERD_MUSA_U3_LMHEAD_R8_32ROW (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32307) ===
static inline bool imma_musa_u3_lmhead_r8_32row_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_R8_32ROW");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_R8_32ROW='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_LMHEAD_R8_16ROW (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32322) ===
static inline bool imma_musa_u3_lmhead_r8_16row_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_R8_16ROW");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_R8_16ROW='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_DENSE_256CTA_R16 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32338) ===
static inline bool imma_musa_dense_256cta_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_256CTA_R16");
        if (!v || v[0] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_DENSE_256CTA_R16='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_DENSE_R8_LOGITS (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32356) ===
static inline bool imma_musa_u3_dense_r8_logits_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_DENSE_R8_LOGITS");
        if (!v || v[0] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_DENSE_R8_LOGITS='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_LMHEAD_R8_SPLIT4 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:32371) ===
static inline bool imma_musa_u3_lmhead_r8_split4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_R8_SPLIT4");
        return !(v && v[0] == '0');
    }();
    return on;
}

// === HERD_MUSA_U3_LMHEAD_PERSIST128 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:32382) ===
static inline bool imma_musa_u3_lmhead_persist128_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_PERSIST128");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_PERSIST128='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_TRUNK_R34_FAST (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32398) ===
static inline bool imma_u4_musa_trunk_r34_fast_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_TRUNK_R34_FAST");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_TRUNK_R34_FAST='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U3_LMHEAD_PERSIST128_V2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:32416) ===
static inline int imma_musa_u3_lmhead_persist128_v2_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_PERSIST128_V2");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_PERSIST128_V2='%s' "
                     "(expected unset, '', '0', '1', or '2'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_WO_256CTA_INLINE (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:34052) ===
    static const bool wo_256cta_inline = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO_256CTA_INLINE");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_WO_256CTA_INLINE='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_WO4096_R34_FAST (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:34103) ===
    static const bool wo4096_r34_fast = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO4096_R34_FAST");
        if (!v || v[0] == '\0') return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_WO4096_R34_FAST='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();

// === HERD_MUSA_GDN_SCALE_128CTA (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:34344) ===
    static const bool preq_128cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SCALE_128CTA");
        return !(v && v[0] == '0');
    }();

// === HERD_MUSA_DENSE_256CTA (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_u4_experts.hip:34400) ===
    static const bool dense_256cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_256CTA");
        return !(v && v[0] == '0');
    }();

// === HERD_MUSA_MULSIG_128CTA (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_u4_experts.hip:34635) ===
    static const int mulsig_128cta = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MULSIG_128CTA");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '4') return 4;
        return 4; // Wave X7-C: default-ON for rows<=4 (X7-0 S80 A/B: b4_mix +7.79 tok/s, beat -315.8 us, 0-ULP!).
    }();

// === HERD_MUSA_MULSIG_256CTA_INLINE (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:34645) ===
    static const bool mulsig_256cta_inline = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MULSIG_256CTA_INLINE");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_MULSIG_256CTA_INLINE='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_MULSIG_4096_X101_4BAR (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_u4_experts.hip:34690) ===
    static const bool mulsig_4096_x101_4bar = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MULSIG_4096_X101_4BAR");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_MULSIG_4096_X101_4BAR='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();

// === HERD_MUSA_MOE_256_SH16_OVERLAP (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:34805) ===
int imma_musa_moe_256_sh16_overlap_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MOE_256_SH16_OVERLAP");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_256_SH16_OVERLAP='%s' (expected 0|1|2|3)\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_MOE_MICRO_MEGA (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:35158) ===
    static const bool micro_mega_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_MICRO_MEGA");
        return v && v[0] == '1';
    }();

// === HERD_MUSA_MOE_ZERO_BAR_FUSED (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:35199) ===
    static const bool zero_bar_fused_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_ZERO_BAR_FUSED");
        return v && v[0] == '1';
    }();

// === HERD_ROCM_MOE_SORT_FAST (STRIP_LOSER_OFF, features/grouped-moe/src/imma_u4_experts.hip:35660) ===
    static const bool moe_sort_fast = []() {
        const char* v = std::getenv("HERD_ROCM_MOE_SORT_FAST");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_MOE_SORT_FAST='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();
