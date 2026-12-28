// Archived stripped optimization variants from features/grouped-moe/src/imma_repack.hip
// Provenance: Phase 3 Wave 3B (devops-imma-repack) against base commit d0daea4.
// Standalone archival material only — NOT compiled or included by production builds.

// === HERD_ROCM_U8_FW_N4_SK4 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:2114) [dead kernel] ===
__global__ void __launch_bounds__(64, 6)
imma_u8_c64_fw_r4_sk4_n4_kernel(const uint4* __restrict__ w64,
                                const float* __restrict__ w_scales,
                                const uint32_t* __restrict__ w_sums,
                                const uint32_t* __restrict__ x_u32,
                                const float* __restrict__ x_scales,
                                const uint32_t* __restrict__ x_sums,
                                float* __restrict__ y,
                                float out_scale,
                                int logical_n_out, int k, int rows) {
    const int tid = int(threadIdx.x); // 0..63
    const int row_base = int(blockIdx.y) * 4;
    if (row_base >= rows) return;
    const int k64 = k >> 6; // 32 for k=2048
    const int k4 = tid & 3;
    const int local_out = (tid >> 2) & 3; // 0..3
    const int ks = tid >> 4;              // 0..3
    const int b4 = int(blockIdx.x);
    const int b64 = b4 >> 4;
    const int lane_off = (b4 & 15) * 16 + (tid & 15);
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) + size_t(ks)) * 256u + size_t(lane_off);

    __shared__ unsigned int smem[4 * 512];
    __shared__ unsigned int s_acc[4][4][4]; // [ks][r][local_out]
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
        const uint4* xr4 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri) * 512u);
        uint4* sr4 = reinterpret_cast<uint4*>(smem + r * 512);
        sr4[tid] = xr4[tid];
        sr4[tid + 64] = xr4[tid + 64];
    }
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = ks; kt < k64; kt += 4) {
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 4 < k64) {
            wp += 1024u;
            w_nxt = wp[0];
        }
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = smem + 0 * 512 + ko;
        const uint32_t* xp1 = smem + 1 * 512 + ko;
        const uint32_t* xp2 = smem + 2 * 512 + ko;
        const uint32_t* xp3 = smem + 3 * 512 + ko;
        acc0 = __dp4a(w_cur.x, xp0[0], acc0); acc0 = __dp4a(w_cur.y, xp0[4], acc0);
        acc0 = __dp4a(w_cur.z, xp0[8], acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
        acc1 = __dp4a(w_cur.x, xp1[0], acc1); acc1 = __dp4a(w_cur.y, xp1[4], acc1);
        acc1 = __dp4a(w_cur.z, xp1[8], acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
        acc2 = __dp4a(w_cur.x, xp2[0], acc2); acc2 = __dp4a(w_cur.y, xp2[4], acc2);
        acc2 = __dp4a(w_cur.z, xp2[8], acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);
        acc3 = __dp4a(w_cur.x, xp3[0], acc3); acc3 = __dp4a(w_cur.y, xp3[4], acc3);
        acc3 = __dp4a(w_cur.z, xp3[8], acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
        w_cur = w_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        s_acc[ks][0][local_out] = acc0;
        s_acc[ks][1][local_out] = acc1;
        s_acc[ks][2][local_out] = acc2;
        s_acc[ks][3][local_out] = acc3;
    }
    __syncthreads();
    if (ks == 0 && k4 == 0) {
        const int mr = b4 * 4 + local_out;
        if (mr < logical_n_out) {
            const unsigned int t0 = s_acc[0][0][local_out] + s_acc[1][0][local_out] + s_acc[2][0][local_out] + s_acc[3][0][local_out];
            const unsigned int t1 = s_acc[0][1][local_out] + s_acc[1][1][local_out] + s_acc[2][1][local_out] + s_acc[3][1][local_out];
            const unsigned int t2 = s_acc[0][2][local_out] + s_acc[1][2][local_out] + s_acc[2][2][local_out] + s_acc[3][2][local_out];
            const unsigned int t3 = s_acc[0][3][local_out] + s_acc[1][3][local_out] + s_acc[2][3][local_out] + s_acc[3][3][local_out];
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
            y_base[0u * ldo + size_t(mr)] = float(static_cast<int32_t>(t0 - ((wsu + x_sums[row_base + 0]) << 7) + bias_c)) * (ws * x_scales[row_base + 0]);
            if (row_base + 1 < rows) y_base[1u * ldo + size_t(mr)] = float(static_cast<int32_t>(t1 - ((wsu + x_sums[row_base + 1]) << 7) + bias_c)) * (ws * x_scales[row_base + 1]);
            if (row_base + 2 < rows) y_base[2u * ldo + size_t(mr)] = float(static_cast<int32_t>(t2 - ((wsu + x_sums[row_base + 2]) << 7) + bias_c)) * (ws * x_scales[row_base + 2]);
            if (row_base + 3 < rows) y_base[3u * ldo + size_t(mr)] = float(static_cast<int32_t>(t3 - ((wsu + x_sums[row_base + 3]) << 7) + bias_c)) * (ws * x_scales[row_base + 3]);
        }
    }
}

// === HERD_ROCM_U8_FW256_Q2048_FULLSMEM (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:23538) [dead kernel] ===
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_r4_fullsmem_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                                  const float* __restrict__ x, float* __restrict__ y,
                                                  int logical_n_out, int rows, float out_scale) {
    __shared__ uint32_t sx[2048];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16];
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int b64 = int(blockIdx.x);
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 0u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            const float row_amax = imma_block_max_256_shfl(am, s_wmax);
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u;
            uint32_t v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            sx[ri * 512 + tid] = v_lo;
            sx[ri * 512 + 256 + tid] = v_hi;
            r_su = imma_block_sum_u_256_shfl(lsum, s_wsum + ((ri & 1) << 3));
        } else {
            sx[ri * 512 + tid] = 0x80808080u;
            sx[ri * 512 + 256 + tid] = 0x80808080u;
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; }
        else              { xsc3 = r_sc; xsu3 = r_su; }
    }
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    constexpr int k64 = 32;
    const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;
        acc0 = __dp4a(w_cur.x, sx[0 * 512 + ko + 0],  acc0);
        acc1 = __dp4a(w_cur.x, sx[1 * 512 + ko + 0],  acc1);
        acc2 = __dp4a(w_cur.x, sx[2 * 512 + ko + 0],  acc2);
        acc3 = __dp4a(w_cur.x, sx[3 * 512 + ko + 0],  acc3);
        acc0 = __dp4a(w_cur.y, sx[0 * 512 + ko + 4],  acc0);
        acc1 = __dp4a(w_cur.y, sx[1 * 512 + ko + 4],  acc1);
        acc2 = __dp4a(w_cur.y, sx[2 * 512 + ko + 4],  acc2);
        acc3 = __dp4a(w_cur.y, sx[3 * 512 + ko + 4],  acc3);
        acc0 = __dp4a(w_cur.z, sx[0 * 512 + ko + 8],  acc0);
        acc1 = __dp4a(w_cur.z, sx[1 * 512 + ko + 8],  acc1);
        acc2 = __dp4a(w_cur.z, sx[2 * 512 + ko + 8],  acc2);
        acc3 = __dp4a(w_cur.z, sx[3 * 512 + ko + 8],  acc3);
        acc0 = __dp4a(w_cur.w, sx[0 * 512 + ko + 12], acc0);
        acc1 = __dp4a(w_cur.w, sx[1 * 512 + ko + 12], acc1);
        acc2 = __dp4a(w_cur.w, sx[2 * 512 + ko + 12], acc2);
        acc3 = __dp4a(w_cur.w, sx[3 * 512 + ko + 12], acc3);
        w_cur = w_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if (2 < rows) emit(acc2, xsu2, xsc2, 2);
            if (3 < rows) emit(acc3, xsu3, xsc3, 3);
        }
    }
}

// === HERD_ROCM_GR_PF_TILED (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:2204) [paired parser] ===
static inline bool imma_rocm_parse_gr_pf_tiled_env(const char* v) noexcept {
    if (!v || !*v) return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_GR_PF_TILED=%s "
                 "(expected unset, \"\", 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_ROCM_GR_PF_TILED_V2 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:2221) [paired parser] ===
static inline bool imma_rocm_parse_gr_pf_tiled_v2_env(const char* v) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!v || !*v) return true;
#else
    if (!v || !*v) return false;
#endif
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_GR_PF_TILED_V2=%s "
                 "(expected unset, \"\", 0, or 1)\n",
                 v);
    std::fflush(stderr);
    std::abort();
}

// === HERD_ROCM_GR_PF_FUSE_EPILOGUE (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:25589) [paired parser] ===
static inline bool imma_rocm_parse_gr_pf_fuse_epilogue_env(const char* v) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!v || !*v) return true;
#else
    if (!v || !*v) return false;
#endif
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_GR_PF_FUSE_EPILOGUE=%s "
                 "(expected unset, \"\", 0, or 1)\n",
                 v);
    std::fflush(stderr);
    std::abort();
}

// === HERD_ROCM_U8_GR_FUSE_FINISH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:25819) [paired parser] ===
static inline bool imma_rocm_parse_u8_gr_fuse_finish_env(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_U8_GR_FUSE_FINISH='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

// === HERD_ROCM_GR_PF_TILED (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:2215) [helper imma_rocm_gr_pf_tiled_enabled] ===
static inline bool imma_rocm_gr_pf_tiled_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_gr_pf_tiled_env(std::getenv("HERD_ROCM_GR_PF_TILED"));
    return enabled;
}

// === HERD_ROCM_GR_PF_TILED_V2 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:2237) [helper imma_rocm_gr_pf_tiled_v2_enabled] ===
static inline bool imma_rocm_gr_pf_tiled_v2_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_gr_pf_tiled_v2_env(std::getenv("HERD_ROCM_GR_PF_TILED_V2"));
    return enabled;
}

// === HERD_ROCM_GR_PF_UNROLL2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:2286) [helper imma_rocm_gr_pf_unroll2_enabled] ===
static bool imma_rocm_gr_pf_unroll2_enabled() noexcept {
    static const bool kOn = []() {
        const char* v = std::getenv("HERD_ROCM_GR_PF_UNROLL2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_PF_UNROLL2='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();
    return kOn;
}

// === HERD_ROCM_GR_PF_SKIP_DEAD_GR_LO (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:2958) [helper imma_rocm_gr_pf_skip_dead_gr_lo_enabled] ===
static inline bool imma_rocm_gr_pf_skip_dead_gr_lo_enabled() noexcept {
    static const int on = []() {
        const char* v = std::getenv("HERD_ROCM_GR_PF_SKIP_DEAD_GR_LO");
        if (!v || v[0] == 0 || (v[0] == 48 && v[1] == 0)) return 0;
        if (v[0] == 49 && v[1] == 0) return 1;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_PF_SKIP_DEAD_GR_LO=%s\n", v);
        std::abort();
    }();
    return on != 0;
}

// === HERD_MUSA_GR_PREP_0SHFL (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:5450) [helper imma_gr_prep_0shfl_enabled] ===
static bool imma_gr_prep_0shfl_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_PREP_0SHFL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_PREP_0SHFL='%s' (expected unset, '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_NOQ_VEC4 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:5465) [helper imma_gr_noq_vec4_enabled] ===
static bool imma_gr_noq_vec4_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_NOQ_VEC4");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_NOQ_VEC4='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_DOWN_LD128_CACHE (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:5480) [helper imma_gr_down_ld128_cache_enabled] ===
static bool imma_gr_down_ld128_cache_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_DOWN_LD128_CACHE");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_DOWN_LD128_CACHE='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_PMAX_QUANT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:5495) [helper imma_gr_pmax_quant_enabled] ===
static bool imma_gr_pmax_quant_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_PMAX_QUANT");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_PMAX_QUANT='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_PMAX_TAIL_VEC (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:5509) [helper imma_gr_pmax_tail_vec_enabled] ===
static bool imma_gr_pmax_tail_vec_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_PMAX_TAIL_VEC");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_PMAX_TAIL_VEC='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_UP_OPT_WARP (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:5523) [helper imma_gr_up_opt_warp_enabled] ===
static bool imma_gr_up_opt_warp_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_UP_OPT_WARP");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_UP_OPT_WARP='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_DOWN_PRESCALE_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:5537) [helper imma_gr_down_prescale_r2_enabled] ===
static bool imma_gr_down_prescale_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_DOWN_PRESCALE_R2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_DOWN_PRESCALE_R2='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_PREP_T512 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:5551) [helper imma_gr_prep_t512_enabled] ===
static bool imma_gr_prep_t512_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_PREP_T512");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_PREP_T512='%s' (expected unset, '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_UP_CTAS (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:8201) [helper imma_gr_up_ctas_mode] ===
static int imma_gr_up_ctas_mode() {
    static const int mode = []() {
        const char* v = std::getenv("HERD_MUSA_GR_UP_CTAS");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 128;
        if (std::strcmp(v, "256") == 0) return 256;
        if (std::strcmp(v, "512") == 0) return 512;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_UP_CTAS='%s' (expected unset, '0', '256', or '512')\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_GR_UP_F32MAGIC (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8218) [helper imma_gr_up_f32magic_enabled] ===
static bool imma_gr_up_f32magic_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_UP_F32MAGIC");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_UP_F32MAGIC='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_UP_F32MAGIC_QSIM (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8231) [helper imma_gr_up_f32magic_qsim_enabled] ===
static bool imma_gr_up_f32magic_qsim_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_UP_F32MAGIC_QSIM");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_UP_F32MAGIC_QSIM='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_NOQ_SMEM4K (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:8248) [helper imma_gr_noq_smem4k_enabled] ===
static bool imma_gr_noq_smem4k_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_NOQ_SMEM4K");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_NOQ_SMEM4K='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_NOQ_DOWN_V2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8266) [helper imma_gr_noq_down_v2_mode] ===
static int imma_gr_noq_down_v2_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_NOQ_DOWN_V2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_NOQ_DOWN_V2='%s' (expected unset, '', '0', '1', '2', or '3')\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_ROUTER_128CTA_V2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8284) [helper imma_router_128cta_v2_mode] ===
static int imma_router_128cta_v2_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_ROUTER_128CTA_V2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_ROUTER_128CTA_V2='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_GDN_SEQS4_R2 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:8299) [helper imma_gdn_seqs4_r2_enabled] ===
static bool imma_gdn_seqs4_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SEQS4_R2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GDN_SEQS4_R2='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_MIXED_PERSIST128 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8315) [helper imma_mixed_persist128_enabled] ===
static bool imma_mixed_persist128_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_PERSIST128");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_MIXED_PERSIST128='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_MIXED4_1PASS_4K_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8330) [helper imma_mixed4_1pass_4k_r2_enabled] ===
static bool imma_mixed4_1pass_4k_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED4_1PASS_4K_R2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_MIXED4_1PASS_4K_R2='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_TRUNK_R34_FAST (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8345) [helper imma_musa_trunk_r34_fast_enabled] ===
static bool imma_musa_trunk_r34_fast_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_TRUNK_R34_FAST");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_TRUNK_R34_FAST='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_ROUTER_128CTA (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:8358) [helper imma_router_128cta_mode] ===
static int imma_router_128cta_mode() noexcept {
    static const int m = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_ROUTER_128CTA");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_ROUTER_128CTA='%s' (expected '0' or '2')\n", v);
        std::abort();
    }();
    return m;
}

// === HERD_MUSA_GR_UP_F32M_V2 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:8372) [helper imma_gr_up_f32m_v2_enabled] ===
static bool imma_gr_up_f32m_v2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_UP_F32M_V2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_UP_F32M_V2='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_PREP_NOQ_0SHFL (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8386) [helper imma_gr_prep_noq_0shfl_enabled] ===
static bool imma_gr_prep_noq_0shfl_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_PREP_NOQ_0SHFL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_PREP_NOQ_0SHFL='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_PREP_NOQ_BAR32 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:8403) [helper imma_gr_prep_noq_bar32_mode] ===
static int imma_gr_prep_noq_bar32_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_PREP_NOQ_BAR32");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_PREP_NOQ_BAR32='%s' (expected unset, '', '0', '1', or '2')\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_GDN_PREQUANT_R2 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:17211) [helper imma_musa_gdn_prequant_r2_enabled] ===
static inline bool imma_musa_gdn_prequant_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PREQUANT_R2");
        if (!v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_PREQUANT_R2='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GDN_INLINE_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:17227) [helper imma_musa_gdn_inline_r2_enabled] ===
static inline bool imma_musa_gdn_inline_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_INLINE_R2");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_INLINE_R2='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GDN_INLINE_0SHFL (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:17243) [helper imma_musa_gdn_inline_0shfl_mode] ===
static inline int imma_musa_gdn_inline_0shfl_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_INLINE_0SHFL");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_INLINE_0SHFL='%s' "
                     "(expected 0|1|2); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_GDN_INLINE_PMAX_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:17260) [helper imma_musa_gdn_inline_pmax_r2_enabled] ===
inline bool imma_musa_gdn_inline_pmax_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_INLINE_PMAX_R2");
        if (!v || !v[0]) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_INLINE_PMAX_R2='%s' "
                     "(expected unset, '', 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GDN_PXSUM_SMEM_REDUCE_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:17277) [helper imma_musa_gdn_pxsum_smem_reduce_r2_enabled] ===
inline bool imma_musa_gdn_pxsum_smem_reduce_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PXSUM_SMEM_REDUCE_R2");
        if (!v || !v[0]) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_PXSUM_SMEM_REDUCE_R2='%s' "
                     "(expected unset, '', 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GDN_PREQUANT_1PASS_4K_R2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:17293) [helper imma_musa_gdn_prequant_1pass_4k_r2_enabled] ===
inline bool imma_musa_gdn_prequant_1pass_4k_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PREQUANT_1PASS_4K_R2");
        if (!v || !v[0]) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_PREQUANT_1PASS_4K_R2='%s' "
                     "(expected unset, '', 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GDN_SLC_DIRECT (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:17483) [helper imma_musa_gdn_slc_direct_enabled] ===
static inline bool imma_musa_gdn_slc_direct_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SLC_DIRECT");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_SLC_DIRECT='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_MIXED_R16_SOUTER (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:20769) [helper imma_musa_mixed_r16_souter_enabled] ===
static inline bool imma_musa_mixed_r16_souter_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_R16_SOUTER");
        if (!v || !v[0] || (v[0] == '0' && !v[1])) return false;
        if (v[0] == '1' && !v[1]) return true;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_MIXED_R16_SOUTER='%s' (expected unset, 0, or 1)\n", v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_ROUTER_R16_IMMA (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:22045) [helper imma_musa_router_r16_imma_enabled] ===
static inline bool imma_musa_router_r16_imma_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_R16_IMMA");
        if (!v || !v[0] || (v[0] == '0' && !v[1])) return false;
        if (v[0] == '1' && !v[1]) return true;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_ROUTER_R16_IMMA='%s' (expected unset, 0, or 1)\n", v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_ROUTER_FUSE_TOP8 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:24328) [helper musa_router_fuse_top8_enabled] ===
static inline bool musa_router_fuse_top8_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_FUSE_TOP8");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_ROUTER_FUSE_TOP8='%s' (expected unset, '', '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_QUANT_R2_U32 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:24403) [helper musa_quant_r2_u32_enabled] ===
static inline bool musa_quant_r2_u32_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QUANT_R2_U32");
        if (!v || !v[0] || (v[0] == '1' && !v[1])) return true;
        if (v[0] == '0' && !v[1]) return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_QUANT_R2_U32='%s' (expected unset, 0, or 1)\n", v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_QUANT_COMPACT_U8_0SHFL (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:24418) [helper musa_quant_compact_u8_0shfl_enabled] ===
static inline bool musa_quant_compact_u8_0shfl_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QUANT_COMPACT_U8_0SHFL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_QUANT_COMPACT_U8_0SHFL='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// === HERD_MUSA_U8_DENSE_SOUTER (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:24686) [helper musa_u8_dense_souter_enabled] ===
static inline bool musa_u8_dense_souter_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U8_DENSE_SOUTER");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-imma] FATAL: invalid HERD_MUSA_U8_DENSE_SOUTER='%s' (expected unset, 0, or 1)\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_U8_DENSE_SOUTER_SMEMB (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:24702) [helper musa_u8_dense_souter_smemb_enabled] ===
static inline bool musa_u8_dense_souter_smemb_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U8_DENSE_SOUTER_SMEMB");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-imma] FATAL: invalid HERD_MUSA_U8_DENSE_SOUTER_SMEMB='%s' (expected unset, 0, or 1)\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_U8_DENSE_R8_SMEMB (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:24718) [helper musa_u8_dense_r8_smemb_enabled] ===
static inline bool musa_u8_dense_r8_smemb_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_U8_DENSE_R8_SMEMB");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_U8_DENSE_R8_SMEMB='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_ROUTER_PREQ_4C (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:24974) [helper musa_router_preq_4c_enabled] ===
static inline bool musa_router_preq_4c_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_PREQ_4C");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_ROUTER_PREQ_4C='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_ROUTER_R2_PREQ (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:24991) [helper musa_router_r2_preq_enabled] ===
static inline bool musa_router_r2_preq_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_R2_PREQ");
        if (!v || v[0] == '\0') return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_ROUTER_R2_PREQ='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_ROCM_ROUTER_R8 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:25006) [helper imma_rocm_router_r8_enabled] ===
static inline bool imma_rocm_router_r8_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_ROUTER_R8");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ROUTER_R8='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return on;
}

// === HERD_ROCM_ROUTER_FUSE_TOP8 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:25018) [helper imma_rocm_router_fuse_top8_enabled] ===
static inline bool imma_rocm_router_fuse_top8_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_ROUTER_FUSE_TOP8");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ROUTER_FUSE_TOP8='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return on;
}

// === HERD_ROCM_GR_PF_FUSE_EPILOGUE (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:25605) [helper imma_rocm_gr_pf_fuse_epilogue_enabled] ===
bool imma_rocm_gr_pf_fuse_epilogue_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_gr_pf_fuse_epilogue_env(std::getenv("HERD_ROCM_GR_PF_FUSE_EPILOGUE"));
    return enabled;
}

// === HERD_ROCM_U8_GR_FUSE_FINISH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:25830) [helper imma_rocm_u8_gr_fuse_finish_enabled] ===
static inline bool imma_rocm_u8_gr_fuse_finish_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_u8_gr_fuse_finish_env(std::getenv("HERD_ROCM_U8_GR_FUSE_FINISH"));
    return enabled;
}

// === HERD_MUSA_GR_FUSE_PREP_DOWN (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:27325) [helper imma_musa_gr_fuse_prep_down_mode] ===
static inline int imma_musa_gr_fuse_prep_down_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_PREP_DOWN");
        if (!v || !v[0]) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if ((v[0] == '1' || v[0] == '2') && v[1] == '\0') return 1;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_PREP_DOWN='%s' (expected '0', '1', or '2')\n", v);
        std::abort();
    }();
    return mode;
}

// === HERD_MUSA_GR_FPD_R34 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:27340) [helper imma_musa_gr_fpd_r34_enabled] ===
static inline bool imma_musa_gr_fpd_r34_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FPD_R34");
        if (!v || !v[0]) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FPD_R34='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_R16_2HALF_GRID (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:27590) [helper musa_gr_r16_2half_grid_enabled] ===
static inline bool musa_gr_r16_2half_grid_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R16_2HALF_GRID");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_2HALF_GRID='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R16_SPLIT_INJ4 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:27603) [helper musa_gr_r16_split_inj4_enabled] ===
static inline bool musa_gr_r16_split_inj4_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R16_SPLIT_INJ4");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_SPLIT_INJ4='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_PREP_R16_0SHFL (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:27615) [helper musa_gr_prep_r16_0shfl_enabled] ===
static inline bool musa_gr_prep_r16_0shfl_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_PREP_R16_0SHFL");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_PREP_R16_0SHFL='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R16_PIGGYBACK_INJ (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:27629) [helper musa_gr_r16_piggyback_inj_enabled] ===
static inline bool musa_gr_r16_piggyback_inj_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R16_PIGGYBACK_INJ");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_PIGGYBACK_INJ='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R16_UP_16ROW (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:27642) [helper musa_gr_r16_up_16row_enabled] ===
static inline bool musa_gr_r16_up_16row_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R16_UP_16ROW");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_UP_16ROW='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R16_DOWN_16ROW (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:27655) [helper musa_gr_r16_down_16row_enabled] ===
static inline bool musa_gr_r16_down_16row_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R16_DOWN_16ROW");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_DOWN_16ROW='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R16_IMMA_DOWN (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:27668) [helper musa_gr_r16_imma_down_enabled] ===
static inline bool musa_gr_r16_imma_down_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R16_IMMA_DOWN");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_IMMA_DOWN='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R16_IMMA_UP (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:27682) [helper musa_gr_r16_imma_up_enabled] ===
static inline bool musa_gr_r16_imma_up_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R16_IMMA_UP");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_IMMA_UP='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R8_IMMA (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:28784) [helper musa_gr_r8_imma_enabled] ===
static inline bool musa_gr_r8_imma_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R8_IMMA");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R8_IMMA='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R8_IMMA_FUSE_FINISH (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:28795) [helper musa_gr_r8_imma_fuse_finish_mode] ===
static inline int musa_gr_r8_imma_fuse_finish_mode() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R8_IMMA_FUSE_FINISH");
    if (!v || v[0] == '\0') return 0;
    if (v[0] >= '0' && v[0] <= '3' && v[1] == '\0') return int(v[0] - '0');
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R8_IMMA_FUSE_FINISH='%s' (expected unset, 0, 1, 2, or 3)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GR_R8_IMMA_DOWN (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:28805) [helper musa_gr_r8_imma_down_enabled] ===
static inline bool musa_gr_r8_imma_down_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_GR_R8_IMMA_DOWN");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R8_IMMA_DOWN='%s' (expected unset, 0, or 1)\n",
                 v);
    std::abort();
}

// === HERD_MUSA_GDN_MIXED2_GROUP (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:29835) [helper imma_musa_gdn_mixed2_group] ===
static inline int imma_musa_gdn_mixed2_group() noexcept {
    static const int grp = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MIXED2_GROUP");
        if (!v || !v[0]) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        return 1;
    }();
    return grp;
}

// === HERD_MUSA_U8_MULSIG_SK4 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:32344) [helper imma_musa_u8_mulsig_sk4_enabled] ===
static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");
        return !(v && v[0] == '0');
    }();
    return on;
}

// === HERD_MUSA_U8_SHEXP_FUSED (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:32850) [helper imma_musa_u8_shexp_fused_enabled] ===
static inline bool imma_musa_u8_shexp_fused_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_SHEXP_FUSED");
        return !(v && v[0] == '0');
    }();
    return on;
}

// === HERD_MUSA_U8_EH_COMPACT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:33081) [helper imma_musa_u8_eh_compact_enabled] ===
static inline bool imma_musa_u8_eh_compact_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_EH_COMPACT");
        return !(v && v[0] == '0');
    }();
    return on;
}

// === HERD_MUSA_GR_DOWN_128CTA_TILE (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:33198) [helper imma_gr_down_128cta_tile_enabled] ===
bool imma_gr_down_128cta_tile_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_DOWN_128CTA_TILE");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_DOWN_128CTA_TILE='%s' (expected unset, '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_DOWN_T8_PREFETCH (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:33211) [helper imma_gr_down_t8_prefetch_enabled] ===
static bool imma_gr_down_t8_prefetch_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_DOWN_T8_PREFETCH");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_DOWN_T8_PREFETCH='%s' (expected unset, '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_MUSA_GR_GRAPH_OVERLAP (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:33594) [helper imma_gr_graph_overlap_enabled] ===
bool imma_gr_graph_overlap_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_GRAPH_OVERLAP");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_GRAPH_OVERLAP='%s' (expected unset, '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// === HERD_ROCM_U8_C64_FW_VEC_LOAD (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:2717) [inline + strip u8_fw_n4_sk4 branch] ===
            static const bool u8_fw_vecload = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_C64_FW_VEC_LOAD");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_C64_FW_VEC_LOAD=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool u8_fw_n8_sk4 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_FW_N8_SK4");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW_N8_SK4=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool u8_fw_n4_sk4 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_FW_N4_SK4");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW_N4_SK4=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            if (u8_fw_n4_sk4 && n_in == 2048 && n_pad <= 256 && (n_pad & 3) == 0 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {
                const dim3 grid_n4(unsigned(n_pad / 4), y_blocks);
                imma_u8_c64_fw_r4_sk4_n4_kernel<<<grid_n4, 64, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (u8_fw_n8_sk4 && n_in == 2048 && (n_pad & 7) == 0 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {

// === HERD_ROCM_U8_FW_N8_SK4 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:2717) [inline + strip u8_fw_n4_sk4 branch] ===
            static const bool u8_fw_vecload = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_C64_FW_VEC_LOAD");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_C64_FW_VEC_LOAD=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool u8_fw_n8_sk4 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_FW_N8_SK4");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW_N8_SK4=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool u8_fw_n4_sk4 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_FW_N4_SK4");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW_N4_SK4=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            if (u8_fw_n4_sk4 && n_in == 2048 && n_pad <= 256 && (n_pad & 3) == 0 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {
                const dim3 grid_n4(unsigned(n_pad / 4), y_blocks);
                imma_u8_c64_fw_r4_sk4_n4_kernel<<<grid_n4, 64, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (u8_fw_n8_sk4 && n_in == 2048 && (n_pad & 7) == 0 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {

// === HERD_ROCM_U8_FW_N4_SK4 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:2717) [inline + strip u8_fw_n4_sk4 branch] ===
            static const bool u8_fw_vecload = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_C64_FW_VEC_LOAD");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_C64_FW_VEC_LOAD=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool u8_fw_n8_sk4 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_FW_N8_SK4");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!v || v[0] == 0) return true;
#else
                if (!v || v[0] == 0) return false;
#endif
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW_N8_SK4=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool u8_fw_n4_sk4 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_U8_FW_N4_SK4");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW_N4_SK4=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            if (u8_fw_n4_sk4 && n_in == 2048 && n_pad <= 256 && (n_pad & 3) == 0 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {
                const dim3 grid_n4(unsigned(n_pad / 4), y_blocks);
                imma_u8_c64_fw_r4_sk4_n4_kernel<<<grid_n4, 64, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (u8_fw_n8_sk4 && n_in == 2048 && (n_pad & 7) == 0 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {

// === HERD_MUSA_QUANT_R16_U32 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:24497) [inline] ===
        static const bool quant_r16_u32_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_QUANT_R16_U32");
            if (!v || !v[0] || (v[0] == '0' && !v[1])) return false;
            if (v[0] == '1' && !v[1]) return true;
            std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_QUANT_R16_U32='%s' (expected unset, 0, or 1)\n", v);
            std::abort();
        }();
        static const bool trunk_r34_quant_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_TRUNK_R34_FAST");
            return v && v[0] == '1' && !v[1];
        }();

// === HERD_MUSA_TRUNK_R34_FAST (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:24497) [inline] ===
        static const bool quant_r16_u32_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_QUANT_R16_U32");
            if (!v || !v[0] || (v[0] == '0' && !v[1])) return false;
            if (v[0] == '1' && !v[1]) return true;
            std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_QUANT_R16_U32='%s' (expected unset, 0, or 1)\n", v);
            std::abort();
        }();
        static const bool trunk_r34_quant_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_TRUNK_R34_FAST");
            return v && v[0] == '1' && !v[1];
        }();

// === HERD_MUSA_DENSE_128CTA (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:24776) [inline] ===
    static const bool dense_128cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_128CTA");
        return !(v && v[0] == '0');
    }();

// === HERD_MUSA_ROUTER_FAST (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:25056) [inline] ===
    static const bool router_fast = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_FAST");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_ROUTER_FAST='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_MOE_TOPK (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:25110) [inline] ===
                // Pruning env safety: disable fuse if HERD_MUSA_MOE_TOPK < 8 or PROB_THRESH > 0.
                static const bool prune_active = []() noexcept -> bool {
                    const char* tk = std::getenv("HERD_MUSA_MOE_TOPK");
                    if (tk && tk[0] && std::atoi(tk) < 8) return true;
                    const char* pt = std::getenv("HERD_MUSA_MOE_PROB_THRESH");
                    if (pt && pt[0] && std::atof(pt) > 0.0) return true;
                    return false;
                }();
                if (prune_active) return nullptr;

// === HERD_MUSA_MOE_PROB_THRESH (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:25110) [inline] ===
                // Pruning env safety: disable fuse if HERD_MUSA_MOE_TOPK < 8 or PROB_THRESH > 0.
                static const bool prune_active = []() noexcept -> bool {
                    const char* tk = std::getenv("HERD_MUSA_MOE_TOPK");
                    if (tk && tk[0] && std::atoi(tk) < 8) return true;
                    const char* pt = std::getenv("HERD_MUSA_MOE_PROB_THRESH");
                    if (pt && pt[0] && std::atof(pt) > 0.0) return true;
                    return false;
                }();
                if (prune_active) return nullptr;

// === HERD_ROCM_ROUTER_R4_OPT (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:25337) [inline] ===
                    static const bool router_r4_opt = []() noexcept -> bool {
                        const char* v = std::getenv("HERD_ROCM_ROUTER_R4_OPT");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                        if (!v || v[0] == 0) return true;
#else
                        if (!v || v[0] == 0) return false;
#endif
                        if (v[0] == 48 && v[1] == 0) return false;
                        if (v[0] == 49 && v[1] == 0) return true;
                        fprintf(stderr, "FATAL: invalid HERD_ROCM_ROUTER_R4_OPT=%s (expected 0 or 1)\n", v);
                        std::abort();
                    }();

// === HERD_ROCM_ROUTER_R4_SN (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:25350) [inline + strip router_r4_sn branch] ===
                        static const bool router_r4_sn = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_ROUTER_R4_SN");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_ROUTER_R4_SN=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (router_r4_sn && (w_router.n_out & 3) == 0 && w_router.n_out <= 256) {
                            const dim3 rgrid64(unsigned(w_router.n_out / 4), rgrid.y);
                            imma_u8_router_shgate_fast_rN_kernel<true, 4, true, true><<<rgrid64, 256, 0, s>>>(
                                w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                                router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                        } else if (router_r4_opt) {

// === HERD_ROCM_GR_PF_NO_SK (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:25683) [inline + fold gr_sk_mode=4, unroll2=false, skip_dead_gr_lo=false] ===
    static const int gr_sk_mode = []() {
        auto parse01 = [](const char* name) -> bool {
            const char* v = std::getenv(name);
            if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
            if (v[0] == '1' && v[1] == '\0') return true;
            std::fprintf(stderr, "FATAL: invalid %s='%s' (expected 0 or 1)\n", name, v);
            std::abort();
        };
        const bool no_sk = parse01("HERD_ROCM_GR_PF_NO_SK");
        const bool sk2 = parse01("HERD_ROCM_GR_PF_SK2");
        if (no_sk && sk2) {
            std::fprintf(stderr, "FATAL: HERD_ROCM_GR_PF_NO_SK=1 and HERD_ROCM_GR_PF_SK2=1 are mutually exclusive\n");
            std::abort();
        }
        if (no_sk) return 1;
        if (sk2) return 2;
        return 4;
    }();
    if (gr_sk_mode == 1) {
        const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), 1u);
        if (imma_rocm_gr_pf_unroll2_enabled()) {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 1, true><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        } else {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 1, false><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        }
        imma_gr_down_k4_finish_silu_quant_kernel<false, true, 1><<<unsigned(rows), 256, 0, s>>>(
            partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
            imma_rocm_gr_pf_skip_dead_gr_lo_enabled() ? nullptr : gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);
    } else if (gr_sk_mode == 2) {
        const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), 2u);
        if (imma_rocm_gr_pf_unroll2_enabled()) {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 2, true><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        } else {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 2, false><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        }
        imma_gr_down_k4_finish_silu_quant_kernel<false, true, 2><<<unsigned(rows), 256, 0, s>>>(
            partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
            imma_rocm_gr_pf_skip_dead_gr_lo_enabled() ? nullptr : gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);
    } else {
        const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), unsigned(kSk));
        if (imma_rocm_gr_pf_unroll2_enabled()) {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, true><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        } else {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, false><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        }
        imma_gr_down_k4_finish_silu_quant_kernel<false, true, 4><<<unsigned(rows), 256, 0, s>>>(
            partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
            imma_rocm_gr_pf_skip_dead_gr_lo_enabled() ? nullptr : gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);
    }

    const dim3 grid_up(unsigned(u_n_pad / 64), unsigned((rows + 63) / 64));
    if (imma_rocm_gr_pf_unroll2_enabled()) {
        imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, true><<<grid_up, 256, 0, s>>>(
            uw64, uw_sc, uw_su, lo_u32, lo_scales, lo_sums, gr_gate, nullptr,
            w_up.out_scale, w_up.n_out, u_n_pad, w_up.n_in, rows);
    } else {
        imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, false><<<grid_up, 256, 0, s>>>(
            uw64, uw_sc, uw_su, lo_u32, lo_scales, lo_sums, gr_gate, nullptr,
            w_up.out_scale, w_up.n_out, u_n_pad, w_up.n_in, rows);
    }

// === HERD_ROCM_GR_PF_SK2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:25683) [inline + fold gr_sk_mode=4, unroll2=false, skip_dead_gr_lo=false] ===
    static const int gr_sk_mode = []() {
        auto parse01 = [](const char* name) -> bool {
            const char* v = std::getenv(name);
            if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
            if (v[0] == '1' && v[1] == '\0') return true;
            std::fprintf(stderr, "FATAL: invalid %s='%s' (expected 0 or 1)\n", name, v);
            std::abort();
        };
        const bool no_sk = parse01("HERD_ROCM_GR_PF_NO_SK");
        const bool sk2 = parse01("HERD_ROCM_GR_PF_SK2");
        if (no_sk && sk2) {
            std::fprintf(stderr, "FATAL: HERD_ROCM_GR_PF_NO_SK=1 and HERD_ROCM_GR_PF_SK2=1 are mutually exclusive\n");
            std::abort();
        }
        if (no_sk) return 1;
        if (sk2) return 2;
        return 4;
    }();
    if (gr_sk_mode == 1) {
        const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), 1u);
        if (imma_rocm_gr_pf_unroll2_enabled()) {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 1, true><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        } else {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 1, false><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        }
        imma_gr_down_k4_finish_silu_quant_kernel<false, true, 1><<<unsigned(rows), 256, 0, s>>>(
            partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
            imma_rocm_gr_pf_skip_dead_gr_lo_enabled() ? nullptr : gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);
    } else if (gr_sk_mode == 2) {
        const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), 2u);
        if (imma_rocm_gr_pf_unroll2_enabled()) {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 2, true><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        } else {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, 2, false><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        }
        imma_gr_down_k4_finish_silu_quant_kernel<false, true, 2><<<unsigned(rows), 256, 0, s>>>(
            partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
            imma_rocm_gr_pf_skip_dead_gr_lo_enabled() ? nullptr : gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);
    } else {
        const dim3 grid_sk(unsigned(d_n_pad / 64), unsigned((rows + 63) / 64), unsigned(kSk));
        if (imma_rocm_gr_pf_unroll2_enabled()) {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, true><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        } else {
            imma_u8_c64_pf_tiled_64x64_v2_kernel<true, kSk, false><<<grid_sk, 256, 0, s>>>(
                dw64, dw_sc, dw_su, cx_xn.x_u32, cx_xn.x_scales, cx_xn.x_sums, nullptr, partials,
                w_down.out_scale, w_down.n_out, d_n_pad, w_down.n_in, rows);
        }
        imma_gr_down_k4_finish_silu_quant_kernel<false, true, 4><<<unsigned(rows), 256, 0, s>>>(
            partials, dw_sc, dw_su, cx_xn.x_scales, cx_xn.x_sums,
            imma_rocm_gr_pf_skip_dead_gr_lo_enabled() ? nullptr : gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, d_n_pad, hc_lr, hc, fused_inj, rows);
    }

    const dim3 grid_up(unsigned(u_n_pad / 64), unsigned((rows + 63) / 64));
    if (imma_rocm_gr_pf_unroll2_enabled()) {
        imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, true><<<grid_up, 256, 0, s>>>(
            uw64, uw_sc, uw_su, lo_u32, lo_scales, lo_sums, gr_gate, nullptr,
            w_up.out_scale, w_up.n_out, u_n_pad, w_up.n_in, rows);
    } else {
        imma_u8_c64_pf_tiled_64x64_v2_kernel<false, 1, false><<<grid_up, 256, 0, s>>>(
            uw64, uw_sc, uw_su, lo_u32, lo_scales, lo_sums, gr_gate, nullptr,
            w_up.out_scale, w_up.n_out, u_n_pad, w_up.n_in, rows);
    }

// === HERD_MUSA_GR_SHARE_WEIGHTS (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:26047) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    // Wave M10-S1: 2x MTT S80 verified A/B (wm10s1_verified_ab.json) proved decoupling loses -0.82%..-1.47%
    // (136-544 KB d_exp+fo stays in SLC 499 GB/s; split adds 38x CsFence+InvCache). Keep opt-in (=1), default OFF.
    static const bool decouple_moe_combine = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return v && v[0] == '1';
    }();

    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1; // Wave CDM-6A/6B: DEFAULT-ON (+21.53 tok/s, 12/12 0-ULP exact)
    }();
    static const int gr_fast_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS");
        if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';
        return 1;
    }();
    // Wave CDM-9G-1: Opt-in vertical GR fusion (prep in-place r_io + fused 128-CTA finish_up).
    // Default OFF ("0"): S80 same-binary A/B proved "1" regressed -1.3%..-6.1% across all 8 cases
    // due to 128-CTA redundant full-row reduction and 31->45 VGPR tier drop vs 22V lo_quant + 20-31V up_128cta.
    // Strictly fail-closed on invalid values (only unset, "0", or "1" allowed).
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return false;
#endif
        }
        if (v[0] == '0' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            (void)imma_rocm_u8_gr_fuse_finish_enabled();
#endif
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return true;
#endif
        }
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    // Wave X3-A: Decouple in-place r_io update inside 8-CTA gr_prep from gr_fuse_finish.
    // Default ON ("1" or unset): gr_prep already holds updated r_io in registers, so writing r_io
    // in place skips comb_buf write (DO_MOE) and switches downstream 128-CTA up / 32x256 finish_up
    // to UPDATE_R=false (-6.05 MB/beat r_io traffic & -42x prev_inj sigmoid on GPU0). Fail-closed.
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_DECOUPLE_MOE_COMBINE (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26047) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    // Wave M10-S1: 2x MTT S80 verified A/B (wm10s1_verified_ab.json) proved decoupling loses -0.82%..-1.47%
    // (136-544 KB d_exp+fo stays in SLC 499 GB/s; split adds 38x CsFence+InvCache). Keep opt-in (=1), default OFF.
    static const bool decouple_moe_combine = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return v && v[0] == '1';
    }();

    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1; // Wave CDM-6A/6B: DEFAULT-ON (+21.53 tok/s, 12/12 0-ULP exact)
    }();
    static const int gr_fast_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS");
        if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';
        return 1;
    }();
    // Wave CDM-9G-1: Opt-in vertical GR fusion (prep in-place r_io + fused 128-CTA finish_up).
    // Default OFF ("0"): S80 same-binary A/B proved "1" regressed -1.3%..-6.1% across all 8 cases
    // due to 128-CTA redundant full-row reduction and 31->45 VGPR tier drop vs 22V lo_quant + 20-31V up_128cta.
    // Strictly fail-closed on invalid values (only unset, "0", or "1" allowed).
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return false;
#endif
        }
        if (v[0] == '0' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            (void)imma_rocm_u8_gr_fuse_finish_enabled();
#endif
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return true;
#endif
        }
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    // Wave X3-A: Decouple in-place r_io update inside 8-CTA gr_prep from gr_fuse_finish.
    // Default ON ("1" or unset): gr_prep already holds updated r_io in registers, so writing r_io
    // in place skips comb_buf write (DO_MOE) and switches downstream 128-CTA up / 32x256 finish_up
    // to UPDATE_R=false (-6.05 MB/beat r_io traffic & -42x prev_inj sigmoid on GPU0). Fail-closed.
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_GR_FAST (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:26047) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    // Wave M10-S1: 2x MTT S80 verified A/B (wm10s1_verified_ab.json) proved decoupling loses -0.82%..-1.47%
    // (136-544 KB d_exp+fo stays in SLC 499 GB/s; split adds 38x CsFence+InvCache). Keep opt-in (=1), default OFF.
    static const bool decouple_moe_combine = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return v && v[0] == '1';
    }();

    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1; // Wave CDM-6A/6B: DEFAULT-ON (+21.53 tok/s, 12/12 0-ULP exact)
    }();
    static const int gr_fast_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS");
        if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';
        return 1;
    }();
    // Wave CDM-9G-1: Opt-in vertical GR fusion (prep in-place r_io + fused 128-CTA finish_up).
    // Default OFF ("0"): S80 same-binary A/B proved "1" regressed -1.3%..-6.1% across all 8 cases
    // due to 128-CTA redundant full-row reduction and 31->45 VGPR tier drop vs 22V lo_quant + 20-31V up_128cta.
    // Strictly fail-closed on invalid values (only unset, "0", or "1" allowed).
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return false;
#endif
        }
        if (v[0] == '0' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            (void)imma_rocm_u8_gr_fuse_finish_enabled();
#endif
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return true;
#endif
        }
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    // Wave X3-A: Decouple in-place r_io update inside 8-CTA gr_prep from gr_fuse_finish.
    // Default ON ("1" or unset): gr_prep already holds updated r_io in registers, so writing r_io
    // in place skips comb_buf write (DO_MOE) and switches downstream 128-CTA up / 32x256 finish_up
    // to UPDATE_R=false (-6.05 MB/beat r_io traffic & -42x prev_inj sigmoid on GPU0). Fail-closed.
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_GR_FUSE_FINISH (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26047) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    // Wave M10-S1: 2x MTT S80 verified A/B (wm10s1_verified_ab.json) proved decoupling loses -0.82%..-1.47%
    // (136-544 KB d_exp+fo stays in SLC 499 GB/s; split adds 38x CsFence+InvCache). Keep opt-in (=1), default OFF.
    static const bool decouple_moe_combine = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return v && v[0] == '1';
    }();

    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1; // Wave CDM-6A/6B: DEFAULT-ON (+21.53 tok/s, 12/12 0-ULP exact)
    }();
    static const int gr_fast_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS");
        if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';
        return 1;
    }();
    // Wave CDM-9G-1: Opt-in vertical GR fusion (prep in-place r_io + fused 128-CTA finish_up).
    // Default OFF ("0"): S80 same-binary A/B proved "1" regressed -1.3%..-6.1% across all 8 cases
    // due to 128-CTA redundant full-row reduction and 31->45 VGPR tier drop vs 22V lo_quant + 20-31V up_128cta.
    // Strictly fail-closed on invalid values (only unset, "0", or "1" allowed).
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return false;
#endif
        }
        if (v[0] == '0' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            (void)imma_rocm_u8_gr_fuse_finish_enabled();
#endif
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return true;
#endif
        }
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    // Wave X3-A: Decouple in-place r_io update inside 8-CTA gr_prep from gr_fuse_finish.
    // Default ON ("1" or unset): gr_prep already holds updated r_io in registers, so writing r_io
    // in place skips comb_buf write (DO_MOE) and switches downstream 128-CTA up / 32x256 finish_up
    // to UPDATE_R=false (-6.05 MB/beat r_io traffic & -42x prev_inj sigmoid on GPU0). Fail-closed.
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_GR_INPLACE_R (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:26047) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    // Wave M10-S1: 2x MTT S80 verified A/B (wm10s1_verified_ab.json) proved decoupling loses -0.82%..-1.47%
    // (136-544 KB d_exp+fo stays in SLC 499 GB/s; split adds 38x CsFence+InvCache). Keep opt-in (=1), default OFF.
    static const bool decouple_moe_combine = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return v && v[0] == '1';
    }();

    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1; // Wave CDM-6A/6B: DEFAULT-ON (+21.53 tok/s, 12/12 0-ULP exact)
    }();
    static const int gr_fast_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS");
        if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';
        return 1;
    }();
    // Wave CDM-9G-1: Opt-in vertical GR fusion (prep in-place r_io + fused 128-CTA finish_up).
    // Default OFF ("0"): S80 same-binary A/B proved "1" regressed -1.3%..-6.1% across all 8 cases
    // due to 128-CTA redundant full-row reduction and 31->45 VGPR tier drop vs 22V lo_quant + 20-31V up_128cta.
    // Strictly fail-closed on invalid values (only unset, "0", or "1" allowed).
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return false;
#endif
        }
        if (v[0] == '0' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            (void)imma_rocm_u8_gr_fuse_finish_enabled();
#endif
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return true;
#endif
        }
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    // Wave X3-A: Decouple in-place r_io update inside 8-CTA gr_prep from gr_fuse_finish.
    // Default ON ("1" or unset): gr_prep already holds updated r_io in registers, so writing r_io
    // in place skips comb_buf write (DO_MOE) and switches downstream 128-CTA up / 32x256 finish_up
    // to UPDATE_R=false (-6.05 MB/beat r_io traffic & -42x prev_inj sigmoid on GPU0). Fail-closed.
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_ROCM_GR_PREP_DEDUP_MOE (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26386) [inline + strip gr_prep_dedup_moe/256 branches] ===
            static const bool gr_prep_dedup_moe = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_GR_PREP_DEDUP_MOE");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_PREP_DEDUP_MOE=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool gr_prep_dedup_256 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_GR_PREP_DEDUP_256");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_PREP_DEDUP_256=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            if (inplace_r_in_prep) {
                if (gr_prep_dedup_moe && comb_buf) {
                    if (gr_prep_dedup_256) {
                        imma_gr_moe_combine_only_kernel<256><<<dim3(8u, unsigned(rows)), 256, 0, s>>>(
                            moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
                    } else {
                        imma_gr_moe_combine_only_kernel<<<dim3(4u, unsigned(rows)), 64, 0, s>>>(
                            moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
                    }
                    launch_prep(std::false_type{}, std::true_type{}, std::true_type{},
                                comb_buf, nullptr, nullptr, nullptr, nullptr, moe_combine->inject, nullptr, 0);
                } else {
                    launch_prep(std::true_type{}, std::false_type{}, std::true_type{},
                                nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                                moe_combine->w, moe_combine->inject, nullptr, moe_combine->n_used);
                }

// === HERD_ROCM_GR_PREP_DEDUP_256 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26386) [inline + strip gr_prep_dedup_moe/256 branches] ===
            static const bool gr_prep_dedup_moe = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_GR_PREP_DEDUP_MOE");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_PREP_DEDUP_MOE=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            static const bool gr_prep_dedup_256 = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_GR_PREP_DEDUP_256");
                if (!v || v[0] == 0) return false;
                if (v[0] == 48 && v[1] == 0) return false;
                if (v[0] == 49 && v[1] == 0) return true;
                fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_PREP_DEDUP_256=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            if (inplace_r_in_prep) {
                if (gr_prep_dedup_moe && comb_buf) {
                    if (gr_prep_dedup_256) {
                        imma_gr_moe_combine_only_kernel<256><<<dim3(8u, unsigned(rows)), 256, 0, s>>>(
                            moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
                    } else {
                        imma_gr_moe_combine_only_kernel<<<dim3(4u, unsigned(rows)), 64, 0, s>>>(
                            moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
                    }
                    launch_prep(std::false_type{}, std::true_type{}, std::true_type{},
                                comb_buf, nullptr, nullptr, nullptr, nullptr, moe_combine->inject, nullptr, 0);
                } else {
                    launch_prep(std::true_type{}, std::false_type{}, std::true_type{},
                                nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d,
                                moe_combine->w, moe_combine->inject, nullptr, moe_combine->n_used);
                }

// === HERD_ROCM_GR_DOWN_FULLSMEM (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26463) [inline] ===
                static const bool gr_down_fullsmem = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_FULLSMEM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_FULLSMEM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                static const bool gr_down_splitsm = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_SPLITSM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_SPLITSM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_GR_DOWN_SPLITSM (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26463) [inline] ===
                static const bool gr_down_fullsmem = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_FULLSMEM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_FULLSMEM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                static const bool gr_down_splitsm = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_SPLITSM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_SPLITSM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();

// === HERD_ROCM_GR_DOWN_U2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26489) [inline + strip gr_down_u2 & gr_down_pf_meta branches] ===
                        static const bool gr_down_u2 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_U2");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_U2=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_down_pf_meta = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_PF_META");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_PF_META=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_down_epi64 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_EPI64");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_EPI64=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_down_u2) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, true, false><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else if (gr_down_pf_meta) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, false, true><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else
                        if (gr_down_epi64) { // Only after U2/PF_META are off (PF prefetch is tid<16-only).

// === HERD_ROCM_GR_DOWN_PF_META (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26489) [inline + strip gr_down_u2 & gr_down_pf_meta branches] ===
                        static const bool gr_down_u2 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_U2");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_U2=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_down_pf_meta = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_PF_META");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_PF_META=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_down_epi64 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_EPI64");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_EPI64=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_down_u2) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, true, false><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else if (gr_down_pf_meta) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, false, true><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else
                        if (gr_down_epi64) { // Only after U2/PF_META are off (PF prefetch is tid<16-only).

// === HERD_ROCM_GR_DOWN_EPI64 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26489) [inline + strip gr_down_u2 & gr_down_pf_meta branches] ===
                        static const bool gr_down_u2 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_U2");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_U2=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_down_pf_meta = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_PF_META");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_PF_META=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_down_epi64 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_DOWN_EPI64");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_EPI64=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_down_u2) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, true, false><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else if (gr_down_pf_meta) {
                            imma_gr_down_prequant_rN_kernel<4, false, true, true, false, true><<<dgrid, 256, 0, s>>>(
                                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                        } else
                        if (gr_down_epi64) { // Only after U2/PF_META are off (PF prefetch is tid<16-only).

// === HERD_ROCM_GR_DOWN_R2_FULLSMEM (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26553) [inline + strip gr_down_r2_fullsmem branch] ===
                static const bool gr_down_r2_fullsmem = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_R2_FULLSMEM");
                    if (!v || v[0] == 0) return false;
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_R2_FULLSMEM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                static const bool gr_down_r2_splitsm = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_SPLITSM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_SPLITSM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                if (gr_down_r2_fullsmem && rows == 2 && w_down.n_in == 8192) {
                    if (gr_down_r2_splitsm) {
                        imma_gr_down_prequant_rN_kernel<2, false, true, true><<<dgrid, 256, 0, s>>>(
                            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                    } else {
                        imma_gr_down_prequant_rN_kernel<2, false, true, false><<<dgrid, 256, 0, s>>>(
                            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                    }
                } else {
                    imma_gr_down_prequant_rN_kernel<2, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                }

// === HERD_ROCM_GR_DOWN_SPLITSM (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26553) [inline + strip gr_down_r2_fullsmem branch] ===
                static const bool gr_down_r2_fullsmem = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_R2_FULLSMEM");
                    if (!v || v[0] == 0) return false;
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_R2_FULLSMEM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                static const bool gr_down_r2_splitsm = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_GR_DOWN_SPLITSM");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_SPLITSM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                if (gr_down_r2_fullsmem && rows == 2 && w_down.n_in == 8192) {
                    if (gr_down_r2_splitsm) {
                        imma_gr_down_prequant_rN_kernel<2, false, true, true><<<dgrid, 256, 0, s>>>(
                            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                    } else {
                        imma_gr_down_prequant_rN_kernel<2, false, true, false><<<dgrid, 256, 0, s>>>(
                            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                    }
                } else {
                    imma_gr_down_prequant_rN_kernel<2, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
                }

// === HERD_MUSA_GR_UP_R4_FOR_R8 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26726) [inline] ===
    static const bool gr_up_r4_for_r8 = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_UP_R4_FOR_R8");
        return v && v[0] == '1';
    }();

// === HERD_ROCM_GR_FINISH_P1_PAR4 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26793) [inline + strip gr_finish_p2_pf4 & gr_finish_up_pf branches] ===
                        static const bool gr_finish_p1_par4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PAR4");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PAR4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_p2_pf4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P2_PF4");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P2_PF4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_pf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_PF");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_PF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_splitbuf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_SPLITBUF");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_SPLITBUF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_finish_p1_par4 && rows == 4 && hc_lr == 256) {
                            if (gr_finish_p2_pf4) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_pf) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_splitbuf) {

// === HERD_ROCM_GR_FINISH_P2_PF4 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26793) [inline + strip gr_finish_p2_pf4 & gr_finish_up_pf branches] ===
                        static const bool gr_finish_p1_par4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PAR4");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PAR4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_p2_pf4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P2_PF4");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P2_PF4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_pf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_PF");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_PF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_splitbuf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_SPLITBUF");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_SPLITBUF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_finish_p1_par4 && rows == 4 && hc_lr == 256) {
                            if (gr_finish_p2_pf4) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_pf) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_splitbuf) {

// === HERD_ROCM_GR_FINISH_UP_PF (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26793) [inline + strip gr_finish_p2_pf4 & gr_finish_up_pf branches] ===
                        static const bool gr_finish_p1_par4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PAR4");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PAR4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_p2_pf4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P2_PF4");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P2_PF4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_pf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_PF");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_PF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_splitbuf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_SPLITBUF");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_SPLITBUF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_finish_p1_par4 && rows == 4 && hc_lr == 256) {
                            if (gr_finish_p2_pf4) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_pf) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_splitbuf) {

// === HERD_ROCM_GR_FINISH_UP_SPLITBUF (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26793) [inline + strip gr_finish_p2_pf4 & gr_finish_up_pf branches] ===
                        static const bool gr_finish_p1_par4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PAR4");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PAR4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_p2_pf4 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P2_PF4");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P2_PF4=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_pf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_PF");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_PF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_up_splitbuf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_SPLITBUF");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_SPLITBUF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_finish_p1_par4 && rows == 4 && hc_lr == 256) {
                            if (gr_finish_p2_pf4) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_pf) {
                                imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else if (gr_finish_up_splitbuf) {

// === HERD_ROCM_GR_FINISH_DROP_B2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26843) [inline + strip gr_finish_drop_b2 branch] ===
                                static const bool gr_finish_drop_b2 = []() noexcept -> bool {
                                    const char* v = std::getenv("HERD_ROCM_GR_FINISH_DROP_B2");
                                    if (!v || v[0] == 0) return false;
                                    if (v[0] == 48 && v[1] == 0) return false;
                                    if (v[0] == 49 && v[1] == 0) return true;
                                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_DROP_B2=%s (expected 0 or 1)\n", v);
                                    std::abort();
                                }();
                                static const int gr_finish_p1_pf_split = []() noexcept -> int {
                                    const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PF_SPLIT");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                    if (!v || v[0] == 0) return 2;
#else
                                    if (!v || v[0] == 0) return 0;
#endif
                                    if (v[1] == 0 && (v[0] == 48 || v[0] == 49 || v[0] == 50)) return int(v[0] - 48);
                                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PF_SPLIT=%s (expected 0, 1 or 2)\n", v);
                                    std::abort();
                                }();
                                if (gr_finish_drop_b2) {
                                    imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, false, true, true><<<128u, 256, 0, s>>>(
                                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                } else if (gr_finish_p1_pf_split == 1) {

// === HERD_ROCM_GR_FINISH_P1_PF_SPLIT (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26843) [inline + strip gr_finish_drop_b2 branch] ===
                                static const bool gr_finish_drop_b2 = []() noexcept -> bool {
                                    const char* v = std::getenv("HERD_ROCM_GR_FINISH_DROP_B2");
                                    if (!v || v[0] == 0) return false;
                                    if (v[0] == 48 && v[1] == 0) return false;
                                    if (v[0] == 49 && v[1] == 0) return true;
                                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_DROP_B2=%s (expected 0 or 1)\n", v);
                                    std::abort();
                                }();
                                static const int gr_finish_p1_pf_split = []() noexcept -> int {
                                    const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PF_SPLIT");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                    if (!v || v[0] == 0) return 2;
#else
                                    if (!v || v[0] == 0) return 0;
#endif
                                    if (v[1] == 0 && (v[0] == 48 || v[0] == 49 || v[0] == 50)) return int(v[0] - 48);
                                    fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PF_SPLIT=%s (expected 0, 1 or 2)\n", v);
                                    std::abort();
                                }();
                                if (gr_finish_drop_b2) {
                                    imma_gr_finish_up_128cta_rN_kernel<4, false, false, true, false, false, true, true><<<128u, 256, 0, s>>>(
                                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                                } else if (gr_finish_p1_pf_split == 1) {

// === HERD_ROCM_GR_FINISH_P2_PF_META (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26871) [inline] ===
                                    static const bool gr_finish_p2_pf_meta = []() noexcept -> bool {
                                        const char* v = std::getenv("HERD_ROCM_GR_FINISH_P2_PF_META");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                                        if (!v || v[0] == 0) return true;
#else
                                        if (!v || v[0] == 0) return false;
#endif
                                        if (v[0] == 48 && v[1] == 0) return false;
                                        if (v[0] == 49 && v[1] == 0) return true;
                                        fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P2_PF_META=%s (expected 0 or 1)\n", v);
                                        std::abort();
                                    }();

// === HERD_ROCM_GR_FINISH_P1_PAR2 (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:26925) [inline + strip gr_finish_p1_par2 branch] ===
                        static const bool gr_finish_p1_par2 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PAR2");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PAR2=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_r2_splitbuf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_SPLITBUF");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_SPLITBUF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_finish_p1_par2 && rows == 2 && hc_lr == 256) {
                            if (gr_finish_r2_splitbuf) {
                                imma_gr_finish_up_128cta_rN_kernel<2, false, false, true, false, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else {
                                imma_gr_finish_up_128cta_rN_kernel<2, false, false, true, false, false, false><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            }
                        } else {
                            imma_gr_finish_up_128cta_rN_kernel<2, false, false><<<128u, 256, 0, s>>>(
                                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                        }

// === HERD_ROCM_GR_FINISH_UP_SPLITBUF (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:26925) [inline + strip gr_finish_p1_par2 branch] ===
                        static const bool gr_finish_p1_par2 = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_P1_PAR2");
                            if (!v || v[0] == 0) return false;
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_P1_PAR2=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        static const bool gr_finish_r2_splitbuf = []() noexcept -> bool {
                            const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_SPLITBUF");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                            if (!v || v[0] == 0) return true;
#else
                            if (!v || v[0] == 0) return false;
#endif
                            if (v[0] == 48 && v[1] == 0) return false;
                            if (v[0] == 49 && v[1] == 0) return true;
                            fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_FINISH_UP_SPLITBUF=%s (expected 0 or 1)\n", v);
                            std::abort();
                        }();
                        if (gr_finish_p1_par2 && rows == 2 && hc_lr == 256) {
                            if (gr_finish_r2_splitbuf) {
                                imma_gr_finish_up_128cta_rN_kernel<2, false, false, true, false, false, true><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            } else {
                                imma_gr_finish_up_128cta_rN_kernel<2, false, false, true, false, false, false><<<128u, 256, 0, s>>>(
                                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                            }
                        } else {
                            imma_gr_finish_up_128cta_rN_kernel<2, false, false><<<128u, 256, 0, s>>>(
                                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                        }

// === HERD_MUSA_GR_SHARE_WEIGHTS (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:28459) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1;
    }();
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    if (!share_weights || gr_fast_mode != 1 || gr_fuse_finish) return false;

// === HERD_MUSA_GR_FAST (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:28459) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1;
    }();
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    if (!share_weights || gr_fast_mode != 1 || gr_fuse_finish) return false;

// === HERD_MUSA_GR_FUSE_FINISH (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:28459) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1;
    }();
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    if (!share_weights || gr_fast_mode != 1 || gr_fuse_finish) return false;

// === HERD_MUSA_GR_INPLACE_R (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:28459) [inline] ===
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1;
    }();
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    if (!share_weights || gr_fast_mode != 1 || gr_fuse_finish) return false;

// === HERD_MUSA_GR_SHARE_WEIGHTS (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:29313) [inline] ===
    const char* share_v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
    if (share_v && share_v[0] == '0') return false;
    const char* fast_v = std::getenv("HERD_MUSA_GR_FAST");
    if (fast_v && (fast_v[0] == '0' || fast_v[0] == '2' || fast_v[0] == '3')) return false;

    bool gr_inplace_r = true;
    if (const char* ir_v = std::getenv("HERD_MUSA_GR_INPLACE_R")) {
        if (ir_v[0] == '1' && ir_v[1] == '\0') gr_inplace_r = true;
        else if (ir_v[0] == '0' && ir_v[1] == '\0') gr_inplace_r = false;
        else {
            std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", ir_v);
            std::abort();
        }
    }

// === HERD_MUSA_GR_FAST (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/imma_repack.hip:29313) [inline] ===
    const char* share_v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
    if (share_v && share_v[0] == '0') return false;
    const char* fast_v = std::getenv("HERD_MUSA_GR_FAST");
    if (fast_v && (fast_v[0] == '0' || fast_v[0] == '2' || fast_v[0] == '3')) return false;

    bool gr_inplace_r = true;
    if (const char* ir_v = std::getenv("HERD_MUSA_GR_INPLACE_R")) {
        if (ir_v[0] == '1' && ir_v[1] == '\0') gr_inplace_r = true;
        else if (ir_v[0] == '0' && ir_v[1] == '\0') gr_inplace_r = false;
        else {
            std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", ir_v);
            std::abort();
        }
    }

// === HERD_MUSA_GR_INPLACE_R (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:29313) [inline] ===
    const char* share_v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
    if (share_v && share_v[0] == '0') return false;
    const char* fast_v = std::getenv("HERD_MUSA_GR_FAST");
    if (fast_v && (fast_v[0] == '0' || fast_v[0] == '2' || fast_v[0] == '3')) return false;

    bool gr_inplace_r = true;
    if (const char* ir_v = std::getenv("HERD_MUSA_GR_INPLACE_R")) {
        if (ir_v[0] == '1' && ir_v[1] == '\0') gr_inplace_r = true;
        else if (ir_v[0] == '0' && ir_v[1] == '\0') gr_inplace_r = false;
        else {
            std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", ir_v);
            std::abort();
        }
    }

// === HERD_MUSA_MIXED_U8_FIRST (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:29514) [inline + fold u8_first=true] ===
    static const bool u8_first = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");
        return !v || v[0] != '0';
    }();
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    if (u8_first) {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    } else {
        for (int i = 0; i < count; ++i) { om[i] = mats[i]; oy[i] = ys[i]; onb[i] = nb[i]; }
    }

// === HERD_MUSA_MIXED_U8_FIRST (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/imma_repack.hip:29670) [inline + fold u8_first=true] ===
    static const bool u8_first = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");
        return !v || v[0] != '0';
    }();
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    if (u8_first) {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    } else {
        for (int i = 0; i < count; ++i) { om[i] = mats[i]; oy[i] = ys[i]; onb[i] = nb[i]; }
    }

// === HERD_ROCM_U8_FW256_Q2048_FULLSMEM (STRIP_LOSER_OFF, features/grouped-moe/src/imma_repack.hip:30859) [inline + strip u8_fw256_fs_on branch] ===
                static const bool u8_fw256_fs_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_U8_FW256_Q2048_FULLSMEM");
                    if (!v || (v[0] == 48 && v[1] == 0)) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW256_Q2048_FULLSMEM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                static const bool u8_fw256_sn8_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_U8_FW256_SN8");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW256_SN8=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                if (u8_fw256_sn8_on && n_pad == 64) {
                    imma_u8_c64_fw256_inline_q2048_r4_sn8_sk8_kernel<<<unsigned(n_pad >> 3), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                } else if (u8_fw256_fs_on) {
                    imma_u8_c64_fw256_inline_q2048_r4_fullsmem_kernel<<<unsigned(n_pad >> 6), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                } else {
                    imma_u8_c64_fw256_inline_q2048_rN_kernel<4><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                }

// === HERD_ROCM_U8_FW256_SN8 (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/imma_repack.hip:30859) [inline + strip u8_fw256_fs_on branch] ===
                static const bool u8_fw256_fs_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_U8_FW256_Q2048_FULLSMEM");
                    if (!v || (v[0] == 48 && v[1] == 0)) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW256_Q2048_FULLSMEM=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                static const bool u8_fw256_sn8_on = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_ROCM_U8_FW256_SN8");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    if (!v || v[0] == 0) return true;
#else
                    if (!v || v[0] == 0) return false;
#endif
                    if (v[0] == 48 && v[1] == 0) return false;
                    if (v[0] == 49 && v[1] == 0) return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_FW256_SN8=%s (expected 0 or 1)\n", v);
                    std::abort();
                }();
                if (u8_fw256_sn8_on && n_pad == 64) {
                    imma_u8_c64_fw256_inline_q2048_r4_sn8_sk8_kernel<<<unsigned(n_pad >> 3), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                } else if (u8_fw256_fs_on) {
                    imma_u8_c64_fw256_inline_q2048_r4_fullsmem_kernel<<<unsigned(n_pad >> 6), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                } else {
                    imma_u8_c64_fw256_inline_q2048_rN_kernel<4><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                        w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
                }
