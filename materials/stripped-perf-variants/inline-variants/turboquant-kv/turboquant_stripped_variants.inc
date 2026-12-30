// =============================================================================
// PolyStrataHerd Wave 3B — Verbatim Archive of Stripped/Collapsed Variants
// Subsystem: features/turboquant-kv/ (devops-turboquant-kv)
// Purpose: Lossless preservation of all stripped loser branches, parsers,
//          dead static/global kernels, and consolidated alias plumbing.
//          NOT compiled into production targets.
// =============================================================================
#if 0

// === HERD_B1_VMM_MOVE, HERD_ROCM_B1_VMM_MOVE (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/include/b1_vmm_lease.hpp:56-76) ===
// Note: Collapsed to unconditional enabled_by_env() == true.
inline int parse_bool_env_strict(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return -1;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '0' && v[1] == '\0') return 0;
    std::fprintf(stderr,
                 "[herd] turboquant-kv: invalid %s='%s' (expected 0|1); refusing to guess\n",
                 name, v);
    std::abort();
}

inline bool enabled_by_env() noexcept {
    static const bool on = []() noexcept -> bool {
        const int b1 = parse_bool_env_strict("HERD_B1_VMM_MOVE");
        const int rocm = parse_bool_env_strict("HERD_ROCM_B1_VMM_MOVE");
        if (b1 >= 0) return b1 == 1;
        if (rocm >= 0) return rocm == 1;
        return true;
    }();
    return on;
}


// === HERD_BFLA_RD_COMP, HERD_BFLA_RD_TAU (STRIP_LOSER_OFF / CASCADE_STRIP_OFF, features/turboquant-kv/src/bfla_prefill.hip:679-692) ===
// Note: Collapsed eff_ratio=cfg.ratio and tile.min_mass=0.98f.
    const double eff_ratio = cfg.rd_comp
        ? double(cfg.ratio) * (0.5 + 0.5 * double(cfg.rd_tau))
        : double(cfg.ratio);
    const int budget = std::min(anchor, std::max(cfg.min_keys,
        std::min(kMaxKeys, int(std::ceil(eff_ratio * anchor)))));
    tile.sink = std::min(cfg.sink_blocks, blocks);
    tile.recent = std::max(tile.sink, prefix - cfg.recent_blocks);
    tile.selected = std::max(tile.sink + blocks - tile.recent, (budget + kBlockSize - 1) / kBlockSize);
    if (tile.selected * 100 >= blocks * cfg.dense_pct) return false;
    tile.prefix = prefix;
    tile.padded = 1;
    while (tile.padded < blocks) tile.padded *= 2;
    tile.min_mass = cfg.rd_comp ? cfg.rd_tau : 0.98f;
    return true;


// === HERD_BFLA_RD_COMP, HERD_BFLA_RD_TAU (STRIP_LOSER_OFF / CASCADE_STRIP_OFF, features/turboquant-kv/src/bfla_prefill.hip:739-740) ===
// Note: Removed softopt_proto parser calls.
    c.rd_comp = herd::softopt_proto::parse_env_bool_onoff_failclosed("HERD_BFLA_RD_COMP");
    c.rd_tau = herd::softopt_proto::parse_env_tau_failclosed("HERD_BFLA_RD_TAU", c.rd_tau);


// === HERD_BFLA_RD_COMP (STRIP_LOSER_OFF, features/turboquant-kv/src/bfla_prefill.hip:944-947) ===
// Note: Collapsed || cfg.rd_comp out of adaptive tile guard.
    if (prompt_end > 65536 - kBlockSize || cfg.rd_comp) {
        const int minimum = std::min<int64_t>(tile.selected, (cfg.min_keys + int64_t(kBlockSize) - 1) / kBlockSize);
        tile.adaptive = std::max(minimum, tile.selected * 3 / 4);
    }


// === HERD_MUSA_IMMA_ATTN (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/gemm_saw4.cuh:625-636) ===
// Note: Promoted IMMA attention keys kernel to unconditional ON under __MUSA_BUILD__.
#if defined(__MUSA_BUILD__)
    static const bool imma_attn_on = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_ATTN");
        return !(v && v[0] == '0');
    }();
    if (imma_attn_on && dim == 256 && !fallback_only && !count && (ldb % 4 == 0) &&
        ((reinterpret_cast<std::uintptr_t>(qg32) & 15u) == 0)) {
        const dim3 igrid((cols + 63) / 64, (m + 63) / 64, kv_heads);
        saw4_prefill_detail::gemm_saw4_keys_imma_musa_kernel<<<igrid, 512, 0, stream>>>(a);
        return;
    }
#endif


// === STRATA_VMM_SETTLE (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/vmm_kv_plane.hip:104-110) ===
// Note: Promoted ROCm KFD/TLB VMM settle to unconditional ON.
#if !defined(_WIN32) && !(defined(__CUDACC__) && !defined(__HIPCC__))
    static const bool settle_off = []() noexcept {
        const char* v = std::getenv("STRATA_VMM_SETTLE");
        return v != nullptr && v[0] == '0';
    }();
    if (settle_off) return;



// === HERD_HACHI_EB_RATIO (CONSOLIDATE_ALIAS, features/turboquant-kv/src/hachi_attention.hip:3899-3901) ===
// Note: Consolidated legacy alias HERD_HACHI_EB_RATIO into canonical HERD_HACHI_EB_KEEP.
    const char* keep = std::getenv("HERD_HACHI_EB_KEEP");
    cfg.eb_keep_ratio = parse_float_env(keep && *keep ? "HERD_HACHI_EB_KEEP" : "HERD_HACHI_EB_RATIO",
                                        cfg.eb_keep_ratio, 0.0f, 1.0f);


// === HERD_MUSA_QSA_SCORE_2BAR (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/saw4.hip:2099-2108) ===
// Note: Promoted 64-thread 2-barrier 2-row QSA scorer to unconditional ON.
inline bool q4_qsa_score_2bar_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_QSA_SCORE_2BAR");
    if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-musa] invalid HERD_MUSA_QSA_SCORE_2BAR='%s' "
                 "(expected 0|1); refusing to guess\n",
                 v);
    std::abort();
}


// === HERD_MUSA_QSA_SCORE_2BAR (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/saw4.hip:3095-3109) ===
// Note: Removed non-2bar fallback launch branch.
        const unsigned gy = unsigned((rows + 1) / 2);
        if (q4_qsa_score_2bar_enabled()) {
            const unsigned gx2 = unsigned((max_blocks + 1) / 2);
            hipLaunchKernelGGL(q4_qsa_score_r2_64t_2bar_musa_kernel,
                               dim3(gx2, gy), dim3(64), 0,
                               reinterpret_cast<hipStream_t>(stream),
                               idx_q, idx_pool, score, score_stride, max_blocks,
                               idx_block, static_cast<long long>(pos), rows, at);
        } else {
            hipLaunchKernelGGL(q4_qsa_score_r2_musa_kernel,
                               dim3(gx, gy), dim3(256), 0,
                               reinterpret_cast<hipStream_t>(stream),
                               idx_q, idx_pool, score, score_stride, max_blocks,
                               idx_block, static_cast<long long>(pos), rows, at);
        }


// === HERD_ROCM_QSA_TOPK_PAR (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/saw4.hip:4013-4023) ===
// Note: Promoted parallel top-k radix select to unconditional ON.
static bool topk_par_enabled() {
    static const bool on = []() -> bool {
        const char* v = std::getenv("HERD_ROCM_QSA_TOPK_PAR");
        if (!v || !*v || std::strcmp(v, "1") == 0) return true;
        if (std::strcmp(v, "0") == 0) return false;
        std::fprintf(stderr,
                     "[herd] turboquant-kv: invalid HERD_ROCM_QSA_TOPK_PAR='%s' (expected 0|1)\n", v);
        std::abort();
    }();
    return on;
}


// === HERD_BFLA_RD_COMP (STRIP_LOSER_OFF, features/turboquant-kv/src/seams.cpp:2151-2158) ===
// Note: Removed dead RD-comp trace log.
            if (cfg.rd_comp) {
                static std::atomic<bool> rd_traced{false};
                if (bfla_trace() && !rd_traced.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr,
                                 "[herd] turboquant-kv: BFLA RD-comp gate active tau=%.4f\n",
                                 cfg.rd_tau);
                }
            }


// === HERD_SAW_K6V2, HERD_GDN_INT8_EF_MP, HERD_BFLA_RD_COMP (STRIP_LOSER_OFF, features/turboquant-kv/src/seams.cpp:2618-2654) ===
// Note: Removed retired SoftOpt / K6V2 / GDN_INT8_EF_MP / BFLA_RD_COMP preflight checks.
    // Isolated 3-gate prototype switches (default OFF, fail-closed on invalid values).
    // Parse only the switches owned by this preflight; bfla_cfg() is the single
    // source for HERD_BFLA_RD_COMP/HERD_BFLA_RD_TAU above.
    const bool proto_k6v2 = herd::softopt_proto::parse_env_bool_failclosed("HERD_SAW_K6V2");
    (void)herd::softopt_proto::parse_env_bool_failclosed("HERD_GDN_INT8_EF_MP");
    if (proto_k6v2 && tq_kv() != TqKv::kSaw4K4V) {
        std::fprintf(stderr,
                     "[herd] turboquant-kv: HERD_SAW_K6V2=1 requires HERD_TQ_KV=saw4k4v\n");
        std::abort();
    }
    if (proto_k6v2 && fp16_kv) {
        std::fprintf(stderr,
                     "[herd] turboquant-kv: HERD_SAW_K6V2=1 is incompatible with HERD_ROCM_QSA_FP16_KV=1\n");
        std::abort();
    }
    if (proto_k6v2) {
        const auto k6v2_layout = herd::turbo_kv::describe(
            herd::turbo_kv::Format::saw_h128_k6v2_asym_g32_v1, 2, herd::turbo_kv::k6v2::kHeadDim);
        if (!k6v2_layout || k6v2_layout->planes.row_bytes() != herd::turbo_kv::k6v2::row_bytes(2)) {
            std::fprintf(stderr,
                         "[herd] turboquant-kv: K6V2 layout geometry mismatch (expected %zu B/row)\n",
                         herd::turbo_kv::k6v2::row_bytes(2));
            std::abort();
        }
        if (bfla_trace()) {
            std::fprintf(stderr,
                         "[herd] turboquant-kv: HERD_SAW_K6V2=1 independent plane %zu B/half %zu B/head %zu B/row\n",
                         herd::turbo_kv::k6v2::kHalfHeadBytes,
                         herd::turbo_kv::k6v2::kHeadBytes,
                         k6v2_layout->planes.row_bytes());
        }
    }
    if (bfla_cfg().rd_comp && !bfla_cfg().enabled) {
        std::fprintf(stderr,
                     "[herd] turboquant-kv: HERD_BFLA_RD_COMP=1 requires HERD_BFLA=1\n");
        std::abort();
    }


// === HERD_MUSA_QSA_SCORE_2BAR (MAKE_UNCONDITIONAL_ON (dead fallback kernel), features/turboquant-kv/src/saw4.hip:2013-2094) ===
// Note: Dead 256t 2-row scorer once HERD_MUSA_QSA_SCORE_2BAR is unconditionally ON
// 0-shfl 2-row shared idx_pool scorer for idx_dim == 128, idx_heads == 4 (halves idx_pool DRAM reads).
// Strictly convergent across all 256 threads (zero warp/block early return before __syncthreads).
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_r2_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                            float* __restrict__ score, int score_stride, int max_blocks,
                            int idx_block, long long pos, int rows,
                            const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[2][8][32]; // 2,048 B (+20 B base = 2,068 B <= 3,072 B cliff)
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const bool in_bounds = (b < max_blocks);

    const int t0 = int(blockIdx.y) * 2;
    const int t1 = t0 + 1;
    const bool has_t1 = (t1 < rows);
    const long long p_base = at ? at[0] : pos;
    const long long nv0 = (p_base + t0 + 1) / idx_block;
    const long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
    const bool v0 = in_bounds && (b < nv0);
    const bool v1 = in_bounds && has_t1 && (b < nv1);
    const bool need = (v0 || v1);

    const float4 k4 = need
        ? *reinterpret_cast<const float4*>(idx_pool + size_t(b) * 128u + size_t(lane) * 4u)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float* qt0 = idx_q + size_t(t0) * 512u;
    const float* qt1 = idx_q + size_t(t1) * 512u;

    // Wave X8-A: Preload all 4 heads per row before reduction barriers to overlap DRAM latency
    // and run lane 0 (row 0) / lane 1 (row 1) reductions in parallel (0 extra SMEM/barriers, 0-ULP).
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    if (v0) {
        const float4 q00 = *reinterpret_cast<const float4*>(qt0 + 0u   + size_t(lane) * 4u);
        const float4 q01 = *reinterpret_cast<const float4*>(qt0 + 128u + size_t(lane) * 4u);
        const float4 q02 = *reinterpret_cast<const float4*>(qt0 + 256u + size_t(lane) * 4u);
        const float4 q03 = *reinterpret_cast<const float4*>(qt0 + 384u + size_t(lane) * 4u);
        d0_0 = k4.x * q00.x + k4.y * q00.y + k4.z * q00.z + k4.w * q00.w;
        d0_1 = k4.x * q01.x + k4.y * q01.y + k4.z * q01.z + k4.w * q01.w;
        d0_2 = k4.x * q02.x + k4.y * q02.y + k4.z * q02.z + k4.w * q02.w;
        d0_3 = k4.x * q03.x + k4.y * q03.y + k4.z * q03.z + k4.w * q03.w;
    }
    if (v1) {
        const float4 q10 = *reinterpret_cast<const float4*>(qt1 + 0u   + size_t(lane) * 4u);
        const float4 q11 = *reinterpret_cast<const float4*>(qt1 + 128u + size_t(lane) * 4u);
        const float4 q12 = *reinterpret_cast<const float4*>(qt1 + 256u + size_t(lane) * 4u);
        const float4 q13 = *reinterpret_cast<const float4*>(qt1 + 384u + size_t(lane) * 4u);
        d1_0 = k4.x * q10.x + k4.y * q10.y + k4.z * q10.z + k4.w * q10.w;
        d1_1 = k4.x * q11.x + k4.y * q11.y + k4.z * q11.z + k4.w * q11.w;
        d1_2 = k4.x * q12.x + k4.y * q12.y + k4.z * q12.z + k4.w * q12.w;
        d1_3 = k4.x * q13.x + k4.y * q13.y + k4.z * q13.z + k4.w * q13.w;
    }

    float tot0 = 0.0f;
    float tot1 = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        s_red[0][warp][lane] = (h == 0) ? d0_0 : ((h == 1) ? d0_1 : ((h == 2) ? d0_2 : d0_3));
        s_red[1][warp][lane] = (h == 0) ? d1_0 : ((h == 1) ? d1_1 : ((h == 2) ? d1_2 : d1_3));
        __syncthreads();
        if (lane == 0 && v0) {
            const float r0 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[0][warp]);
            tot0 += (r0 > 0.0f ? r0 : 0.0f);
        }
        if (lane == 1 && v1) {
            const float r1 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[1][warp]);
            tot1 += (r1 > 0.0f ? r1 : 0.0f);
        }
        if (h + 1 < 4) __syncthreads();
    }

    if (in_bounds) {
        constexpr float inv_sqrt_d = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
        if (lane == 0) {
            score[size_t(t0) * size_t(score_stride) + size_t(b)] = v0 ? (tot0 * inv_sqrt_d) : -INFINITY;
        }
        if (lane == 1 && has_t1) {
            score[size_t(t1) * size_t(score_stride) + size_t(b)] = v1 ? (tot1 * inv_sqrt_d) : -INFINITY;
        }
    }
}


// === HERD_ROCM_QSA_SPLIT_STEP (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:80-98) ===
// Note: Original fp16_split_step_env with ROCm split-step override
static inline int fp16_split_step_env() {
    static const int step = []() -> int {
        const char* v = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
        v = std::getenv("HERD_ROCM_QSA_SPLIT_STEP");
        if (!v || !*v) v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
#else
        v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
#endif
        if (!v || !*v) return 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 0;
        if (parsed < 16) return 16;
        if (parsed > 4096) return 4096;
        return int(parsed);
    }();
    return step;
}


// === HERD_MUSA_QSA_SEQS_STEP64, HERD_MUSA_QSA_FP16_SEQS8, HERD_MUSA_QSA_FP16_SCAN_2CTA, HERD_MUSA_QSA_FP16_WAVE_CAP, HERD_MUSA_QSA_FP16_DIRECT1_MAX, HERD_ROCM_QSA_FP16_DIRECT1_MAX (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:100-215) ===
// Note: Stripped QSA FP16 opt-in env parsers
// Wave X32-C/X33-G: Fail-closed toggle enabling step-64 split-K for high-batch multi-seq QSA (seq_count >= 8, e.g. B=16).
// Physical wave boundary on mp_21 (128 CTA/wave, 2 kv_heads): seq_count<=7 fits in 1 wave at step-32 (2*9*7=126<=128),
// whereas seq_count>=8 spills into a 2nd tail wave (2*9*8=144>128 -> step-64 gives 80 CTA, 1 full wave).
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts): dual-S80 A/B (Wave X33-G) showed step-64 changes
// the split-K reduction tree and breaks strict 0-ULP token parity while step-32 is also faster end-to-end (321.2 vs 305.7 tok/s).
static inline bool fp16_seqs_step64_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SEQS_STEP64");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_SEQS_STEP64='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X35-A: Fail-closed opt-in toggle enabling 8-seq merged QSA scan+merge (count > 4, e.g. B=16 seqs.n=8).
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts): S80 mp_21 ELF measured SH=258/280
// (vs seqs4 SH=127/134), halving scalar-register occupancy (+0.09 ms on 5xQSA); retained fail-closed opt-in.
static inline bool fp16_seqs8_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_SEQS8");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_FP16_SEQS8='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X41-A: Fail-closed opt-in toggle to launch 2-CTA/MP (__launch_bounds__(128, 2))
// ov_fp16_seqs4_scan_2cta_kernel for heterogeneous-batch A/B and residency fallback.
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts).
static bool qsa_fp16_scan_2cta_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_SCAN_2CTA");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_FP16_SCAN_2CTA='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X63 D2-2: Fail-closed opt-in toggle to cap split-K count to 1 full mp_21 wave (128 CTAs)
// for dense rows=2/3/4 decode when step-32 spills <= 0.5 wave past 128 CTAs and per-split keys <= 64.
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts) to preserve strict 0-ULP parity
// against rows=1 until dual-S80 A/B confirms net speedup.
static inline bool fp16_wave_cap_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_WAVE_CAP");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_FP16_WAVE_CAP='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X11-B: Fail-closed threshold for 1-CTA/Q-head 128T half2 0-Split-K + inline PerHead128 kernel.
// unset/""/"0" -> 0 (disabled); strict base-10 integer in [64, 2048] -> enabled up to max_room <= max_keys;
// any invalid value prints to stderr and calls std::abort().
static inline int fp16_direct1_max_env() {
    static const int max_keys = []() -> int {
        const char* env_name = "HERD_MUSA_QSA_FP16_DIRECT1_MAX";
        const char* v = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
        v = std::getenv("HERD_ROCM_QSA_FP16_DIRECT1_MAX");
        if (v && *v) {
            env_name = "HERD_ROCM_QSA_FP16_DIRECT1_MAX";
        } else {
            v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");
        }
#else
        v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");
#endif
        if (!v || !*v) return 0;
        if (v[0] == '0' && v[1] == '\0') return 0;
        bool ok = (v[0] >= '1' && v[0] <= '9');
        long parsed = 0;
        if (ok) {
            for (const char* p = v; *p; ++p) {
                if (*p < '0' || *p > '9') {
                    ok = false;
                    break;
                }
                parsed = parsed * 10L + long(*p - '0');
                if (parsed > 2048L) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok && parsed >= 64 && parsed <= 2048) {
            return int(parsed);
        }
        std::fprintf(stderr,
                     "QSA-FP16: invalid %s='%s' (expected 0 or [64..2048])\n",
                     env_name, v);
        std::abort();
    }();
    return max_keys;
}



// === HERD_MUSA_QSA_SIBLING_TREE (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:966-1045) ===
// Note: q4_prep_fp16_sibling_tree_musa_kernel
template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_sibling_tree_musa_kernel(const float* __restrict__ qg,
                                      const float* __restrict__ kraw,
                                      const float* __restrict__ vraw,
                                      const float* __restrict__ q_norm,
                                      const float* __restrict__ k_norm,
                                      float* __restrict__ q_out,
                                      uint16_t* __restrict__ k_fp16,
                                      uint16_t* __restrict__ v_fp16,
                                      const float* __restrict__ idx_kraw,
                                      const float* __restrict__ idx_k_norm,
                                      float* __restrict__ idx_raw_ring,
                                      float* __restrict__ idx_pool,
                                      int idx_block,
                                      int n_rot,
                                      float theta_scale,
                                      long long base_pos,
                                      long long base_turn,
                                      float eps,
                                      const long long* __restrict__ at,
                                      const float* __restrict__ idx_qraw,
                                      const float* __restrict__ idx_q_norm,
                                      float* __restrict__ idx_q_out,
                                      int idx_heads) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const long long base_slot = at ? at[0] : base_pos;
    const long long base_trn = at ? at[1] : base_turn;
    const long long p = base_slot + static_cast<long long>(r);
    const long long trn = (r == 0) ? base_trn : (base_trn + 1LL);
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg + size_t(r) * kQgStride, nullptr, nullptr, q_norm, nullptr,
            q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
            nullptr, k_norm, nullptr, k_fp16, v_fp16,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        if (r == 0) {
            q4_prep_fp16_body<3, N_HEAD, N_KV>(
                sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                idx_kraw, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool,
                idx_block, n_rot, theta_scale, base_slot, base_slot, base_trn, eps);
        } else if (idx_raw_ring && idx_block <= (kIdxRing - 4)) {
            const int itid = fp16_fresh_tid();
            if (itid < kIdxDim) {
                const long long dst_slot = base_slot + static_cast<long long>(r);
                idx_raw_ring[size_t(dst_slot & (kIdxRing - 1)) * kIdxDim + size_t(itid)] =
                    idx_kraw[size_t(r) * kIdxDim + size_t(itid)];
            }
        }
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        const size_t iq_stride = size_t(idx_heads) * kIdxDim;
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            idx_qraw + size_t(r) * iq_stride, idx_q_norm,
            idx_q_out + size_t(r) * iq_stride, blk - idx_q_base);
    }
}


// === HERD_MUSA_QSA_SIBLING_TREE (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:1271-1387) ===
// Note: store_fp16_sibling_tree_musa_kernel + compact_kv_fp16_sibling_tree_musa_kernel
__global__ void __launch_bounds__(256, 4)
store_fp16_sibling_tree_musa_kernel(const float* __restrict__ k_in,
                                    const float* __restrict__ v_in,
                                    uint16_t* __restrict__ k_fp16,
                                    uint16_t* __restrict__ v_fp16,
                                    int width,
                                    long long base_pos,
                                    const long long* __restrict__ at,
                                    const long long* __restrict__ kv_slots) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < width) {
        const int r = int(blockIdx.y);
        const long long base_slot = at ? at[0] : base_pos;
        const long long dst_pos = kv_slots ? kv_slots[r] : (base_slot + static_cast<long long>(r));
        if (dst_pos < 0) HERD_GPU_TRAP();
        const size_t src_off = size_t(r) * size_t(width) + size_t(idx);
        const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(idx);
        k_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(k_in[src_off])));
        v_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[src_off])));
    }
#if defined(__MUSA_ARCH__)
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

__global__ void __launch_bounds__(256, 4)
compact_kv_fp16_sibling_tree_musa_kernel(Fp16SiblingCompactArgs args,
                                         int width,
                                         long long base_pos,
                                         long long dst_turn,
                                         int hit_branch,
                                         int n_rot,
                                         float theta_scale,
                                         float eps) {
    __shared__ float sm_sv[kIdxDim];
    __shared__ float sm_sw[4];

    const int lay = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (lay < args.n_layers) {
        const long long src_pos = base_pos + static_cast<long long>(hit_branch);
        const long long dst_pos = base_pos + 1LL;
        if (hit_branch >= 2) {
            uint16_t* const k_base = args.k_fp16[lay];
            uint16_t* const v_base = args.v_fp16[lay];
            if (k_base && v_base) {
#pragma unroll 1
                for (int i = tid; i < width; i += 256) {
                    const size_t src_off = size_t(src_pos) * size_t(width) + size_t(i);
                    const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(i);
                    k_base[dst_off] = k_base[src_off];
                    v_base[dst_off] = v_base[src_off];
                }
            }
        }

        const int idx_block = args.idx_block[lay];
        float* const idx_raw_ring = args.idx_raw_ring[lay];
        float* const idx_pool = args.idx_pool[lay];
        if (hit_branch >= 2 && idx_block > 0 && idx_raw_ring != nullptr && tid < kIdxDim) {
            const size_t src_ring = size_t(src_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid);
            const size_t dst_ring = size_t(dst_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid);
            idx_raw_ring[dst_ring] = idx_raw_ring[src_ring];
        }
        __syncthreads();

        if (idx_block > 0 && idx_raw_ring != nullptr && idx_pool != nullptr &&
            (dst_pos % idx_block == idx_block - 1)) {
            float m = 0.0f;
            if (tid < kIdxDim) {
                float sum = 0.0f;
#pragma unroll 1
                for (int k = 0; k < idx_block; ++k) {
                    const long long pk = dst_pos - static_cast<long long>(idx_block - 1 - k);
                    sum += idx_raw_ring[size_t(pk & (kIdxRing - 1)) * kIdxDim + size_t(tid)];
                }
                m = sum * (1.0f / float(idx_block));
                sm_sv[tid] = m * m;
            }
            __syncthreads();
#if defined(__HIP_PLATFORM_AMD__)
            const float wsum = fp16_hip_wave32_sum(m * m);
            if ((tid & 31) == 0 && tid < kIdxDim) {
                sm_sw[tid >> 5] = wsum;
            }
#else
            if ((tid & 31) == 0 && tid < kIdxDim) {
                sm_sw[tid >> 5] = fp16_reduce32_sum(&sm_sv[tid]);
            }
#endif
            __syncthreads();
            const float total_ss = (sm_sw[0] + sm_sw[1]) + (sm_sw[2] + sm_sw[3]);
            if (tid < kIdxDim) {
                const float inv = fp16_rsqrtf(total_ss * (1.0f / float(kIdxDim)) + eps);
                const float* const kn_ptr = args.idx_k_norm[lay];
                const float kn = kn_ptr ? kn_ptr[tid] : 1.0f;
                sm_sv[tid] = m * inv * kn;
            }
            __syncthreads();
            const long long blk_id = dst_pos / idx_block;
            float* const dst_pool = idx_pool + size_t(blk_id) * kIdxDim;
            const int half = n_rot >> 1;
            if (tid < half) {
                const long long turn_first = dst_turn - static_cast<long long>(idx_block - 1);
                const float theta = float(turn_first) * fp16_pow_pos_int(theta_scale, tid);
                float s, c;
                sincosf(theta, &s, &c);
                const float x0 = sm_sv[tid];
                const float x1 = sm_sv[tid + half];
                dst_pool[tid] = x0 * c - x1 * s;
                dst_pool[tid + half] = x0 * s + x1 * c;
            } else if (tid >= n_rot && tid < kIdxDim) {
                dst_pool[tid] = sm_sv[tid];
            }
        }
    }
}


// === HERD_MUSA_QSA_SIBLING_TREE (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:2645-2688) ===
// Note: ov_fp16_dense_sibling_tree_window_kernel
template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_dense_sibling_tree_window_kernel(const float* __restrict__ query,
                                         const uint16_t* __restrict__ k_fp16,
                                         const uint16_t* __restrict__ v_fp16,
                                         float* __restrict__ score,
                                         float* __restrict__ output,
                                         int heads,
                                         int kv_heads,
                                         long long base_pos,
                                         const long long* __restrict__ at,
                                         int room,
                                         int first_tok,
                                         int tokens,
                                         float scale,
                                         int splits,
                                         int rec_stride,
                                         const float* __restrict__ qg_gate,
                                         void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, t = 0;
    fp16_decode_split_outer_cta(kh, split, t);
    const int row_idx = first_tok + t;
    const long long base_slot = at ? at[0] : base_pos;
    const long long self_slot = base_slot + static_cast<long long>(row_idx);
    int n_keys = int(self_slot) + 1;
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<false, DirectSplit1, true>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        nullptr,
        qg_gate,
        ph128_out, tokens, row_idx,
        int(base_slot), int(self_slot));
}


// === HERD_MUSA_QSA_SIBLING_TREE (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:2732-2777) ===
// Note: ov_fp16_selected_sibling_tree_kernel
template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_selected_sibling_tree_kernel(const float* __restrict__ query,
                                     const uint16_t* __restrict__ k_fp16,
                                     const uint16_t* __restrict__ v_fp16,
                                     const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ counts,
                                     int capacity,
                                     long long base_pos,
                                     const long long* __restrict__ at,
                                     float* __restrict__ score,
                                     float* __restrict__ output,
                                     int heads,
                                     int kv_heads,
                                     int first_tok,
                                     int total_rows,
                                     float scale,
                                     int splits,
                                     int rec_stride,
                                     const float* __restrict__ qg_gate,
                                     void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, r = 0;
    fp16_decode_split_outer_cta(kh, split, r);
    const int row_idx = first_tok + r;
    const long long base_slot = at ? at[0] : base_pos;
    const long long self_slot = base_slot + static_cast<long long>(row_idx);
    int n_keys = counts ? counts[row_idx] : 0;
    if (n_keys > capacity) n_keys = capacity;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(r) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<true, DirectSplit1, true>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        ids + size_t(row_idx) * size_t(capacity),
        qg_gate,
        ph128_out, total_rows, row_idx,
        int(base_slot), int(self_slot));
}


// === HERD_MUSA_QSA_FP16_SCAN_2CTA (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:2861-2917) ===
// Note: ov_fp16_seqs4_scan_2cta_kernel
// gated by HERD_MUSA_QSA_FP16_SCAN_2CTA=1 for heterogeneous-batch A/B and residency fallback.
template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 2)
ov_fp16_seqs4_scan_2cta_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                               const float* q0, float* o0, const uint16_t* k0, const uint16_t* v0, const long long* at0,
                               float* sc0, int keys0, int sr0, int rc0, int tok0, int str0, int sp0,
                               const float* q1, float* o1, const uint16_t* k1, const uint16_t* v1, const long long* at1,
                               float* sc1, int keys1, int sr1, int rc1, int tok1, int str1, int sp1,
                               const float* q2, float* o2, const uint16_t* k2, const uint16_t* v2, const long long* at2,
                               float* sc2, int keys2, int sr2, int rc2, int tok2, int str2, int sp2,
                               const float* q3, float* o3, const uint16_t* k3, const uint16_t* v3, const long long* at3,
                               float* sc3, int keys3, int sr3, int rc3, int tok3, int str3, int sp3,
                               const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                               int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, z = 0;
    fp16_decode_split_outer_cta(kh, split, z);
    const int slot = z / max_tok;
    const int t = z - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = q0; float* out = o0; const uint16_t* kc = k0; const uint16_t* vc = v0;
    const long long* at = at0; float* sc = sc0;
    int keys = keys0, sr = sr0, rc = rc0, toks = tok0, stride = str0, splits = sp0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: q = q1; out = o1; kc = k1; vc = v1; at = at1; sc = sc1; keys = keys1; sr = sr1; rc = rc1; toks = tok1; stride = str1; splits = sp1; rb = rb1; break;
        case 2: q = q2; out = o2; kc = k2; vc = v2; at = at2; sc = sc2; keys = keys2; sr = sr2; rc = rc2; toks = tok2; stride = str2; splits = sp2; rb = rb2; break;
        default: q = q3; out = o3; kc = k3; vc = v3; at = at3; sc = sc3; keys = keys3; sr = sr3; rc = rc3; toks = tok3; stride = str3; splits = sp3; rb = rb3; break;
    }
    if (t >= toks || split >= splits) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_gate, ph128_out,
            ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}


// === HERD_MUSA_QSA_FP16_SEQS8 (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:2955-3116) ===
// Note: MUSA seqs8 args/scan/merge kernels
struct Fp16Seqs8ScanArgs {
    const float* q[8];
    float* out[8];
    const uint16_t* kc[8];
    const uint16_t* vc[8];
    const long long* at[8];
    float* sc[8];
    int keys[8], sr[8], rc[8], toks[8], stride[8], splits[8], rb[8];
};

struct Fp16Seqs8MergeArgs {
    float* out[8];
    const float* sc[8];
    int toks[8], stride[8], splits[8], rb[8];
};

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 4)
ov_fp16_seqs8_scan_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                          Fp16Seqs8ScanArgs args,
                          const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                          int ph128_total_rows) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, z = 0;
    fp16_decode_split_outer_cta(kh, split, z);
    const int slot = z / max_tok;
    const int t = z - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = args.q[0];
    float* out = args.out[0];
    const uint16_t* kc = args.kc[0];
    const uint16_t* vc = args.vc[0];
    const long long* at = args.at[0];
    float* sc = args.sc[0];
    int keys = args.keys[0], sr = args.sr[0], rc = args.rc[0];
    int toks = args.toks[0], stride = args.stride[0], splits = args.splits[0], rb = args.rb[0];
    switch (slot) {
        case 0: break;
        case 1:
            q = args.q[1]; out = args.out[1]; kc = args.kc[1]; vc = args.vc[1]; at = args.at[1]; sc = args.sc[1];
            keys = args.keys[1]; sr = args.sr[1]; rc = args.rc[1]; toks = args.toks[1];
            stride = args.stride[1]; splits = args.splits[1]; rb = args.rb[1];
            break;
        case 2:
            q = args.q[2]; out = args.out[2]; kc = args.kc[2]; vc = args.vc[2]; at = args.at[2]; sc = args.sc[2];
            keys = args.keys[2]; sr = args.sr[2]; rc = args.rc[2]; toks = args.toks[2];
            stride = args.stride[2]; splits = args.splits[2]; rb = args.rb[2];
            break;
        case 3:
            q = args.q[3]; out = args.out[3]; kc = args.kc[3]; vc = args.vc[3]; at = args.at[3]; sc = args.sc[3];
            keys = args.keys[3]; sr = args.sr[3]; rc = args.rc[3]; toks = args.toks[3];
            stride = args.stride[3]; splits = args.splits[3]; rb = args.rb[3];
            break;
        case 4:
            q = args.q[4]; out = args.out[4]; kc = args.kc[4]; vc = args.vc[4]; at = args.at[4]; sc = args.sc[4];
            keys = args.keys[4]; sr = args.sr[4]; rc = args.rc[4]; toks = args.toks[4];
            stride = args.stride[4]; splits = args.splits[4]; rb = args.rb[4];
            break;
        case 5:
            q = args.q[5]; out = args.out[5]; kc = args.kc[5]; vc = args.vc[5]; at = args.at[5]; sc = args.sc[5];
            keys = args.keys[5]; sr = args.sr[5]; rc = args.rc[5]; toks = args.toks[5];
            stride = args.stride[5]; splits = args.splits[5]; rb = args.rb[5];
            break;
        case 6:
            q = args.q[6]; out = args.out[6]; kc = args.kc[6]; vc = args.vc[6]; at = args.at[6]; sc = args.sc[6];
            keys = args.keys[6]; sr = args.sr[6]; rc = args.rc[6]; toks = args.toks[6];
            stride = args.stride[6]; splits = args.splits[6]; rb = args.rb[6];
            break;
        case 7:
            q = args.q[7]; out = args.out[7]; kc = args.kc[7]; vc = args.vc[7]; at = args.at[7]; sc = args.sc[7];
            keys = args.keys[7]; sr = args.sr[7]; rc = args.rc[7]; toks = args.toks[7];
            stride = args.stride[7]; splits = args.splits[7]; rb = args.rb[7];
            break;
        default: break;
    }
    if (t >= toks || split >= splits) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_gate, ph128_out,
            ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_seqs8_merge_kernel(int chunk, int max_tok, int heads,
                           Fp16Seqs8MergeArgs args,
                           const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                           int ph128_total_rows) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / max_tok;
    const int t = y - slot * max_tok;
    if (slot >= chunk) return;

    float* out = args.out[0];
    const float* sc = args.sc[0];
    int toks = args.toks[0], stride = args.stride[0], splits = args.splits[0], rb = args.rb[0];
    switch (slot) {
        case 0: break;
        case 1:
            out = args.out[1]; sc = args.sc[1]; toks = args.toks[1];
            stride = args.stride[1]; splits = args.splits[1]; rb = args.rb[1];
            break;
        case 2:
            out = args.out[2]; sc = args.sc[2]; toks = args.toks[2];
            stride = args.stride[2]; splits = args.splits[2]; rb = args.rb[2];
            break;
        case 3:
            out = args.out[3]; sc = args.sc[3]; toks = args.toks[3];
            stride = args.stride[3]; splits = args.splits[3]; rb = args.rb[3];
            break;
        case 4:
            out = args.out[4]; sc = args.sc[4]; toks = args.toks[4];
            stride = args.stride[4]; splits = args.splits[4]; rb = args.rb[4];
            break;
        case 5:
            out = args.out[5]; sc = args.sc[5]; toks = args.toks[5];
            stride = args.stride[5]; splits = args.splits[5]; rb = args.rb[5];
            break;
        case 6:
            out = args.out[6]; sc = args.sc[6]; toks = args.toks[6];
            stride = args.stride[6]; splits = args.splits[6]; rb = args.rb[6];
            break;
        case 7:
            out = args.out[7]; sc = args.sc[7]; toks = args.toks[7];
            stride = args.stride[7]; splits = args.splits[7]; rb = args.rb[7];
            break;
        default: break;
    }
    if (t >= toks) return;
    const int row_idx = rb + t;
    const float* rec_h = sc + (size_t(t) * size_t(heads) + size_t(head_idx)) * size_t(stride);
    float* out_h = out + (size_t(t) * size_t(heads) + size_t(head_idx)) * 256u;
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    const float* qg_h = do_ph128
        ? (qg_gate + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, do_ph128 ? ph128_out : nullptr,
                       heads, head_idx, do_ph128 ? ph128_total_rows : 0, row_idx);
}


// === HERD_MUSA_QSA_FP16_DIRECT1_MAX, HERD_ROCM_QSA_FP16_DIRECT1_MAX (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:3121-3485) ===
// Note: direct1_qhead core/dense/seqs4 kernels
__device__ __forceinline__ void ov_fp16_qhead_direct1_core(
    Fp16ScanSmem& sm,
    const float* __restrict__ q_head,
    const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc,
    float* __restrict__ out_head,
    int heads,
    int kv_heads,
    int head_idx,
    int n_keys,
    float scale,
    const float* __restrict__ qg_gate_base,
    void* __restrict__ ph128_out,
    int ph128_total_rows,
    int ph128_row_idx) {
    const int tid = int(threadIdx.x);
    const int gqa = heads / kv_heads;
    const int kh = (gqa == 8) ? (head_idx >> 3) : (head_idx / gqa);
    const float2 q_raw = reinterpret_cast<const float2*>(q_head)[tid];
    const float2 q_val = make_float2(q_raw.x * scale, q_raw.y * scale);
    float2 acc = make_float2(0.0f, 0.0f);

    if (tid == 0) {
        sm.s_ts[0] = make_float2(-INFINITY, 0.0f);
        sm.shrink[0] = 0.0f;
    }

    const size_t kv_step = size_t(kv_heads) * 128u;
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(kc);
    const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(vc);

#pragma unroll 1
    for (int t0 = 0; t0 < n_keys; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, n_keys - t0);
        const int n_quads = (n_tile + 3) >> 2;

        // K phase: 4-key ILP coalesced LDG.32 (half2), wave32 __shfl_xor on HIP.
#pragma unroll 1
        for (int q = 0; q < n_quads; ++q) {
            const int k0 = t0 + (q << 2);
            const int u_max = min(4, n_keys - k0);
            const size_t k_off = (size_t(k0) * size_t(kv_heads) + size_t(kh)) * 128u + size_t(tid);
#if !defined(__HIP_PLATFORM_AMD__)
            {
                const float2 kv0 = fp16_unpack_h2(k_u32[k_off]);
                sm.stage.k_phase.red[0][tid] = fmaf(q_val.x, kv0.x, q_val.y * kv0.y);
            }
            if (u_max > 1) {
                const float2 kv1 = fp16_unpack_h2(k_u32[k_off + kv_step]);
                sm.stage.k_phase.red[1][tid] = fmaf(q_val.x, kv1.x, q_val.y * kv1.y);
            }
            if (u_max > 2) {
                const float2 kv2 = fp16_unpack_h2(k_u32[k_off + 2u * kv_step]);
                sm.stage.k_phase.red[2][tid] = fmaf(q_val.x, kv2.x, q_val.y * kv2.y);
            }
            if (u_max > 3) {
                const float2 kv3 = fp16_unpack_h2(k_u32[k_off + 3u * kv_step]);
                sm.stage.k_phase.red[3][tid] = fmaf(q_val.x, kv3.x, q_val.y * kv3.y);
            }
            __syncthreads();
            if (tid < u_max) {
                const float* rrow = sm.stage.k_phase.red[tid];
                const float s0 = fp16_reduce32_sum(rrow + 0);
                const float s1 = fp16_reduce32_sum(rrow + 32);
                const float s2 = fp16_reduce32_sum(rrow + 64);
                const float s3 = fp16_reduce32_sum(rrow + 96);
                sm.weights[(q << 2) + tid][0] = (s0 + s1) + (s2 + s3);
            }
            if (q + 1 < n_quads) {
                __syncthreads();
            }
#else
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            {
                const float2 kv0 = fp16_unpack_h2(k_u32[k_off]);
                d0 = fmaf(q_val.x, kv0.x, q_val.y * kv0.y);
            }
            if (u_max > 1) {
                const float2 kv1 = fp16_unpack_h2(k_u32[k_off + kv_step]);
                d1 = fmaf(q_val.x, kv1.x, q_val.y * kv1.y);
            }
            if (u_max > 2) {
                const float2 kv2 = fp16_unpack_h2(k_u32[k_off + 2u * kv_step]);
                d2 = fmaf(q_val.x, kv2.x, q_val.y * kv2.y);
            }
            if (u_max > 3) {
                const float2 kv3 = fp16_unpack_h2(k_u32[k_off + 3u * kv_step]);
                d3 = fmaf(q_val.x, kv3.x, q_val.y * kv3.y);
            }
            d0 = fp16_hip_wave32_sum(d0);
            if (u_max > 1) d1 = fp16_hip_wave32_sum(d1);
            if (u_max > 2) d2 = fp16_hip_wave32_sum(d2);
            if (u_max > 3) d3 = fp16_hip_wave32_sum(d3);
            if ((tid & 31) == 0) {
                const int w = tid >> 5;
                sm.stage.k_phase.red[0][w] = d0;
                if (u_max > 1) sm.stage.k_phase.red[1][w] = d1;
                if (u_max > 2) sm.stage.k_phase.red[2][w] = d2;
                if (u_max > 3) sm.stage.k_phase.red[3][w] = d3;
            }
            __syncthreads();
            if (tid < u_max) {
                const float* rrow = sm.stage.k_phase.red[tid];
                sm.weights[(q << 2) + tid][0] = (rrow[0] + rrow[1]) + (rrow[2] + rrow[3]);
            }
            if (q + 1 < n_quads) {
                __syncthreads();
            }
#endif
        }

        // Online Softmax: wave32 __shfl_xor on HIP, 0-shfl on MUSA.
#if !defined(__HIP_PLATFORM_AMD__)
        __syncthreads();
        if (tid == 0) {
            float tmax = -INFINITY;
#pragma unroll 1
            for (int k = 0; k < n_tile; ++k) {
                tmax = fmaxf(tmax, sm.weights[k][0]);
            }
            const float old_top = sm.s_ts[0].x;
            const float old_sum = sm.s_ts[0].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            sm.shrink[0] = sh;
            sm.s_ts[0].x = new_top;
        }
        __syncthreads();
        {
            const float top = sm.s_ts[0].x;
            const float sh = sm.shrink[0];
            acc.x *= sh;
            acc.y *= sh;
            if (tid < n_tile) {
                const float sc_val = sm.weights[tid][0];
                sm.weights[tid][1] = (isfinite(top) && isfinite(sc_val)) ? fp16_expf(sc_val - top) : 0.0f;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float tsum = 0.0f;
#pragma unroll 1
            for (int k = 0; k < n_tile; ++k) {
                tsum += sm.weights[k][1];
            }
            sm.s_ts[0].y = sm.s_ts[0].y * sm.shrink[0] + tsum;
        }
#else
        __syncthreads();
        if (tid < 32) {
            const float sc_val = (tid < n_tile) ? sm.weights[tid][0] : -INFINITY;
            const float tmax = fp16_hip_sub16_max(sc_val);
            const float old_top = sm.s_ts[0].x;
            const float old_sum = sm.s_ts[0].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            const float w = (tid < n_tile && isfinite(new_top) && isfinite(sc_val))
                ? fp16_expf(sc_val - new_top) : 0.0f;
            if (tid < n_tile) sm.weights[tid][1] = w;
            const float tsum = fp16_hip_sub16_sum(w);
            if (tid == 0) {
                sm.shrink[0] = sh;
                sm.s_ts[0].x = new_top;
                sm.s_ts[0].y = old_sum * sh + tsum;
            }
        }
        __syncthreads();
        {
            const float sh = sm.shrink[0];
            acc.x *= sh;
            acc.y *= sh;
        }
#endif

        // V phase: 0 SMEM vbuf, 0 barriers, coalesced LDG.32 (half2).
        size_t v_off = (size_t(t0) * size_t(kv_heads) + size_t(kh)) * 128u + size_t(tid);
#pragma unroll 1
        for (int k = 0; k < n_tile; ++k) {
            const float w = sm.weights[k][1];
            const float2 vv = fp16_unpack_h2(v_u32[v_off]);
            acc.x = fmaf(w, vv.x, acc.x);
            acc.y = fmaf(w, vv.y, acc.y);
            v_off += kv_step;
        }
    }

    __syncthreads();
    const float sum_val = (n_keys > 0) ? sm.s_ts[0].y : 0.0f;
    const float inv_sum = (sum_val > 0.0f) ? fp16_rcpf(sum_val) : 0.0f;
    acc.x *= inv_sum;
    acc.y *= inv_sum;

    const bool do_ph128 = (qg_gate_base != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    if (do_ph128) {
        const float* qg_h = qg_gate_base +
            (size_t(ph128_row_idx) * size_t(heads) + size_t(head_idx)) * 512u + 256u;
        const float2 gv = reinterpret_cast<const float2*>(qg_h)[tid];
        acc.x *= fp16_sigmoidf(gv.x);
        acc.y *= fp16_sigmoidf(gv.y);

        const int grp = tid >> 6;
#if !defined(__HIP_PLATFORM_AMD__)
        float* s_red = &sm.stage.k_phase.red[0][0];
        s_red[tid] = fmaxf(fabsf(acc.x), fabsf(acc.y));
        __syncthreads();
        if (tid < 2) {
            const float m0 = fp16_reduce32_max(s_red + (tid << 6));
            const float m1 = fp16_reduce32_max(s_red + (tid << 6) + 32);
            sm.shrink[tid] = fmaxf(m0, m1);
        }
        __syncthreads();
        const float am = sm.shrink[grp];
#else
        {
            const float wmax = fp16_hip_wave32_max(fmaxf(fabsf(acc.x), fabsf(acc.y)));
            if ((tid & 31) == 0) sm.shrink[tid >> 5] = wmax;
        }
        __syncthreads();
        const int g2 = grp << 1;
        const float am = fmaxf(sm.shrink[g2], sm.shrink[g2 + 1]);
#endif
        const bool nz = (am > 0.0f);
        const float q_inv = nz ? (127.0f / am) : 0.0f;
        auto quant1 = [&](float v) -> uint32_t {
            int qi = fp16_float2int_rn(v * q_inv);
            qi = max(-127, min(127, qi));
            return uint32_t(qi + 128);
        };
        const uint32_t b0 = quant1(acc.x);
        const uint32_t b1 = quant1(acc.y);
        const uint16_t packed16 = static_cast<uint16_t>(b0 | (b1 << 8));

        const size_t n_in_ph = size_t(heads) * 256u;
        uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(
            base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u);
        dst16[tid] = packed16;

#if !defined(__HIP_PLATFORM_AMD__)
        uint32_t* s_u = reinterpret_cast<uint32_t*>(s_red);
        s_u[tid] = b0 + b1;
        __syncthreads();
        if (tid < 2) {
            const uint32_t tot_u =
                fp16_reduce32_sum_u32(s_u + (tid << 6)) +
                fp16_reduce32_sum_u32(s_u + (tid << 6) + 32);
            const size_t n_heads_ph = size_t(heads) * 2u;
            float* h_scale = reinterpret_cast<float*>(
                base_u8 + size_t(ph128_total_rows) * n_in_ph);
            int32_t* h_bias = reinterpret_cast<int32_t*>(
                base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx) * 2u + size_t(tid);
            const float hsc = (sm.shrink[tid] > 0.0f) ? (sm.shrink[tid] * (1.0f / 127.0f)) : 0.0f;
            h_scale[slot] = hsc;
            h_bias[slot] = int32_t(131072u - (tot_u << 3));
        }
#else
        uint32_t* s_u = reinterpret_cast<uint32_t*>(&sm.stage.k_phase.red[0][0]);
        {
            const uint32_t wsum = fp16_hip_wave32_sum_u32(b0 + b1);
            if ((tid & 31) == 0) s_u[tid >> 5] = wsum;
        }
        __syncthreads();
        if (tid < 2) {
            const uint32_t tot_u = s_u[tid * 2] + s_u[tid * 2 + 1];
            const float am_grp = fmaxf(sm.shrink[tid * 2], sm.shrink[tid * 2 + 1]);
            const size_t n_heads_ph = size_t(heads) * 2u;
            float* h_scale = reinterpret_cast<float*>(
                base_u8 + size_t(ph128_total_rows) * n_in_ph);
            int32_t* h_bias = reinterpret_cast<int32_t*>(
                base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx) * 2u + size_t(tid);
            const float hsc = (am_grp > 0.0f) ? (am_grp * (1.0f / 127.0f)) : 0.0f;
            h_scale[slot] = hsc;
            h_bias[slot] = int32_t(131072u - (tot_u << 3));
        }
#endif
        return;
    }

    reinterpret_cast<float2*>(out_head)[tid] = acc;
}

__global__ void __launch_bounds__(128, 4)
ov_fp16_dense_direct1_qhead_kernel(const float* __restrict__ query,
                                   const uint16_t* __restrict__ k_fp16,
                                   const uint16_t* __restrict__ v_fp16,
                                   float* __restrict__ output,
                                   int heads,
                                   int kv_heads,
                                   long long pos,
                                   const long long* __restrict__ at,
                                   int room,
                                   int first_tok,
                                   int tokens,
                                   bool whole,
                                   float scale,
                                   const float* __restrict__ qg_gate,
                                   void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    const int head_idx = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int row_idx = first_tok + t;
    const long long key_last = at
        ? (whole ? at[2 * (tokens - 1)] : at[2 * row_idx])
        : (pos + (whole ? (tokens - 1) : row_idx));
    int n_keys = int(key_last) + 1;
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t h_off = (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 256u;
    ov_fp16_qhead_direct1_core(
        sm,
        query + h_off,
        k_fp16,
        v_fp16,
        output + h_off,
        heads, kv_heads, head_idx, n_keys, scale,
        qg_gate, ph128_out, tokens, row_idx);
}

__global__ void __launch_bounds__(128, 4)
ov_fp16_seqs4_direct1_qhead_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                                   const float* q0, float* o0, const uint16_t* k0, const uint16_t* v0, const long long* at0,
                                   int keys0, int sr0, int rc0, int tok0,
                                   const float* q1, float* o1, const uint16_t* k1, const uint16_t* v1, const long long* at1,
                                   int keys1, int sr1, int rc1, int tok1,
                                   const float* q2, float* o2, const uint16_t* k2, const uint16_t* v2, const long long* at2,
                                   int keys2, int sr2, int rc2, int tok2,
                                   const float* q3, float* o3, const uint16_t* k3, const uint16_t* v3, const long long* at3,
                                   int keys3, int sr3, int rc3, int tok3,
                                   const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                                   int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16ScanSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / max_tok;
    const int t = y - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = q0; float* out = o0; const uint16_t* kc = k0; const uint16_t* vc = v0;
    const long long* at = at0;
    int keys = keys0, sr = sr0, rc = rc0, toks = tok0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: q = q1; out = o1; kc = k1; vc = v1; at = at1; keys = keys1; sr = sr1; rc = rc1; toks = tok1; rb = rb1; break;
        case 2: q = q2; out = o2; kc = k2; vc = v2; at = at2; keys = keys2; sr = sr2; rc = rc2; toks = tok2; rb = rb2; break;
        default: q = q3; out = o3; kc = k3; vc = v3; at = at3; keys = keys3; sr = sr3; rc = rc3; toks = tok3; rb = rb3; break;
    }
    if (t >= toks) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t h_off = (size_t(t) * size_t(heads) + size_t(head_idx)) * 256u;
    ov_fp16_qhead_direct1_core(
        sm,
        q + h_off,
        kc,
        vc,
        out + h_off,
        heads, kv_heads, head_idx, n_keys, scale,
        qg_gate, ph128_out, ph128_total_rows, rb + t);
}


// === HERD_ROCM_QSA_FP16_DIRECT1_MAX (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:3594-3630) ===
// Note: ov_fp16_seqs8_direct1_qhead_hip_kernel
__global__ void __launch_bounds__(128, 4)
ov_fp16_seqs8_direct1_qhead_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16ScanSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / args.max_tok;
    const int t = y - slot * args.max_tok;
    if (slot >= args.chunk) return;

    const int toks = args.tok[slot];
    if (t >= toks) return;

    const float* q = args.q[slot];
    float* out = args.o[slot];
    const uint16_t* kc = args.k[slot];
    const uint16_t* vc = args.v[slot];
    const long long* at = args.at[slot];
    const int keys = args.keys[slot];
    const int sr = args.sr[slot];
    const int rc = args.rc[slot];
    const int rb = args.rb[slot];

    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t h_off = (size_t(t) * size_t(args.heads) + size_t(head_idx)) * 256u;
    ov_fp16_qhead_direct1_core(
        sm,
        q + h_off,
        kc,
        vc,
        out + h_off,
        args.heads, args.kv_heads, head_idx, n_keys, args.scale,
        args.qg_gate, args.ph128_out, args.ph128_total_rows, rb + t);
}


// === HERD_MUSA_QSA_SEQS_STEP64, HERD_MUSA_QSA_FP16_WAVE_CAP (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:3653-3690) ===
// Note: calc_fp16_seqs_split_count + calc_fp16_wave_capped_splits
inline int calc_fp16_seqs_split_count(int bound, int max_splits, int seq_count) noexcept {
    const int cap = std::min(kFp16MaxSplits, max_splits);
    if (cap <= 1 || bound <= 0) return 1;
    const int env_step = fp16_split_step_env();
    if (env_step > 0) {
        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));
    }
    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {
        if (bound <= 64) return 1;
        return std::max(1, std::min(cap, (bound - 1) / 64 + 1));
    }
    return calc_fp16_split_count(bound, max_splits);
}

int calc_fp16_splits(int bound, int max_splits) noexcept {
    return calc_fp16_split_count(bound, max_splits);
}

// Wave X63 D2-2: Wave-aligned split-K capper for dense multi-row decode (rows=2/3/4) on 32-MP mp_21.
// Leaves calc_fp16_split_count / calc_fp16_splits untouched so existing token-independent contracts hold.
// When HERD_MUSA_QSA_FP16_WAVE_CAP=1, trims small tail-wave spills (<= 1.5 waves, i.e. <= 192 CTAs)
// back down to 1 full wave (128 CTAs = 32 MPs * 4 CTAs/MP) provided per-split keys stay <= 64.
inline int calc_fp16_wave_capped_splits(int bound, int max_splits, int kv_heads, int total_rows) noexcept {
    const int base = calc_fp16_split_count(bound, max_splits);
    if (!fp16_wave_cap_enabled() || base <= 1 || kv_heads <= 0 || total_rows <= 1 || bound > 1024) {
        return base;
    }
    constexpr int kMp21WaveCtas = 128;
    constexpr int kMaxTailWaveCtas = kMp21WaveCtas + (kMp21WaveCtas / 2);
    const int ctas_per_split = kv_heads * total_rows;
    if (ctas_per_split <= 0) return base;
    const int wave1 = std::max(1, kMp21WaveCtas / ctas_per_split);
    const int total_ctas = ctas_per_split * base;
    if (base > wave1 && total_ctas <= kMaxTailWaveCtas && bound <= wave1 * 64) {
        return std::max(1, std::min(base, wave1));
    }
    return base;
}


// === HERD_MUSA_QSA_SIBLING_TREE (STRIP_LOSER_OFF, features/turboquant-kv/src/qsa_fp16_musa.hip:4532-4726) ===
// Note: Original 5 sibling-tree host wrappers
void q4_prep_fp16_sibling_tree_musa(const float* qg, const float* kraw, const float* vraw,
                                    const float* q_norm, const float* k_norm,
                                    float* q_out,
                                    uint16_t* k_fp16, uint16_t* v_fp16,
                                    const float* idx_kraw, const float* idx_k_norm,
                                    float* idx_raw_ring, float* idx_pool,
                                    int idx_block, int n_rot, float theta_scale,
                                    long long base_pos, long long base_turn, int rows, float eps,
                                    const long long* at, void* stream,
                                    int n_head, int n_kv,
                                    const float* idx_qraw, const float* idx_q_norm,
                                    float* idx_q_out, int idx_heads) {
    if (!qg || !kraw || !vraw || !q_out || !k_fp16 || !v_fp16 ||
        !qsa_sibling_tree_rows_valid(rows) || (!at && (base_pos < 0 || base_turn < 0)) ||
        n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_sibling_tree_musa", [&](auto h_c, auto kv_c) {
        constexpr int NH = decltype(h_c)::value;
        constexpr int NKV = decltype(kv_c)::value;
        q4_prep_fp16_sibling_tree_musa_kernel<NH, NKV><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, base_pos, base_turn, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    });
#else
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_sibling_tree_musa");
    if (is_half) {
        q4_prep_fp16_sibling_tree_musa_kernel<8, 1><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, base_pos, base_turn, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    } else {
        q4_prep_fp16_sibling_tree_musa_kernel<16, 2><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, base_pos, base_turn, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    }
#endif
    fp16_check("q4_prep_fp16_sibling_tree_musa");
}

void store_fp16_sibling_tree_musa(const float* k_in, const float* v_in,
                                  uint16_t* k_fp16, uint16_t* v_fp16,
                                  int width, int64_t base_pos, int rows,
                                  const long long* at, const long long* kv_slots, void* stream) {
    if (!k_in || !v_in || !k_fp16 || !v_fp16 || width <= 0 ||
        !qsa_sibling_tree_rows_valid(rows) || (!at && !kv_slots && base_pos < 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid store_fp16_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    const unsigned bx = unsigned((width + 255) / 256);
    store_fp16_sibling_tree_musa_kernel<<<dim3(bx, unsigned(rows)), dim3(256), 0, fp16_stream(stream)>>>(
        k_in, v_in, k_fp16, v_fp16, width, static_cast<long long>(base_pos), at, kv_slots);
    fp16_check("store_fp16_sibling_tree_musa");
}

void attend_fp16_dense_sibling_tree_musa(const float* query,
                                         const uint16_t* k_fp16, const uint16_t* v_fp16,
                                         float* output, int heads, int kv_heads,
                                         int64_t base_pos, int tokens, float scale, void* stream,
                                         float* score, int score_stride,
                                         const long long* at, int max_keys,
                                         const float* qg_gate, void* ph128_out,
                                         bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !output || !qsa_sibling_tree_rows_valid(tokens) ||
        !gqa_ok || (!at && base_pos < 0) || (at && max_keys <= 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_dense_sibling_tree_musa arguments (tokens=%d)\n", tokens);
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(base_pos + tokens));
    const int bound = std::max(1, at ? room : int(base_pos + tokens));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);

    const int max_splits_1 = (score && score_stride >= kFp16RecordFloats)
        ? std::min(kFp16MaxSplits, score_stride / kFp16RecordFloats)
        : 1;
    const int splits = calc_fp16_wave_capped_splits(bound, std::max(1, max_splits_1), kv_heads, tokens);
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, score_stride / rec_stride));

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_dense_sibling_tree_window_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, nullptr, output,
                heads, kv_heads, static_cast<long long>(base_pos), at, room, first, tokens, scale,
                1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_dense_sibling_tree_window_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, score, output,
                heads, kv_heads, static_cast<long long>(base_pos), at, room, first, tokens, scale,
                splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_dense_sibling_tree_musa");
}

void attend_fp16_selected_sibling_tree_musa(const float* query,
                                            const uint16_t* k_fp16, const uint16_t* v_fp16,
                                            const int32_t* ids, const int32_t* counts, int capacity,
                                            int64_t base_pos, int total_rows, const long long* at,
                                            float* output, int heads, int kv_heads, int tokens, float scale,
                                            float* score, size_t score_floats, void* stream,
                                            const float* qg_gate, void* ph128_out,
                                            bool* out_ph128_done) {
    (void)total_rows;
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !ids || !counts || !output || capacity <= 0 ||
        !qsa_sibling_tree_rows_valid(tokens) || !gqa_ok || (!at && base_pos < 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_selected_sibling_tree_musa arguments (tokens=%d)\n", tokens);
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const size_t per_tok_max = (score && heads > 0) ? (score_floats / size_t(heads)) : 0u;
    const int max_splits_1 = (per_tok_max >= size_t(kFp16RecordFloats))
        ? int(std::min<size_t>(size_t(kFp16MaxSplits), per_tok_max / size_t(kFp16RecordFloats)))
        : 1;
    const int splits = calc_fp16_splits(capacity, std::max(1, max_splits_1));
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, int(score_floats / (size_t(heads) * size_t(rec_stride)))));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_selected_sibling_tree_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity,
                static_cast<long long>(base_pos), at, nullptr, output,
                heads, kv_heads, first, tokens, scale, 1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_selected_sibling_tree_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity,
                static_cast<long long>(base_pos), at, score, output,
                heads, kv_heads, first, tokens, scale, splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_selected_sibling_tree_musa");
}

void compact_kv_fp16_sibling_tree_musa(const Fp16SiblingCompactArgs& args,
                                       int width, int64_t base_pos, int64_t dst_turn,
                                       int hit_branch, int n_rot, float theta_scale,
                                       float eps, void* stream) {
    if (args.n_layers <= 0 || args.n_layers > Fp16SiblingCompactArgs::kMaxLayers ||
        width <= 0 || base_pos < 0 || dst_turn < 0 || hit_branch < 1 || hit_branch > 3 ||
        n_rot < 0 || n_rot > kIdxDim || (n_rot & 1)) {
        std::fprintf(stderr,
                     "QSA-FP16: invalid compact_kv_fp16_sibling_tree_musa arguments (n_layers=%d hit_branch=%d)\n",
                     args.n_layers, hit_branch);
        std::abort();
    }
    compact_kv_fp16_sibling_tree_musa_kernel<<<dim3(unsigned(args.n_layers)), dim3(256), 0, fp16_stream(stream)>>>(
        args, width, static_cast<long long>(base_pos), static_cast<long long>(dst_turn),
        hit_branch, n_rot, theta_scale, eps);
    fp16_check("compact_kv_fp16_sibling_tree_musa");
}


// === HERD_MUSA_QSA_COLD_DP4A, HERD_MUSA_QSA_256T_DUAL, HERD_MUSA_QSA_SELECTED_COLD16 (STRIP_LOSER_OFF / MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/attention_overhaul.hip:1731-1774) ===
// Note: Original cold_dp4a, 256t_dual, selected_cold16 env parsers
static inline bool ov_musa_qsa_cold_dp4a_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_COLD_DP4A");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

// Wave CDM-9D: 256T dual-group (vg=tid>>7) <=64 VGPR QSA scan (opt-in default OFF; =1 enables).
// S80 A/B (both IQ2_M and UD-Q4_K_XL) proved 0-ULP exact at 61-62 VGPR / 0 LMEM / 0 atomics,
// but still slower than 128T reg-Q due to identical 16-warp/Core occupancy + SubTile Q reload.
static inline bool ov_musa_qsa_256t_dual_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_256T_DUAL");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_QSA_256T_DUAL='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave CDM-13D + CDM-15B: cold 16-key Tile=16 (+ optional ColdDp4a) fast path inside
// ov_saw_selected_hot (default ON: unset/""/"1" -> true; "0" -> false; other -> abort).
// The later CDM-15B probe accepts ANY 16 valid ids below sel_cold_end, including windows
// assembled from multiple non-contiguous 4-key idx_block=4 atoms. That arbitrary-gather
// superset subsumes the planned atomic-block collection: every selected id is loaded
// individually via sel_p[base + sub_off + ...], so no separate atom-assembly path is needed.
static inline bool ov_musa_qsa_selected_cold16_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SELECTED_COLD16");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_QSA_SELECTED_COLD16='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_QSA_SELECTED_BUCKET (STRIP_LOSER_OFF, features/turboquant-kv/src/attention_overhaul.hip:6839-6852) ===
// Note: attend_selected_turbo3 HERD_MUSA_QSA_SELECTED_BUCKET block
        static const bool sel_bucket_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_QSA_SELECTED_BUCKET");
            if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
            if (v[0] == '1' && v[1] == '\0') return true;
            std::fprintf(stderr,
                         "[herd-musa] invalid HERD_MUSA_QSA_SELECTED_BUCKET='%s' "
                         "(expected unset, 0, or 1); refusing to guess\n",
                         v);
            std::abort();
        }();
        int eff_room = capacity;
        if (sel_bucket_on && split_room_hint >= 0 && split_room_hint <= capacity) {
            eff_room = std::max(1, split_room_hint);
        }


// === HERD_MUSA_QSA_FUSE_MERGE, HERD_MUSA_QSA_SPLIT_COLDHOT (STRIP_LOSER_OFF, features/turboquant-kv/src/attention_overhaul.hip:7001-7026) ===
// Note: Original fuse_merge and split_coldhot env parsers
static inline bool ov_musa_qsa_fuse_merge_enabled() {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");
        return v && v[0] == '1';
    }();
    return enabled;
}

// Legacy done_cnt pool (kept only for symbol compatibility): the former in-scan
// last-arriver consumed it; the two-stage kFusedMulti path launches
// ov_saw_skinny_fuse_merge_window on the same stream and never arrives on done_cnt.
// Split cold/hot phases (HERD_MUSA_QSA_SPLIT_COLDHOT): default OFF (=0 or unset
// uses the single-launch unsplit scan); =1 opts into split cold+hot; unknown values
// are rejected by name (repo convention).
static inline bool ov_musa_qsa_split_coldhot_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_COLDHOT");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_QSA_SPLIT_COLDHOT='%s' "
                     "(expected 1|0); refusing to guess\n", v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_QSA_QR_SMEM (STRIP_LOSER_OFF, features/turboquant-kv/src/attention_overhaul.hip:7081-7087) ===
// Note: Original qr_smem env parser
static inline bool ov_musa_qsa_qr_smem_enabled() {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_QR_SMEM");
        return v && v[0] == '1';
    }();
    return enabled;
}


// === HERD_MUSA_QSA_SPLIT_WAVECAP (STRIP_LOSER_OFF, features/turboquant-kv/src/attention_overhaul.hip:7107-7168) ===
// Note: Original split_wavecap env parser and wavecap branch in ov_musa_qsa_calc_splits
// Wave-cap opt-in (default OFF, pending S80 A/B): fail-closed switch for the wave-geometry
// split cap in ov_musa_qsa_calc_splits below. Unset/""/"0" -> OFF, "1" -> ON, anything else
// prints the variable name to stderr and aborts (never guess). The incumbent step-64 formula
// earned -0.60 ms/beat on b2_1280, so capping direction must be settled by real-machine A/B
// before this is ever flipped default-ON.
static inline bool ov_musa_qsa_split_wavecap_enabled() {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_WAVECAP");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_QSA_SPLIT_WAVECAP='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Selected-bucket opt-in (default OFF, pending S80 A/B): HERD_MUSA_QSA_SELECTED_BUCKET
// sizes sparse splits by the host-resolved max visible keys (split_room_hint) instead
// of the full selection capacity. Unset/""/"0" -> OFF, "1" -> ON, anything else prints
// the variable name to stderr and aborts (never guess), mirroring the wavecap switch
// below. The hint only ever lowers the split room (never above capacity); a negative
// or oversize hint means "unknown" and falls back to capacity. When ON, selected
// partitions may vary with the chunk's visible length by design (no 0-ULP invariance
// is claimed for the ON path); when OFF the hint is ignored and splits follow capacity
// exactly as before. The switch+room computation is inlined at both selected call
// sites (attend_selected_turbo3 / ov_launch_saw4_selected_hot_tail_musa) so each
// launcher stays self-contained for the CDM-13D host-extraction CCT.

// Wave M10-N1 + Wave M10-Q2 + Wave CDM-13C (CF-04 32-MP saturation + MTP==NoDraft bit-exactness):
// Adaptive split count when env_step == 0:
//   - bound <= 64: 1-split 0-merge direct path;
//   - bound > 64: uniform step-64 partitioning up to max_splits:
//     * bound <= 1024 (2..16 splits): fits kMusaQsaFuseMaxSplits (0 extra merge, b2_288 unchanged);
//     * bound in (1024, 2048] (17..32 splits): lifts the 16-split ceiling so b2_1280 runs
//       20..22 splits (64 keys/CTA) via kSplit + ov_saw_skinny_merge_window<4,2> (-0.60 ms/beat on S80);
//     * bound > 2048: monotone continuous step-64 up to max_splits.
// Independent of tokens/kv_heads so MTP (tokens>=2) and NoDraft (tokens=1) select identical
// split partitions (strict 0-ULP merge parity).
// HERD_MUSA_QSA_SPLIT_WAVECAP=1 (opt-in, default OFF) only REDUCES the step-64 desired count
// to a whole number of 32-MP waves at the tokens=1 worst case (per_wave = ceil(32/kv_heads),
// never below 1, never amplifying a sub-wave desired count): total key coverage is unchanged
// (merge still walks splits in order), partitions change only when the switch is ON, and the
// tokens argument stays ignored so the MTP==NoDraft partition invariance above is preserved.
static inline int ov_musa_qsa_calc_splits(int bound, int tokens, int kv_heads,
                                          int env_step, int max_splits) {
    (void)tokens;
    if (max_splits <= 1) return 1;
    if (env_step > 0) {
        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    int desired = std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
    if (ov_musa_qsa_split_wavecap_enabled()) {
        const int kv = std::max(1, kv_heads);
        const int per_wave = (32 + kv - 1) / kv;
        if (desired >= per_wave) desired = std::max(1, (desired / per_wave) * per_wave);
    }
    return desired;
}


// === HERD_MUSA_QSA_DIRECT_QGROUPS (MAKE_UNCONDITIONAL_VAL (=1), features/turboquant-kv/src/attention_overhaul.hip:7170-7183) ===
// Note: Original direct_qgroups env parser (locked to 1)
// Wave M10-L + Wave M10-M1: QGroups=4 (2 Q-Heads/CTA) 0-atomic 0-merge direct WHT128 attention control.
// Hardware verdict on MTT S80 (L2=0): splitting 8 Q-heads across 4 CTAs amplifies cold KV DRAM reads 4x
// (-20% to -46% on bound 288..1280 vs 1x-KV skinny_splits). Default OFF (1); opt-in via =4 for A/B only.
static inline int ov_musa_qsa_direct_qgroups() {
    static const int qg = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_DIRECT_QGROUPS");
        if (!v || !*v) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '4' && v[1] == '\0') return 4;
        return 1;
    }();
    return qg;
}


// === HERD_MUSA_QSA_SHARED_KV2 (STRIP_LOSER_OFF, features/turboquant-kv/src/attention_overhaul.hip:7199-7214) ===
// Note: Original shared_kv2_mode env parser
// Wave M10-T2 / M10-V3: 2-Token Shared-KV 256T merged scan (opt-in; 111 VGPR 1-Cluster slightly trails 128T on b2_288/b2_1280).
// HERD_MUSA_QSA_SHARED_KV2:
//   unset / "" / "0" (default): disabled (128T per-token window scan, faster on S80 b2_288/b2_1280)
//   "1": auto opt-in — enable iff kv_heads * skinny_splits * (tokens >> 1) >= 32 (CF-04 full wave)
//   "2": force opt-in for any even tokens >= 2 and skinny_splits >= 2 (A/B probe on short ctx)
static inline int ov_musa_qsa_shared_kv2_mode() {
    static const int mode = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SHARED_KV2");
        if (!v || !*v) return 0;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 0;
    }();
    return mode;
}


// === HERD_MUSA_QSA_SELECTED_BUCKET (STRIP_LOSER_OFF, features/turboquant-kv/src/attention_overhaul.hip:7529-7542) ===
// Note: attend_selected_saw4_hot_tail_musa HERD_MUSA_QSA_SELECTED_BUCKET block
    static const bool sel_bucket_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SELECTED_BUCKET");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_QSA_SELECTED_BUCKET='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    int eff_room = capacity;
    if (sel_bucket_on && split_room_hint >= 0 && split_room_hint <= capacity) {
        eff_room = std::max(1, split_room_hint);
    }


// === HERD_MUSA_QSA_SIBLING_TREE (STRIP_LOSER_OFF, features/turboquant-kv/src/seams_cuda.cpp:957-971) ===
// Note: QsaSiblingTreeArmState + q4_sibling_tree_armed_match
struct QsaSiblingTreeArmState {
    const Qwen4* engine = nullptr;
    int rows = 0;
    int64_t base_pos = -1;
    bool armed = false;
};
thread_local QsaSiblingTreeArmState g_q4_sibling_tree_arm{};

inline bool q4_sibling_tree_armed_match(const Qwen4* e, int rows, int64_t* out_base_pos = nullptr) noexcept {
    if (!herd::qsa_fp16::qsa_sibling_tree_env_enabled()) return false;
    if (!g_q4_sibling_tree_arm.armed || g_q4_sibling_tree_arm.engine != e) return false;
    if (g_q4_sibling_tree_arm.rows != rows || !herd::qsa_fp16::qsa_sibling_tree_rows_valid(rows)) return false;
    if (out_base_pos) *out_base_pos = g_q4_sibling_tree_arm.base_pos;
    return true;
}


// === HERD_MUSA_QSA_HOT_TAIL (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/seams_cuda.cpp:1028-1034) ===
// Note: q4_hot_tail_enabled()
bool q4_hot_tail_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_HOT_TAIL");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}


// === HERD_MUSA_WO_PERHEAD128 (STRIP_LOSER_OFF (WRONG DEFAULT ON -> OFF), features/turboquant-kv/src/seams_cuda.cpp:1611-1624) ===
// Note: q4_wo_perhead128_enabled() stripped to false
// Wave X8-D: Default ON (unset/""/"1" -> true, "0" -> false, fail-closed abort on invalid).
bool q4_wo_perhead128_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO_PERHEAD128");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_WO_PERHEAD128='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_QSA_FAST_TOPK (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/seams_cuda.cpp:1653-1662) ===
// Note: FP16 sparse qsa_fast_topk_on
            static const bool qsa_fast_topk_on = []() noexcept -> bool {
                const char* v = std::getenv("HERD_MUSA_QSA_FAST_TOPK");
                if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
                if (v[0] == '0' && v[1] == '\0') return false;
                std::fprintf(stderr,
                             "[herd-musa] invalid HERD_MUSA_QSA_FAST_TOPK='%s' "
                             "(expected 0|1); refusing to guess\n",
                             v);
                std::abort();
            }();


// === HERD_MUSA_QSA_FAST_TOPK (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/seams_cuda.cpp:1788-1797) ===
// Note: SAW4 sparse qsa_fast_topk_on
        static const bool qsa_fast_topk_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_QSA_FAST_TOPK");
            if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
            if (v[0] == '0' && v[1] == '\0') return false;
            std::fprintf(stderr,
                         "[herd-musa] invalid HERD_MUSA_QSA_FAST_TOPK='%s' "
                         "(expected 0|1); refusing to guess\n",
                         v);
            std::abort();
        }();


// === HERD_MUSA_QSA_5IN1 (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/seams_cuda.cpp:2198-2201) ===
// Note: batch qsa_5in1_on
    static const bool qsa_5in1_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_5IN1");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();


// === HERD_MUSA_QSA_5IN1, HERD_MUSA_QSA_SPARSE_FUSED_PREP (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/seams_cuda.cpp:2730-2739) ===
// Note: single-seq qsa_5in1_single_on + qsa_sparse_fused_prep_on
    static const bool qsa_5in1_single_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_5IN1");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    // Wave CDM-13C: Allow sparse QSA (ctx > qsa_dense_limit) to reuse fused Q/K/V/idx_k prep
    // while computing idx_q_proj + head_norm_rope(idx_q) and preserving exact sparse topk attention!
    static const bool qsa_sparse_fused_prep_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_SPARSE_FUSED_PREP");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();


// === HERD_MUSA_QSA_5IN1, HERD_MUSA_QSA_SPARSE_FUSED_PREP (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/seams_cuda.cpp:4244-4251) ===
// Note: mtp single qsa_5in1_single_on + qsa_sparse_fused_prep_on
        static const bool qsa_5in1_single_on = [] {
            const char* v = std::getenv("HERD_MUSA_QSA_5IN1");
            return !(v && v[0] == '0' && v[1] == '\0');
        }();
        static const bool qsa_sparse_fused_prep_on = [] {
            const char* v = std::getenv("HERD_MUSA_QSA_SPARSE_FUSED_PREP");
            return !(v && v[0] == '0' && v[1] == '\0');
        }();


// === HERD_MUSA_QSA_5IN1, HERD_MUSA_QSA_SPARSE_FUSED_PREP (MAKE_UNCONDITIONAL_ON, features/turboquant-kv/src/seams_cuda.cpp:4401-4408) ===
// Note: mtp draft qsa_5in1_on + qsa_sparse_fused_prep_on
        static const bool qsa_5in1_on = [] {
            const char* v = std::getenv("HERD_MUSA_QSA_5IN1");
            return !(v && v[0] == '0' && v[1] == '\0');
        }();
        static const bool qsa_sparse_fused_prep_on = [] {
            const char* v = std::getenv("HERD_MUSA_QSA_SPARSE_FUSED_PREP");
            return !(v && v[0] == '0' && v[1] == '\0');
        }();


// === HERD_MUSA_QSA_SIBLING_TREE (STRIP_LOSER_OFF, features/turboquant-kv/src/seams_cuda.cpp:4644-4794) ===
// Note: 8 extern C herd_q4_fp16_sibling_tree_* functions
// Campaign 3: C ABI exports for 1-Step Top-2/Top-3 Sibling-Tree MTP (rows == 3 or rows == 4).
// Default OFF + fail-closed via HERD_MUSA_QSA_SIBLING_TREE=1; zero overhead on default path.
extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_enabled() noexcept {
    return herd::qsa_fp16::qsa_sibling_tree_env_enabled();
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_supported(
    const void* engine_ptr, int rows) noexcept {
    if (!engine_ptr || !herd::qsa_fp16::qsa_sibling_tree_rows_valid(rows)) return false;
    const auto* e = dynamic_cast<const strata::poly::Qwen4*>(
        static_cast<const strata::poly::Engine*>(engine_ptr));
    if (!e || !q4_fp16_kv_active(e)) return false;
    return e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_);
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_arm(
    void* engine_ptr, int rows, int64_t base_pos) noexcept {
    if (!herd::qsa_fp16::qsa_sibling_tree_env_enabled()) return false;
    if (!herd_q4_fp16_sibling_tree_supported(engine_ptr, rows)) return false;
    const auto* e = dynamic_cast<const strata::poly::Qwen4*>(
        static_cast<const strata::poly::Engine*>(engine_ptr));
    g_q4_sibling_tree_arm.engine = e;
    g_q4_sibling_tree_arm.rows = rows;
    g_q4_sibling_tree_arm.base_pos = base_pos;
    g_q4_sibling_tree_arm.armed = true;
    return true;
}

extern "C" __attribute__((visibility("default"))) void herd_q4_fp16_sibling_tree_disarm(
    void* engine_ptr) noexcept {
    if (!engine_ptr || g_q4_sibling_tree_arm.engine ==
        dynamic_cast<const strata::poly::Qwen4*>(static_cast<const strata::poly::Engine*>(engine_ptr))) {
        g_q4_sibling_tree_arm = QsaSiblingTreeArmState{};
    }
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_prep(
    void* engine_ptr, int il, int64_t base_pos, int rows) noexcept {
    if (!herd::qsa_fp16::qsa_sibling_tree_env_enabled()) return false;
    if (!engine_ptr || !herd::qsa_fp16::qsa_sibling_tree_rows_valid(rows)) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4_fp16_kv_active(e) || e->rows_of_) return false;
        if (il < 0 || il >= int(e->blocks_.size())) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (e->buf_rows_ < rows || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        int64_t first0 = 0;
        const auto* axes = e->turns(base_pos, rows, &first0);
        if (axes) return false;
        const auto* at = e->recording_ ? e->at_ : nullptr;
        const int seq = e->bound();
        const Cache c = q4cache(e, b, seq);
        herd::qsa_fp16::q4_prep_fp16_sibling_tree_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
            b.idx_block > 0 ? e->idx_kraw_ : nullptr,
            b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
            (b.idx_block > 0 && b.idx_raw_ring) ? static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring)) : nullptr,
            (b.idx_block > 0 && b.idx_pool) ? static_cast<float*>(e->seq_buf(seq, b.idx_pool)) : nullptr,
            b.idx_block, e->n_rot_, e->theta_scale_, base_pos, first0, rows, e->rms_eps_,
            at, e->st_, e->n_head_, e->n_kv_);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_store(
    const float* k_in, const float* v_in,
    uint16_t* k_fp16, uint16_t* v_fp16,
    int width, int64_t base_pos, int rows,
    const long long* at, const long long* kv_slots, void* stream) noexcept {
    if (!herd::qsa_fp16::qsa_sibling_tree_env_enabled()) return false;
    if (!k_in || !v_in || !k_fp16 || !v_fp16 || width <= 0 ||
        !herd::qsa_fp16::qsa_sibling_tree_rows_valid(rows)) return false;
    try {
        herd::qsa_fp16::store_fp16_sibling_tree_musa(
            k_in, v_in, k_fp16, v_fp16, width, base_pos, rows, at, kv_slots, stream);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_attend_dense(
    const float* query, const uint16_t* k_fp16, const uint16_t* v_fp16,
    float* output, int heads, int kv_heads,
    int64_t base_pos, int rows, float scale, void* stream,
    float* score, int score_stride, const long long* at, int max_keys,
    const float* qg_gate, void* ph128_out, bool* out_ph128_done) noexcept {
    if (!herd::qsa_fp16::qsa_sibling_tree_env_enabled()) return false;
    if (!query || !k_fp16 || !v_fp16 || !output ||
        !herd::qsa_fp16::qsa_sibling_tree_rows_valid(rows)) return false;
    try {
        herd::qsa_fp16::attend_fp16_dense_sibling_tree_musa(
            query, k_fp16, v_fp16, output, heads, kv_heads, base_pos, rows,
            scale, stream, score, score_stride, at, max_keys,
            qg_gate, ph128_out, out_ph128_done);
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_compact_kv(
    void* engine_ptr, int64_t base_pos, int hit_branch) noexcept {
    if (!herd::qsa_fp16::qsa_sibling_tree_env_enabled()) return false;
    if (!engine_ptr || base_pos < 0 || hit_branch < 1 || hit_branch > 3) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4_fp16_kv_active(e)) return false;
        const int width = e->n_kv_ * e->head_dim_;
        if (width <= 0) return false;
        const int64_t dst_pos = base_pos + 1;
        const int64_t dst_turn = e->turn(dst_pos);
        const int seq = e->bound();
        herd::qsa_fp16::Fp16SiblingCompactArgs args{};
        for (int il = 0; il < int(e->blocks_.size()); ++il) {
            if (!e->runs(il)) continue;
            auto& b = e->blocks_[size_t(il)];
            if (b.gdn) continue;
            const bool need_pool = (b.idx_block > 0 && (dst_pos % b.idx_block == b.idx_block - 1));
            if (hit_branch == 1 && !need_pool) continue;
            const Cache c = q4cache(e, b, seq);
            const int idx = args.n_layers++;
            args.k_fp16[idx] = reinterpret_cast<uint16_t*>(c.k);
            args.v_fp16[idx] = reinterpret_cast<uint16_t*>(c.v);
            args.idx_raw_ring[idx] = (b.idx_block > 0 && b.idx_raw_ring)
                ? static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring)) : nullptr;
            args.idx_pool[idx] = (b.idx_block > 0 && b.idx_pool)
                ? static_cast<float*>(e->seq_buf(seq, b.idx_pool)) : nullptr;
            args.idx_k_norm[idx] = b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr;
            args.idx_block[idx] = b.idx_block;
            if (args.n_layers == herd::qsa_fp16::Fp16SiblingCompactArgs::kMaxLayers) {
                herd::qsa_fp16::compact_kv_fp16_sibling_tree_musa(
                    args, width, base_pos, dst_turn, hit_branch,
                    e->n_rot_, e->theta_scale_, e->rms_eps_, e->st_);
                args = herd::qsa_fp16::Fp16SiblingCompactArgs{};
            }
        }
        if (args.n_layers > 0) {
            herd::qsa_fp16::compact_kv_fp16_sibling_tree_musa(
                args, width, base_pos, dst_turn, hit_branch,
                e->n_rot_, e->theta_scale_, e->rms_eps_, e->st_);
        }
        return true;
    } catch (...) {
        return false;
    }
}

#endif

// === HERD_BFLA_RD_COMP, HERD_BFLA_RD_TAU (STRIP_LOSER_OFF / CASCADE_STRIP_OFF, features/turboquant-kv/include/bfla_prefill.hpp:55-56) ===
// Dead Config struct fields removed after folding HERD_BFLA_RD_COMP=0 and cascade child HERD_BFLA_RD_TAU in bfla_prefill.hip.
    bool rd_comp = false;   // HERD_BFLA_RD_COMP (default OFF)
    float rd_tau = 0.96f;   // HERD_BFLA_RD_TAU in (0.5, 1.0), default 0.96

// === HERD_HACHI_AGGRESSIVE (STRIP_LOSER_OFF, features/turboquant-kv/src/hachi_attention.hip:4119-4125) ===
// Stripped after MTT S80 GPU 0 16K benchmark: eb_keep=0.10 dropped cosine 0.74486 -> 0.59663 (-0.148)
// for only 5.0 us (0.8%) decode gain vs r32/r32/eb20 (623.2 vs 628.2 us). Rank-32 fast-path kernels
// (hachi_decode_skinny_factor_r32 / hachi_decode_batched_factor_r32) stay default-ON branchlessly via HERD_HACHI_RANK=32.
    // B2 aggressive preset (fail-closed, default OFF): rk=32, rv=32, eb_keep=0.10;
    // explicit HERD_HACHI_RANK* / HERD_HACHI_EB_KEEP overrides below still win.
    if (herd::parse_strict_01_getenv("hachi", "HERD_HACHI_AGGRESSIVE", false)) {
        cfg.scb_rank_k = 32;
        cfg.scb_rank_v = 32;
        cfg.eb_keep_ratio = 0.10f;
    }

// === HERD_HACHI_PREFILL_SEGMENT, HERD_HACHI_PREFILL_TAIL (STRIP_LOSER_OFF / CASCADE_STRIP_OFF, features/turboquant-kv/src/hachi_attention.hip:4164-4174,5908-6307) ===
// Stripped after MTT S80 GPU 0 16K benchmark: seg2x8k decode 34.88-35.91 ms vs 0.62-0.91 ms monolithic (39.7x-56.0x slower),
// seal 42-90 ms vs 33-68 ms (1.28x-1.32x slower), eval_sealed_prefill_partials(nq=512) 1974.68 ms/chunk/layer (~25x slower prefill),
// and bypassed on all 11 Qwen4-35B-A3B QSA layers (idx_block=4).
    cfg.prefill_segment_tokens = herd::parse_strict_int_getenv(
        "hachi", "HERD_HACHI_PREFILL_SEGMENT", cfg.prefill_segment_tokens, 0, 1 << 20);
    if (cfg.prefill_segment_tokens != 0 && cfg.prefill_segment_tokens < 1024) {
        std::fprintf(stderr,
                     "[hachi] FATAL: invalid HERD_HACHI_PREFILL_SEGMENT=%d (expected 0 or in [1024, 1048576])\n",
                     cfg.prefill_segment_tokens);
        std::fflush(stderr);
        std::abort();
    }
    cfg.prefill_tail_tokens = herd::parse_strict_int_getenv(
        "hachi", "HERD_HACHI_PREFILL_TAIL", cfg.prefill_tail_tokens, 64, 65536);



namespace {

// Self-contained evaluation of one sealed LayerState segment into unnormalized
// (out_o, out_max, out_sum) in the rotated V basis. NEVER dereferences raw KV planes.
// MUSA mp_21 safe: uses hc_block_sum256 (0 bare __shfl under __MUSA_BUILD__), priv=0, SMEM < 3 KiB.
__global__ void hachi_eval_segment_partial_kernel(
    const float* __restrict__ query,
    float* __restrict__ out_o, float* __restrict__ out_max, float* __restrict__ out_sum,
    int heads, int kv_heads, int64_t pos, int tokens, bool whole, float scale,
    const long long* __restrict__ at, int room, int codec_id,
    int64_t seg_start, int64_t seg_seal_end, bool use_full_seg, bool accumulate,
    int sink, int mid_len, int scb_rank_k, int scb_rank_v, int scb_head, int eb_head, int eb_kept,
    const float* __restrict__ d_vk, const float* __restrict__ d_vv,
    const int8_t* __restrict__ d_ak_q, const uint16_t* __restrict__ d_ak_scale,
    const int8_t* __restrict__ d_av_q, const uint16_t* __restrict__ d_av_scale,
    const float* __restrict__ d_mu_k, const float* __restrict__ d_mu_v,
    int n_rot, const uint8_t* rope_codes, const uint16_t* rope_scales,
    const int32_t* __restrict__ d_eb_rows,
    const uint8_t* __restrict__ d_eb_k_codes, const uint16_t* __restrict__ d_eb_k_scales,
    const uint8_t* __restrict__ d_eb_v_blocks, const uint16_t* __restrict__ d_eb_v_scales,
    const uint8_t* __restrict__ d_exact_k_codes, const uint16_t* __restrict__ d_exact_k_scales,
    const uint8_t* __restrict__ d_exact_v_blocks, const uint16_t* __restrict__ d_exact_v_scales) {
    const int head = blockIdx.x;
    const int tok = blockIdx.y;
    const int64_t qr = int64_t(tok) * heads + head;
    const int d = threadIdx.x;
    const int hpb = heads / kv_heads;
    const int kh = head / hpb;

    int64_t vis = seg_seal_end;
    if (!use_full_seg) {
        const int64_t p = at ? int64_t(at[0]) : pos;
        const int64_t delta = whole ? int64_t(tokens) : int64_t(tok + 1);
        const int64_t vis_global = hc_visible(p, delta, room);
        const int64_t rel = vis_global - seg_start;
        vis = rel <= 0 ? 0 : (rel < seg_seal_end ? rel : seg_seal_end);
    }

    const float qd = query[qr * kHeadDim + d];
    __shared__ float warp_buf[9];
    float m = -INFINITY;
    float l = 0.0f;
    float ud = 0.0f;

    auto step_exact_buf = [&](const int8_t* kc, const uint16_t* ks,
                              const unsigned char* vb, const uint16_t* vs, int64_t row) {
        const float kd = hc_unpack_k(kc, ks, row, kv_heads, kh, d, codec_id);
        const float dot = hc_block_sum256(qd * kd, d, warp_buf);
        const float s = dot * scale;
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float w = expf(s - m_new);
        const float vd = hc_unpack_v(vb, vs, row, kv_heads, kh, d, codec_id);
        l = isfinite(s) ? l * alpha + w : NAN;
        ud = ud * alpha + w * vd;
        m = m_new;
    };

    const bool has_exact_buf = (d_exact_k_codes != nullptr && d_exact_v_blocks != nullptr);
    const int8_t* ex_kc = reinterpret_cast<const int8_t*>(d_exact_k_codes);

    const int64_t sink_end = vis < int64_t(sink) ? vis : int64_t(sink);
    const int64_t mid_beg = int64_t(sink);
    const int64_t mid_full_end = int64_t(sink) + int64_t(mid_len);
    const int64_t mid_end = vis < mid_full_end ? vis : mid_full_end;

    // 1. Exact sink [0, min(sink, vis))
    if (has_exact_buf) {
        for (int64_t row = 0; row < sink_end; ++row)
            step_exact_buf(ex_kc, d_exact_k_scales, d_exact_v_blocks, d_exact_v_scales, row);
    }

    // 2. Sealed middle [sink, min(sink + mid_len, vis))
    if (mid_end > mid_beg) {
        const int mid_vis = int(mid_end - mid_beg);
        const bool scb = kh == scb_head && scb_rank_v > 0;
        if (scb) {
            __shared__ float q_pre[kHeadDim], u_low[kMaxRank];
            const bool saw = codec_id == int(herd::turbo3::KvCodec::kSaw4K4V);
            const int cache_dims = saw ? n_rot & ~127 : 0;
            q_pre[d] = qd;
            __syncthreads();
            if (n_rot && cache_dims != kHeadDim && hc_wht_k(codec_id))
                hc_wht_double128(q_pre, d, true);
            float proj = 0.0f;
            if (d < scb_rank_k) for (int k = n_rot; k < kHeadDim; ++k)
                proj = fmaf(q_pre[k], d_vk[(k - n_rot) * scb_rank_k + d], proj);
            const float qmu = hc_block_sum256(d >= n_rot ? q_pre[d] * d_mu_k[d - n_rot] : 0.0f,
                                              d, warp_buf);
            const float qr_val = d < cache_dims ? qd : q_pre[d];
            float u_low_d = 0.0f;
            bool bad_score = false;
            float m_scb = -INFINITY, l_scb = 0.0f;
            for (int i = 0; i < mid_vis; ++i) {
                const float ak = d < scb_rank_k
                    ? float(d_ak_q[factor_code_offset(i, scb_rank_k, d)]) *
                          __half2float(__ushort_as_half(d_ak_scale[i])) : 0.0f;
                float prod = proj * ak;
                if (d < n_rot) prod = fmaf(qr_val, hc_unpack_rope(rope_codes, rope_scales, i, n_rot, d), prod);
                const float dot = hc_block_sum256(prod, d, warp_buf);
                const float s = (dot + qmu) * scale;
                bad_score |= !isfinite(s);
                const float m_new = fmaxf(m_scb, s);
                const float alpha = (m_scb == -INFINITY) ? 0.0f : expf(m_scb - m_new);
                const float w = expf(s - m_new);
                l_scb = l_scb * alpha + w;
                if (d < scb_rank_v) {
                    const float av = float(d_av_q[factor_code_offset(i, scb_rank_v, d)]) *
                                     __half2float(__ushort_as_half(d_av_scale[i]));
                    u_low_d = u_low_d * alpha + w * av;
                }
                m_scb = m_new;
            }
            if (d < scb_rank_v) u_low[d] = u_low_d;
            __syncthreads();
            if (bad_score) l = NAN;
            if (l_scb > 0.0f) {
                float u_scb_d = 0.0f;
                const float* vv_row = d_vv + size_t(d) * size_t(scb_rank_v);
                for (int c = 0; c < scb_rank_v; ++c) u_scb_d += u_low[c] * vv_row[c];
                if (d_mu_v) u_scb_d += l_scb * d_mu_v[d];
                const float m_new = fmaxf(m, m_scb);
                const float a_exact = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float a_scb = expf(m_scb - m_new);
                ud = ud * a_exact + u_scb_d * a_scb;
                l = l * a_exact + l_scb * a_scb;
                m = m_new;
            }
        } else if (!scb && kh == eb_head && eb_kept > 0 && d_eb_rows && d_eb_k_codes && d_eb_v_blocks) {
            const int8_t* eb_kc = reinterpret_cast<const int8_t*>(d_eb_k_codes);
            const int kept = hc_eb_visible(d_eb_rows, eb_kept, vis);
            for (int j = 0; j < kept; ++j) {
                const float kd = hc_unpack_k(eb_kc, d_eb_k_scales, int64_t(j), 1, 0, d, codec_id);
                const float dot = hc_block_sum256(qd * kd, d, warp_buf);
                const float s = dot * scale;
                const float m_new = fmaxf(m, s);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float w = expf(s - m_new);
                const float vd = hc_unpack_v(d_eb_v_blocks, d_eb_v_scales, int64_t(j), 1, 0, d, codec_id);
                l = isfinite(s) ? l * alpha + w : NAN;
                ud = ud * alpha + w * vd;
                m = m_new;
            }
        }
    }

    // 3. Exact sealed recent [sink + mid_len, vis)
    if (has_exact_buf && vis > mid_full_end) {
        const int64_t recent_rows = vis - mid_full_end;
        for (int64_t r = 0; r < recent_rows; ++r)
            step_exact_buf(ex_kc, d_exact_k_scales, d_exact_v_blocks, d_exact_v_scales,
                           int64_t(sink) + r);
    }

    float* dst_o = out_o + qr * kHeadDim;
    if (!accumulate) {
        dst_o[d] = ud;
        if (d == 0) { out_max[qr] = m; out_sum[qr] = l; }
    } else {
        const float prev_l = out_sum[qr];
        const float prev_m = out_max[qr];
        const float prev_o = dst_o[d];
        __syncthreads();
        if (l <= 0.0f) return;
        if (prev_l <= 0.0f) {
            dst_o[d] = ud;
            if (d == 0) { out_max[qr] = m; out_sum[qr] = l; }
        } else {
            const float m_new = fmaxf(prev_m, m);
            const float a = expf(prev_m - m_new);
            const float b = expf(m - m_new);
            dst_o[d] = prev_o * a + ud * b;
            if (d == 0) {
                out_max[qr] = m_new;
                out_sum[qr] = prev_l * a + l * b;
            }
        }
    }
}

// Evaluates live unpunched tail [total_seal_end, vis_global) and online-softmax-merges
// with accumulated sealed partials (in_o, in_max, in_sum), finishing via inverse WHT.
__global__ void hachi_eval_live_tail_and_finish_kernel(
    const float* __restrict__ query,
    const int8_t* __restrict__ k_codes, const uint16_t* __restrict__ k_scales,
    const unsigned char* __restrict__ v_blocks, const uint16_t* __restrict__ v_scales,
    const float* __restrict__ in_o, const float* __restrict__ in_max, const float* __restrict__ in_sum,
    float* __restrict__ output,
    int heads, int kv_heads, int64_t pos, int tokens, bool whole, float scale,
    const long long* __restrict__ at, int room, int codec_id, int64_t total_seal_end) {
    const int head = blockIdx.x;
    const int tok = blockIdx.y;
    const int64_t qr = int64_t(tok) * heads + head;
    const int d = threadIdx.x;
    const int hpb = heads / kv_heads;
    const int kh = head / hpb;

    const int64_t p = at ? int64_t(at[0]) : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(tok + 1);
    const int64_t vis = hc_visible(p, delta, room);

    float m = in_max[qr];
    float l = in_sum[qr];
    float ud = in_o[qr * kHeadDim + d];
    if (l <= 0.0f) { m = -INFINITY; l = 0.0f; ud = 0.0f; }

    if (vis > total_seal_end && k_codes && v_blocks) {
        const float qd = query[qr * kHeadDim + d];
        __shared__ float warp_buf[9];
        for (int64_t row = total_seal_end; row < vis; ++row) {
            const float kd = hc_unpack_k(k_codes, k_scales, row, kv_heads, kh, d, codec_id);
            const float dot = hc_block_sum256(qd * kd, d, warp_buf);
            const float s = dot * scale;
            const float m_new = fmaxf(m, s);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            const float w = expf(s - m_new);
            const float vd = hc_unpack_v(v_blocks, v_scales, row, kv_heads, kh, d, codec_id);
            l = isfinite(s) ? l * alpha + w : NAN;
            ud = ud * alpha + w * vd;
            m = m_new;
        }
    }
    hc_finish_decode(ud, l, output + qr * kHeadDim, d);
}

}  // namespace

bool seal_segment(SegmentedLayerBank& bank,
                  const int8_t* k_codes, const uint16_t* k_scales,
                  const unsigned char* v_blocks, const uint16_t* v_scales,
                  int dim, int kv_heads, int64_t seg_start, int64_t seg_end,
                  herd::turbo3::KvCodec codec, const Config& cfg, void* stream,
                  const float* obs_q_rot, int obs_q_count,
                  int heads, float scale,
                  const RoPEParams& rope_params,
                  int obs_pos_start, SealDecline* declined,
                  size_t graph_tail_rows) {
    if (seg_start < 0 || seg_end <= seg_start || seg_start != bank.total_seal_end) return false;
    if (!k_codes || !v_blocks) return false;
    if (dim != kHeadDim || (kv_heads != 1 && kv_heads != 2)) return false;

    int k_code_b = 0, k_scale_u16 = 0, v_block_b = 0, v_scale_u16 = 0;
    eb_strides_for_codec(codec, k_code_b, k_scale_u16, v_block_b, v_scale_u16);
    const int8_t* k_off = k_codes + size_t(seg_start) * size_t(k_code_b * kv_heads);
    const uint16_t* ks_off = k_scales ? k_scales + size_t(seg_start) * size_t(k_scale_u16 * kv_heads) : nullptr;
    const unsigned char* v_off = v_blocks + size_t(seg_start) * size_t(v_block_b * kv_heads);
    const uint16_t* vs_off = v_scales ? v_scales + size_t(seg_start) * size_t(v_scale_u16 * kv_heads) : nullptr;

    const int64_t seg_len = seg_end - seg_start;
    Config seg_cfg = cfg;
    if (seg_start > 0) seg_cfg.sink = 0;

    int local_obs_start = -1;
    if (obs_q_rot && obs_q_count > 0 && obs_pos_start >= 0) {
        const int64_t shifted = int64_t(obs_pos_start) - seg_start;
        local_obs_start = shifted <= 0 ? 0 : int(std::min<int64_t>(shifted, seg_len));
    }

    LayerState st;
    if (!seal_layer(st, k_off, ks_off, v_off, vs_off, dim, kv_heads, seg_len,
                    codec, seg_cfg, stream, obs_q_rot, obs_q_count, heads, scale,
                    rope_params, local_obs_start, declined, graph_tail_rows)) {
        return false;
    }
    st.seg_start = seg_start;
    bank.segments.push_back(std::move(st));
    bank.total_seal_end = seg_end;
    return true;
}

bool eval_sealed_prefill_partials(const SegmentedLayerBank& bank,
                                  const float* d_q, int tokens,
                                  int heads, int kv_heads, int dim,
                                  float scale,
                                  float* d_out_o, float* d_out_max, float* d_out_sum,
                                  void* stream) {
    if (bank.empty() || !d_q || !d_out_o || !d_out_max || !d_out_sum) return false;
    if (tokens <= 0 || tokens > 65535 || dim != kHeadDim || (kv_heads != 1 && kv_heads != 2) ||
        heads <= 0 || (heads % kv_heads) != 0 || !std::isfinite(scale) || scale <= 0.0f) {
        return false;
    }
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    for (size_t idx = 0; idx < bank.segments.size(); ++idx) {
        const auto& st = bank.segments[idx];
        if (!st.sealed) return false;
        hachi_eval_segment_partial_kernel<<<dim3(heads, tokens), dim3(256), 0, s>>>(
            d_q, d_out_o, d_out_max, d_out_sum,
            heads, kv_heads, st.seal_end, tokens, true, scale,
            nullptr, int(st.seal_end), int(st.codec),
            st.seg_start, st.seal_end, true, idx > 0,
            st.sink, st.mid_len, st.scb_rank_k, st.scb_rank_v, st.scb_head, st.eb_head, st.eb_kept,
            st.d_vk, st.d_vv, st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
            st.d_mu_k, st.d_mu_v, st.rope_n_rot, st.d_rope_codes, st.d_rope_scales,
            st.d_eb_rows, st.d_eb_k_codes, st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales,
            st.d_exact_k_codes, st.d_exact_k_scales, st.d_exact_v_blocks, st.d_exact_v_scales);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "herd::hachi::eval_sealed_prefill_partials: launch failed: %s\n",
                     hipGetErrorString(err));
        return false;
    }
    return true;
}

bool decode_segmented(const SegmentedLayerBank& bank, const float* query,
                      const int8_t* k_codes, const uint16_t* k_scales,
                      const unsigned char* v_blocks, const uint16_t* v_scales,
                      float* output, int dim, int heads, int kv_heads,
                      int64_t pos, int tokens, bool whole, float scale,
                      const long long* at, int max_keys,
                      herd::turbo3::KvCodec codec, void* stream,
                      const RoPEParams& rope_params) {
    if (bank.empty()) return false;
    if (bank.segments.size() == 1 && bank.segments[0].seg_start == 0) {
        return decode_layer(bank.segments[0], query, k_codes, k_scales, v_blocks, v_scales,
                            output, dim, heads, kv_heads, pos, tokens, whole, scale,
                            at, max_keys, codec, stream, rope_params);
    }
    if (!query || !output || dim != kHeadDim || (kv_heads != 1 && kv_heads != 2) ||
        heads <= 0 || (heads % kv_heads) != 0 || tokens <= 0 || tokens > 65535 ||
        !std::isfinite(scale) || scale <= 0.0f) {
        return false;
    }
    if (k_codes && v_blocks) {
        if (codec == herd::turbo3::KvCodec::kSaw4K4V && (!k_scales || !v_scales)) return false;
        if (codec == herd::turbo3::KvCodec::kTurbo3V && !k_scales) return false;
    }
    if (max_keys <= 0 && (at || pos > int64_t(std::numeric_limits<int>::max()) - tokens ||
                          pos <= -int64_t(tokens))) return false;
    const int room = max_keys > 0 ? max_keys : int(pos + tokens);
    if (room <= 0) return false;

    // Validate all segments up front before launching any kernel.
    for (const auto& st : bank.segments) {
        if (!st.sealed || st.codec != codec) return false;
        if (rope_params.active() &&
            (rope_params.n_rot != st.rope_n_rot ||
             std::fabs(rope_params.theta_scale - st.rope_theta_scale) > 1e-12f)) {
            std::fprintf(stderr,
                         "herd::hachi::decode_segmented: rope_params mismatch with sealed geometry\n");
            return false;
        }
    }

    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const size_t n_rows = size_t(tokens) * size_t(heads);
    const size_t o_floats = n_rows * kHeadDim;
    const size_t total_floats = o_floats + 2 * n_rows;

    float* buf = nullptr;
    bool owns_buf = false;
    const auto& ws = bank.segments[0].decode_workspace;
    if (ws && ws->stream == s && ws->data &&
        ws->capacity * sizeof(DecodePartial) >= total_floats * sizeof(float)) {
        buf = static_cast<float*>(ws->data);
    } else {
        if (hipMalloc(&buf, total_floats * sizeof(float)) != hipSuccess) return false;
        owns_buf = true;
    }
    float* tmp_o = buf;
    float* tmp_max = buf + o_floats;
    float* tmp_sum = tmp_max + n_rows;

    bool ok = true;
    for (size_t idx = 0; idx < bank.segments.size(); ++idx) {
        const auto& st = bank.segments[idx];
        hachi_eval_segment_partial_kernel<<<dim3(heads, tokens), dim3(256), 0, s>>>(
            query, tmp_o, tmp_max, tmp_sum,
            heads, kv_heads, pos, tokens, whole, scale,
            at, room, int(codec),
            st.seg_start, st.seal_end, false, idx > 0,
            st.sink, st.mid_len, st.scb_rank_k, st.scb_rank_v, st.scb_head, st.eb_head, st.eb_kept,
            st.d_vk, st.d_vv, st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
            st.d_mu_k, st.d_mu_v, st.rope_n_rot, st.d_rope_codes, st.d_rope_scales,
            st.d_eb_rows, st.d_eb_k_codes, st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales,
            st.d_exact_k_codes, st.d_exact_k_scales, st.d_exact_v_blocks, st.d_exact_v_scales);
    }
    if (ok) {
        hachi_eval_live_tail_and_finish_kernel<<<dim3(heads, tokens), dim3(256), 0, s>>>(
            query, k_codes, k_scales, v_blocks, v_scales,
            tmp_o, tmp_max, tmp_sum, output,
            heads, kv_heads, pos, tokens, whole, scale,
            at, room, int(codec), bank.total_seal_end);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            std::fprintf(stderr, "herd::hachi::decode_segmented: launch failed: %s\n",
                         hipGetErrorString(err));
            ok = false;
        }
    }
    if (owns_buf) {
        (void)hipStreamSynchronize(s);
        (void)hipFree(buf);
    }
    return ok;
}


// === HERD_HACHI_PREFILL_SEGMENT, HERD_HACHI_PREFILL_TAIL (STRIP_LOSER_OFF / CASCADE_STRIP_OFF, features/turboquant-kv/include/hachi_gpu.hpp) ===
#if 0
diff --git a/features/turboquant-kv/include/hachi_gpu.hpp b/features/turboquant-kv/include/hachi_gpu.hpp
index 4af4a66..d0bafd1 100644
--- a/features/turboquant-kv/include/hachi_gpu.hpp
+++ b/features/turboquant-kv/include/hachi_gpu.hpp
@@ -9,0 +10 @@
+#include <vector>
@@ -64,0 +66,3 @@ struct Config {
+    // B2 mid-prefill segmented sealing (default OFF: 0 disables segmented prefill seal).
+    int prefill_segment_tokens = 0;
+    int prefill_tail_tokens = 512;
@@ -133,0 +138 @@ struct LayerState {
+    int64_t seg_start = 0;
@@ -423,0 +429,57 @@ void wht_inverse_256(float* x, int rows, void* stream);
+// Multi-segment Hachi bank for B2 incremental mid-prefill sealing + VMM hole-punching.
+// Segment s covers global KV rows [segments[s].seg_start, segments[s].seg_start + segments[s].seal_end).
+struct SegmentedLayerBank {
+    std::vector<LayerState> segments;
+    int64_t total_seal_end = 0;
+
+    bool empty() const noexcept { return segments.empty(); }
+    int num_segments() const noexcept { return int(segments.size()); }
+    size_t allocated_bytes() const {
+        size_t total = 0;
+        for (const auto& s : segments) total += s.allocated_bytes();
+        return total;
+    }
+    void reset() { release(); }
+    void release() {
+        for (auto& s : segments) s.release();
+        segments.clear();
+        total_seal_end = 0;
+    }
+};
+
+// Seals global KV rows [seg_start, seg_end) into a new LayerState appended to `bank`.
+// `seg_start` must equal `bank.total_seal_end`. Raw KV pointers are offset by `seg_start`
+// internally so prior VMM-punched segments [0, seg_start) are never dereferenced.
+bool seal_segment(SegmentedLayerBank& bank,
+                  const int8_t* k_codes, const uint16_t* k_scales,
+                  const unsigned char* v_blocks, const uint16_t* v_scales,
+                  int dim, int kv_heads, int64_t seg_start, int64_t seg_end,
+                  herd::turbo3::KvCodec codec, const Config& cfg, void* stream,
+                  const float* obs_q_rot = nullptr, int obs_q_count = 0,
+                  int heads = 16, float scale = 0.0625f,
+                  const RoPEParams& rope_params = RoPEParams{},
+                  int obs_pos_start = -1, SealDecline* declined = nullptr,
+                  size_t graph_tail_rows = 4096);
+
+// Decodes `tokens` queries against all sealed segments in `bank` plus live tail
+// [bank.total_seal_end, vis). Delegates to decode_layer when bank has a single segment.
+bool decode_segmented(const SegmentedLayerBank& bank, const float* query,
+                      const int8_t* k_codes, const uint16_t* k_scales,
+                      const unsigned char* v_blocks, const uint16_t* v_scales,
+                      float* output, int dim, int heads, int kv_heads,
+                      int64_t pos, int tokens, bool whole, float scale,
+                      const long long* at, int max_keys,
+                      herd::turbo3::KvCodec codec, void* stream,
+                      const RoPEParams& rope_params = RoPEParams{});
+
+// Evaluates `tokens` prefill queries (in cache K domain, e.g. WHT-rotated for SAW4)
+// against ALL sealed segments [0, bank.total_seal_end) in `bank` without touching raw KV.
+// Outputs unnormalized weighted V in the rotated V basis (`d_out_o` [tokens, heads, 256]),
+// per-query-head max logit (`d_out_max` [tokens, heads]), and exp sum (`d_out_sum` [tokens, heads]).
+bool eval_sealed_prefill_partials(const SegmentedLayerBank& bank,
+                                  const float* d_q, int tokens,
+                                  int heads, int kv_heads, int dim,
+                                  float scale,
+                                  float* d_out_o, float* d_out_max, float* d_out_sum,
+                                  void* stream);
+

#endif

// === HERD_HACHI_PREFILL_SEGMENT (STRIP_LOSER_OFF, features/turboquant-kv/include/attention_gpu.hpp & src/attention_overhaul.hip) ===
#if 0
diff --git a/features/turboquant-kv/include/attention_gpu.hpp b/features/turboquant-kv/include/attention_gpu.hpp
index d2cc438..7bce371 100644
--- a/features/turboquant-kv/include/attention_gpu.hpp
+++ b/features/turboquant-kv/include/attention_gpu.hpp
@@ -161,0 +162,22 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
+// Prefill over live unpunched keys [key_start, pos + rows) merged via online softmax
+// with prior unnormalized (prior_o, prior_max, prior_sum) from sealed HACHI segments.
+// prior_o is [rows, heads, dim] in the rotated V basis; prior_max and prior_sum are [rows, heads].
+// Raw KV rows below key_start are never dereferenced (VMM hole-punch safe).
+void attend_prefill_turbo3_merged(const float* query, const int8_t* k_codes,
+                                  const uint16_t* k_scales, const uint8_t* v_blocks,
+                                  float* output, int dim, int heads, int kv_heads,
+                                  int64_t pos, int rows, bool whole, float scale,
+                                  int window, int ring, bool use_blas, void* blas,
+                                  float* score, size_t score_floats, void* work,
+                                  size_t work_halves, void* stream, bool k_turbo4 = false,
+                                  const uint16_t* v_scales = nullptr,
+                                  KvCodec codec = KvCodec::kTurbo3V,
+                                  const KeySpan* spans = nullptr, int num_spans = 0,
+                                  const bfla::DevicePlan* device_plan = nullptr,
+                                  PrefillHalfGemm half_gemm = nullptr,
+                                  const bfla::GroupPlan* group_plan = nullptr,
+                                  int64_t key_start = 0,
+                                  const float* prior_o = nullptr,
+                                  const float* prior_max = nullptr,
+                                  const float* prior_sum = nullptr);
+

diff --git a/features/turboquant-kv/src/attention_overhaul.hip b/features/turboquant-kv/src/attention_overhaul.hip
index 92484e0..190ed6f 100644
--- a/features/turboquant-kv/src/attention_overhaul.hip
+++ b/features/turboquant-kv/src/attention_overhaul.hip
@@ -461,0 +462,55 @@ __global__ void ov_finish(const float* og, const float* sum, float* out, int dim
+// Online-softmax merge of live-tail unnormalized (og, top, sum) with prior sealed-segment
+// unnormalized (prior_o, prior_max, prior_sum) in the rotated V basis, followed by
+// inverse 128-pt Rademacher WHT and final normalization. MUSA mp_21 safe (0 shfl, priv=0).
+__global__ void ov_merge_prior_and_finish(
+    const float* __restrict__ og, const float* __restrict__ top, const float* __restrict__ sum,
+    const float* __restrict__ prior_o, const float* __restrict__ prior_max,
+    const float* __restrict__ prior_sum, bool has_tail,
+    float* __restrict__ out, int dim, int heads, int per, int cols, int first) {
+    __shared__ float lane_buf[2][128];
+    const int tid = threadIdx.x;
+    const int grp = tid >> 7, lane = tid & 127;
+    const int d = grp * 128 + lane;
+    if (d >= dim) return;
+    const int idx = blockIdx.x;
+    const int g = idx / cols, rem = idx - g * cols;
+    const int t = rem / per, h = rem - t * per;
+    const int head = g * per + h;
+    const size_t qr = size_t(first + t) * heads + head;
+
+    const float l_t = has_tail ? sum[idx] : 0.0f;
+    const float m_t = has_tail ? top[idx] : -INFINITY;
+    const float o_t = has_tail ? og[size_t(idx) * dim + d] : 0.0f;
+
+    const float l_p = prior_sum ? prior_sum[qr] : 0.0f;
+    const float m_p = prior_max ? prior_max[qr] : -INFINITY;
+    const float o_p = prior_o ? prior_o[qr * dim + d] : 0.0f;
+
+    float merged_o = 0.0f;
+    float merged_l = 0.0f;
+    if (l_t > 0.0f && l_p > 0.0f) {
+        const float m_new = fmaxf(m_t, m_p);
+        const float a = expf(m_t - m_new);
+        const float b = expf(m_p - m_new);
+        merged_o = o_t * a + o_p * b;
+        merged_l = l_t * a + l_p * b;
+    } else if (l_t > 0.0f) {
+        merged_o = o_t;
+        merged_l = l_t;
+    } else if (l_p > 0.0f) {
+        merged_o = o_p;
+        merged_l = l_p;
+    }
+
+    lane_buf[grp][lane] = merged_l > 0.0f ? ov_signed(merged_o, ov_sign2, lane) : 0.0f;
+    __syncthreads();
+    for (int step = 1; step < 128; step <<= 1) {
+        const float a = lane_buf[grp][lane], b = lane_buf[grp][lane ^ step];
+        __syncthreads();
+        lane_buf[grp][lane] = (lane & step) ? b - a : a + b;
+        __syncthreads();
+    }
+    const float v = merged_l > 0.0f ? ov_signed(lane_buf[grp][lane] * kUnit, ov_sign1, lane) / merged_l : 0.0f;
+    out[qr * dim + d] = v;
+}
+
@@ -6333,10 +6388,12 @@ int saw_record_floats(int room) { return saw_splits(room, kSkinnySplits) * kReco
-void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-                           const uint16_t* k_scales, const uint8_t* v_blocks,
-                           float* output, int dim, int heads, int kv_heads,
-                           int64_t pos, int rows, bool whole, float scale,
-                           int window, int ring, bool use_blas, void* blas,
-                           float* score, size_t score_floats, void* work,
-                           size_t work_halves, void* stream, bool k_turbo4,
-                           const uint16_t* v_scales, KvCodec codec,
-                           const KeySpan* spans, int num_spans, const bfla::DevicePlan* device_plan,
-                           PrefillHalfGemm half_gemm, const bfla::GroupPlan* group_plan) {
+void attend_prefill_turbo3_merged(const float* query, const int8_t* k_codes,
+                                  const uint16_t* k_scales, const uint8_t* v_blocks,
+                                  float* output, int dim, int heads, int kv_heads,
+                                  int64_t pos, int rows, bool whole, float scale,
+                                  int window, int ring, bool use_blas, void* blas,
+                                  float* score, size_t score_floats, void* work,
+                                  size_t work_halves, void* stream, bool k_turbo4,
+                                  const uint16_t* v_scales, KvCodec codec,
+                                  const KeySpan* spans, int num_spans, const bfla::DevicePlan* device_plan,
+                                  PrefillHalfGemm half_gemm, const bfla::GroupPlan* group_plan,
+                                  int64_t key_start, const float* prior_o,
+                                  const float* prior_max, const float* prior_sum) {
@@ -6349,2 +6406,8 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-    if (!query || !k_codes || (need_k_scales && !k_scales) || !v_blocks ||
-        (need_v_scales && !v_scales) || !output || !score ||
+    const bool has_prior = prior_o != nullptr;
+    if ((prior_max != nullptr) != has_prior || (prior_sum != nullptr) != has_prior || key_start < 0) {
+        std::fprintf(stderr, "herd::turbo3::attend_prefill_turbo3_merged: invalid prior or key_start\n");
+        std::abort();
+    }
+    const bool need_live_kv = !(has_prior && key_start >= pos + rows);
+    if (!query || (need_live_kv && (!k_codes || (need_k_scales && !k_scales) || !v_blocks ||
+        (need_v_scales && !v_scales) || !score)) || !output ||
@@ -6371,0 +6435,8 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
+    if (!need_live_kv) {
+        const int cols = rows * (heads / kv_heads);
+        ov_merge_prior_and_finish<<<dim3(unsigned(cols) * unsigned(kv_heads)), dim3(256), 0, s>>>(
+            nullptr, nullptr, nullptr, prior_o, prior_max, prior_sum, false,
+            output, dim, heads, heads / kv_heads, cols, 0);
+        ov_check("attend_prefill_turbo3");
+        return;
+    }
@@ -6401,2 +6472,4 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-            const int lo = window > 0 && p0 >= window ? int(p0 - window + 1) : 0;
-            const int n = group_plan ? group_plan->keys : int((whole ? last + 1 : p0 + c) - lo);
+            const int64_t win_lo = window > 0 && p0 >= window ? (p0 - window + 1) : 0;
+            const int lo = int(std::max(win_lo, key_start));
+            const int64_t end_excl = whole ? last + 1 : p0 + c;
+            const int n = group_plan ? group_plan->keys : (end_excl > lo ? int(end_excl - lo) : 0);
@@ -6405,6 +6478,8 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-            if (is_saw4 || is_turbo4)
-                ov_saw_half_columns<false, true><<<wave_blocks, 256, 0, s>>>(
-                    query, q16, nullptr, nullptr, heads, per, cols, first);
-            else
-                ov_saw_half_columns<false, false><<<wave_blocks, 256, 0, s>>>(
-                    query, q16, nullptr, nullptr, heads, per, cols, first);
+            if (n > 0) {
+                if (is_saw4 || is_turbo4)
+                    ov_saw_half_columns<false, true><<<wave_blocks, 256, 0, s>>>(
+                        query, q16, nullptr, nullptr, heads, per, cols, first);
+                else
+                    ov_saw_half_columns<false, false><<<wave_blocks, 256, 0, s>>>(
+                        query, q16, nullptr, nullptr, heads, per, cols, first);
+            }
@@ -6482,2 +6557,8 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-            ov_saw_half_columns<true><<<wave_blocks, 256, 0, s>>>(
-                og, nullptr, output, sum, heads, per, cols, first);
+            if (has_prior || n <= 0) {
+                ov_merge_prior_and_finish<<<dim3(unsigned(cols) * unsigned(kv_heads)), dim3(256), 0, s>>>(
+                    og, top, sum, prior_o, prior_max, prior_sum, n > 0,
+                    output, dim, heads, per, cols, first);
+            } else {
+                ov_saw_half_columns<true><<<wave_blocks, 256, 0, s>>>(
+                    og, nullptr, output, sum, heads, per, cols, first);
+            }
@@ -6507,2 +6588,4 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-        const long long lo0 = window > 0 && p0 >= window ? p0 - window + 1 : 0;
-        const int n_keys = int((whole ? last : p0 + c - 1) - lo0) + 1;
+        const long long win_lo0 = window > 0 && p0 >= window ? p0 - window + 1 : 0;
+        const long long lo0 = std::max<long long>(win_lo0, key_start);
+        const long long end_excl = (whole ? last : p0 + c - 1) + 1;
+        const int n_keys = end_excl > lo0 ? int(end_excl - lo0) : 0;
@@ -6516,9 +6599,11 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-        ov_group_f32<<<dim3((dim + 255) / 256, unsigned(cols_rows)), dim3(256), 0, s>>>(
-            query + size_t(first) * heads * dim, qg32, dim, heads, kv_heads, c);
-        // Each rotated codec applies its own exported analysis operator, so the frame
-        // the query lands in is the same one its store wrote, by construction rather
-        // than by assuming the two implementations stay bit-identical.
-        if (is_saw4) {
-            herd::saw4::rotate_query_h128(qg32, dim, int(cols_rows), stream);
-        } else if (is_turbo4) {
-            herd::turbo4::rotate_query(qg32, dim, int(cols_rows), stream);
+        if (n_keys > 0) {
+            ov_group_f32<<<dim3((dim + 255) / 256, unsigned(cols_rows)), dim3(256), 0, s>>>(
+                query + size_t(first) * heads * dim, qg32, dim, heads, kv_heads, c);
+            // Each rotated codec applies its own exported analysis operator, so the frame
+            // the query lands in is the same one its store wrote, by construction rather
+            // than by assuming the two implementations stay bit-identical.
+            if (is_saw4) {
+                herd::saw4::rotate_query_h128(qg32, dim, int(cols_rows), stream);
+            } else if (is_turbo4) {
+                herd::turbo4::rotate_query(qg32, dim, int(cols_rows), stream);
+            }
@@ -6720,2 +6805,8 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
-        ov_finish<<<dim3(unsigned(cols) * unsigned(kv_heads)), dim3(256), 0, s>>>(
-            og, sum, output, dim, heads, per, int(cols), first);
+        if (has_prior || n_keys <= 0) {
+            ov_merge_prior_and_finish<<<dim3(unsigned(cols) * unsigned(kv_heads)), dim3(256), 0, s>>>(
+                og, top, sum, prior_o, prior_max, prior_sum, n_keys > 0,
+                output, dim, heads, per, int(cols), first);
+        } else {
+            ov_finish<<<dim3(unsigned(cols) * unsigned(kv_heads)), dim3(256), 0, s>>>(
+                og, sum, output, dim, heads, per, int(cols), first);
+        }
@@ -6725,0 +6817,17 @@ void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
+void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
+                           const uint16_t* k_scales, const uint8_t* v_blocks,
+                           float* output, int dim, int heads, int kv_heads,
+                           int64_t pos, int rows, bool whole, float scale,
+                           int window, int ring, bool use_blas, void* blas,
+                           float* score, size_t score_floats, void* work,
+                           size_t work_halves, void* stream, bool k_turbo4,
+                           const uint16_t* v_scales, KvCodec codec,
+                           const KeySpan* spans, int num_spans, const bfla::DevicePlan* device_plan,
+                           PrefillHalfGemm half_gemm, const bfla::GroupPlan* group_plan) {
+    attend_prefill_turbo3_merged(query, k_codes, k_scales, v_blocks, output, dim, heads, kv_heads,
+                                 pos, rows, whole, scale, window, ring, use_blas, blas,
+                                 score, score_floats, work, work_halves, stream, k_turbo4,
+                                 v_scales, codec, spans, num_spans, device_plan, half_gemm,
+                                 group_plan, 0, nullptr, nullptr, nullptr);
+}
+

#endif

// === HERD_QWEN4_VMM_PROD, HERD_HACHI_PREFILL_SEGMENT, HERD_QSA_COMPRESS_IDX, HERD_QSA_COMPRESS_KV (STRIP_LOSER_OFF, features/turboquant-kv/src/seams_cuda.cpp) ===
// Stripped after live 2x MTT S80 PP=2 Qwen4-35B-A3B (20K w=8/w=1 and 32K w=1) benchmarks:
// - HERD_QWEN4_VMM_PROD=1: -0.8% to -2.0% prefill overhead, -5.4% w=8 decode, 0 MiB VRAM saved without punching.
// - HERD_QSA_COMPRESS_IDX (scb/q8/q4/hybrid): -10.5% to -21.1% prefill, -7.7% to -22.4% w=1 decode (bypasses tiled MUSA scorer).
// - HERD_QSA_COMPRESS_KV (scb_q8/scb_q4): 4.25x-4.94x slower prefill (host SVD), 3.06x-5.07x slower decode (breaks MUSA graphs), +12..+14 MiB peak VRAM.
// Winning default: uncompressed baseline QSA + SAW4k4v + native MUSA tiled scorer + 5-in-1 prep + MUSA graphs.
#if 0
diff --git a/features/turboquant-kv/src/seams_cuda.cpp b/features/turboquant-kv/src/seams_cuda.cpp
index d7b9c4b..e3c9f26 100644
--- a/features/turboquant-kv/src/seams_cuda.cpp
+++ b/features/turboquant-kv/src/seams_cuda.cpp
@@ -35,0 +36 @@
+#include <qsa_compress_gpu.hpp>
@@ -84,0 +86,6 @@ const ExtensionV2* providers[2]{};
+bool q4_vmm_prod = false;
+herd::qsa_compress::Config q4_qsa_cfg{};
+bool q4_qsa_compress_active() noexcept {
+    return q4_qsa_cfg.idx_mode != herd::qsa_compress::IdxMode::off ||
+           q4_qsa_cfg.kv_mode != herd::qsa_compress::KvMode::off;
+}
@@ -120,0 +128,5 @@ struct Slot {
+    qh::SegmentedLayerBank qwen_seg_bank;
+    herd::qsa_compress::IdxBank qsa_idx_bank;
+    herd::qsa_compress::KvBank qsa_kv_bank;
+    int64_t kv_punched_end = 0;
+    int64_t idx_punched_blocks = 0;
@@ -127,0 +140,5 @@ void record_obs(Slot& slot, const void* keys, KvLayout l, const float* q, int he
+        slot.qwen_seg_bank.reset();
+        slot.qsa_idx_bank.reset();
+        slot.qsa_kv_bank.reset();
+        slot.kv_punched_end = 0;
+        slot.idx_punched_blocks = 0;
@@ -147,0 +165,16 @@ struct ColdPlane {
+    bool no_shadow=false;
+    int per=1;
+    size_t punched_rows=0;
+    size_t punch_prod(size_t end,void* stream) {
+        if (end <= sealed_at) return 0;
+        const auto freed=plane.punch_hole(0,end,stream,true);
+        sealed_at=end;
+        const size_t row=plane.row_bytes();
+        const size_t chunk=plane.chunk_bytes();
+        if (row > 0 && chunk > 0) {
+            const size_t whole_chunks=(end*row)/chunk;
+            const size_t pr=(whole_chunks*chunk)/row;
+            if (pr > punched_rows) punched_rows=pr;
+        }
+        return freed;
+    }
@@ -202 +235 @@ struct State {
-    Buffer spans, work, query;
+    Buffer spans, work, query, b2_prior_o, b2_prior_max, b2_prior_sum, b2_q_rot, b2_qsa_at;
@@ -574,0 +608,16 @@ Status rollback(void*,const VisitV2& v,Range rows) {
+    if (slot.qwen_seg_bank.total_seal_end > 0 && int64_t(rows.first) < slot.qwen_seg_bank.total_seal_end) {
+        slot.qwen_seg_bank.reset();
+        slot.kv_punched_end = 0;
+        ++s.graph_epoch;
+    }
+    if (slot.qsa_idx_bank.sealed_blocks > 0 &&
+        int64_t(rows.first) < int64_t(slot.qsa_idx_bank.sealed_blocks) * std::max(1, slot.qsa_idx_bank.idx_block)) {
+        slot.qsa_idx_bank.reset();
+        slot.idx_punched_blocks = 0;
+        ++s.graph_epoch;
+    }
+    if (slot.qsa_kv_bank.sealed_tokens > 0 && int64_t(rows.first) < slot.qsa_kv_bank.sealed_tokens) {
+        slot.qsa_kv_bank.reset();
+        slot.kv_punched_end = 0;
+        ++s.graph_epoch;
+    }
@@ -675,0 +725,8 @@ void preflight() {
+    q4_vmm_prod = herd::parse_strict_01_getenv("turboquant-kv", "HERD_QWEN4_VMM_PROD", false);
+    q4_qsa_cfg = herd::qsa_compress::parse_config_from_env();
+    if (q4_vmm_prod && layout == KvLayout::native)
+        fail("HERD_QWEN4_VMM_PROD=1 requires compressed HERD_TQ_KV");
+    if (q4_vmm_prod && q4_vmm)
+        fail("HERD_QWEN4_VMM_PROD=1 is incompatible with diagnostic HERD_QWEN4_HACHI_VMM=1");
+    if (q4_qsa_compress_active() && layout != KvLayout::saw4k4v)
+        fail("HERD_QSA_COMPRESS_IDX/KV requires HERD_TQ_KV=saw4k4v");
@@ -1317 +1374,2 @@ void q4alloc(Qwen4* e) {
-    if (!e->axes_ && !q4_vmm && e->vmm_ && !e->opt_.kv_grow) {
+    if (q4_vmm_prod) e->opt_.kv_grow = true;
+    if (!e->axes_ && !q4_vmm && !q4_vmm_prod && e->vmm_ && !e->opt_.kv_grow) {
@@ -1350,0 +1409,19 @@ void q4alloc(Qwen4* e) {
+    if (q4_vmm_prod) {
+        if (!e->vmm_ || !herd::vmm::query_vmm_support(e->device_, &grain))
+            fail("HERD_QWEN4_VMM_PROD=1 requires device VMM support");
+        grain = std::max(grain, size_t(65536));
+    }
+    const auto alloc_prod = [&](size_t width, int per) -> void* {
+        if (e->again_ != SIZE_MAX) return e->bufs_.at(e->again_++).p;
+        bh::ColdPlane owner;
+        const size_t max_rows = (size_t(e->opt_.max_context) + size_t(per) - 1) / size_t(per);
+        if (!owner.plane.reserve(max_rows, width, e->device_, e->st_))
+            fail("reserve Qwen4 prod VMM KV plane");
+        owner.dense_limit = e->opt_.max_context;
+        owner.no_shadow = true;
+        owner.per = per;
+        auto* base = owner.plane.data();
+        bh::states()[e].planes.emplace(base, std::move(owner));
+        e->bufs_.push_back({base, width, per});
+        return base;
+    };
@@ -1352,0 +1430 @@ void q4alloc(Qwen4* e) {
+        if (q4_vmm_prod) return alloc_prod(width, 1);
@@ -1378 +1456,4 @@ void q4alloc(Qwen4* e) {
-            b.idx_pool = static_cast<float*>(e->kv_alloc(idx_bytes, b.idx_block));
+            b.idx_pool = static_cast<float*>(
+                (q4_vmm_prod && q4_qsa_cfg.idx_mode != herd::qsa_compress::IdxMode::off)
+                    ? alloc_prod(idx_bytes, b.idx_block)
+                    : e->kv_alloc(idx_bytes, b.idx_block));
@@ -1706,0 +1788,220 @@ void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row,
+    // Option B2: Segmented mid-prefill HACHI sealing + VMM hole-punching + online-softmax live-tail merge.
+    const bool b2_hachi_eligible = (b.idx_block == 0 || e->qsa_dense_limit(b.idx_block) >= e->opt_.max_context);
+    if (providers[1] && !sparse && b2_hachi_eligible && saw() && bh::images(*e, seq).empty() &&
+        bh::q4_hachi_cfg().prefill_segment_tokens > 0) {
+        auto seg_cfg = bh::q4_hachi_cfg();
+        if (seg_cfg.min_seal_keys > seg_cfg.prefill_segment_tokens)
+            seg_cfg.min_seal_keys = seg_cfg.prefill_segment_tokens;
+        const auto info = visit(e, Model::qwen4, seq, il, 0, il);
+        auto& st = bh::states()[e];
+        auto& slot = st.slots[bh::slot_key(info)];
+        if (slot.qwen_keys != c.k) {
+            slot.qwen_keys = c.k;
+            slot.qwen_index.reset();
+            slot.qwen_bank.reset();
+            slot.qwen_seg_bank.reset();
+            slot.qsa_idx_bank.reset();
+            slot.qsa_kv_bank.reset();
+            slot.kv_punched_end = 0;
+            slot.idx_punched_blocks = 0;
+            slot.obs_count = 0;
+            slot.obs_start = slot.obs_end = -1;
+        }
+        if (slot.qwen_seg_bank.total_seal_end > 0 && pos < slot.qwen_seg_bank.total_seal_end) {
+            slot.qwen_seg_bank.reset();
+            slot.kv_punched_end = 0;
+            ++st.graph_epoch;
+            if (e->opt_.graphs) {
+                e->drop_recordings();
+                e->trim_step_graphs(0, true);
+            }
+        }
+        const auto rope = (e->n_rot_ > 0 && e->n_rot_ <= dim && (e->n_rot_ % 2 == 0) &&
+                           e->theta_scale_ > 0.0f && e->theta_scale_ < 1.0f)
+            ? bh::qh::RoPEParams{e->n_rot_, e->theta_scale_} : bh::qh::RoPEParams{};
+        if (!q_rotated && !at && n >= kStageRows && e->score_floats_ >=
+            herd::turbo3::prefill_reserve_floats(heads, dim) + size_t(4) * heads) {
+            if (!e->recording_)
+                bh::record_obs(slot, c.k, layout, q, heads, dim, pos, n, e->st_);
+            if (slot.qwen_seg_bank.total_seal_end > 0) {
+                const size_t q_cells = size_t(n) * hq;
+                auto* q_rot = static_cast<float*>(st.b2_q_rot.get(q_cells * sizeof(float)));
+                ck(cudaMemcpyAsync(q_rot, q, q_cells * sizeof(float), cudaMemcpyDeviceToDevice, cs(e->st_)),
+                   "B2 prefill query copy");
+                herd::saw4::rotate_query_h128(q_rot, int(hq), n, e->st_);
+                auto* prior_o = static_cast<float*>(st.b2_prior_o.get(q_cells * sizeof(float)));
+                auto* prior_max = static_cast<float*>(st.b2_prior_max.get(size_t(n) * size_t(heads) * sizeof(float)));
+                auto* prior_sum = static_cast<float*>(st.b2_prior_sum.get(size_t(n) * size_t(heads) * sizeof(float)));
+                if (!bh::qh::eval_sealed_prefill_partials(
+                        slot.qwen_seg_bank, q_rot, n, heads, kv, dim, e->attn_scale_,
+                        prior_o, prior_max, prior_sum, e->st_))
+                    fail("Qwen4 B2 eval_sealed_prefill_partials failed");
+                herd::turbo3::attend_prefill_turbo3_merged(
+                    q, c.k, c.ks, v, out, dim, heads, kv, pos, n,
+                    false, e->attn_scale_, 0, 0, false, e->blas_, e->score_, e->score_floats_,
+                    nullptr, 0, e->st_, false, c.vs, codec, nullptr, 0, nullptr, bh::prefill_half_gemm,
+                    nullptr, slot.qwen_seg_bank.total_seal_end, prior_o, prior_max, prior_sum);
+            } else {
+                herd::turbo3::attend_prefill_turbo3(
+                    q, c.k, c.ks, v, out, dim, heads, kv, pos, n,
+                    false, e->attn_scale_, 0, 0, false, e->blas_, e->score_, e->score_floats_,
+                    nullptr, 0, e->st_, false, c.vs, codec, nullptr, 0, nullptr, bh::prefill_half_gemm);
+            }
+            if (!e->recording_) {
+                const int64_t total_kv = pos + n;
+                while (total_kv - slot.qwen_seg_bank.total_seal_end >=
+                       int64_t(seg_cfg.prefill_segment_tokens) + int64_t(seg_cfg.prefill_tail_tokens)) {
+                    const int64_t seg_start = slot.qwen_seg_bank.total_seal_end;
+                    const int64_t seg_end = seg_start + int64_t(seg_cfg.prefill_segment_tokens);
+                    const bool use_obs = slot.obs_count > 0 && slot.obs_end <= total_kv;
+                    const float* obs_q = use_obs ? static_cast<const float*>(slot.obs_q.data) : nullptr;
+                    const int obs_n = use_obs ? slot.obs_count : 0;
+                    const int obs_start = use_obs ? int(slot.obs_start) : -1;
+                    if (!bh::qh::seal_segment(
+                            slot.qwen_seg_bank, c.k, c.ks, v, c.vs, dim, kv, seg_start, seg_end,
+                            codec, seg_cfg, e->st_, obs_q, obs_n, heads, e->attn_scale_, rope,
+                            obs_start, nullptr, e->opt_.graphs ? 4096 : 0))
+                        break;
+                    slot.kv_punched_end = std::max(slot.kv_punched_end, seg_end);
+                    if (q4_vmm_prod) {
+                        ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 B2 segment seal before VMM punch");
+                        size_t freed = 0;
+                        const void* const addrs[]{c.k, c.ks, c.v, c.vs};
+                        for (const auto* ptr : addrs) {
+                            if (auto pit = st.planes.find(ptr); pit != st.planes.end())
+                                freed += pit->second.punch_prod(size_t(seg_end), e->st_);
+                        }
+                        if (freed) {
+                            herd::vmm::settle_mappings(e->device_);
+                            std::fprintf(stderr,
+                                         "[herd] Qwen4 VMM cold KV released %zu bytes (segmented layer %d, seg_end %lld, bank %zu bytes)\n",
+                                         freed, il, static_cast<long long>(seg_end), slot.qwen_seg_bank.allocated_bytes());
+                        }
+                    }
+                    ++st.graph_epoch;
+                    if (e->opt_.graphs) {
+                        e->drop_recordings();
+                        e->trim_step_graphs(0, true);
+                    }
+                }
+            }
+            q4trace("b2-prefill", il, n, false, batch);
+            return;
+        }
+        if (slot.qwen_seg_bank.total_seal_end > 0) {
+            const float* q_rot = q;
+            if (!q_rotated) {
+                const size_t q_cells = size_t(n) * hq;
+                auto* tmp = static_cast<float*>(st.b2_q_rot.get(q_cells * sizeof(float)));
+                ck(cudaMemcpyAsync(tmp, q, q_cells * sizeof(float), cudaMemcpyDeviceToDevice, cs(e->st_)),
+                   "B2 decode query copy");
+                herd::saw4::rotate_query_h128(tmp, int(hq), n, e->st_);
+                q_rot = tmp;
+            }
+            if (!bh::qh::decode_segmented(
+                    slot.qwen_seg_bank, q_rot, c.k, c.ks, v, c.vs, out,
+                    dim, heads, kv, pos, n, false, e->attn_scale_, at, at ? room : int(pos + n),
+                    codec, e->st_, rope))
+                fail("Qwen4 B2 decode_segmented failed");
+            q4trace("b2-decode", il, n, false, batch);
+            return;
+        }
+    }
+    // QSA row-preserving (no-drop) SCB/quantization incremental sealing for idx_pool & KV.
+    bh::Slot* qsa_slot = nullptr;
+    if (b.idx_block > 0 && saw() && q4_qsa_compress_active() && bh::images(*e, seq).empty()) {
+        const auto info = visit(e, Model::qwen4, seq, il, 0, il);
+        auto& st = bh::states()[e];
+        auto& slot = st.slots[bh::slot_key(info)];
+        qsa_slot = &slot;
+        if (slot.qwen_keys != c.k) {
+            slot.qwen_keys = c.k;
+            slot.qwen_index.reset();
+            slot.qwen_bank.reset();
+            slot.qwen_seg_bank.reset();
+            slot.qsa_idx_bank.reset();
+            slot.qsa_kv_bank.reset();
+            slot.kv_punched_end = 0;
+            slot.idx_punched_blocks = 0;
+            slot.obs_count = 0;
+            slot.obs_start = slot.obs_end = -1;
+        }
+        if (slot.qsa_idx_bank.sealed_blocks > 0 && int(pos / b.idx_block) < slot.qsa_idx_bank.sealed_blocks) {
+            slot.qsa_idx_bank.reset();
+            slot.idx_punched_blocks = 0;
+            ++st.graph_epoch;
+        }
+        if (slot.qsa_kv_bank.sealed_tokens > 0 && pos < slot.qsa_kv_bank.sealed_tokens) {
+            slot.qsa_kv_bank.reset();
+            slot.kv_punched_end = 0;
+            ++st.graph_epoch;
+        }
+        if (!e->recording_ && !at) {
+            const int64_t total_kv = pos + n;
+            if (q4_qsa_cfg.idx_mode != herd::qsa_compress::IdxMode::off && idx_pool) {
+                const int avail_blocks = int(total_kv / b.idx_block);
+                const int seg_blocks = std::max(1, q4_qsa_cfg.segment_tokens / b.idx_block);
+                const int tail_blocks = std::max(1, q4_qsa_cfg.keep_tail_tokens / b.idx_block);
+                while (avail_blocks - slot.qsa_idx_bank.sealed_blocks >= seg_blocks + tail_blocks) {
+                    const int b_start = slot.qsa_idx_bank.sealed_blocks;
+                    const int b_end = b_start + seg_blocks;
+                    if (!herd::qsa_compress::seal_idx_segment(
+                            slot.qsa_idx_bank, q4_qsa_cfg, idx_pool, b_start, b_end,
+                            e->idx_dim_, b.idx_block, e->device_, e->st_))
+                        break;
+                    slot.idx_punched_blocks = b_end;
+                    if (q4_vmm_prod) {
+                        ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 QSA idx seal before VMM punch");
+                        if (auto pit = st.planes.find(idx_pool); pit != st.planes.end()) {
+                            const size_t freed = pit->second.punch_prod(size_t(b_end), e->st_);
+                            if (freed) {
+                                herd::vmm::settle_mappings(e->device_);
+                                std::fprintf(stderr,
+                                             "[herd] Qwen4 VMM QSA idx_pool released %zu bytes (layer %d, blocks %d, bank %zu bytes)\n",
+                                             freed, il, b_end, slot.qsa_idx_bank.allocated_bytes());
+                            }
+                        }
+                    }
+                    ++st.graph_epoch;
+                    if (e->opt_.graphs) {
+                        e->drop_recordings();
+                        e->trim_step_graphs(0, true);
+                    }
+                }
+            }
+            if (q4_qsa_cfg.kv_mode != herd::qsa_compress::KvMode::off && sparse &&
+                total_kv > e->qsa_dense_limit(b.idx_block)) {
+                while (total_kv - slot.qsa_kv_bank.sealed_tokens >=
+                       int64_t(q4_qsa_cfg.segment_tokens) + int64_t(q4_qsa_cfg.keep_tail_tokens)) {
+                    const int t_start = slot.qsa_kv_bank.sealed_tokens;
+                    const int t_end = t_start + q4_qsa_cfg.segment_tokens;
+                    if (!herd::qsa_compress::seal_kv_segment(
+                            slot.qsa_kv_bank, q4_qsa_cfg,
+                            reinterpret_cast<const uint8_t*>(c.k), c.ks, v, c.vs,
+                            t_start, t_end, kv, dim, e->n_rot_, e->device_, e->st_))
+                        break;
+                    slot.kv_punched_end = std::max<int64_t>(slot.kv_punched_end, t_end);
+                    if (q4_vmm_prod) {
+                        ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 QSA KV seal before VMM punch");
+                        size_t freed = 0;
+                        const void* const addrs[]{c.k, c.ks, c.v, c.vs};
+                        for (const auto* ptr : addrs) {
+                            if (auto pit = st.planes.find(ptr); pit != st.planes.end())
+                                freed += pit->second.punch_prod(size_t(t_end), e->st_);
+                        }
+                        if (freed) {
+                            herd::vmm::settle_mappings(e->device_);
+                            std::fprintf(stderr,
+                                         "[herd] Qwen4 VMM cold KV released %zu bytes (QSA layer %d, tokens %d, bank %zu bytes)\n",
+                                         freed, il, t_end, slot.qsa_kv_bank.allocated_bytes());
+                        }
+                    }
+                    ++st.graph_epoch;
+                    if (e->opt_.graphs) {
+                        e->drop_recordings();
+                        e->trim_step_graphs(0, true);
+                    }
+                }
+            }
+        }
+    }
@@ -1730 +2031,13 @@ void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row,
-        if (!q_rotated) {
+        const bool use_qsa_idx = qsa_slot && qsa_slot->qsa_idx_bank.sealed_blocks > 0;
+        const bool use_qsa_kv = qsa_slot && qsa_slot->qsa_kv_bank.sealed_tokens > 0;
+        const float* q_unrot = q;
+        if (use_qsa_kv) {
+            if (q_rotated) {
+                auto& st = bh::states()[e];
+                auto* tmp = static_cast<float*>(st.b2_q_rot.get(size_t(n) * hq * sizeof(float)));
+                ck(cudaMemcpyAsync(tmp, q, size_t(n) * hq * sizeof(float), cudaMemcpyDeviceToDevice, cs(e->st_)),
+                   "QSA KV unrot query copy");
+                bh::qh::wht_inverse_256(tmp, n * heads, e->st_);
+                q_unrot = tmp;
+            }
+        } else if (!q_rotated) {
@@ -1764,0 +2078,38 @@ void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row,
+            if (use_qsa_idx) {
+                int64_t score_pos = pos + off;
+                const int* d_at_i32 = nullptr;
+                if (ai && !e->recording_) {
+                    if (m == 1) {
+                        long long p0 = 0;
+                        ck(cudaMemcpyAsync(&p0, ai, sizeof(p0), cudaMemcpyDeviceToHost, cs(e->st_)), "QSA idx pos readback");
+                        ck(cudaStreamSynchronize(cs(e->st_)), "QSA idx pos readback sync");
+                        score_pos = int64_t(p0);
+                    } else {
+                        std::vector<long long> h_at64(static_cast<size_t>(2 * m));
+                        std::vector<int> h_at32(static_cast<size_t>(m));
+                        ck(cudaMemcpyAsync(h_at64.data(), ai, size_t(2 * m) * sizeof(long long), cudaMemcpyDeviceToHost, cs(e->st_)), "QSA idx pos readback");
+                        ck(cudaStreamSynchronize(cs(e->st_)), "QSA idx pos readback sync");
+                        for (int qi = 0; qi < m; ++qi) h_at32[size_t(qi)] = int(h_at64[size_t(2 * qi)]);
+                        auto& st_at = bh::states()[e];
+                        auto* dev_at = static_cast<int*>(st_at.b2_qsa_at.get(size_t(m) * sizeof(int)));
+                        ck(cudaMemcpyAsync(dev_at, h_at32.data(), size_t(m) * sizeof(int), cudaMemcpyHostToDevice, cs(e->st_)), "QSA idx pos upload");
+                        ck(cudaStreamSynchronize(cs(e->st_)), "QSA idx pos upload sync");
+                        d_at_i32 = dev_at;
+                    }
+                }
+                if (!herd::qsa_compress::score_idx_bank(
+                        qsa_slot->qsa_idx_bank, e->idx_q_ + (row + off) * iq, idx_pool,
+                        e->score_, m, e->idx_heads_, e->idx_dim_, b.idx_block, max_blocks,
+                        score_pos, d_at_i32, e->st_))
+                    fail("Qwen4 QSA score_idx_bank failed");
+#if defined(__MUSA_BUILD__)
+                if (qsa_fast_topk_on) {
+                    herd::saw4::q4_qsa_topk_musa(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
+                                                 e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, ai, e->st_);
+                } else
+#endif
+                {
+                    q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
+                                e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
+                }
+            } else
@@ -1778,0 +2130,26 @@ void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row,
+            if (use_qsa_kv) {
+                const uint16_t* hk_sel = nullptr;
+                const uint16_t* hv_sel = nullptr;
+                int64_t hot_cold_end = INT64_MAX;
+#if defined(__MUSA_BUILD__)
+                if (sel_hot && sh_k && sh_v) {
+                    hk_sel = sh_k;
+                    hv_sel = sh_v;
+                    int64_t end_p = pos + off + m;
+                    if (ai && !e->recording_) {
+                        long long p_last = 0;
+                        ck(cudaMemcpyAsync(&p_last, ai + 2 * (m - 1), sizeof(p_last), cudaMemcpyDeviceToHost, cs(e->st_)), "QSA hot pos");
+                        ck(cudaStreamSynchronize(cs(e->st_)), "QSA hot pos sync");
+                        end_p = int64_t(p_last) + 1;
+                    }
+                    hot_cold_end = end_p & ~int64_t(63);
+                }
+#endif
+                if (!herd::qsa_compress::attend_selected_kv_bank(
+                        qsa_slot->qsa_kv_bank, q_unrot + off * hq,
+                        reinterpret_cast<const uint8_t*>(c.k), c.ks, v, c.vs,
+                        hk_sel, hv_sel, e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
+                        out + off * hq, m, heads, kv, dim, e->attn_scale_, hot_cold_end, e->st_))
+                    fail("Qwen4 QSA attend_selected_kv_bank failed");
+                continue;
+            }
@@ -1917,0 +2295,3 @@ void seal_qwen4_slots_cuda(Qwen4* e, const int* seqs, const int64_t* ends, int n
+            if (slot.qwen_seg_bank.total_seal_end > 0 || slot.qsa_kv_bank.sealed_tokens > 0 ||
+                cfg.prefill_segment_tokens > 0)
+                continue;
@@ -2368,0 +2749 @@ void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
+    const bh::qh::SegmentedLayerBank* seg_seals[RowCaches::kMax]{};
@@ -2380,0 +2762 @@ void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
+            const bh::qh::SegmentedLayerBank* seg_bank = nullptr;
@@ -2383,3 +2765,6 @@ void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
-                if (auto sit = state_ptr->slots.find(bh::slot_key(info)); sit != state_ptr->slots.end() &&
-                    sit->second.qwen_bank.sealed)
-                    bank = &sit->second.qwen_bank;
+                if (auto sit = state_ptr->slots.find(bh::slot_key(info)); sit != state_ptr->slots.end()) {
+                    if (sit->second.qwen_seg_bank.total_seal_end > 0)
+                        seg_bank = &sit->second.qwen_seg_bank;
+                    else if (sit->second.qwen_bank.sealed)
+                        bank = &sit->second.qwen_bank;
+                }
@@ -2387 +2772,3 @@ void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
-            if (bank) {
+            if (seg_bank) {
+                seg_seals[i] = seg_bank;
+            } else if (bank) {
@@ -2544,0 +2932,14 @@ void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
+        struct SegDecodeItem {
+            const bh::qh::SegmentedLayerBank* bank = nullptr;
+            const float* q = nullptr;
+            float* out = nullptr;
+            const int8_t* k_codes = nullptr;
+            const uint16_t* k_scales = nullptr;
+            const uint8_t* v_blocks = nullptr;
+            const uint16_t* v_scales = nullptr;
+            const long long* at = nullptr;
+            int room = 0;
+            int tokens = 0;
+            KvCodec codec = KvCodec::kSaw4K4V;
+        } seg_items[RowCaches::kMax]{};
+        int seg_count = 0;
@@ -2553,0 +2955,15 @@ void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
+            if (seg_seals[i]) {
+                auto& it = seg_items[seg_count++];
+                it.bank = seg_seals[i];
+                it.q = e->q_ + size_t(i) * hq;
+                it.out = e->att_ + size_t(i) * hq;
+                it.k_codes = static_cast<const int8_t*>(skc.codes[i]);
+                it.k_scales = skc.scales[i];
+                it.v_blocks = static_cast<const uint8_t*>(svc.codes[i]);
+                it.v_scales = svc.scales[i];
+                it.at = at + 2 * i;
+                it.room = sized;
+                it.tokens = m;
+                it.codec = bh::codec(layout);
+                continue;
+            }
@@ -2611,0 +3028,14 @@ void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
+        if (seg_count) {
+            const auto rope = (e->n_rot_ > 0 && e->n_rot_ <= dim && (e->n_rot_ % 2 == 0) &&
+                               e->theta_scale_ > 0.0f && e->theta_scale_ < 1.0f)
+                ? bh::qh::RoPEParams{e->n_rot_, e->theta_scale_} : bh::qh::RoPEParams{};
+            for (int k = 0; k < seg_count; ++k) {
+                const auto& it = seg_items[k];
+                if (!bh::qh::decode_segmented(*it.bank, it.q, it.k_codes, it.k_scales,
+                        it.v_blocks, it.v_scales, it.out, dim, e->n_head_, e->n_kv_,
+                        0, it.tokens, false, scale, it.at, it.room, it.codec, e->st_, rope))
+                    fail("Hachi failed to decode segmented batch seal");
+            }
+            if (herd::seam_trace_enabled())
+                bh::trace("HachiWare", visit(e, Model::qwen4, e->rows_of_[0].seq, il, 0, il));
+        }
@@ -2686 +3116,3 @@ void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
-            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
+            const int eff_min = (hcfg.prefill_segment_tokens > 0)
+                ? std::min(hcfg.min_seal_keys, hcfg.prefill_segment_tokens) : hcfg.min_seal_keys;
+            if (hcfg.enabled && pos + n - 1 >= eff_min) {
@@ -2692 +3124,2 @@ void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
-                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
+                        sit != it->second.slots.end() &&
+                        (sit->second.qwen_bank.sealed || sit->second.qwen_seg_bank.total_seal_end > 0)) {
@@ -2795 +3228,3 @@ void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
-            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
+            const int eff_min = (hcfg.prefill_segment_tokens > 0)
+                ? std::min(hcfg.min_seal_keys, hcfg.prefill_segment_tokens) : hcfg.min_seal_keys;
+            if (hcfg.enabled && pos + n - 1 >= eff_min) {
@@ -2801 +3236,2 @@ void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
-                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
+                        sit != it->second.slots.end() &&
+                        (sit->second.qwen_bank.sealed || sit->second.qwen_seg_bank.total_seal_end > 0)) {
@@ -2954,0 +3391,96 @@ void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
+
+static bool q4_rewind_and_remap_slot_banks(Qwen4* q4, bh::State& st, int slot_id, int64_t new_pos,
+                                           bool reconstruct_prefix, int only_layer = -1) {
+    if (!q4) return false;
+    int prev_dev = 0;
+    ck(cudaGetDevice(&prev_dev), "q4 rewind device");
+    struct RestoreDev { int dev; ~RestoreDev() { (void)cudaSetDevice(dev); } } restore_dev{prev_dev};
+    if (prev_dev != q4->device_) ck(cudaSetDevice(q4->device_), "q4 rewind set device");
+
+    auto remap_plane = [&](const void* ptr) {
+        if (!ptr) return;
+        auto pit = st.planes.find(ptr);
+        if (pit == st.planes.end()) return;
+        if (pit->second.punched_rows > 0) {
+            const size_t need = std::min<size_t>(pit->second.plane.max_rows(), pit->second.punched_rows);
+            if (need > 0 && !pit->second.plane.is_range_mapped(0, need))
+                (void)pit->second.plane.ensure_mapped(0, need, q4->st_);
+        }
+        pit->second.punched_rows = 0;
+        pit->second.sealed_at = 0;
+    };
+
+    bool any_cleared = false;
+    bool any_reconstructed = false;
+    const int il_begin = (only_layer >= 0) ? only_layer : 0;
+    const int il_end = (only_layer >= 0) ? (only_layer + 1) : int(q4->blocks_.size());
+    for (int il = il_begin; il < il_end; ++il) {
+        const auto& b = q4->blocks_[size_t(il)];
+        if (!q4->runs(il) || b.gdn) continue;
+        const auto info = visit(q4, Model::qwen4, slot_id, il, 0, il);
+        auto sit = st.slots.find(bh::slot_key(info));
+        if (sit == st.slots.end()) continue;
+        auto& slot = sit->second;
+        const auto c = q4cache(q4, b, slot_id);
+        const auto remap_kv = [&]() {
+            remap_plane(c.k);
+            remap_plane(c.ks);
+            remap_plane(c.v);
+            remap_plane(c.vs);
+        };
+        if (slot.qwen_seg_bank.total_seal_end > 0 && slot.qwen_seg_bank.total_seal_end > new_pos) {
+            remap_kv();
+            slot.qwen_seg_bank.reset();
+            slot.kv_punched_end = 0;
+            any_cleared = true;
+        }
+        if (slot.qsa_idx_bank.sealed_blocks > 0) {
+            const int ib = std::max(1, b.idx_block > 0 ? b.idx_block : slot.qsa_idx_bank.idx_block);
+            if (int64_t(slot.qsa_idx_bank.sealed_blocks) * ib > new_pos) {
+                float* pool = b.idx_pool
+                    ? static_cast<float*>((slot_id == q4->bound_) ? static_cast<void*>(b.idx_pool)
+                                                                  : q4->seq_buf(slot_id, b.idx_pool))
+                    : nullptr;
+                remap_plane(pool);
+                if (reconstruct_prefix && new_pos > 0 && pool) {
+                    const int rec_blocks = std::min<int>(slot.qsa_idx_bank.sealed_blocks, int((new_pos + ib - 1) / ib));
+                    if (rec_blocks > 0) {
+                        (void)herd::qsa_compress::reconstruct_idx_range(
+                            slot.qsa_idx_bank, 0, rec_blocks, pool, q4->st_);
+                        any_reconstructed = true;
+                    }
+                }
+                slot.qsa_idx_bank.reset();
+                slot.idx_punched_blocks = 0;
+                any_cleared = true;
+            }
+        }
+        if (slot.qsa_kv_bank.sealed_tokens > 0 && slot.qsa_kv_bank.sealed_tokens > new_pos) {
+            remap_kv();
+            if (reconstruct_prefix && new_pos > 0) {
+                const int rec_toks = std::min<int>(slot.qsa_kv_bank.sealed_tokens, int(new_pos));
+                if (rec_toks > 0) {
+                    (void)herd::qsa_compress::reconstruct_kv_range(
+                        slot.qsa_kv_bank, 0, rec_toks,
+                        reinterpret_cast<uint8_t*>(c.k), c.ks,
+                        reinterpret_cast<uint8_t*>(c.v), c.vs, q4->st_);
+                    any_reconstructed = true;
+                }
+            }
+            slot.qsa_kv_bank.reset();
+            slot.kv_punched_end = 0;
+            any_cleared = true;
+        }
+    }
+    if (any_reconstructed)
+        ck(cudaStreamSynchronize(cs(q4->st_)), "q4 rewind reconstruct sync");
+    if (any_cleared) {
+        ++st.graph_epoch;
+        if (q4->opt_.graphs) {
+            q4->drop_recordings();
+            q4->trim_step_graphs(0, true);
+        }
+    }
+    return any_cleared;
+}
+
@@ -2960 +3492 @@ int q4_head_key(const Qwen4* ce, int il, int n) {
-    if (!providers[1] || !q4compressed(e) || b.gdn) return orig;
+    if ((!providers[1] && !q4_qsa_compress_active()) || !q4compressed(e) || b.gdn) return orig;
@@ -2963,0 +3496,9 @@ int q4_head_key(const Qwen4* ce, int il, int n) {
+        if (e->opt_.graphs && it != table.end()) {
+            for (const auto& [_, sl] : it->second.slots) {
+                if (sl.qwen_seg_bank.total_seal_end > 0 || sl.qsa_idx_bank.sealed_blocks > 0 ||
+                    sl.qsa_kv_bank.sealed_tokens > 0) {
+                    e->rec_off_ = std::max(e->rec_off_, 1);
+                    break;
+                }
+            }
+        }
@@ -2981 +3522,5 @@ int q4_head_key(const Qwen4* ce, int il, int n) {
-            sealed = bank.sealed;
+            q4_rewind_and_remap_slot_banks(e, it->second, e->bound(), pos, /*reconstruct_prefix=*/pos > 0, il);
+            if ((sit->second.qsa_idx_bank.sealed_blocks > 0 || sit->second.qsa_kv_bank.sealed_tokens > 0 ||
+                 sit->second.qwen_seg_bank.total_seal_end > 0) && e->opt_.graphs)
+                e->rec_off_ = std::max(e->rec_off_, 1);
+            sealed = bank.sealed || sit->second.qwen_seg_bank.total_seal_end > 0;
@@ -3028,0 +3574,4 @@ void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
+    int prev_save_dev = 0;
+    ck(cudaGetDevice(&prev_save_dev), "Qwen4 save device");
+    struct RestoreSaveDev { int dev; ~RestoreSaveDev() { (void)cudaSetDevice(dev); } } restore_save_dev{prev_save_dev};
+    if (prev_save_dev != e->device_) ck(cudaSetDevice(e->device_), "Qwen4 save set device");
@@ -3054,0 +3604,26 @@ void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
+    auto find_slot_for_ptr = [&](const void* live_ptr, int& out_plane_kind) -> const bh::Slot* {
+        out_plane_kind = -1;
+        if (state == bh::states().end()) return nullptr;
+        for (int il = 0; il < int(e->blocks_.size()); ++il) {
+            const auto& b = e->blocks_[size_t(il)];
+            if (!e->runs(il) || b.gdn) continue;
+            const auto c = q4cache(e, b, src_seq);
+            const void* idx_p = b.idx_block > 0
+                ? ((src_seq == e->bound_) ? static_cast<const void*>(b.idx_pool)
+                                          : e->seq_buf(src_seq, b.idx_pool))
+                : nullptr;
+            int kind = -1;
+            if (live_ptr == c.k) kind = 0;
+            else if (live_ptr == c.ks) kind = 1;
+            else if (live_ptr == c.v) kind = 2;
+            else if (live_ptr == c.vs) kind = 3;
+            else if (idx_p && live_ptr == idx_p) kind = 4;
+            if (kind >= 0) {
+                out_plane_kind = kind;
+                const auto info = visit(e, Model::qwen4, src_seq, il, 0, il);
+                auto sit = state->second.slots.find(bh::slot_key(info));
+                return sit != state->second.slots.end() ? &sit->second : nullptr;
+            }
+        }
+        return nullptr;
+    };
@@ -3057,0 +3633,3 @@ void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
+        const bh::ColdPlane* cold = nullptr;
+        if (state != bh::states().end())
+            if (auto i = state->second.planes.find(live_ptr); i != state->second.planes.end()) cold = &i->second;
@@ -3059,5 +3637,34 @@ void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
-            const bh::ColdPlane* cold=nullptr;
-            if (state!=bh::states().end())
-                if (auto i=state->second.planes.find(live_ptr);i!=state->second.planes.end()) cold=&i->second;
-            if (cold) cold->download(first,n,dst);
-            else ck(cudaMemcpy(dst,src+first*width,n*width,cudaMemcpyDeviceToHost),"Qwen4 save KV plane");
+            if (cold && cold->no_shadow && cold->punched_rows > 0 && first < int64_t(cold->punched_rows)) {
+                int kind = -1;
+                const bh::Slot* sl = find_slot_for_ptr(live_ptr, kind);
+                const int64_t rec_end = std::min<int64_t>(first + n, int64_t(cold->punched_rows));
+                const int64_t rec_n = rec_end - first;
+                if (sl && sl->qsa_kv_bank.sealed_tokens >= rec_end && kind >= 0 && kind <= 3) {
+                    const auto p = q4_planes(e);
+                    uint8_t *tk = nullptr, *tv = nullptr;
+                    uint16_t *tks = nullptr, *tvs = nullptr;
+                    ck(cudaMalloc(&tk, size_t(rec_n) * p.key_codes), "QSA save recon k");
+                    ck(cudaMalloc(&tks, size_t(rec_n) * p.key_scales), "QSA save recon ks");
+                    ck(cudaMalloc(&tv, size_t(rec_n) * p.value_codes), "QSA save recon v");
+                    ck(cudaMalloc(&tvs, size_t(rec_n) * p.value_scales), "QSA save recon vs");
+                    const bool ok = herd::qsa_compress::reconstruct_kv_range(
+                        sl->qsa_kv_bank, int(first), int(rec_end), tk, tks, tv, tvs, e->st_);
+                    ck(cudaStreamSynchronize(cs(e->st_)), "QSA save recon kv sync");
+                    const void* tmp_p = kind == 0 ? static_cast<const void*>(tk)
+                                      : kind == 1 ? static_cast<const void*>(tks)
+                                      : kind == 2 ? static_cast<const void*>(tv)
+                                                  : static_cast<const void*>(tvs);
+                    if (ok) ck(cudaMemcpy(dst, tmp_p, size_t(rec_n) * width, cudaMemcpyDeviceToHost), "QSA save recon kv D2H");
+                    else std::memset(dst, 0, size_t(rec_n) * width);
+                    cudaFree(tk); cudaFree(tks); cudaFree(tv); cudaFree(tvs);
+                } else {
+                    std::memset(dst, 0, size_t(rec_n) * width);
+                }
+                if (rec_n < n)
+                    ck(cudaMemcpy(dst + size_t(rec_n) * width, src + size_t(rec_end) * width,
+                                  size_t(n - rec_n) * width, cudaMemcpyDeviceToHost), "Qwen4 save live KV tail");
+            } else if (cold) {
+                cold->download(first, n, dst);
+            } else {
+                ck(cudaMemcpy(dst, src + first * width, n * width, cudaMemcpyDeviceToHost), "Qwen4 save KV plane");
+            }
@@ -3067,3 +3674,25 @@ void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
-            if (hi > lo)
-                ck(cudaMemcpy2D(dst + (lo * per + per - 1 - first) * width, per * width,
-                    src + lo * width, width, width, hi - lo, cudaMemcpyDeviceToHost), "Qwen4 save QSA pool");
+            if (hi > lo) {
+                if (cold && cold->no_shadow && cold->punched_rows > 0 && lo < int64_t(cold->punched_rows)) {
+                    int kind = -1;
+                    const bh::Slot* sl = find_slot_for_ptr(live_ptr, kind);
+                    const int64_t rec_hi = std::min<int64_t>(hi, int64_t(cold->punched_rows));
+                    const int64_t rec_b = rec_hi - lo;
+                    if (sl && sl->qsa_idx_bank.sealed_blocks >= rec_hi) {
+                        float* tidx = nullptr;
+                        ck(cudaMalloc(&tidx, size_t(rec_b) * width), "QSA save recon idx");
+                        const bool ok = herd::qsa_compress::reconstruct_idx_range(
+                            sl->qsa_idx_bank, int(lo), int(rec_hi), tidx, e->st_);
+                        ck(cudaStreamSynchronize(cs(e->st_)), "QSA save recon idx sync");
+                        if (ok)
+                            ck(cudaMemcpy2D(dst + (lo * per + per - 1 - first) * width, per * width,
+                                tidx, width, width, size_t(rec_b), cudaMemcpyDeviceToHost), "QSA save recon idx D2H");
+                        cudaFree(tidx);
+                    }
+                    if (hi > rec_hi)
+                        ck(cudaMemcpy2D(dst + (rec_hi * per + per - 1 - first) * width, per * width,
+                            src + rec_hi * width, width, width, size_t(hi - rec_hi), cudaMemcpyDeviceToHost), "Qwen4 save QSA pool tail");
+                } else {
+                    ck(cudaMemcpy2D(dst + (lo * per + per - 1 - first) * width, per * width,
+                        src + lo * width, width, width, hi - lo, cudaMemcpyDeviceToHost), "Qwen4 save QSA pool");
+                }
+            }
@@ -3086 +3715,14 @@ void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t f
-    if (auto i = bh::states().find(e); i != bh::states().end()) i->second.restore(e->st_);
+    if (auto i = bh::states().find(e); i != bh::states().end()) {
+        i->second.restore(e->st_);
+        if (q4_vmm_prod || q4_qsa_compress_active()) {
+            q4_rewind_and_remap_slot_banks(e, i->second, e->bound(), first, /*reconstruct_prefix=*/first > 0);
+            for (const auto& buf : e->bufs_) {
+                if (auto pit = i->second.planes.find(buf.p); pit != i->second.planes.end()) {
+                    const size_t per = size_t(std::max(1, pit->second.per));
+                    const size_t first_row = size_t(first) / per;
+                    if (first_row < pit->second.punched_rows) pit->second.punched_rows = first_row;
+                    if (first_row < pit->second.sealed_at) pit->second.sealed_at = first_row;
+                }
+            }
+        }
+    }
@@ -3726,0 +4369,22 @@ void cover(Engine* e,int64_t end) {
+    if (q4_vmm_prod && dynamic_cast<Qwen4*>(e)) {
+        const auto target = std::max(end, e->kv_rows_for(end));
+        std::vector<herd::vmm::VmmKvPlane::Range> missing;
+        size_t bytes = 0;
+        for (const auto& buf : e->bufs_) {
+            auto pit = state.planes.find(buf.p);
+            if (pit == state.planes.end()) continue;
+            auto& p = pit->second;
+            const size_t per = size_t(std::max(1, p.per));
+            const size_t end_rows = (size_t(end) + per - 1) / per;
+            const size_t target_rows = (size_t(target) + per - 1) / per;
+            const size_t first = p.punched_rows;
+            if (end_rows <= first || p.plane.is_range_mapped(first, end_rows)) continue;
+            const auto to = std::min<size_t>(std::max<size_t>(target_rows, end_rows), p.plane.max_rows());
+            bytes += p.plane.missing_bytes(first, to);
+            missing.push_back({&p.plane, first, to});
+        }
+        if (!missing.empty() && (!e->ensure_vram_for_kv(bytes, true) ||
+            !herd::vmm::VmmKvPlane::ensure_ranges(missing.data(), missing.size(), e->st_)))
+            throw KvFull("not enough VRAM to map required Qwen4 prod VMM KV; existing rows are preserved");
+        return;
+    }
@@ -3797,0 +4462,9 @@ void keep(Engine* e,int n) {
+    if (n < offered && (q4_vmm_prod || q4_qsa_compress_active())) {
+        const int64_t kept_end = first + n;
+        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
+            if (auto* q4 = dynamic_cast<Qwen4*>(cur)) {
+                if (auto i = bh::states().find(cur); i != bh::states().end())
+                    q4_rewind_and_remap_slot_banks(q4, i->second, cur->bound(), kept_end, /*reconstruct_prefix=*/kept_end > 0);
+            }
+        }
+    }
@@ -3847,0 +4521,21 @@ void reset(Engine* e) {
+    if (is_top && (q4_vmm_prod || q4_qsa_compress_active())) {
+        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
+            if (auto i = bh::states().find(cur); i != bh::states().end()) {
+                const unsigned bound_slot = unsigned(cur->bound());
+                for (const auto& buf : cur->bufs_) {
+                    if (auto pit = i->second.planes.find(buf.p); pit != i->second.planes.end()) {
+                        pit->second.sealed_at = 0;
+                        pit->second.punched_rows = 0;
+                    }
+                }
+                for (auto& [key, slot] : i->second.slots) {
+                    if (key.first != bound_slot) continue;
+                    slot.qwen_seg_bank.reset();
+                    slot.qsa_idx_bank.reset();
+                    slot.qsa_kv_bank.reset();
+                    slot.kv_punched_end = 0;
+                    slot.idx_punched_blocks = 0;
+                }
+            }
+        }
+    }
@@ -3871 +4565 @@ void reset(Engine* e) {
-                     (q4_vmm && dynamic_cast<Qwen4*>(e) != nullptr) ||
+                     ((q4_vmm || q4_vmm_prod) && dynamic_cast<Qwen4*>(e) != nullptr) ||
@@ -3880 +4574,4 @@ void reset(Engine* e) {
-                    if (slot.qwen_bank.sealed || slot.banked) {
+                    if (slot.qwen_bank.sealed || slot.banked ||
+                        slot.qwen_seg_bank.total_seal_end > 0 ||
+                        slot.qsa_idx_bank.sealed_blocks > 0 ||
+                        slot.qsa_kv_bank.sealed_tokens > 0) {
@@ -3946,0 +4644,31 @@ void load_state(Engine* e, const uint8_t* src, int64_t pos) {
+    if (pos < old_pos && (q4_vmm_prod || q4_qsa_compress_active())) {
+        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
+            if (auto i = bh::states().find(cur); i != bh::states().end()) {
+                const unsigned bound_slot = unsigned(cur->bound());
+                for (const auto& buf : cur->bufs_) {
+                    if (auto pit = i->second.planes.find(buf.p); pit != i->second.planes.end()) {
+                        const size_t per = size_t(std::max(1, pit->second.per));
+                        const size_t p_row = size_t(std::max<int64_t>(0, pos)) / per;
+                        if (p_row < pit->second.punched_rows) pit->second.punched_rows = p_row;
+                        if (p_row < pit->second.sealed_at) pit->second.sealed_at = p_row;
+                    }
+                }
+                for (auto& [key, slot] : i->second.slots) {
+                    if (key.first != bound_slot) continue;
+                    if (slot.qwen_seg_bank.total_seal_end > pos) {
+                        slot.qwen_seg_bank.reset();
+                        slot.kv_punched_end = 0;
+                    }
+                    if (slot.qsa_idx_bank.sealed_blocks > 0 &&
+                        int64_t(slot.qsa_idx_bank.sealed_blocks) * std::max(1, slot.qsa_idx_bank.idx_block) > pos) {
+                        slot.qsa_idx_bank.reset();
+                        slot.idx_punched_blocks = 0;
+                    }
+                    if (slot.qsa_kv_bank.sealed_tokens > pos) {
+                        slot.qsa_kv_bank.reset();
+                        slot.kv_punched_end = 0;
+                    }
+                }
+            }
+        }
+    }
@@ -4054,0 +4783,50 @@ void copy_seq(Engine* e, int from, int to) {
+    if (!moved && is_top && from != to && q4_vmm_prod) {
+        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
+            auto st_it = bh::states().find(cur);
+            if (st_it == bh::states().end()) continue;
+            int prev_copy_dev = 0;
+            ck(cudaGetDevice(&prev_copy_dev), "copy_seq prod device");
+            struct RestoreCopyDev { int dev; ~RestoreCopyDev() { (void)cudaSetDevice(dev); } } restore_copy_dev{prev_copy_dev};
+            if (prev_copy_dev != cur->device_) ck(cudaSetDevice(cur->device_), "copy_seq prod set device");
+            const int64_t src_pos = (from == cur->bound_) ? cur->pos_ : cur->seqs_[size_t(from)].pos;
+            const auto remap_if_punched = [&](int slot_id) {
+                const auto& bufs = (slot_id == cur->bound_) ? cur->bufs_ : cur->seqs_[size_t(slot_id)].bufs;
+                for (const auto& buf : bufs) {
+                    auto pit = st_it->second.planes.find(buf.p);
+                    if (pit == st_it->second.planes.end() || pit->second.punched_rows == 0) continue;
+                    const size_t per = size_t(std::max(1, pit->second.per));
+                    const size_t need = std::min<size_t>(
+                        pit->second.plane.max_rows(),
+                        std::max<size_t>(pit->second.punched_rows, (size_t(std::max<int64_t>(0, src_pos)) + per - 1) / per));
+                    if (need > 0 && !pit->second.plane.is_range_mapped(0, need))
+                        (void)pit->second.plane.ensure_mapped(0, need, cur->st_);
+                    pit->second.sealed_at = 0;
+                    pit->second.punched_rows = 0;
+                }
+            };
+            remap_if_punched(to);
+            remap_if_punched(from);
+            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_qsa_compress_active()) {
+                for (int il = 0; il < int(q4->blocks_.size()); ++il) {
+                    const auto& b = q4->blocks_[size_t(il)];
+                    if (!q4->runs(il) || b.gdn) continue;
+                    const auto info = visit(cur, Model::qwen4, from, il, 0, il);
+                    auto sit = st_it->second.slots.find(bh::slot_key(info));
+                    if (sit == st_it->second.slots.end()) continue;
+                    if (sit->second.qsa_idx_bank.sealed_blocks > 0 && b.idx_pool) {
+                        auto* pool = static_cast<float*>(cur->seq_buf(from, b.idx_pool));
+                        (void)herd::qsa_compress::reconstruct_idx_range(
+                            sit->second.qsa_idx_bank, 0, sit->second.qsa_idx_bank.sealed_blocks, pool, cur->st_);
+                    }
+                    if (sit->second.qsa_kv_bank.sealed_tokens > 0) {
+                        const auto c = q4cache(q4, b, from);
+                        (void)herd::qsa_compress::reconstruct_kv_range(
+                            sit->second.qsa_kv_bank, 0, sit->second.qsa_kv_bank.sealed_tokens,
+                            reinterpret_cast<uint8_t*>(c.k), c.ks,
+                            reinterpret_cast<uint8_t*>(c.v), c.vs, cur->st_);
+                    }
+                }
+                ck(cudaStreamSynchronize(cs(cur->st_)), "copy_seq QSA reconstruct sync");
+            }
+        }
+    }
@@ -4068,0 +4847,19 @@ void copy_seq(Engine* e, int from, int to) {
+        if (q4_vmm_prod || q4_qsa_compress_active()) {
+            if (auto st_it = bh::states().find(cur); st_it != bh::states().end()) {
+                const auto& dst_bufs = (to == cur->bound_) ? cur->bufs_ : cur->seqs_[size_t(to)].bufs;
+                for (const auto& buf : dst_bufs) {
+                    if (auto pit = st_it->second.planes.find(buf.p); pit != st_it->second.planes.end()) {
+                        pit->second.sealed_at = 0;
+                        pit->second.punched_rows = 0;
+                    }
+                }
+                for (auto& [key, slot] : st_it->second.slots) {
+                    if (key.first != unsigned(to)) continue;
+                    slot.qwen_seg_bank.reset();
+                    slot.qsa_idx_bank.reset();
+                    slot.qsa_kv_bank.reset();
+                    slot.kv_punched_end = 0;
+                    slot.idx_punched_blocks = 0;
+                }
+            }
+        }
@@ -4712 +5509 @@ bool plan_batch_graph(strata::poly::Engine& base, const strata::poly::Engine::Ro
-    if (!cfg.enabled) return false;
+    if (!cfg.enabled || cfg.prefill_segment_tokens > 0 || q4_qsa_compress_active()) return false;

#endif

// === HERD_QWEN4_VMM_PROD, HERD_HACHI_PREFILL_SEGMENT, HERD_QSA_COMPRESS_IDX, HERD_QSA_COMPRESS_KV (STRIP_LOSER_OFF, features/turboquant-kv/tests/cuda/qwen4_state_test.cpp & .py) ===
#if 0
diff --git a/features/turboquant-kv/tests/cuda/qwen4_state_test.cpp b/features/turboquant-kv/tests/cuda/qwen4_state_test.cpp
index 911974b..38c2430 100644
--- a/features/turboquant-kv/tests/cuda/qwen4_state_test.cpp
+++ b/features/turboquant-kv/tests/cuda/qwen4_state_test.cpp
@@ -713,0 +714,36 @@ void exercise_hachi_saw4(Qwen4& e, std::string_view spec, bool graph) {
+    if (spec == "b2_segmented_b0") {
+        // Option B2 segmented mid-prefill seal + VMM hole-punching (batch=0 single slot).
+        e.bind(0);
+        eval_chunked(e, make_seq_tokens(12288, 1), 256, false);
+        for (int32_t t : {3, 5, 2, 6}) {
+            e.eval(&t, 1, true);
+            print(read(e.logits()));
+        }
+        return;
+    }
+    if (spec == "b2_segmented_b2") {
+        // Option B2 segmented mid-prefill seal + VMM hole-punching (batch=2 multi-slot).
+        const int slots[]{1, 2};
+        e.bind(1);
+        eval_chunked(e, make_seq_tokens(12288, 1), 256, false);
+        e.bind(2);
+        eval_chunked(e, make_seq_tokens(12288, 4), 256, false);
+        e.bind(0);
+        for (int s = 0; s < 4; ++s) {
+            const int32_t f[2]{(s + 1) % 8, (s * 3 + 2) % 8};
+            e.step(slots, f, 2);
+            print(read(e.logits_of(0)));
+            print(read(e.logits_of(1)));
+        }
+        return;
+    }
+    if (spec == "qsa_compress_e2e") {
+        // QSA row-preserving compression E2E: crosses dense_limit=2051 and 16384-tok 2 MiB VMM idx_pool + KV pages.
+        e.bind(0);
+        eval_chunked(e, make_seq_tokens(17408, 2), 256, false);
+        for (int32_t t : {1, 6, 3, 5, 2}) {
+            e.eval(&t, 1, true);
+            print(read(e.logits()));
+        }
+        return;
+    }

diff --git a/features/turboquant-kv/tests/cuda/qwen4_state_test.py b/features/turboquant-kv/tests/cuda/qwen4_state_test.py
index ffb2416..640a553 100755
--- a/features/turboquant-kv/tests/cuda/qwen4_state_test.py
+++ b/features/turboquant-kv/tests/cuda/qwen4_state_test.py
@@ -9 +9 @@ sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
-from cuda_model_paths import LAYOUTS, qwen4_model
+from cuda_model_paths import LAYOUTS, qwen4_model, write_model
@@ -112 +112 @@ def regression_matrix(exe, model, has_yarn):
-def run_hachi_saw4(exe, model, spec, batch, graphs, max_ctx, modules, layout="saw4k4v", **switches):
+def run_hachi_saw4(exe, model, spec, batch, graphs, max_ctx, modules, layout="saw4k4v", timeout=10, **switches):
@@ -117 +117 @@ def run_hachi_saw4(exe, model, spec, batch, graphs, max_ctx, modules, layout="sa
-        env=env, text=True, capture_output=True, timeout=10)
+        env=env, text=True, capture_output=True, timeout=timeout)
@@ -342,0 +343,178 @@ def main(exe):
+def _rows_cosine(a, b):
+    ab = sum(x * y for ra, rb in zip(a, b) for x, y in zip(ra, rb))
+    aa = sum(x * x for ra in a for x in ra)
+    bb = sum(y * y for rb in b for y in rb)
+    if aa == 0.0 and bb == 0.0:
+        return 1.0
+    if aa == 0.0 or bb == 0.0:
+        return 0.0
+    return ab / ((aa ** 0.5) * (bb ** 0.5))
+
+
+def _assert_all_finite(rows, label):
+    import math
+    assert rows, (label, "empty logits")
+    for r in rows:
+        assert all(math.isfinite(x) for x in r), (label, "non-finite logit", r)
+
+
+def _qwen4_qsa128_model(path, ratio=4, top_k=2048):
+    """Synthetic mixed-state Qwen4 GGUF matching production QSA compression geometry (idx_dim=128, rope_dim=64)."""
+    import math
+    import struct
+    dim, rank, head, idx_dim = 256, 16, 256, 128
+    heads, kv, layers = 4, 2, 3
+    weights = []
+
+    def fill(name, shape, value=0.):
+        weights.append((name, shape, 0, struct.pack("<f", value) * math.prod(shape)))
+
+    def project(name, rows, cols, salt, gain=1.):
+        payload = bytearray(rows * cols * 4)
+        for r in range(rows):
+            c = (r + salt) % cols
+            struct.pack_into("<f", payload, (r * cols + c) * 4, gain)
+            struct.pack_into("<f", payload, (r * cols + (c + 3) % cols) * 4, -.31 * gain)
+        weights.append((name, (cols, rows), 0, payload))
+
+    weights.append(("token_embd.weight", (dim, 8), 0,
+                    struct.pack(f"<{dim * 8}f", *(math.sin(i * .123) + .4 * math.cos(i * .617)
+                                                  for i in range(dim * 8)))))
+    fill("per_layer_token_embd.weight", (dim, 8), .025)
+    fill("output_hc_norm.weight", (dim,), 1.)
+    fill("output_hc_down.weight", (dim, rank))
+    fill("output_hc_up.weight", (rank, dim))
+    for layer in range(layers):
+        prefix = f"blk.{layer}."
+        for branch in ("hc_attn", "hc_ffn"):
+            fill(prefix + branch + "_norm.weight", (dim,), 1.)
+            fill(prefix + branch + "_down.weight", (dim, rank))
+            fill(prefix + branch + "_up.weight", (rank, dim))
+            fill(prefix + branch + "_inject.weight", (dim, 1))
+        if layer == 1:
+            for name, rows, salt, gain in (("attn_qkv", 384, 5, .25), ("attn_gate", 128, 9, .3),
+                                           ("ssm_beta", 1, 3, .04), ("ssm_alpha", 1, 23, .04)):
+                project(prefix + name + ".weight", rows, dim, salt, gain)
+            project(prefix + "ssm_out.weight", dim, 128, 2, .08)
+            fill(prefix + "ssm_conv1d.weight", (4, 384), .25)
+            fill(prefix + "ssm_dt.bias", (1,), -.2)
+            fill(prefix + "ssm_a", (1,), -.9)
+            fill(prefix + "ssm_norm.weight", (128,), 1.)
+            project(prefix + "ple_key.weight", dim, dim, 5, .6)
+            project(prefix + "ple_value.weight", dim, dim, 13, .2)
+            for name in ("key", "query", "conv"):
+                fill(prefix + f"ple_norm_{name}.weight", (dim,), 1.)
+            fill(prefix + "ple_conv1d.weight", (2, dim), .08)
+        else:
+            project(prefix + "attn_q.weight", heads * 2 * head, dim, 3 + layer)
+            project(prefix + "attn_k.weight", kv * head, dim, 13 + layer)
+            project(prefix + "attn_v.weight", kv * head, dim, 5 + layer, .4)
+            project(prefix + "attn_output.weight", dim, heads * head, 23 + layer, .45)
+            for name in ("attn_q_norm", "attn_k_norm"):
+                fill(prefix + name + ".weight", (head,), 1.)
+            if layer == layers - 1 and ratio:
+                for name in ("q", "k"):
+                    project(prefix + f"indexer.{name}_proj.weight", idx_dim, dim, 5)
+                    fill(prefix + f"indexer.{name}_norm.weight", (idx_dim,), 1.)
+        fill(prefix + "ffn_gate_inp.weight", (dim, 1))
+        fill(prefix + "ffn_gate_inp_shexp.weight", (dim,))
+        for name, cols, rows in (("gate", dim, 32), ("up", dim, 32), ("down", 32, dim)):
+            weights.append((prefix + f"ffn_{name}_exps.weight", (cols, rows, 1), 8, bytes(cols * rows // 32 * 34)))
+            fill(prefix + f"ffn_{name}_shexp.weight", (cols, rows))
+    ple = {"ple.layers": [1], "ple.ngram_size": 2, "ple.heads_per_ngram": 1, "ple.conv_kernel": 2,
+           "embedding_length_per_layer_input": dim, "ple.eos_token_id": 0,
+           "ple.layer_multipliers": [31, 7], "ple.head_offsets": [0], "ple.head_vocab_sizes": [8]}
+    write_model(path, "qwen4exp", dim, layers, {
+        "hyper_connection.count": 1, "hyper_connection.low_rank": rank,
+        "attention.head_count": heads, "attention.head_count_kv": kv,
+        "attention.key_length": head, "attention.value_length": head,
+        "ssm.state_size": 128, "ssm.group_count": 1, "ssm.time_step_rank": 1,
+        "ssm.inner_size": 128, "ssm.conv_kernel": 4,
+        "context_length": 96, "rope.dimension_count": 64, "rope.dimension_sections": [11, 11, 10],
+        "attention.recurrent_layers": [0, 1, 0],
+        "attention.compress_ratios": [0] * (layers - 1) + [ratio],
+        "attention.indexer.head_count": 1, "attention.indexer.key_length": idx_dim, "attention.indexer.top_k": top_k,
+        **ple,
+    }, weights)
+
+
+def b2_segmented(exe):
+    with tempfile.TemporaryDirectory(dir=".") as d:
+        model = Path(d) / "b2-segmented.gguf"
+        qwen4_model(model, 4, mixed_state=True, top_k=20000)
+        # kv=2 * 128 B/tok = 256 B/tok -> 8192 tokens crosses one 2 MiB VMM page per plane (4 MiB K+V > bank).
+        b2_env = dict(
+            HERD_HACHI="1",
+            HERD_HACHI_AGGRESSIVE="1",
+            HERD_HACHI_PREFILL_SEGMENT="8192",
+            HERD_HACHI_PREFILL_TAIL="512",
+            HERD_QWEN4_VMM_PROD="1",
+        )
+        base_env = dict(HERD_HACHI="0", HERD_QWEN4_VMM_PROD="0")
+        for spec, batch, expect_rows in (("b2_segmented_b0", 0, 4), ("b2_segmented_b2", 2, 8)):
+            base_res = run_hachi_saw4(exe, model, spec, batch, False, 16384, "turboquant-kv",
+                                      timeout=60, **base_env)
+            cand_res = run_hachi_saw4(exe, model, spec, batch, False, 16384, "turboquant-kv",
+                                      timeout=60, **b2_env)
+            base_rows = parse_rows(base_res.stdout, "logits ")
+            cand_rows = parse_rows(cand_res.stdout, "logits ")
+            _assert_all_finite(base_rows, (spec, "baseline"))
+            _assert_all_finite(cand_rows, (spec, "b2_segmented"))
+            assert len(base_rows) == len(cand_rows) == expect_rows, (
+                spec, len(base_rows), len(cand_rows), expect_rows)
+            cos = _rows_cosine(base_rows, cand_rows)
+            err = rel_l2(base_rows, cand_rows)
+            released = [l for l in cand_res.stderr.splitlines()
+                        if "Qwen4 VMM cold KV released" in l and "segmented" in l]
+            assert released, (spec, "expected segmented VMM cold KV release trace", cand_res.stderr)
+            for line in released:
+                fields = line.split()
+                assert int(fields[6]) > 0, (spec, line)
+            assert cos >= 0.95 and err <= 0.35, (spec, cos, err)
+            print(f"Qwen4 B2 segmented ({spec}): cos={cos:.5f} rel_l2={err:.5f} releases={len(released)}")
+    print("Qwen4 B2 segmented PASS")
+
+
+def qsa_compress(exe):
+    with tempfile.TemporaryDirectory(dir=".") as d:
+        model = Path(d) / "qsa-compress.gguf"
+        _qwen4_qsa128_model(model, ratio=4, top_k=2048)
+        base_res = run_hachi_saw4(exe, model, "qsa_compress_e2e", 0, False, 18432, "turboquant-kv",
+                                  timeout=60, HERD_HACHI="0", HERD_QWEN4_VMM_PROD="0")
+        base_rows = parse_rows(base_res.stdout, "logits ")
+        _assert_all_finite(base_rows, ("qsa_compress_e2e", "baseline"))
+        assert len(base_rows) == 5, len(base_rows)
+
+        variants = (
+            ("idx_only", dict(HERD_QSA_COMPRESS_IDX="4", HERD_QSA_COMPRESS_SEGMENT="8192",
+                              HERD_QWEN4_VMM_PROD="1"), True, False),
+            ("kv_only", dict(HERD_QSA_COMPRESS_KV="1", HERD_QSA_COMPRESS_SEGMENT="8192",
+                             HERD_QWEN4_VMM_PROD="1"), False, True),
+            ("dual_idx_kv", dict(HERD_QSA_COMPRESS_IDX="4", HERD_QSA_COMPRESS_KV="1",
+                                 HERD_QSA_COMPRESS_SEGMENT="8192", HERD_QWEN4_VMM_PROD="1"), True, True),
+        )
+        for name, sw, expect_idx_vmm_punch, expect_kv_vmm_punch in variants:
+            res = run_hachi_saw4(exe, model, "qsa_compress_e2e", 0, False, 18432, "turboquant-kv",
+                                 timeout=60, **sw)
+            rows = parse_rows(res.stdout, "logits ")
+            _assert_all_finite(rows, ("qsa_compress_e2e", name))
+            assert len(rows) == 5, (name, len(rows))
+            cos = _rows_cosine(base_rows, rows)
+            err = rel_l2(base_rows, rows)
+            kv_rel = [l for l in res.stderr.splitlines()
+                      if "Qwen4 VMM cold KV released" in l and "QSA" in l]
+            idx_rel = [l for l in res.stderr.splitlines()
+                       if "Qwen4 VMM QSA idx_pool released" in l]
+            if expect_idx_vmm_punch:
+                assert idx_rel, (name, "expected QSA VMM idx_pool release trace", res.stderr)
+                for line in idx_rel:
+                    assert int(line.split()[6]) > 0, (name, line)
+            if expect_kv_vmm_punch:
+                assert kv_rel, (name, "expected QSA VMM cold KV release trace", res.stderr)
+                for line in kv_rel:
+                    assert int(line.split()[6]) > 0, (name, line)
+            assert cos >= 0.95 and err <= 0.35, (name, cos, err)
+            print(f"Qwen4 QSA compress ({name}): cos={cos:.5f} rel_l2={err:.5f} kv_rel={len(kv_rel)} idx_rel={len(idx_rel)}")
+    print("Qwen4 QSA compress PASS")
+
+
@@ -344 +522 @@ if __name__ == "__main__":
-    if len(sys.argv)>2 and sys.argv[2]=="--cold-vmm":
+    if len(sys.argv) > 2 and sys.argv[2] == "--cold-vmm":
@@ -345,0 +524,4 @@ if __name__ == "__main__":
+    elif len(sys.argv) > 2 and sys.argv[2] == "--b2-segmented":
+        b2_segmented(sys.argv[1])
+    elif len(sys.argv) > 2 and sys.argv[2] == "--qsa-compress":
+        qsa_compress(sys.argv[1])

#endif
