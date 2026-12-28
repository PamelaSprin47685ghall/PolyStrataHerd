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
