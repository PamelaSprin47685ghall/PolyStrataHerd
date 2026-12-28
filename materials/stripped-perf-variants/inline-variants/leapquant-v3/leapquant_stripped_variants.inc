// ============================================================================
// PolyStrataHerd — Archived Stripped/Collapsed Variants for features/leapquant-v3
// ============================================================================
// Standalone reference archive extracted verbatim from:
//   - features/leapquant-v3/src/seams_qwen4.cpp
//   - features/leapquant-v3/src/gdn_leap.hip
// Zero build or #include coupling with production code.
//
// WARNING — CRITICAL HARDWARE HAZARD CONTAINED BELOW:
//   HERD_MUSA_GDN_VSPLIT_WO=2 causes mp_21 512T 27-barrier deadlock / fail-closed
//   abort() -> permanent mtgpu GPU1 VRAM pool leak (3693/16335 MiB, requires
//   watchdog hard-reboot); =4 regresses -7.86% (AGENTS.md §5.1/§5.3).
// ============================================================================


// === HERD_ROCM_GDN_PF_CHUNK / HERD_ROCM_GDN_PF_STRIDED_FUSE (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:231-237) ===
static bool parse_rocm_gdn_bool_env(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid %s=%s (expected unset, \"\", 0, or 1)\n", name, v);
    std::abort();
}


// === HERD_GDN_INT8_EF_MP (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:252-269) ===
// Default OFF + fail-closed switch for the 3-gate Error-Feedback + 4xFP16 outlier GDN INT8 prototype.
bool rocm_gdn_int8_ef_mp_env() {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_GDN_INT8_EF_MP");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant-v3: invalid HERD_GDN_INT8_EF_MP='%s' (expected 0 or 1)\n",
                     v);
        std::abort();
    }();
    return env_on;
}

bool rocm_gdn_i4ef_active(const Qwen4* e) {
    return rocm_gdn_int8_ef_mp_env() && e &&
           e->s_dim_ == herd::leapquant::kHeadDim && e->v_heads_ > 0;
}


// === HERD_ROCM_GDN_PF_CHUNK / HERD_ROCM_GDN_PF_STRIDED_FUSE (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:271-279) ===
bool rocm_gdn_pf_chunk_env() {
    static const bool env_on = parse_rocm_gdn_bool_env("HERD_ROCM_GDN_PF_CHUNK");
    return env_on;
}

bool rocm_gdn_pf_strided_fuse_env() {
    static const bool env_on = parse_rocm_gdn_bool_env("HERD_ROCM_GDN_PF_STRIDED_FUSE");
    return env_on;
}


// === HERD_MUSA_GDN_RAW_FP16 (MAKE_UNCONDITIONAL_ON, features/leapquant-v3/src/seams_qwen4.cpp:282-289) ===
bool musa_gdn_raw_fp16_enabled(const Qwen4* e) {
#if defined(__MUSA_BUILD__)
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_RAW_FP16");
        return !(v && v[0] == '0');
    }();
    if (!env_on || !e) return false;
    return e->s_dim_ == herd::leapquant::kHeadDim &&


// === HERD_MUSA_GDN_INT8_STATE (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:315-334) ===
// Wave X58 Lever B: Opt-in 128x128 INT8 + per-row FP16 scale GDN state compression.
// Strictly default OFF; enables only on "1" and fails closed on invalid values.
bool musa_gdn_int8_state_enabled(const Qwen4* e = nullptr) {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_INT8_STATE");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant-v3: invalid HERD_MUSA_GDN_INT8_STATE='%s' (expected 0 or 1)\n",
                     v);
        std::abort();
    }();
    if (!env_on) return false;
    return e ? musa_gdn_raw_fp16_enabled(e) : true;
#else
    (void)e;
    return false;
#endif
}


// === HERD_MUSA_GDN_SKIP_WO_Q8 (MAKE_UNCONDITIONAL_ON, features/leapquant-v3/src/seams_qwen4.cpp:342-349) ===
bool musa_gdn_skip_wo_q8(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8");
        return !(v && v[0] == '0');
    }();
    // Wave M10-A2: Align with grouped-moe/src/seams.cpp (`is_gdn_gated` drops e->q8_ for all n < 32),
    // eliminating 30-layer dead Q8_1 writes (1.11 MB/beat) and lowering GDN VGPR on B=8 (n=5..8)!
    if (!env_on || !e || n < 1 || n > 31) return false;


// === HERD_MUSA_GDN_FUSE_CONV_EPILOGUE (MAKE_UNCONDITIONAL_ON, features/leapquant-v3/src/seams_qwen4.cpp:360-368) ===
// Wave M1 (O-07 / P0-1) + Wave R4: Zero-barrier fusion of 30-layer GDN conv4+SiLU+past+alpha/beta into
// grouped-moe imma_mixed2 epilogue via zero-coupling weak C ABI. Default ON; set =0 to disable.
bool musa_gdn_fuse_conv_epilogue_enabled() noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    return env_on;
}


// === HERD_MUSA_GDN_FUSE_CONV_R8 (MAKE_UNCONDITIONAL_ON, features/leapquant-v3/src/seams_qwen4.cpp:371-387) ===
// Wave X40-2b: Fail-closed switch for single-seq rows in [5..8] GDN conv4+gates fusion
// into grouped-moe imma_mixed2 epilogue via weak C ABI herd_imma_gdn_mixed2_conv_gates_r8.
// Default ON (unset/""/"1"); set =0 to disable; invalid values abort fail-closed.
[[maybe_unused]]
bool musa_gdn_fuse_conv_r8_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_R8");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_FUSE_CONV_R8='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_VSPLIT_WO (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:390-407) ===
// HARDWARE_HAZARD: =2 causes 512T 27-barrier deadlock / mtgpu GPU1 VRAM pool leak; =4 regresses -7.86%
// Wave M10-Q3 + Wave X41-E: Opt-in zero-atomic, zero-SLC-barrier Split-V GDN (V4=128x256T) paired with
// wo scalar inv_rms fusion via zero-coupling weak C ABI. Default 0 (OFF); set =4 (V4) to enable;
// =2 (V2=64x512T) is disabled fail-closed to prevent mp_21 512T 27-barrier hardware hang.
int musa_gdn_vsplit_wo_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_VSPLIT_WO");
        if (!v || !*v) return 0;
        if (v[0] == '2' && v[1] == '\0') {
            std::fprintf(stderr,
                         "[herd-musa] FATAL: HERD_MUSA_GDN_VSPLIT_WO=2 is disabled fail-closed "
                         "(mp_21 512T 27-barrier hardware hang); use unset/0 or 4\n");
            std::abort();
        }
        if (v[0] == '4' && v[1] == '\0') return 4;
        return 0;
    }();
    return mode;
}


// === HERD_MUSA_WO_PERHEAD128_R16 (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:409-425) ===
// Wave X19-A2: Fail-closed opt-in switch for PerHead128 dp4a wo on rows in [9..16].
// S80 empirical result at B=16 (n=16): 64-barrier dp4a perhead128<16> regresses GPU0 st0 +3.01 ms
// (17xGDN 23.21 -> 25.62 ms) vs hardware IMMA direct_decode<2,false,2>. Default OFF for n>8;
// set =1 to opt in; invalid values abort fail-closed.
bool musa_wo_perhead128_r16_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO_PERHEAD128_R16");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_WO_PERHEAD128_R16='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV (MAKE_UNCONDITIONAL_ON, features/leapquant-v3/src/seams_qwen4.cpp:427-441) ===
// Wave CDM-14: Fail-closed gate-in-SplitV switch (default ON = 1/unset/""; =0 falls back to
// legacy wo-side use_exact_gate path for same-binary A/B). Invalid values abort fail-closed.
bool musa_gdn_vsplit_gate_in_splitv_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_WO_PERHEAD128 (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:443-457) ===
// Wave X4-A + Wave X8-D: Fail-closed PerHead128 wo fusion switch (default ON = 1/unset/"";
// S80 11-arm ablation: beat -117..-259 us across all workloads, b4_mix +6.87 tok/s, 0-ULP; =0 disables).
bool musa_wo_perhead128_enabled() noexcept {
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


// === HERD_MUSA_PLE_CONV_BAR_FIX (MAKE_UNCONDITIONAL_ON, features/leapquant-v3/src/seams_qwen4.cpp:459-473) ===
// Wave X93: Default-OFF fail-closed switch for barrier-safe (.has_barrier=true) single-seq PLE conv_res
// kernel (eliminates GPU0 node#18 +29us forceSplitKick(localBarrier) with strict 0-ULP parity).
[[maybe_unused]] bool musa_ple_conv_bar_fix_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_PLE_CONV_BAR_FIX");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_PLE_CONV_BAR_FIX='%s' "
                     "(expected unset, 0, or 1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_VSPLIT_WO (helpers) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:522-573) ===
// HARDWARE_HAZARD: =2 causes 512T 27-barrier deadlock / mtgpu GPU1 VRAM pool leak; =4 regresses -7.86%
using HasU4GdnScaleWoFn = bool (*)(const void*, int, int, int) noexcept;
using U4DenseGdnScaleDecodeFn = bool (*)(
    const void*, float, int, int, const float*, const float*, float*, int, float, void*) noexcept;

HasU4GdnScaleWoFn resolve_has_u4_gdn_scale_wo() noexcept {
    static const HasU4GdnScaleWoFn fn = []() noexcept -> HasU4GdnScaleWoFn {
        if (&herd_imma_has_u4_gdn_scale_wo != nullptr) return &herd_imma_has_u4_gdn_scale_wo;
        return reinterpret_cast<HasU4GdnScaleWoFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_gdn_scale_wo"));
    }();
    return fn;
}

U4DenseGdnScaleDecodeFn resolve_u4_dense_gdn_scale_decode() noexcept {
    static const U4DenseGdnScaleDecodeFn fn = []() noexcept -> U4DenseGdnScaleDecodeFn {
        if (&herd_imma_u4_dense_gdn_scale_decode != nullptr) return &herd_imma_u4_dense_gdn_scale_decode;
        return reinterpret_cast<U4DenseGdnScaleDecodeFn>(dlsym(RTLD_DEFAULT, "herd_imma_u4_dense_gdn_scale_decode"));
    }();
    return fn;
}

bool musa_gdn_vsplit_wo_eligible(const void* wo_p, int n_in, int n_out, int rows) noexcept {
    const HasU4GdnScaleWoFn has_fn = resolve_has_u4_gdn_scale_wo();
    const U4DenseGdnScaleDecodeFn dec_fn = resolve_u4_dense_gdn_scale_decode();
    return has_fn != nullptr && dec_fn != nullptr && has_fn(wo_p, n_in, n_out, rows);
}

bool musa_gdn_vsplit_wo_decode(const void* wo_p, float out_scale, int n_in, int n_out,
                               const float* x_scaled, const float* ss, float* y,
                               int rows, float eps, void* stream) noexcept {
    const U4DenseGdnScaleDecodeFn dec_fn = resolve_u4_dense_gdn_scale_decode();
    return dec_fn != nullptr && dec_fn(wo_p, out_scale, n_in, n_out, x_scaled, ss, y, rows, eps, stream);
}

using U4DenseGdnScaleGateDecodeFn = bool (*)(
    const void*, float, int, int, const float*, const float*, const float*,
    const float*, std::size_t, bool, float*, int, float, void*) noexcept;

U4DenseGdnScaleGateDecodeFn resolve_u4_dense_gdn_scale_gate_decode() noexcept {
    static const U4DenseGdnScaleGateDecodeFn fn = []() noexcept -> U4DenseGdnScaleGateDecodeFn {
        if (&herd_imma_u4_dense_gdn_scale_gate_decode != nullptr) return &herd_imma_u4_dense_gdn_scale_gate_decode;
        return reinterpret_cast<U4DenseGdnScaleGateDecodeFn>(dlsym(RTLD_DEFAULT, "herd_imma_u4_dense_gdn_scale_gate_decode"));
    }();
    return fn;
}

bool musa_gdn_vsplit_wo_gate_decode(const void* wo_p, float out_scale, int n_in, int n_out,
                                    const float* x_raw, const float* ss, const float* o_norm,
                                    const float* z_base, std::size_t z_row_stride, bool output_sigmoid,
                                    float* y, int rows, float eps, void* stream) noexcept {
    const U4DenseGdnScaleGateDecodeFn dec_fn = resolve_u4_dense_gdn_scale_gate_decode();
    return dec_fn != nullptr && dec_fn(wo_p, out_scale, n_in, n_out, x_raw, ss, o_norm, z_base, z_row_stride, output_sigmoid, y, rows, eps, stream);
}


// === HERD_MUSA_GDN_HEAD32_STAGED_R2 (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:575-626) ===
inline bool musa_gdn_head32_staged_r2_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_STAGED_R2");
        if (!v || !*v || (v[0] == '0' && !v[1])) return false;
        if (v[0] == '1' && !v[1]) return true;
        std::fprintf(stderr, "leapquant-v3: invalid HERD_MUSA_GDN_HEAD32_STAGED_R2='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();
    return enabled;
}

// Only the fused, single-sequence raw FP16 path calls this. The convolution
// has consumed the projection, so proj_ can hold [2][32][4] square sums.
// q8_ stays separate: two 4096-element Q8_1 rows fit CompactX, not both.
bool musa_try_staged_gdn_r2(Qwen4* e, const Qwen4::Block& b, int n, bool int8_state,
                            void* gdn_out_q, float* cur_s, float* snap_s, bool output_sigmoid) {
    if (!musa_gdn_head32_staged_r2_enabled() || n != 2 || int8_state || gdn_out_q || e->opt_.dump ||
        e->v_heads_ != 32 || e->s_dim_ != 128 || e->d_inner_ != 4096 ||
        e->k_heads_ <= 0 || e->k_heads_ > 32 || (e->k_heads_ & (e->k_heads_ - 1)) ||
        b.wo.n_in != 4096 || b.wo.n_out != 2048 || e->rows_ < 2 || e->buf_rows_ < 2 || !e->st_) return false;
    const float* norm = strata::poly::fp(b.o_norm);
    const auto aligned = [](const void* p) { return p && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; };
    if (!aligned(cur_s) || !aligned(e->qkv_) || !aligned(e->alpha_) || !aligned(e->beta_) ||
        !aligned(e->qkv_gate_) || !aligned(e->gated_) || !aligned(e->proj_) || !aligned(e->q8_) ||
        !aligned(norm) || !e->ao_ || e->proj_ == e->gated_ || e->proj_ == e->qkv_ ||
        e->q8_ == e->gated_ || e->q8_ == e->proj_) return false;
    if (e->snap_bits_ && (!aligned(snap_s) || snap_s == cur_s || e->rec_n_ % 4)) return false;
    if (!musa_gdn_vsplit_wo_eligible(b.wo.p, 4096, 2048, n)) return false;
    if (!herd_imma_has_staged_gdn_wo_r2 || !herd_imma_staged_gdn_wo_r2) {
        std::fprintf(stderr, "leapquant-v3: missing staged GDN wo provider\n");
        std::abort();
    }
    if (!herd_imma_has_staged_gdn_wo_r2(b.wo.p)) return false;

    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_staged_r2(
        e->qkv_, e->alpha_, e->beta_, cur_s, e->gated_, e->proj_, e->k_heads_, e->rms_eps_,
        e->st_, snap_s, e->rec_n_, e->snap_bits_);
    // Once state is advanced, a fallback would apply both tokens twice.
    const int conv = (2 * e->k_heads_ + 32) * 128;
    if (!herd_imma_staged_gdn_wo_r2(b.wo.p, b.wo.scale, e->gated_, e->proj_, norm,
                                     e->qkv_gate_ + conv, conv + 4096, output_sigmoid,
                                     e->ao_, e->rms_eps_, e->q8_, e->st_)) {
        std::fprintf(stderr, "leapquant-v3: staged GDN wo rejected after state update\n");
        std::abort();
    }
    static thread_local bool reported = false;
    if (!reported) {
        std::fprintf(stderr, "[herd-x102] staged_gdn_r2 n=4096\n");
        reported = true;
    }
    return true;
}


// === HERD_MUSA_GDN_HEAD_AMAX_QUANT (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:628-669) ===
// Wave X94 (2B-1): Fail-closed switch for GDN head-amax fused 64-CTA quantize + 256-CTA pxsum wo decode.
// Default OFF (unset/""/"0"); set =1 to enable; invalid values abort fail-closed.
bool musa_gdn_head_amax_quant_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD_AMAX_QUANT");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant-v3: invalid HERD_MUSA_GDN_HEAD_AMAX_QUANT='%s' (expected 0 or 1)\n",
                     v);
        std::abort();
    }();
    return enabled;
}

using U4DenseDecodeFromHamaxR2Fn = bool (*)(
    const void*, float, int, int, const float*, const float*, float*, int, void*) noexcept;

U4DenseDecodeFromHamaxR2Fn resolve_u4_dense_decode_from_hamax_r2() noexcept {
    static const U4DenseDecodeFromHamaxR2Fn fn = []() noexcept -> U4DenseDecodeFromHamaxR2Fn {
        if (&herd_imma_u4_dense_decode_from_hamax_r2 != nullptr) return &herd_imma_u4_dense_decode_from_hamax_r2;
        return reinterpret_cast<U4DenseDecodeFromHamaxR2Fn>(
            dlsym(RTLD_DEFAULT, "herd_imma_u4_dense_decode_from_hamax_r2"));
    }();
    return fn;
}

bool musa_has_u4_dense_ptr(const void* ptr) noexcept {
    using HasU4DenseFn = bool (*)(const void*) noexcept;
    static const HasU4DenseFn has_u4_dense = []() noexcept -> HasU4DenseFn {
        if (&herd_imma_has_u4_dense != nullptr) return &herd_imma_has_u4_dense;
        return reinterpret_cast<HasU4DenseFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));
    }();
    return has_u4_dense != nullptr && has_u4_dense(ptr);
}

bool musa_u4_dense_decode_from_hamax_r2(const void* wo_p, float out_scale, int n_in, int n_out,
                                        const float* x, const float* head_amax, float* y,
                                        int rows, void* stream) noexcept {
    const U4DenseDecodeFromHamaxR2Fn fn = resolve_u4_dense_decode_from_hamax_r2();
    return fn != nullptr && fn(wo_p, out_scale, n_in, n_out, x, head_amax, y, rows, stream);
}


// === HERD_GDN_INT8_EF_MP (q4_layer_gdn_floats) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:678-685) ===
#if defined(STRATA_USE_HIP)
    if (rocm_gdn_i4ef_active(e)) {
        const std::size_t rows = std::size_t(e->s_dim_);
        const std::size_t per_head_bytes = herd::leapquant::GdnI4EfRowLayout::bytes_for_rows(rows);
        return std::size_t(3) * e->conv_dim_ +
               std::size_t(e->v_heads_) * (per_head_bytes / sizeof(float));
    }
#endif


// === HERD_MUSA_PLE_FUSED_GATE_CONV (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1186-1202) ===
    static const bool ple_fused_on = [] {
        const char* v = std::getenv("HERD_MUSA_PLE_FUSED_GATE_CONV");
        return v && v[0] == '1';
    }();
    e->lin_pair(b.ple_key, b.ple_value, e->ple_emb_, e->ple_k_, e->ple_v_, n, nullptr);

    if (chain_rows || graph_verifier) {
        const bool v2 = chain_rows != 0;
        float* ple_ws = e->step_snap_ + q4_ple_ws_offset(*e, v2);
        const auto* dev_plan = reinterpret_cast<const PleVerifyPlan*>(graph_verifier + e->n_gdn_);
        if (ple_fused_on && !v2 && graph_slots >= 2) {
            herd::leapquant::leap_q4_ple_gate_norm_conv_verify_device(dev_plan, graph_slots, ple_ws,
                e->ple_k_, e->ple_v_, strata::poly::fp(b.ple_norm_key), strata::poly::fp(b.ple_norm_query),
                strata::poly::fp(b.ple_norm_conv), strata::poly::fp(b.ple_conv1d), e->r_,
                e->n_embd_, e->hc_, e->ple_conv_k_, e->ple_dil_, e->rms_eps_, e->st_);
            return;
        }


// === HERD_ROCM_GDN_PF_CHUNK / HERD_ROCM_GDN_PF_STRIDED_FUSE (gdn dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1248-1300) ===
#if defined(STRATA_USE_HIP)
    if (!qwen4_cfg().enabled && !musa_gdn_raw_fp16_enabled(e) && !rocm_gdn_int8_ef_mp_env()) {
        const bool pf_chunk = rocm_gdn_pf_chunk_env();
        const bool pf_fuse = rocm_gdn_pf_strided_fuse_env();
        if ((pf_chunk || pf_fuse) && !e->rows_of_ && n >= 16 &&
            e->s_dim_ == herd::leapquant::kHeadDim && e->snap_bits_ == 0 && !e->recording_ &&
            b.wqkv_gate.p && b.beta_alpha.p &&
            e->k_heads_ > 0 && e->v_heads_ > 0 && (e->v_heads_ % e->k_heads_ == 0)) {
            e->lin(b.wqkv_gate, e->xn_, e->qkv_gate_, n, e->xq_);
            e->lin(b.beta_alpha, e->xn_, e->beta_alpha_, n, e->xq_);
            if (!pf_fuse) {
                strata::poly::q4_split_2d(e->qkv_gate_, e->proj_, e->z_, e->conv_dim_, e->d_inner_, n, e->st_);
                strata::poly::q4_split_2d(e->beta_alpha_, e->beta_, e->alpha_, e->v_heads_, e->v_heads_, n, e->st_);
                strata::poly::conv4_silu(e->proj_, b.past, strata::poly::fp(b.conv), e->qkv_, e->conv_dim_, n, e->st_,
                                         nullptr, e->rec_n_, 0u);
                const auto slot = acquire_q4_prefill_slot(e);
                void* wy_ws = static_cast<float*>(slot.ptr) +
                              std::size_t(e->v_heads_) * (std::size_t(herd::leapquant::kHeadDim) * herd::leapquant::kHeadDim);
                herd::leapquant::leap_gdn_prefill_fp32(
                    e->qkv_, e->alpha_, e->beta_, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                    b.s, e->z_, strata::poly::fp(b.o_norm), e->gated_,
                    e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, wy_ws, true);
            } else {
                const int qkv_gate_stride = e->conv_dim_ + e->d_inner_;
                const int gate_stride = 2 * e->v_heads_;
                herd::leapquant::leap_gdn_conv4_silu_strided(
                    e->qkv_gate_, qkv_gate_stride, b.past, strata::poly::fp(b.conv),
                    e->qkv_, e->conv_dim_, n, e->st_);
                if (pf_chunk) {
                    const auto slot = acquire_q4_prefill_slot(e);
                    void* wy_ws = static_cast<float*>(slot.ptr) +
                                  std::size_t(e->v_heads_) * (std::size_t(herd::leapquant::kHeadDim) * herd::leapquant::kHeadDim);
                    herd::leapquant::leap_gdn_prefill_fp32_strided(
                        e->qkv_, e->beta_alpha_, gate_stride, e->alpha_, e->beta_,
                        strata::poly::fp(b.dt), strata::poly::fp(b.a), b.s,
                        e->qkv_gate_ + e->conv_dim_, qkv_gate_stride,
                        strata::poly::fp(b.o_norm), e->gated_,
                        e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, wy_ws, true);
                } else {
                    herd::leapquant::leap_gdn_step_fp32_strided(
                        e->qkv_, e->beta_alpha_, gate_stride, e->alpha_, e->beta_,
                        strata::poly::fp(b.dt), strata::poly::fp(b.a), b.s,
                        e->qkv_gate_ + e->conv_dim_, qkv_gate_stride,
                        strata::poly::fp(b.o_norm), e->gated_,
                        e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, true);
                }
            }
            e->lin(b.wo, e->gated_, e->ao_, n);
            return;
        }
        gdn_orig(e, b, n);
        return;
    }


// === HERD_GDN_INT8_EF_MP (gdn s_dim check) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1324-1333) ===
#if defined(STRATA_USE_HIP)
    if (rocm_gdn_int8_ef_mp_env()) {
        if (e->s_dim_ != herd::leapquant::kHeadDim) {
            std::fprintf(stderr,
                         "leapquant-v3: HERD_GDN_INT8_EF_MP=1 requires s_dim==%d (got %d)\n",
                         herd::leapquant::kHeadDim, e->s_dim_);
            std::abort();
        }
    }
#endif


// === HERD_MUSA_GDN_VSPLIT_WO (gdn dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1432-1463) ===
// HARDWARE_HAZARD: =2 causes 512T 27-barrier deadlock / mtgpu GPU1 VRAM pool leak; =4 regresses -7.86%
                const int vsplit_wo = musa_gdn_vsplit_wo_mode();
                if (!int8_state && vsplit_wo > 0 && raw_wo_q8 == nullptr && (e->v_heads_ == 32 || e->v_heads_ == 16) &&
                    e->gated_ != nullptr && e->q8_ != nullptr &&
                    ((reinterpret_cast<std::uintptr_t>(e->gated_) |
                      reinterpret_cast<std::uintptr_t>(e->q8_)) & 15u) == 0u &&
                    musa_gdn_vsplit_wo_eligible(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n)) {
                    float* const ss_buf = reinterpret_cast<float*>(e->q8_);
                    const bool gate_in_splitv = musa_gdn_vsplit_gate_in_splitv_enabled();
                    const bool use_exact_gate = !gate_in_splitv && (resolve_u4_dense_gdn_scale_gate_decode() != nullptr);
                    const int conv_dim = (2 * e->k_heads_ + e->v_heads_) * e->s_dim_;
                    const std::size_t qg_stride = std::size_t(conv_dim + e->v_heads_ * e->s_dim_);
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
                        use_exact_gate ? nullptr : e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                        cur_s, use_exact_gate ? nullptr : strata::poly::fp(b.o_norm), e->gated_, ss_buf,
                        e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                        snap_s,
                        e->rec_n_, e->snap_bits_, cfg.output_sigmoid, vsplit_wo);
                    const bool ok = use_exact_gate
                        ? musa_gdn_vsplit_wo_gate_decode(
                            b.wo.p, b.wo.scale, int(b.wo.n_in), int(b.wo.n_out),
                            e->gated_, ss_buf, strata::poly::fp(b.o_norm),
                            e->qkv_gate_ + conv_dim, qg_stride, cfg.output_sigmoid,
                            e->ao_, n, e->rms_eps_, e->st_)
                        : musa_gdn_vsplit_wo_decode(
                            b.wo.p, b.wo.scale, int(b.wo.n_in), int(b.wo.n_out),
                            e->gated_, ss_buf, e->ao_, n, e->rms_eps_, e->st_);
                    if (!ok) {
                        std::fprintf(stderr, "leapquant-v3: GDN splitv_wo decode rejected after eligible probe\n");
                        std::abort();
                    }
                    return;
                }


// === HERD_MUSA_GDN_HEAD_AMAX_QUANT (gdn dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1464-1484) ===
                if (!int8_state && musa_gdn_head_amax_quant_enabled() &&
                    raw_wo_q8 == nullptr && n == 2 && e->v_heads_ == 32 && e->s_dim_ == 128 &&
                    int(b.wo.n_in) == 4096 && e->gated_ != nullptr && e->q8_ != nullptr &&
                    ((reinterpret_cast<std::uintptr_t>(e->gated_) |
                      reinterpret_cast<std::uintptr_t>(e->q8_)) & 15u) == 0u &&
                    resolve_u4_dense_decode_from_hamax_r2() != nullptr &&
                    musa_has_u4_dense_ptr(b.wo.p)) {
                    float* const head_amax_buf = reinterpret_cast<float*>(e->q8_);
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_hamax_r2(
                        e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                        cur_s, strata::poly::fp(b.o_norm), e->gated_, head_amax_buf,
                        e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                        snap_s, e->rec_n_, e->snap_bits_, cfg.output_sigmoid);
                    if (musa_u4_dense_decode_from_hamax_r2(
                            b.wo.p, b.wo.scale, int(b.wo.n_in), int(b.wo.n_out),
                            e->gated_, head_amax_buf, e->ao_, n, e->st_)) {
                        return;
                    }
                    e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                    return;
                }


// === HERD_MUSA_GDN_HEAD32_VSPLIT2_256 / HERD_MUSA_GDN_HEAD32_STAGED_R2 (gdn dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1498-1529) ===
#if defined(__MUSA_BUILD__)
                // HERD_MUSA_GDN_HEAD32_VSPLIT2_256 / leap_q4_gdn_raw_fp16_head32_vsplit2_256_r2_kernel
                if (!int8_state && !use_ph128 && raw_wo_q8 == nullptr && gdn_out_q == nullptr && n == 2 && e->v_heads_ == 32 &&
                    e->s_dim_ == 128 && e->k_heads_ > 0 && ((e->k_heads_ & (e->k_heads_ - 1)) == 0) &&
                    e->gated_ != nullptr && e->q8_ != nullptr &&
                    ((reinterpret_cast<std::uintptr_t>(e->gated_) |
                      reinterpret_cast<std::uintptr_t>(e->q8_)) & 15u) == 0u &&
                    !musa_gdn_vsplit_gate_in_splitv_enabled() &&
                    resolve_u4_dense_gdn_scale_gate_decode() != nullptr &&
                    musa_gdn_vsplit_wo_eligible(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n)) {
                    float* const ss_buf = reinterpret_cast<float*>(e->q8_);
                    const int conv_dim = (2 * e->k_heads_ + e->v_heads_) * e->s_dim_;
                    const std::size_t qg_stride = std::size_t(conv_dim + e->v_heads_ * e->s_dim_);
                    if (herd::leapquant::leap_q4_gdn_raw_fp16_state_only_vsplit2_256_r2(
                            e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                            cur_s, strata::poly::fp(b.o_norm), e->gated_, ss_buf,
                            e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                            snap_s, e->rec_n_, e->snap_bits_, cfg.output_sigmoid)) {
                        const bool ok = musa_gdn_vsplit_wo_gate_decode(
                            b.wo.p, b.wo.scale, int(b.wo.n_in), int(b.wo.n_out),
                            e->gated_, ss_buf, strata::poly::fp(b.o_norm),
                            e->qkv_gate_ + conv_dim, qg_stride, cfg.output_sigmoid,
                            e->ao_, n, e->rms_eps_, e->st_);
                        if (!ok) {
                            std::fprintf(stderr, "leapquant-v3: GDN vsplit2_256 wo decode rejected after eligible probe\n");
                            std::abort();
                        }
                        return;
                    }
                }
                if (musa_try_staged_gdn_r2(e, b, n, int8_state, gdn_out_q, cur_s, snap_s, cfg.output_sigmoid)) return;
#endif


// === HERD_GDN_INT8_EF_MP (gdn i4ef dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1879-1981) ===
#if defined(STRATA_USE_HIP)
    if (rocm_gdn_i4ef_active(e)) {
        if (e->snap_bits_ != 0) {
            std::fprintf(stderr,
                         "leapquant-v3: HERD_GDN_INT8_EF_MP=1 is incompatible with GDN snapshots\n");
            std::abort();
        }
        const auto i4ef_slot = acquire_q4_prefill_slot(e);
        auto* state_fp32 = static_cast<float*>(i4ef_slot.ptr);
        void* wy_ws = state_fp32 + std::size_t(e->v_heads_) *
                                      (std::size_t(herd::leapquant::kHeadDim) * herd::leapquant::kHeadDim);
        const int heads = e->v_heads_;
        const int keys = e->k_heads_;
        auto finish_i4ef = [&](int rows) {
            e->lin(b.wo, e->gated_, e->ao_, rows, wo_q8);
        };
        if (!e->rows_of_) {
            if (snap_s || snap_past) {
                std::fprintf(stderr,
                             "leapquant-v3: HERD_GDN_INT8_EF_MP=1 is incompatible with GDN snapshots\n");
                std::abort();
            }
            if (packed_proj) {
                const int qkv_gate_stride = e->conv_dim_ + e->d_inner_;
                herd::leapquant::leap_gdn_conv4_silu_strided(
                    e->qkv_gate_, qkv_gate_stride, cur_past, strata::poly::fp(b.conv),
                    e->qkv_, e->conv_dim_, n, e->st_);
                herd::leapquant::leap_gdn_i4ef_to_fp32(
                    cur_s, state_fp32, heads, e->s_dim_, e->st_);
                herd::leapquant::leap_gdn_prefill_fp32_strided(
                    e->qkv_, e->beta_alpha_, gate_stride, e->alpha_, e->beta_,
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), state_fp32,
                    z, proj_stride, strata::poly::fp(b.o_norm), e->gated_,
                    heads, keys, n, e->rms_eps_, e->st_, wy_ws, cfg.output_sigmoid);
            } else {
                strata::poly::conv4_silu(proj, cur_past, strata::poly::fp(b.conv), e->qkv_,
                                         e->conv_dim_, n, e->st_, nullptr, e->rec_n_, 0u);
                herd::leapquant::leap_gdn_i4ef_to_fp32(
                    cur_s, state_fp32, heads, e->s_dim_, e->st_);
                herd::leapquant::leap_gdn_prefill_fp32(
                    e->qkv_, alpha, beta, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                    state_fp32, z, strata::poly::fp(b.o_norm), e->gated_,
                    heads, keys, n, e->rms_eps_, e->st_, wy_ws, cfg.output_sigmoid);
            }
            herd::leapquant::leap_gdn_fp32_to_i4ef(
                state_fp32, cur_s, heads, e->s_dim_, e->st_);
            finish_i4ef(n);
            return;
        }
        for (int i = 0, m; i < n; i += m) {
            const int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            if (e->rows_of_[i].snap != nullptr) {
                std::fprintf(stderr,
                             "leapquant-v3: HERD_GDN_INT8_EF_MP=1 is incompatible with GDN snapshots\n");
                std::abort();
            }
            float* seq_past = e->seq_state(seq, b.past);
            float* seq_s = e->seq_state(seq, b.s);
            if (packed_proj) {
                const int qkv_gate_stride = e->conv_dim_ + e->d_inner_;
                const int gate_stride = 2 * e->v_heads_;
                herd::leapquant::leap_gdn_conv4_silu_strided(
                    e->qkv_gate_ + std::size_t(i) * std::size_t(qkv_gate_stride), qkv_gate_stride,
                    seq_past, strata::poly::fp(b.conv),
                    e->qkv_ + std::size_t(i) * std::size_t(e->conv_dim_),
                    e->conv_dim_, m, e->st_);
                herd::leapquant::leap_gdn_i4ef_to_fp32(
                    seq_s, state_fp32, heads, e->s_dim_, e->st_);
                herd::leapquant::leap_gdn_prefill_fp32_strided(
                    e->qkv_ + std::size_t(i) * std::size_t(e->conv_dim_),
                    e->beta_alpha_ + std::size_t(i) * std::size_t(gate_stride), gate_stride,
                    e->alpha_ + std::size_t(i) * std::size_t(heads),
                    e->beta_ + std::size_t(i) * std::size_t(heads),
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), state_fp32,
                    e->qkv_gate_ + std::size_t(i) * std::size_t(qkv_gate_stride) + e->conv_dim_,
                    qkv_gate_stride, strata::poly::fp(b.o_norm),
                    e->gated_ + std::size_t(i) * std::size_t(e->d_inner_),
                    heads, keys, m, e->rms_eps_, e->st_, wy_ws, cfg.output_sigmoid);
            } else {
                strata::poly::conv4_silu(
                    proj + std::size_t(i) * std::size_t(e->conv_dim_), seq_past,
                    strata::poly::fp(b.conv),
                    e->qkv_ + std::size_t(i) * std::size_t(e->conv_dim_),
                    e->conv_dim_, m, e->st_, nullptr, e->rec_n_, 0u);
                herd::leapquant::leap_gdn_i4ef_to_fp32(
                    seq_s, state_fp32, heads, e->s_dim_, e->st_);
                herd::leapquant::leap_gdn_prefill_fp32(
                    e->qkv_ + std::size_t(i) * std::size_t(e->conv_dim_),
                    alpha + std::size_t(i) * std::size_t(heads),
                    beta + std::size_t(i) * std::size_t(heads),
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), state_fp32,
                    z + std::size_t(i) * std::size_t(e->d_inner_),
                    strata::poly::fp(b.o_norm),
                    e->gated_ + std::size_t(i) * std::size_t(e->d_inner_),
                    heads, keys, m, e->rms_eps_, e->st_, wy_ws, cfg.output_sigmoid);
            }
            herd::leapquant::leap_gdn_fp32_to_i4ef(
                state_fp32, seq_s, heads, e->s_dim_, e->st_);
        }
        finish_i4ef(n);
        return;
    }


// === HERD_MUSA_GDN_SPLIT_V / HERD_MUSA_WO_PERHEAD128 / HERD_MUSA_WO_PERHEAD128_R16 (step_seqs_fused) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:2087-2103) ===
#if defined(__MUSA_BUILD__)
                static const bool gdn_split_v_off = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V");
                    return !(v && v[0] >= '1' && v[0] <= '4' && v[1] == '\0');
                }();
                const Q4Ph128Decision ph128 =
                    q4_ph128_decide(e, b, n, raw_wo_q8 == nullptr,
                                    (packed_proj && gdn_split_v_off && musa_wo_perhead128_enabled() &&
                                     conv.n >= 1 && conv.n <= 8 &&
                                     (n <= 8 || musa_wo_perhead128_r16_enabled())),
                                    16);
                const std::uint8_t* const d_parity =
                    (gdn_split_v_off && conv.n >= 1 && conv.n <= 8 &&
                     !(conv.n == 1 && conv.rows[0] == 1))
                        ? resolve_packed_dparity_ptr(e)
                        : nullptr;
#else


// === HERD_ROCM_GDN_PF_FUSE_FP16 / HERD_MUSA_GDN_INT8_STATE (prefill dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:2260-2280) ===
            static const bool gdn_pf_fuse_fp16 = []() {
                const char* v = std::getenv("HERD_ROCM_GDN_PF_FUSE_FP16");
                if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
                if (v[0] == '1' && v[1] == '\0') return true;
                std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GDN_PF_FUSE_FP16=%s (expected 0 or 1)\n", v);
                std::abort();
            }();
            auto* state_fp32 = static_cast<float*>(slot.ptr);
            void* wy_ws = state_fp32 + std::size_t(e->v_heads_) *
                          (std::size_t(herd::leapquant::kHeadDim) * herd::leapquant::kHeadDim);
            if (int8_state) {
                herd::leapquant::leap_gdn_int8_to_fp32(cur_s, state_fp32, e->v_heads_, e->s_dim_, e->st_);
                herd::leapquant::leap_gdn_prefill_fp32(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                    strata::poly::fp(b.a), state_fp32, z, strata::poly::fp(b.o_norm), e->gated_,
                    e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, wy_ws, cfg.output_sigmoid);
                herd::leapquant::leap_gdn_fp32_to_int8(state_fp32, cur_s, e->v_heads_, e->s_dim_, e->st_);
            } else if (gdn_pf_fuse_fp16) {
                herd::leapquant::leap_gdn_prefill_raw_fp16(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                    strata::poly::fp(b.a), cur_s, state_fp32, z, strata::poly::fp(b.o_norm), e->gated_,
                    e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, wy_ws, cfg.output_sigmoid);
            } else {


// === HERD_MUSA_GDN_MEGA_FUSED (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6016-6024) ===
inline bool musa_gdn_mega_fused_enabled() noexcept {
    // Default OFF based on 2x MTT S80 A/B (pair_bar atomics + 20T divergence cost +0.45 ms/step vs split Raw-FP16);
    // opt-in via HERD_MUSA_GDN_MEGA_FUSED=1.
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MEGA_FUSED");
        return v && v[0] == '1';
    }();
    return enabled;
}


// === HERD_MUSA_GDN_SPLIT_V (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6086-6098) ===
inline int musa_gdn_split_v_mode() noexcept {
    // 0 = legacy head32_512 [default on mp_21: S80 A/B proved multi-CTA __musa_barrier_slc() flushes
    //     cost +4.21 ms (S=2) / +5.05 ms (S=4+mega), while V=0 hits 53.52 tok/s with 0-ULP parity],
    // 1 = 32x512 4-pass zero-atomic (53.23 tok/s, -40 us), 2 = 64x512 S=2,
    // 3 = 128x256 S=4 2-pass, 4 = 128x512 S=4 1-pass.
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V");
        if (!v || v[0] == '\0') return 0;
        if (v[0] >= '0' && v[0] <= '4' && v[1] == '\0') return v[0] - '0';
        return 0;
    }();
    return mode;
}


// === HERD_MUSA_GDN_SPLIT_V_2K (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6100-6114) ===
// Wave X64 D1-H: Fail-closed 2-Kernel zero-barrier Split-V=2/4 toggle for Raw-FP16 GDN.
// Default OFF (0). Accepts only "2" or "4"; any other non-empty value warns and falls back to 0.
inline int musa_gdn_split_v_2k_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V_2K");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '4' && v[1] == '\0') return 4;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_SPLIT_V_2K='%s' (expected 0|2|4); fail-closed to 0\n",
                     v);
        return 0;
    }();
    return mode;
}


// === HERD_MUSA_GDN_SEQS8_INLINE_L2 (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6116-6132) ===
inline bool musa_gdn_seqs8_inline_l2_enabled() noexcept {
    // Wave X22-A: Default OFF (opt-in via HERD_MUSA_GDN_SEQS8_INLINE_L2=1).
    // Wave X21-A A/B on 2x MTT S80 B=16 proved moving q/k L2 norm from the V=51 512-CTA conv
    // kernel into the V=105 512T state kernel (2x v-head duplicate norm + 2 extra barriers)
    // regressed 17xGDN 22.64 -> 23.13 ms/beat and wall_tps 279.17 -> 266.40 tok/s.
    // Fail-closed env: unset/""/"0" -> false, "1" -> true, any other value aborts.
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SEQS8_INLINE_L2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_SEQS8_INLINE_L2='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_SEQS8_ZERO_SHFL (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6134-6149) ===
// Wave X28-B: Fail-closed opt-in toggle for 0-shfl SMEM reduction in 256-CTA x 512T seqs8 GDN state kernels.
// Default OFF based on 2x MTT S80 mp_21 verification: ZERO_SHFL=true raises 512T barriers 3->8/row, keeps SMEM=2644 B
// and VGPR 105->106, and triggers MTGPU StructurizeCFG+CONDEND_ALWAYS+BARRIER_LM $pe corruption/hang on GPU0.
// Opt-in only: unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_seqs8_zero_shfl_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SEQS8_ZERO_SHFL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_SEQS8_ZERO_SHFL='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_HEAD32_PARK_ARGS (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6151-6165) ===
// Wave X71 (GDN-CAND-1): Default-OFF fail-closed opt-in to park single-sequence head32 loop-invariant
// arguments in the reused s_red1_u.park_raw SMEM slot (+108 B SMEM, +1 initial __syncthreads()).
// Unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_head32_park_args_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_PARK_ARGS");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_PARK_ARGS='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_HEAD32_TID_FENCE (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6167-6181) ===
// Wave X71 (GDN-CAND-2): Default-OFF fail-closed opt-in to emit a per-iteration tid_iter +R fence
// at the top of the head32 row loop (modeled on Split-V Wave X5-P0). Zero SMEM overhead.
// Unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_head32_tid_fence_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_TID_FENCE");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_TID_FENCE='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_HEAD32_PRED_O_0SHFL (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6183-6197) ===
// Wave X85: Default-OFF fail-closed toggle to replace only the 16-warp pred+o 4-lane __shfl_xor_sync
// in head32_512_seqs4_dparity (FIXED_ROWS=2, !WRITE_PH128, !INT8_STATE) with dedicated 512 B SMEM (0-ULP,
// avoids s_red1_u.park_raw aliasing and full ZERO_SHFL 124V+32B spill).
inline bool musa_gdn_head32_pred_o_0shfl_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_PRED_O_0SHFL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_PRED_O_0SHFL='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_HEAD32_RS4 (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6199-6212) ===
// Wave X72: Default-OFF fail-closed opt-in for 2-kernel zero-sync Row-Split=4 raw-FP16 GDN.
// Unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_head32_rs4_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_RS4");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_RS4='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_HEAD32_LOWREG (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6214-6229) ===
// Wave X95 (2B-2): Default-OFF fail-closed opt-in for low-VGPR head32 raw-FP16 GDN kernels.
// Unset/""/"0" -> 0 (off), "1" -> single-kernel 32x512T lazy-SMEM-param (<=64V, 0-ULP),
// "2" -> RS4 128x256T lazy-SMEM-param (<=52V, <=2560B SMEM, 4 CTA/MP) + 14V tail.
inline int musa_gdn_head32_lowreg_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_LOWREG");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_LOWREG='%s' (expected 0|1|2); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode;
}


// === HERD_MUSA_GDN_HEAD32_VSPLIT2_256 (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6231-6243) ===
// Wave X100: Default-OFF fail-closed opt-in for the strict 64x256T head32 v-split producer.
inline bool musa_gdn_head32_vsplit2_256_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_VSPLIT2_256");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_VSPLIT2_256='%s' (expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_SPLIT_MEGA (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:6994-7002) ===
inline bool musa_gdn_split_mega_enabled() noexcept {
    // Default OFF based on 2x MTT S80 A/B (128-CTA __musa_barrier_slc() + qk_bar contention costs +5.05 ms/tok).
    // Opt-in via HERD_MUSA_GDN_SPLIT_MEGA=1 for reproducible A/B testing.
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_MEGA");
        return v && v[0] == '1';
    }();
    return enabled;
}


// === HERD_MUSA_GDN_MEGA (MAKE_UNCONDITIONAL_VAL, features/leapquant-v3/src/gdn_leap.hip:8899-8910) ===
inline int musa_gdn_mega_mode() noexcept {
    // 0 = off, 1 = auto (default: GDN-Mega for seqs.n >= 2 where >=32 CTAs saturate all 32 MPs),
    // 2 = force (also use 16x512T for rows==1)
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MEGA");
        if (!v || !*v) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 1;
    }();
    return mode;
}


// === HERD_MUSA_GDN_HEAD32 (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:8912-8921) ===
inline bool musa_gdn_head32_enabled() noexcept {
    // Hardware A/B on mp_21 proved conv_shfl + 128x256 slice(__float2int_rn) + finish_shfl
    // beats 32x512T 2-pass on rows==1 (+0.36 tok/s B=1, +0.49 tok/s B=2) due to 2x boundary-commit parallelism.
    // Opt-in via HERD_MUSA_GDN_HEAD32=1.
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32");
        return (v && v[0] == '1' && v[1] == '\0');
    }();
    return enabled;
}


// === HERD_MUSA_GDN_INT8_STATE (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:12144-12155) ===
static inline bool musa_gdn_int8_state_env() noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_INT8_STATE");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant-v3: invalid HERD_MUSA_GDN_INT8_STATE='%s' (expected 0 or 1)\n",
                     v);
        std::abort();
    }();
    return env_on;
}


// === HERD_MUSA_GDN_FP16_FIXED / HERD_MUSA_GDN_FP16_FIXED_R8 (MAKE_UNCONDITIONAL_ON, features/leapquant-v3/src/gdn_leap.hip:12513-12539) ===
static inline bool musa_gdn_fp16_fixed_rows_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("HERD_MUSA_GDN_FP16_FIXED");
        if (!value || (value[0] == '1' && value[1] == '\0')) return true;
        if (value[0] == '0' && value[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_FP16_FIXED='%s' "
                     "(expected 1|0); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}

static inline bool musa_gdn_fp16_fixed_rows_r8_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* value = std::getenv("HERD_MUSA_GDN_FP16_FIXED_R8");
        if (!value || !*value || (value[0] == '1' && value[1] == '\0')) return true;
        if (value[0] == '0' && value[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_FP16_FIXED_R8='%s' "
                     "(expected 0|1); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_HEAD32_LOWREG / HERD_MUSA_GDN_HEAD32_RS4 (dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:12593-12638) ===
#if defined(__MUSA_BUILD__)
        const int lowreg_mode = musa_gdn_head32_lowreg_mode();
        if (lowreg_mode == 1 && rows == 2 && !do_ph128 && out_xq == nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_lowreg_r2_musa_kernel<<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
                o_norm, k_heads, v_heads, eps, output_sigmoid, snap_state, stride, sn_s);
            check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
            return;
        }
        if (lowreg_mode == 2 && rows == 2 && !do_ph128 && out_xq == nullptr &&
            v_heads <= kMaxSplitVHeads && rows <= kMaxSplitRows) {
            if (const GdnRs4Ws* ws = musa_gdn_rs4_ws(v_heads, rows, stream)) {
                const dim3 st_grid(static_cast<unsigned>(v_heads), 4u);
                const dim3 tl_grid(static_cast<unsigned>(v_heads), 2u);
                leap_q4_gdn_raw_fp16_head32_rs4_lowreg_r2_state_kernel<<<st_grid, 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, ws->o_raw, ws->o_sq_part,
                    k_heads, v_heads, eps, snap_state, stride, sn_s);
                leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<false><<<tl_grid, 128, 0, st>>>(
                    ws->o_raw, ws->o_sq_part, out, qkv_gate + conv_dim, qg_stride,
                    o_norm, nullptr, v_heads, rows, eps, output_sigmoid);
                check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
                return;
            }
        }
        if (musa_gdn_head32_rs4_enabled() && rows >= 1 && rows <= 4 &&
            v_heads <= kMaxSplitVHeads && rows <= kMaxSplitRows) {
            if (const GdnRs4Ws* ws = musa_gdn_rs4_ws(v_heads, rows, stream)) {
                const dim3 st_grid(static_cast<unsigned>(v_heads), 4u);
                const dim3 tl_grid(static_cast<unsigned>(v_heads), static_cast<unsigned>(rows));
                leap_q4_gdn_raw_fp16_head32_rs4_state_kernel<<<st_grid, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, ws->o_raw, ws->o_sq_part,
                    k_heads, v_heads, rows, eps, snap_state, stride, sn_s);
                if (do_ph128) {
                    leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<true><<<tl_grid, 128, 0, st>>>(
                        ws->o_raw, ws->o_sq_part, out, qkv_gate + conv_dim, qg_stride,
                        o_norm, out_xq, v_heads, rows, eps, output_sigmoid);
                } else {
                    leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<false><<<tl_grid, 128, 0, st>>>(
                        ws->o_raw, ws->o_sq_part, out, qkv_gate + conv_dim, qg_stride,
                        o_norm, nullptr, v_heads, rows, eps, output_sigmoid);
                }
                check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
                return;
            }
        }
#endif


// === HERD_MUSA_GDN_R34_SNAPS (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:13436-13450) ===
// Wave X65 D2: Fail-closed opt-in toggle enabling rows in {2, 3, 4} d_parity ping-pong snaps.
// Default OFF (0). Invalid values abort immediately instead of silently guessing.
static inline bool musa_gdn_r34_snaps_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* value = std::getenv("HERD_MUSA_GDN_R34_SNAPS");
        if (!value || !*value || (value[0] == '0' && value[1] == '\0')) return false;
        if (value[0] == '1' && value[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_R34_SNAPS='%s' "
                     "(expected 0|1); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_SEQS4_FIXED2 (BACKEND_SPLIT_DEFAULT, features/leapquant-v3/src/gdn_leap.hip:13452-13464) ===
static inline bool musa_gdn_seqs4_fixed2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* value = std::getenv("HERD_MUSA_GDN_SEQS4_FIXED2");
        if (!value || !*value || (value[0] == '0' && value[1] == '\0')) return false;
        if (value[0] == '1' && value[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_SEQS4_FIXED2='%s' "
                     "(expected 0|1); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_SPLIT_V_2K (dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:13687-13734) ===
    const int split_v_2k = musa_gdn_split_v_2k_mode();
    if ((split_v_2k == 2 || split_v_2k == 4) && !musa_gdn_int8_state_env() &&
        rows <= kMaxSplitRows && v_heads <= kMaxSplitVHeads && k_heads <= kMaxSplitKHeads) {
        const GdnSplitWs* ws = musa_gdn_split_ws(v_heads, k_heads, stream);
        if (ws != nullptr && ws->head_red != nullptr && ws->o_scratch != nullptr) {
            if (split_v_2k == 2) {
                leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel<2><<<dim3(v_heads * 2, seqs.n), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity,
                    ws->head_red, ws->o_scratch, k_heads, v_heads, eps);
                if (write_ph128) {
                    require_arg(out_xq != nullptr,
                                "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, false, true><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        nullptr, out_xq, v_heads, rows, eps, output_sigmoid);
                } else if (out_xq != nullptr) {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, true, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, out_xq, v_heads, rows, eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, false, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, nullptr, v_heads, rows, eps, output_sigmoid);
                }
            } else {
                leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel<4><<<dim3(v_heads * 4, seqs.n), 128, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity,
                    ws->head_red, ws->o_scratch, k_heads, v_heads, eps);
                if (write_ph128) {
                    require_arg(out_xq != nullptr,
                                "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, false, true><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        nullptr, out_xq, v_heads, rows, eps, output_sigmoid);
                } else if (out_xq != nullptr) {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, true, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, out_xq, v_heads, rows, eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, false, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, nullptr, v_heads, rows, eps, output_sigmoid);
                }
            }
            check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(splitv_2k)");
            return;
        }
    }


// === HERD_MUSA_GDN_R34_SNAPS (dispatch) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:13754-13814) ===
    if (r34_snaps) {
        if (write_ph128) {
            require_arg(out_xq != nullptr,
                        "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
            if (seqs4_fixed_r == 2) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 2, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 3) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 3, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 4) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 4, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 0, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            }
        } else if (out_xq != nullptr) {
            if (seqs4_fixed_r == 2) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 2, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 3) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 3, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 4) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 4, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 0, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            }
        } else {
            if (seqs4_fixed_r == 2) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 2, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 3) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 3, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 4) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 4, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 0, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            }
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(r34_snaps)");
        return;
    }

// ============================================================================
// Dead MUSA kernels/helpers retired after Wave 3B switch collapse (gdn_leap.hip)
// ============================================================================

// === HERD_MUSA_GDN_MEGA / HERD_MUSA_GDN_MEGA_FUSED (dead kernel: leap_q4_gdn_mega_musa_kernel) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:2428-2451) ===
__global__ void __launch_bounds__(512) leap_q4_gdn_mega_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past,
    float* __restrict__ snap_past,
    std::size_t stride,
    unsigned snaps,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads,
    int window,
    int rank,
    float eps,
    bool output_sigmoid) {
    float* sp = leap_snap_of(snap_past, stride, snaps, 0);
    leap_q4_gdn_mega_musa_body(
        qkv_gate, beta_alpha, conv_w, past, sp, dt, a, state, o_norm, out, out_q8,
        k_heads, window, rank, eps, output_sigmoid);
}

// === HERD_MUSA_GDN_HEAD32 (dead kernel: leap_gdn_skinny_head32_512_musa_kernel) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:2579-2922) ===
#if defined(__MUSA_BUILD__)
// Wave G5b: 32-MP saturated 32x512T GDN head kernel for rows==1 (B=1 & Tik-Tok B=2!).
// Each 512T CTA owns 1 value head h = blockIdx.x (ALL 32 MPs active, 16,384 threads outside 8K trough!),
// runs 2 passes x 2 slices concurrently, eliminates skinny_finish launch + out[4096] DRAM round-trip,
// uses 1-barrier warp-shuffle RMSNorm + 0-barrier warp-shuffle Q8_1 + fast __float2int_rn commit!
__global__ void __launch_bounds__(512) leap_gdn_skinny_head32_512_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state,
    float* __restrict__ out,
    int k_heads,
    int window,
    int rank,
    const float* __restrict__ z,
    const float* __restrict__ o_norm,
    float eps,
    bool output_sigmoid,
    void* __restrict__ out_q8) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    const bool ready = (header.magic == kPackMagic &&
                        header.j_count < static_cast<unsigned>(window) &&
                        header.rank <= kMaxRank);
    if (!ready) {
        if (tid < kHeadDim) {
            out[h * kHeadDim + tid] = __int_as_float(0x7fc00000);
            if (out_q8) {
                poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid);
            }
        }
        return;
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_decay_suffix[kMaxWindow];
    __shared__ float s_factor_k[kMaxRank + kMaxWindow - 1];
    __shared__ float s_factor_q[kMaxRank + kMaxWindow - 1];
    __shared__ float s_kq_sum;
    alignas(16) __shared__ float s_q_key[2][kHeadDim];
    alignas(16) __shared__ float s_k_key[2][kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_bdelta[2][kDecodeRows];
    __shared__ float s_gain[kMaxRank];
    __shared__ float s_inv[2][kHeadDim];
    __shared__ float s_smooth_part[2][kGroupDim][kRowLanes][9];
    __shared__ float s_warp[16];

    if (tid < kHeadDim) {
        s_q[tid] = qkv[hk * kHeadDim + tid];
    } else if (tid < 2 * kHeadDim) {
        s_k[tid - kHeadDim] = qkv[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
    }

    const int m = int(header.j_count);
    const int old_rank = int(header.rank);
    const bool boundary = (m + 1 == window);
    const float dc = decay[h];
    const float sh = share[h];
    const int recent = min(rank, m + 1);

    if (tid == 0) {
        float acc_d = 1.0f;
        s_decay_suffix[m] = 1.0f;
        for (int i = m - 1; i >= 0; --i) {
            acc_d *= ph->decay[i];
            s_decay_suffix[i] = acc_d;
        }
    }
    if (boundary && tid < recent) {
        const int at = m - recent + 1 + tid;
        float w = (at == m) ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) w *= ph->decay[i];
        s_gain[tid] = w;
    }
    __syncthreads();

    const int sub = tid >> 8;
    const int ltid = tid & 255;
    const int g = ltid & 7;
    const int row = ltid >> 3;
    const int i0 = g * kTileKeys;

    // Head-wide factors computed ONCE in sub==0 (all 512T run uniform shfl_xor_sync!).
    float fk = 0.0f, fq = 0.0f;
    if (sub == 0 && row < old_rank + m) {
        if (row < old_rank) {
            const float* rhs = ph->comp_v[row] + i0;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                fk = fmaf(rhs[i], s_k[i0 + i], fk);
                fq = fmaf(rhs[i], s_q[i0 + i], fq);
            }
        } else {
            const auto* rhs = ph->journal[row - old_rank].k;
            uint4 v[2];
            __builtin_memcpy(v, rhs + i0, sizeof(v));
            const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float val = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                fk = fmaf(val, s_k[i0 + i], fk);
                fq = fmaf(val, s_q[i0 + i], fq);
            }
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        fk += __shfl_xor_sync(0xffffffffu, fk, off);
        fq += __shfl_xor_sync(0xffffffffu, fq, off);
    }
    if (sub == 0 && row < old_rank + m && g == 0) {
        s_factor_k[row] = fk;
        s_factor_q[row] = fq;
    }

    float kq_dot = 0.0f;
    if (sub == 1 && row == 0) {
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            const float kv = boundary ? s_k[i0 + i] : dev_half_bits(dev_bits_half(s_k[i0 + i]));
            kq_dot = fmaf(kv, s_q[i0 + i], kq_dot);
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) kq_dot += __shfl_xor_sync(0xffffffffu, kq_dot, off);
    if (sub == 1 && row == 0 && g == 0) s_kq_sum = kq_dot;
    if (!boundary && tid < kHeadDim) {
        ph->journal[m].k[tid] = dev_bits_half(s_k[tid]);
    }

    // 2 passes x 2 concurrent slices = all 4 slices across ALL 32 MPs!
    const int subwarp = ltid >> 5;
    const int lane32 = ltid & 31;
    const float* v_head = qkv + (2 * k_heads + h) * kHeadDim;
    for (int pass = 0; pass < 2; ++pass) {
        const int slice = pass * 2 + sub;
        const int j = slice * kDecodeRows + row;
        if (ltid < kHeadDim) {
            const float ci = dev_half_bits(ph->smooth[slice][ltid]);
            const int col = partial_column(ltid);
            s_q_key[sub][col] = ci * s_q[ltid];
            s_k_key[sub][col] = ci * s_k[ltid];
        }
        const uint4 codes = load_codes(ph->residual[j] + i0);
        const unsigned signs = ph->residual_sign[j][g];
        std::uint64_t gscales = 0ull;
        __builtin_memcpy(&gscales, ph->group_scale[j] + i0 / kGroupDim, sizeof(gscales));
        __syncthreads();

        float sk = 0.0f, o = 0.0f;
        const std::uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
        for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
            float skg = 0.0f, og = 0.0f;
#pragma unroll
            for (int b = 0; b < kGroupDim; ++b) {
                const int i = group * kGroupDim + b;
                const float c = unpack_code(words[group], b, signs, i);
                const int col = partial_column(i0 + i);
                skg = fmaf(c, s_k_key[sub][col], skg);
                og = fmaf(c, s_q_key[sub][col], og);
            }
            const float scale = dev_half_bits(std::uint16_t(gscales >> (16 * group)));
            sk = fmaf(scale, skg, sk);
            o = fmaf(scale, og, o);
        }
        const float d0 = s_decay_suffix[0];
        sk *= d0;
        o *= d0;
        if (g < old_rank) {
            const float u = ph->comp_u[g][j] * d0;
            sk = fmaf(u, s_factor_k[g], sk);
            o = fmaf(u, s_factor_q[g], o);
        }
        for (int i = g; i < m; i += kRowLanes) {
            const float dj = s_decay_suffix[i + 1] * dev_half_bits(ph->journal[i].d[j]);
            sk = fmaf(dj, s_factor_k[old_rank + i], sk);
            o = fmaf(dj, s_factor_q[old_rank + i], o);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, off);
            o += __shfl_xor_sync(0xffffffffu, o, off);
        }
        if (g == 0) {
            const float raw_delta = (v_head[j] - dc * sk) * sh;
            const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
            const float d_val = boundary ? raw_delta : dev_half_bits(half_delta);
            s_out[j] = fmaf(d_val, s_kq_sum, dc * o);
            if (boundary) {
                s_bdelta[sub][row] = d_val;
            } else {
                ph->journal[m].d[j] = half_delta;
            }
        }

        if (boundary) {
            __syncthreads();
            float c[kTileKeys];
            load_boundary(ph, c, old_rank, 0, j);
            const int replay = min(m, m + 1 - recent);
            for (int r = 0; r < replay; ++r) {
                const float delta = dev_half_bits(ph->journal[r].d[j]);
                const float a_dec = ph->decay[r];
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) {
                    const float key = dev_half_bits(ph->journal[r].k[i0 + i]);
                    c[i] = fmaf(key, delta, a_dec * c[i]);
                }
            }
            float tail = dc;
            for (int r = replay; r < m; ++r) tail *= ph->decay[r];
            const float d_b = s_bdelta[sub][row];
            if (recent == 0) {
                update_tile(c, s_k + i0, dc, d_b);
            } else {
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) c[i] *= tail;
            }
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                const float u = s_gain[r] * (at == m ? d_b : dev_half_bits(ph->journal[at].d[j]));
                if (g == 0) ph->comp_u[r][j] = u;
            }
            if (g == 0) {
                for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
            }
            for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
                for (int gi = 0; gi < kGroupDim; ++gi) {
                    const int i = g_batch * kGroupDim + gi;
                    float aval = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
                    aval += __shfl_xor_sync(0xffffffffu, aval, 8);
                    aval += __shfl_xor_sync(0xffffffffu, aval, 16);
                    if (lane32 < kRowLanes) s_smooth_part[sub][gi][g][subwarp] = aval;
                }
                __syncthreads();
                if (ltid < kGroupDim * kRowLanes) {
                    const int gi = ltid / kRowLanes;
                    const int ln = ltid % kRowLanes;
                    const int col = ln * kTileKeys + g_batch * kGroupDim + gi;
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) sum += s_smooth_part[sub][gi][ln][w];
                    const auto bits = dev_bits_half(sqrtf(sum / float(kDecodeRows) + 1e-12f));
                    ph->smooth[slice][col] = bits;
                    s_inv[sub][col] = 1.0f / dev_half_bits(bits);
                }
                __syncthreads();
            }
            std::uint16_t sign = 0u;
#pragma unroll 2
            for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                float amax = 0.0f;
                bool finite = true;
#pragma unroll
                for (int b = 0; b < kGroupDim; ++b) {
                    const int i = group * kGroupDim + b;
                    c[i] *= s_inv[sub][i0 + i];
                    finite &= isfinite(c[i]);
                    amax = fmaxf(amax, fabsf(c[i]));
                }
                auto bits = finite ? dev_bits_half(amax > 0.0f ? amax / 255.0f : 1.0f) : kHalfNanBits;
                if (bits == 0u) bits = 1u;
                const float scale = dev_half_bits(bits);
                const float inv_scale = __fdividef(1.0f, scale);
                std::uint32_t qcodes = 0u;
#pragma unroll
                for (int b = 0; b < kGroupDim; ++b) {
                    const int i = group * kGroupDim + b;
                    const int code = finite ? __float2int_rn(fminf(255.0f, fmaxf(-255.0f, c[i] * inv_scale))) : 0;
                    qcodes |= (static_cast<std::uint32_t>(code) & 0xffu) << (b * 8);
                    sign |= std::uint16_t(code < 0) << i;
                }
                __builtin_memcpy(ph->residual[j] + i0 + group * kGroupDim, &qcodes, sizeof(qcodes));
                ph->group_scale[j][i0 / kGroupDim + group] = bits;
            }
            ph->residual_sign[j][g] = sign;
        }
        if (pass == 0) __syncthreads();
    }

    __syncthreads();
    if (boundary) {
        if (tid < kHeadDim) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = (at == m) ? s_k[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        }
        if (tid == 0) {
            ph->hdr.j_count = 0u;
            ph->hdr.rank = static_cast<unsigned>(recent);
        }
    } else if (tid == 0) {
        ph->decay[m] = dc;
        ph->hdr.j_count = static_cast<unsigned>(m + 1);
    }

    // Fused RMSNorm + o_norm + output gate + direct out & out_q8 (0 out DRAM round-trip, 0-barrier Q8_1!)
    const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
    float o_sq = o_val * o_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
    __syncthreads();

    float val = 0.0f;
    if (tid < kHeadDim) {
        const float sum = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
        const int at = h * kHeadDim + tid;
        val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z[at], output_sigmoid);
        out[at] = val;
    }
    if (out_q8) {
        float amax = fabsf(val);
        float qsum = val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        if (tid < kHeadDim) {
            auto* blocks = static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32);
            const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
            const float fs = strata::kernels::q8_1_finite(qsum);
            const int b = tid >> 5;
            blocks[b].qs[tid & 31] = q_i;
            if ((tid & 31) == 0) {
                blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
            }
        }
    }
}

#endif

// === HERD_MUSA_GDN_HEAD32_VSPLIT2_256 (dead kernel: leap_q4_gdn_raw_fp16_head32_vsplit2_256_r2_kernel) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:4304-4445) ===
// Wave X100: Standalone strict-equivalent raw-FP16 head32 v-split producer (64 CTA x 256T).
// Each CTA owns one 64-row tile of one head and preserves the active 4-thread/row state mapping,
// INLINE_L2_QK reductions, dot/update order, snapshot writes, and final state writeback. It writes
// unnormalized output plus four o_sq segments for the existing exact-gate scale consumer.
__global__ void __launch_bounds__(256, 4)
leap_q4_gdn_raw_fp16_head32_vsplit2_256_r2_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    int k_heads, int v_heads,
    float eps,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    const int h = int(blockIdx.x) >> 1;
    const int tile = int(blockIdx.x) & 1;
    const int tid = int(threadIdx.x);
    const int local_row = tid >> 2;
    const int g = tid & 3;
    const int row = tile * 64 + local_row;
    const int hk = h & (k_heads - 1);
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
    const int k_off0 = g << 3;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[64];
    __shared__ float s_out[64];
    __shared__ float s_warp[8];
    static_assert(sizeof(s_q) + sizeof(s_k) + sizeof(s_v) + sizeof(s_out) + sizeof(s_warp) == 1568u,
                  "head32 vsplit2_256 raw SMEM must stay 1,568 B");

    float* state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0{}, s1{}, s2{}, s3{};

#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        asm volatile("" : "+R"(t) :: "memory");
        const float* qkv_t = qkv + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        }
        if (tid < 64) {
            s_v[tid] = qkv_t[(2 * k_heads + h) * kHeadDim + tile * 64 + tid];
        }

        if (tid < 2 * kHeadDim) {
            float sq = qk_val * qk_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
        }
        __syncthreads();

        constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
        if (tid < kHeadDim) {
            const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
        } else if (tid < 2 * kHeadDim) {
            const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
            s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
        }
        __syncthreads();

        if (t == 0) {
            s0 = sp[g];
            s1 = sp[4 + g];
            s2 = sp[8 + g];
            s3 = sp[12 + g];
        }
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));

        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);

        const float delta = (s_v[local_row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        asm volatile("" ::: "memory");
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        asm volatile("" ::: "memory");
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (g == 0) s_out[local_row] = o;
        __syncthreads();

        if (tid < 64) {
            const float o_val = s_out[tid];
            out[uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim) + uint32_t(tile * 64 + tid)] = o_val;
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) {
                const int seg = tile * 2 + (tid >> 5);
                float* ss_outputs = ss_out;
                const std::size_t out_idx = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * 4u + std::size_t(seg);
                ss_outputs[out_idx] = o_sq;
            }
        }

        if (snap_state && leap_snap_hit(snaps, t)) {
            float* snap_h = snap_state + std::size_t(h) * kRawFp16HeadFloats +
                            leap_snap_off(snap_stride, snaps, t);
            uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
            snp[12 + g] = s3;
        }
        __syncthreads();
    }

    sp[g] = s0;
    sp[4 + g] = s1;
    sp[8 + g] = s2;
    sp[12 + g] = s3;
}

// === HERD_MUSA_GDN_MEGA_FUSED / HERD_MUSA_GDN_SPLIT_V / HERD_MUSA_GDN_SPLIT_V_2K / HERD_MUSA_GDN_SPLIT_MEGA / HERD_MUSA_GDN_HEAD32_LOWREG / HERD_MUSA_GDN_HEAD32_RS4 (dead kernels + workspaces + dispatchers) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:5560-8275) ===
// Wave K (Road 2A): Single-launch 32-CTA x 512T fully-fused GDN Mega kernel on MUSA.
// Fuses conv4 + SiLU + L2 norm + alpha/beta gates + Raw-FP16 recurrence + RMSNorm + o_norm +
// output_gate(z) + optional Q8_1 + past/state snapshots into ONE kernel (0 qkv_tmp/alpha_tmp/beta_tmp
// DRAM round-trips, -15 graph nodes/card, 16,384T saturating all 32 MPs, 0 B/thread LMEM).
// Concurrency safety: shared q[hk]/k[hk] conv past updates use spin-free, deadlock-free last-arriver
// writeback via per-hk 64B cache-line-padded atomicAdd(&pair_bar[hk * 16], 1u) with self-reset to 0
// for 100% idempotent MUSA Graph replay across arbitrary CTA scheduling orders.
// Register-pressure discipline: for rows==1 hot path, compute conv4+SiLU+L2 first and stash updated
// past into SMEM (4.5 KiB) BEFORE loading the 4x uint4 Raw-FP16 state registers so conv4 and state
// live ranges never overlap (eliminates +326 us/layer register-pressure penalty on mp_21!).
template <bool MULTI_ROW>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state_fp16,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_past,
    float* __restrict__ snap_state,
    std::size_t snap_stride,
    unsigned snaps_p,
    unsigned snaps_s,
    std::uint32_t* __restrict__ pair_bar) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int peers = v_heads / k_heads;
    const int row = tid >> 2;
    const int g = tid & 3;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim) + d_inner;
    const unsigned sn_p = snap_past ? snaps_p : 0u;
    const unsigned sn_s = snap_state ? snaps_s : 0u;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    __shared__ float sw_q[4];
    __shared__ float sw_k[4];
    __shared__ bool s_is_last;

    const int k_off0 = g * 8;

    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    float* const snap_state_h = snap_state ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
    __half2* sh_h2 = reinterpret_cast<__half2*>(state_h);
    uint4* sp = reinterpret_cast<uint4*>(sh_h2) + std::size_t(row) * 16u;

    if constexpr (!MULTI_ROW) {
        // ---- Phase 1 (rows == 1): Conv4 + SiLU + L2 -> s_q/s_k/s_v, stash updated past in SMEM ----
        // Zero live-range overlap with s0..s3 state registers!
        __shared__ float s_ps0[3 * kHeadDim];
        __shared__ float s_ps1[3 * kHeadDim];
        __shared__ float s_ps2[3 * kHeadDim];
        {
            float y = 0.0f;
            if (tid < 3 * kHeadDim) {
                const int cc = (tid < kHeadDim)
                    ? (hk * kHeadDim + tid)
                    : ((tid < 2 * kHeadDim)
                        ? ((k_heads + hk) * kHeadDim + (tid - kHeadDim))
                        : ((2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)));
                const float* wc = conv_w + std::size_t(cc) * 4u;
                const float* st_in = past + std::size_t(cc) * 3u;
                const float p0 = st_in[0], p1 = st_in[1], p2 = st_in[2];
                const float v_in = qkv_gate[cc];
                const float sum = fmaf(v_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
                s_ps0[tid] = p1;
                s_ps1[tid] = p2;
                s_ps2[tid] = v_in;
                y = sum * dev_sigmoid(sum);
                if (tid >= 2 * kHeadDim) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = p1;
                        dst[1] = p2;
                        dst[2] = v_in;
                    }
                    s_v[tid - 2 * kHeadDim] = y;
                } else {
                    float sq = y * y;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    if ((tid & 31) == 0) {
                        if (tid < kHeadDim) sw_q[tid >> 5] = sq;
                        else sw_k[(tid - kHeadDim) >> 5] = sq;
                    }
                }
            }
            __syncthreads();
            if (tid < kHeadDim) {
                const float ss = (sw_q[0] + sw_q[1]) + (sw_q[2] + sw_q[3]);
#if defined(__MUSA_BUILD__)
                s_q[tid] = (y * herd::musa_math::rsqrtf_fast(ss + eps)) * q_scale;
#else
                s_q[tid] = (y * rsqrtf(ss + eps)) * q_scale;
#endif
            } else if (tid < 2 * kHeadDim) {
                const float ss = (sw_k[0] + sw_k[1]) + (sw_k[2] + sw_k[3]);
#if defined(__MUSA_BUILD__)
                s_k[tid - kHeadDim] = y * herd::musa_math::rsqrtf_fast(ss + eps);
#else
                s_k[tid - kHeadDim] = y * rsqrtf(ss + eps);
#endif
            }
            __syncthreads();
        }

        // ---- Phase 2 (rows == 1): Raw-FP16 state recurrence (identical register footprint to 2-kernel!) ----
        {
            uint4 s0 = sp[g];
            uint4 s1 = sp[4 + g];
            uint4 s2 = sp[8 + g];
            uint4 s3 = sp[12 + g];

            const float raw_b = beta_alpha[h];
            const float raw_a = beta_alpha[v_heads + h];
            const float g_val = raw_a + dt[h];
#if defined(__MUSA_BUILD__)
            const float dc = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g_val) * a[h]);
#else
            const float dc = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
#endif
            const float sh = dev_sigmoid(raw_b);

            float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0)
                       + raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32)
                       + raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64)
                       + raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);

            const float delta = (s_v[row] - pred) * sh;
            float o = 0.0f;
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
            s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
            s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);

            sp[g] = s0;
            sp[4 + g] = s1;
            sp[8 + g] = s2;
            sp[12 + g] = s3;
            if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, sn_s, 0)) {
                uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                snp[g] = s0;
                snp[4 + g] = s1;
                snp[8 + g] = s2;
                snp[12 + g] = s3;
            }
            if (g == 0) s_out[row] = o;
            __syncthreads();

            const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
            __syncthreads();

            float val = 0.0f;
            const std::size_t out_base = std::size_t(h) * kHeadDim;
            if (tid < kHeadDim) {
                const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                const float z_val = qkv_gate[std::size_t(conv_dim) + out_base + tid];
                val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
                out[out_base + tid] = val;
            }
            if (out_q8) {
                float amax = fabsf(val);
                float qsum = val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                }
                if (tid < kHeadDim) {
                    auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                    const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                    const float fs = strata::kernels::q8_1_finite(qsum);
                    const int b = tid >> 5;
                    blocks[b].qs[tid & 31] = q_i;
                    if ((tid & 31) == 0) {
                        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                    }
                }
            }
        }

        // ---- Phase 3 (rows == 1): Write back exclusive v[h] past + spin-free last-arriver q/k past ----
        if (tid >= 2 * kHeadDim && tid < 3 * kHeadDim) {
            const int cc = (2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim);
            float* st_out = past + std::size_t(cc) * 3u;
            st_out[0] = s_ps0[tid];
            st_out[1] = s_ps1[tid];
            st_out[2] = s_ps2[tid];
        }
        __syncthreads();
        if (tid == 0) {
            __musa_barrier_slc();
            const std::uint32_t prev = atomicAdd(&pair_bar[hk * 16], 1u);
            s_is_last = (prev == static_cast<std::uint32_t>(peers - 1));
        }
        __syncthreads();
        if (s_is_last) {
            if (tid < 2 * kHeadDim) {
                const int cc = (tid < kHeadDim)
                    ? (hk * kHeadDim + tid)
                    : ((k_heads + hk) * kHeadDim + (tid - kHeadDim));
                float* st_out = past + std::size_t(cc) * 3u;
                st_out[0] = s_ps0[tid];
                st_out[1] = s_ps1[tid];
                st_out[2] = s_ps2[tid];
                if (snap_past && sn_p) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = s_ps0[tid];
                        dst[1] = s_ps1[tid];
                        dst[2] = s_ps2[tid];
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                pair_bar[hk * 16] = 0u;
                __musa_barrier_slc();
            }
        }
        return;
    }

    // ---- MULTI_ROW path (rows in 2..8): preserves orig_ps0/1/2 for exact snap_past replay ----
    int conv_c = -1;
    float cw0 = 0.0f, cw1 = 0.0f, cw2 = 0.0f, cw3 = 0.0f;
    float ps0 = 0.0f, ps1 = 0.0f, ps2 = 0.0f;
    float orig_ps0 = 0.0f, orig_ps1 = 0.0f, orig_ps2 = 0.0f;
    if (tid < 3 * kHeadDim) {
        if (tid < kHeadDim) {
            conv_c = hk * kHeadDim + tid;
        } else if (tid < 2 * kHeadDim) {
            conv_c = (k_heads + hk) * kHeadDim + (tid - kHeadDim);
        } else {
            conv_c = (2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim);
        }
        const float* wc = conv_w + std::size_t(conv_c) * 4u;
        cw0 = wc[0];
        cw1 = wc[1];
        cw2 = wc[2];
        cw3 = wc[3];
        const float* st_in = past + std::size_t(conv_c) * 3u;
        ps0 = st_in[0];
        ps1 = st_in[1];
        ps2 = st_in[2];
        orig_ps0 = ps0;
        orig_ps1 = ps1;
        orig_ps2 = ps2;
    }

    uint4 s0 = sp[g];
    uint4 s1 = sp[4 + g];
    uint4 s2 = sp[8 + g];
    uint4 s3 = sp[12 + g];

    for (int t = 0; t < rows; ++t) {
        const float* qg_t = qkv_gate + std::size_t(t) * qg_stride;
        float y = 0.0f;
        if (tid < 3 * kHeadDim) {
            const float v_in = qg_t[conv_c];
            const float sum = fmaf(v_in, cw3, fmaf(ps2, cw2, fmaf(ps1, cw1, __fmul_rn(ps0, cw0))));
            ps0 = ps1;
            ps1 = ps2;
            ps2 = v_in;
            y = sum * dev_sigmoid(sum);
            if (tid >= 2 * kHeadDim) {
                if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, t)) {
                    float* dst = sp_p + std::size_t(conv_c) * 3u;
                    dst[0] = ps0;
                    dst[1] = ps1;
                    dst[2] = ps2;
                }
                s_v[tid - 2 * kHeadDim] = y;
            } else {
                float sq = y * y;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((tid & 31) == 0) {
                    if (tid < kHeadDim) sw_q[tid >> 5] = sq;
                    else sw_k[(tid - kHeadDim) >> 5] = sq;
                }
            }
        }
        __syncthreads();

        if (tid < kHeadDim) {
            const float ss = (sw_q[0] + sw_q[1]) + (sw_q[2] + sw_q[3]);
#if defined(__MUSA_BUILD__)
            s_q[tid] = (y * herd::musa_math::rsqrtf_fast(ss + eps)) * q_scale;
#else
            s_q[tid] = (y * rsqrtf(ss + eps)) * q_scale;
#endif
        } else if (tid < 2 * kHeadDim) {
            const float ss = (sw_k[0] + sw_k[1]) + (sw_k[2] + sw_k[3]);
#if defined(__MUSA_BUILD__)
            s_k[tid - kHeadDim] = y * herd::musa_math::rsqrtf_fast(ss + eps);
#else
            s_k[tid - kHeadDim] = y * rsqrtf(ss + eps);
#endif
        }
        __syncthreads();

        const float* ba_t = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
        const float raw_b = ba_t[h];
        const float raw_a = ba_t[v_heads + h];
        const float g_val = raw_a + dt[h];
#if defined(__MUSA_BUILD__)
        const float dc = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g_val) * a[h]);
#else
        const float dc = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
#endif
        const float sh = dev_sigmoid(raw_b);

        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0)
                   + raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32)
                   + raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64)
                   + raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);

        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);

        if (g == 0) s_out[row] = o;
        __syncthreads();

        const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
        float o_sq = o_val * o_val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
        if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
        __syncthreads();

        float val = 0.0f;
        const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
        if (tid < kHeadDim) {
            const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            const float z_val = qg_t[std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
            val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
            out[out_base + tid] = val;
        }
        if (out_q8) {
            float amax = fabsf(val);
            float qsum = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
            }
            if (tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                const float fs = strata::kernels::q8_1_finite(qsum);
                const int b = tid >> 5;
                blocks[b].qs[tid & 31] = q_i;
                if ((tid & 31) == 0) {
                    blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                    blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                }
            }
        }
        if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, sn_s, t)) {
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
            snp[12 + g] = s3;
        }
        if (t + 1 < rows) __syncthreads();
    }

    sp[g] = s0;
    sp[4 + g] = s1;
    sp[8 + g] = s2;
    sp[12 + g] = s3;

    // v[h] past is exclusively owned by CTA h -> write back directly with zero contention.
    if (tid >= 2 * kHeadDim && tid < 3 * kHeadDim) {
        float* st_out = past + std::size_t(conv_c) * 3u;
        st_out[0] = ps0;
        st_out[1] = ps1;
        st_out[2] = ps2;
    }

    // Spin-free, deadlock-free last-arriver writeback for shared q[hk] / k[hk] conv past & snap_past.
    __syncthreads();
    if (tid == 0) {
        __musa_barrier_slc();
        const std::uint32_t prev = atomicAdd(&pair_bar[hk * 16], 1u);
        s_is_last = (prev == static_cast<std::uint32_t>(peers - 1));
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < 2 * kHeadDim) {
            float* st_out = past + std::size_t(conv_c) * 3u;
            st_out[0] = ps0;
            st_out[1] = ps1;
            st_out[2] = ps2;
            if (snap_past && sn_p) {
                float r0 = orig_ps0;
                float r1 = orig_ps1;
                float r2 = orig_ps2;
                for (int t = 0; t < rows; ++t) {
                    const float v_in = qkv_gate[std::size_t(t) * qg_stride + std::size_t(conv_c)];
                    r0 = r1;
                    r1 = r2;
                    r2 = v_in;
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, t)) {
                        float* dst = sp_p + std::size_t(conv_c) * 3u;
                        dst[0] = r0;
                        dst[1] = r1;
                        dst[2] = r2;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            pair_bar[hk * 16] = 0u;
            __musa_barrier_slc();
        }
    }
}

inline std::uint32_t* musa_gdn_pair_barrier(int k_heads, void* stream = nullptr) noexcept {
    if (k_heads <= 0 || k_heads > 64) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::atomic<std::uint32_t*> bars[8]{};
    if (std::uint32_t* p = bars[dev].load(std::memory_order_acquire)) return p;
    if (stream && leap_gdn_stream_is_capturing(stream)) return nullptr;
    static std::atomic<bool> bar_lock{false};
    while (bar_lock.exchange(true, std::memory_order_acquire)) {}
    std::uint32_t* p = bars[dev].load(std::memory_order_relaxed);
    if (!p) {
        void* raw = nullptr;
        if (cudaMalloc(&raw, 4096u) == cudaSuccess && raw != nullptr) {
            const cudaError_t merr = stream
                ? cudaMemsetAsync(raw, 0, 4096u, as_stream(stream))
                : cudaMemset(raw, 0, 4096u);
            const cudaError_t serr = (merr == cudaSuccess)
                ? (stream ? cudaStreamSynchronize(as_stream(stream)) : cudaDeviceSynchronize())
                : merr;
            if (serr == cudaSuccess) {
                p = static_cast<std::uint32_t*>(raw);
                bars[dev].store(p, std::memory_order_release);
            } else {
                (void)cudaFree(raw);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    bar_lock.store(false, std::memory_order_release);
    return p;
}

// Wave L4C: Low-VGPR 64/128-CTA split-V Raw-FP16 GDN kernels (Scheme 1 & Scheme 2) on MUSA.
// Breaks the 32-CTA x 512T (regs=138, 1 CTA/MP) occupancy wall by mapping 16 threads per v-row
// (1x uint4 = 8 FP16 per pass, #pragma unroll 1 across passes, 0 local stack arrays -> 0 B LMEM).
// Cross-CTA output RMSNorm reduction and shared q/k conv-past writeback use cache-line-isolated
// spin-free last-arriver counters with __musa_barrier_slc() inside tid==0 and self-reset to 0
// for 100% idempotent MUSA Graph replay.
constexpr int kMaxSplitVHeads = 64;
constexpr int kMaxSplitKHeads = 64;
constexpr int kMaxSplitRows = 8;

struct alignas(64) GdnSplitHeadRed {
    float part_sq[kMaxSplitRows][4];
    alignas(64) std::uint32_t arrived;
};
static_assert(sizeof(GdnSplitHeadRed) == 192u, "GdnSplitHeadRed must span 3x64B cache lines");
static_assert(alignof(GdnSplitHeadRed) == 64u, "GdnSplitHeadRed must be 64B aligned");

struct GdnSplitWs {
    GdnSplitHeadRed* head_red = nullptr;
    std::uint32_t* qk_bar = nullptr;
    float* o_scratch = nullptr;
};

struct GdnRs4Ws {
    float* o_raw = nullptr;
    float* o_sq_part = nullptr;
};

inline const GdnRs4Ws* musa_gdn_rs4_ws(int v_heads, int rows, void* stream = nullptr) noexcept {
    if (v_heads <= 0 || v_heads > kMaxSplitVHeads || rows <= 0 || rows > kMaxSplitRows) {
        return nullptr;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::atomic<GdnRs4Ws*> ws_by_dev[8]{};
    static GdnRs4Ws ws_storage[8]{};
    if (GdnRs4Ws* p = ws_by_dev[dev].load(std::memory_order_acquire)) return p;
    if (stream && leap_gdn_stream_is_capturing(stream)) return nullptr;
    static std::atomic<bool> ws_lock{false};
    while (ws_lock.exchange(true, std::memory_order_acquire)) {
        while (ws_lock.load(std::memory_order_relaxed)) {}
    }
    GdnRs4Ws* p = ws_by_dev[dev].load(std::memory_order_relaxed);
    if (!p) {
        constexpr std::size_t kORawBytes =
            sizeof(float) * std::size_t(kMaxSplitVHeads) * std::size_t(kMaxSplitRows) * std::size_t(kHeadDim);
        constexpr std::size_t kOSqPartBytes =
            sizeof(float) * std::size_t(kMaxSplitVHeads) * std::size_t(kMaxSplitRows) * 4u;
        constexpr std::size_t kTotalBytes = kORawBytes + kOSqPartBytes;
        void* raw = nullptr;
        if (cudaMalloc(&raw, kTotalBytes) == cudaSuccess && raw != nullptr) {
            const cudaError_t merr = stream
                ? cudaMemsetAsync(raw, 0, kTotalBytes, as_stream(stream))
                : cudaMemset(raw, 0, kTotalBytes);
            const cudaError_t serr = (merr == cudaSuccess)
                ? (stream ? cudaStreamSynchronize(as_stream(stream)) : cudaDeviceSynchronize())
                : merr;
            if (serr == cudaSuccess) {
                auto* base = static_cast<std::uint8_t*>(raw);
                ws_storage[dev].o_raw = reinterpret_cast<float*>(base);
                ws_storage[dev].o_sq_part = reinterpret_cast<float*>(base + kORawBytes);
                p = &ws_storage[dev];
                ws_by_dev[dev].store(p, std::memory_order_release);
            } else {
                (void)cudaFree(raw);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    ws_lock.store(false, std::memory_order_release);
    return p;
}

#if defined(__MUSA_BUILD__)
// Wave X95 (2B-2, Mode 1): Single-kernel 32x512T FIXED_ROWS=2 raw-FP16 GDN with
// phase-lazy SMEM parameter loading (breaks the +36V loop-invariant carry-over wall:
// FIXED_ROWS=1 is 57V vs FIXED_ROWS=2 93V). Zero extra launch, strict 0-ULP.
__global__ void __launch_bounds__(512, 2)
leap_q4_gdn_raw_fp16_head32_512_lowreg_r2_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    struct LowRegArgs {
        const float* qkv;
        const float* decay;
        const float* share;
        float* state_h;
        float* out;
        const float* z_base;
        const float* o_norm;
        float* snap_state;
        std::size_t z_row_stride;
        std::size_t snap_stride;
        float eps;
        unsigned snaps;
        int k_heads;
        int v_heads;
        uint32_t row_n;
        uint32_t d_inner;
        int hk;
        int output_sigmoid;
    };
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[12];
    __shared__ LowRegArgs s_args;

    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_args.qkv = qkv;
        s_args.decay = decay;
        s_args.share = share;
        s_args.state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        s_args.out = out;
        s_args.z_base = z_base;
        s_args.o_norm = o_norm;
        s_args.snap_state = snap_state;
        s_args.z_row_stride = z_row_stride;
        s_args.snap_stride = snap_stride;
        s_args.eps = eps;
        s_args.snaps = snaps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
        s_args.d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
        s_args.hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
        s_args.output_sigmoid = output_sigmoid ? 1 : 0;
    }
    __syncthreads();

    uint4 s0, s1, s2, s3;
    {
        const int row0 = tid >> 2;
        const int g0 = tid & 3;
        const volatile LowRegArgs* vp = &s_args;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(row0) * 16u;
        s0 = sp[g0];
        s1 = sp[4 + g0];
        s2 = sp[8 + g0];
        s3 = sp[12 + g0];
    }

    int loop_rows = 2;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(loop_rows));
#endif

#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        // Phase 1: QKV load + inline L2 norm (only qkv/hk/k_heads/v_heads/row_n/eps live).
        {
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
            const volatile LowRegArgs* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lhk = vp->hk;
            const int lkh = vp->k_heads;
            const float* qkv_t = vp->qkv + uint32_t(t) * vp->row_n;
            float qk_val = 0.0f;
            if (lt < kHeadDim) {
                qk_val = qkv_t[lhk * kHeadDim + lt];
            } else if (lt < 2 * kHeadDim) {
                qk_val = qkv_t[(lhk + lkh) * kHeadDim + (lt - kHeadDim)];
            } else if (lt < 3 * kHeadDim) {
                s_v[lt - 2 * kHeadDim] = qkv_t[(2 * lkh + lh) * kHeadDim + (lt - 2 * kHeadDim)];
            }
            if (lt < 2 * kHeadDim) {
                float sq = qk_val * qk_val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((lt & 31) == 0) s_warp[lt >> 5] = sq;
            }
            __syncthreads();
            const float leps = vp->eps;
            if (lt < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[lt] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps) * kInvSqrtHeadDim;
            } else if (lt < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[lt - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps);
            }
            __syncthreads();
        }

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
#endif

        // Phase 2: Dot8 + Update8_DotQ (zero output/snap/qkv pointers live in VGPRs!).
        {
            const volatile LowRegArgs* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lrow = lt >> 2;
            const int lg = lt & 3;
            const int k_off0 = lg << 3;
            const std::size_t hv_idx = std::size_t(t) * std::size_t(vp->v_heads) + std::size_t(lh);
            const float dc = vp->decay[hv_idx];
            const float sh = vp->share[hv_idx];
            float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);

            const float delta = (s_v[lrow] - pred) * sh;
            float o = 0.0f;
            if (vp->v_heads > 0) {
                s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
            }
            asm volatile("" ::: "memory");
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
            asm volatile("" ::: "memory");
            s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
            asm volatile("" ::: "memory");
            s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            if (lg == 0) s_out[lrow] = o;
            __syncthreads();
        }

        // Phase 3: RMSNorm + Gate + Out store (loaded lazily from SMEM after dotq retires).
        {
            const volatile LowRegArgs* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            float o_val = 0.0f;
            if (lt < kHeadDim) {
                o_val = s_out[lt];
                float o_sq = o_val * o_val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
                if ((lt & 31) == 0) s_warp[8 + (lt >> 5)] = o_sq;
            }
            __syncthreads();
            if (lt < kHeadDim) {
                const float z_val = vp->z_base[uint32_t(t) * uint32_t(vp->z_row_stride) +
                                               uint32_t(lh) * uint32_t(kHeadDim) + uint32_t(lt)];
                const float on_val = vp->o_norm[lt];
                const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
                const float val = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + vp->eps) *
                                  on_val * dev_output_gate(z_val, vp->output_sigmoid != 0);
                const uint32_t out_base = uint32_t(t) * vp->d_inner + uint32_t(lh) * uint32_t(kHeadDim);
                vp->out[out_base + uint32_t(lt)] = val;
            }
        }

        // Phase 4: Optional snapshot store (loaded lazily from SMEM).
        {
            const volatile LowRegArgs* vp = &s_args;
            float* const sbase = vp->snap_state;
            const unsigned lsnaps = vp->snaps;
            if (sbase && leap_snap_hit(lsnaps, t)) {
                const int lt = int(threadIdx.x);
                const int lh = int(blockIdx.x);
                const int lrow = lt >> 2;
                const int lg = lt & 3;
                float* snap_h = sbase + std::size_t(lh) * kRawFp16HeadFloats +
                                leap_snap_off(vp->snap_stride, lsnaps, t);
                uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(lrow) * 16u;
                snp[lg] = s0;
                snp[4 + lg] = s1;
                snp[8 + lg] = s2;
                snp[12 + lg] = s3;
            }
        }
    }

    {
        const volatile LowRegArgs* vp = &s_args;
        const int lt = int(threadIdx.x);
        const int lrow = lt >> 2;
        const int lg = lt & 3;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(lrow) * 16u;
        sp[lg] = s0;
        sp[4 + lg] = s1;
        sp[8 + lg] = s2;
        sp[12 + lg] = s3;
    }
}

// Wave X95 (2B-2, Mode 2): RS4 128x256T FIXED_ROWS=2 raw-FP16 GDN state kernel.
// 32 rows/CTA x 8 threads/row (2 uint4 = 8 VGPR state/thread), 0-shfl, 0-atomic,
// SMEM <= 2,560 B (< 3,072 B 4-Cluster cliff), target <= 48-56V -> 4 CTAs/MP (32 warps/MP)!
__global__ void __launch_bounds__(256, 4)
leap_q4_gdn_raw_fp16_head32_rs4_lowreg_r2_state_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ o_raw,
    float* __restrict__ o_sq_part,
    int k_heads, int v_heads,
    float eps,
    float* __restrict__ snap_state_base, std::size_t snap_stride, unsigned snaps) {
    struct Rs4Args {
        const float* qkv;
        const float* decay;
        const float* share;
        float* state_h;
        float* o_raw;
        float* o_sq_part;
        float* snap_state_base;
        std::size_t snap_stride;
        float eps;
        unsigned snaps;
        int k_heads;
        int v_heads;
        uint32_t row_n;
        int hk;
    };
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_red[256];
    __shared__ float s_pv[32];
    __shared__ float s_sq[32];
    __shared__ float s_warp[8];
    __shared__ Rs4Args s_args;

    const int h = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_args.qkv = qkv;
        s_args.decay = decay;
        s_args.share = share;
        s_args.state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        s_args.o_raw = o_raw;
        s_args.o_sq_part = o_sq_part;
        s_args.snap_state_base = snap_state_base;
        s_args.snap_stride = snap_stride;
        s_args.eps = eps;
        s_args.snaps = snaps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
        s_args.hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    }
    __syncthreads();

    uint4 s0, s1;
    {
        const volatile Rs4Args* vp = &s_args;
        const int row = by * 32 + (tid >> 3);
        const int g = tid & 7;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(row) * 16u;
        s0 = sp[g];
        s1 = sp[8 + g];
    }

    int loop_rows = 2;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(loop_rows));
#endif

#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        // Phase 1: QKV + 0-shfl L2 norm (reusing s_red[0..63] as scratch).
        {
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
            const volatile Rs4Args* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lby = int(blockIdx.y);
            const int lhk = vp->hk;
            const int lkh = vp->k_heads;
            const float* qkv_t = vp->qkv + uint32_t(t) * vp->row_n;
            float qk_val = 0.0f;
            if (lt < kHeadDim) {
                qk_val = qkv_t[lhk * kHeadDim + lt];
                s_q[lt] = qk_val * qk_val;
            } else {
                qk_val = qkv_t[(lhk + lkh) * kHeadDim + (lt - kHeadDim)];
                s_k[lt - kHeadDim] = qk_val * qk_val;
            }
            if (lt < 32) {
                s_v[lt] = qkv_t[(2 * lkh + lh) * kHeadDim + lby * 32 + lt];
            }
            __syncthreads();
            if (lt < 64) {
                const int w = lt >> 3;
                const int j = lt & 7;
                const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
                s_red[lt] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
            }
            __syncthreads();
            if (lt < 8) {
                const float* p = s_red + lt * 8;
                const float b0 = p[0] + p[4];
                const float b1 = p[1] + p[5];
                const float b2 = p[2] + p[6];
                const float b3 = p[3] + p[7];
                s_warp[lt] = (b0 + b2) + (b1 + b3);
            }
            __syncthreads();
            const float leps = vp->eps;
            if (lt < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[lt] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps) * kInvSqrtHeadDim;
            } else {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[lt - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps);
            }
            __syncthreads();
        }

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
#endif

        // Phase 2: Dot8 + 8-way SMEM reduce + Update8_DotQ + 8-way SMEM reduce.
        {
            const volatile Rs4Args* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lby = int(blockIdx.y);
            const int row_local = lt >> 3;
            const int lg = lt & 7;
            const int k_off0 = lg << 3;
            const std::size_t hv_idx = std::size_t(t) * std::size_t(vp->v_heads) + std::size_t(lh);
            const float dc = vp->decay[hv_idx];
            const float sh = vp->share[hv_idx];
            float pred_part = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred_part += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 64);
            s_red[lt] = pred_part;
            __syncthreads();
            if (lg == 0) {
                const float* pr = s_red + row_local * 8;
                s_pv[row_local] = ((pr[0] + pr[1]) + (pr[2] + pr[3])) +
                                  ((pr[4] + pr[5]) + (pr[6] + pr[7]));
            }
            __syncthreads();

            const float delta = (s_v[row_local] - s_pv[row_local]) * sh;
            float o_part = 0.0f;
            if (vp->v_heads > 0) {
                s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o_part);
            }
            asm volatile("" ::: "memory");
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o_part);
            s_red[lt] = o_part;
            __syncthreads();
            if (lg == 0) {
                const float* pr = s_red + row_local * 8;
                const float o_val = ((pr[0] + pr[1]) + (pr[2] + pr[3])) +
                                    ((pr[4] + pr[5]) + (pr[6] + pr[7]));
                const std::size_t o_off = hv_idx * std::size_t(kHeadDim);
                vp->o_raw[o_off + std::size_t(lby * 32 + row_local)] = o_val;
                s_sq[row_local] = o_val * o_val;
            }
            __syncthreads();
            if (lt == 0) {
                float r0 = ((s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3])) +
                           ((s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]));
                float r1 = ((s_sq[8] + s_sq[9]) + (s_sq[10] + s_sq[11])) +
                           ((s_sq[12] + s_sq[13]) + (s_sq[14] + s_sq[15]));
                float r2 = ((s_sq[16] + s_sq[17]) + (s_sq[18] + s_sq[19])) +
                           ((s_sq[20] + s_sq[21]) + (s_sq[22] + s_sq[23]));
                float r3 = ((s_sq[24] + s_sq[25]) + (s_sq[26] + s_sq[27])) +
                           ((s_sq[28] + s_sq[29]) + (s_sq[30] + s_sq[31]));
                vp->o_sq_part[hv_idx * 4u + std::size_t(lby)] = (r0 + r1) + (r2 + r3);
            }
        }

        // Phase 3: Optional snapshot store.
        {
            const volatile Rs4Args* vp = &s_args;
            float* const sbase = vp->snap_state_base;
            const unsigned lsnaps = vp->snaps;
            if (sbase && leap_snap_hit(lsnaps, t)) {
                const int lt = int(threadIdx.x);
                const int lh = int(blockIdx.x);
                const int row = int(blockIdx.y) * 32 + (lt >> 3);
                const int lg = lt & 7;
                float* snap_h = sbase + std::size_t(lh) * kRawFp16HeadFloats +
                                leap_snap_off(vp->snap_stride, lsnaps, t);
                uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
                snp[lg] = s0;
                snp[8 + lg] = s1;
            }
        }
        if (t + 1 < loop_rows) {
            __syncthreads();
        }
    }

    {
        const volatile Rs4Args* vp = &s_args;
        const int lt = int(threadIdx.x);
        const int row = int(blockIdx.y) * 32 + (lt >> 3);
        const int lg = lt & 7;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(row) * 16u;
        sp[lg] = s0;
        sp[8 + lg] = s1;
    }
}

// Wave X72: 2-kernel Row-Split=4 raw-FP16 GDN.
// State kernel: grid=(v_heads, 4), block=512 (32 rows/CTA x 16 threads/row, 1 uint4/thread).
// Zero cross-CTA sync and zero warp shuffles.
__global__ void __launch_bounds__(512, 2)
leap_q4_gdn_raw_fp16_head32_rs4_state_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ o_raw,
    float* __restrict__ o_sq_part,
    int k_heads, int v_heads, int rows,
    float eps,
    float* __restrict__ snap_state_base, std::size_t snap_stride, unsigned snaps) {
    constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
    const int h = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    const int row_local = tid >> 4;
    const int g = tid & 15;
    const int row = by * 32 + row_local;
    const int k_off0 = g << 3;
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);

    float* state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[8];
    __shared__ float s_red[512];
    __shared__ float s_pv[32];
    __shared__ float s_sq[32];

    for (int t = 0; t < rows; ++t) {
        const float* qkv_t = qkv + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
            s_q[tid] = qk_val * qk_val;
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
            s_k[tid - kHeadDim] = qk_val * qk_val;
        } else if (tid < 2 * kHeadDim + 32) {
            const int vl = tid - 2 * kHeadDim;
            s_v[vl] = qkv_t[(2 * k_heads + h) * kHeadDim + by * 32 + vl];
        }
        __syncthreads();
        if (tid < 64) {
            const int w = tid >> 3;
            const int j = tid & 7;
            const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
            s_out[tid] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
        }
        __syncthreads();
        if (tid < 8) {
            const float* p = s_out + tid * 8;
            const float b0 = p[0] + p[4];
            const float b1 = p[1] + p[5];
            const float b2 = p[2] + p[6];
            const float b3 = p[3] + p[7];
            s_warp[tid] = (b0 + b2) + (b1 + b3);
        }
        __syncthreads();
        if (tid < kHeadDim) {
            const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
        } else if (tid < 2 * kHeadDim) {
            const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
            s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
        }
        __syncthreads();

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
#endif
        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        const float pred_part = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        s_red[tid] = pred_part;
        __syncthreads();
        if (g == 0) {
            const float* pr = s_red + row_local * 16;
            const float q0 = (pr[0] + pr[1]) + (pr[2] + pr[3]);
            const float q1 = (pr[4] + pr[5]) + (pr[6] + pr[7]);
            const float q2 = (pr[8] + pr[9]) + (pr[10] + pr[11]);
            const float q3 = (pr[12] + pr[13]) + (pr[14] + pr[15]);
            s_pv[row_local] = (q0 + q1) + (q2 + q3);
        }
        __syncthreads();

        const float delta = (s_v[row_local] - s_pv[row_local]) * sh;
        float o_part = 0.0f;
        if (v_heads > 0) {
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o_part);
        }
        s_red[tid] = o_part;
        __syncthreads();
        if (g == 0) {
            const float* pr = s_red + row_local * 16;
            const float q0 = (pr[0] + pr[1]) + (pr[2] + pr[3]);
            const float q1 = (pr[4] + pr[5]) + (pr[6] + pr[7]);
            const float q2 = (pr[8] + pr[9]) + (pr[10] + pr[11]);
            const float q3 = (pr[12] + pr[13]) + (pr[14] + pr[15]);
            const float o_val = (q0 + q1) + (q2 + q3);
            const std::size_t o_off = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * std::size_t(kHeadDim);
            o_raw[o_off + std::size_t(row)] = o_val;
            s_sq[row_local] = o_val * o_val;
        }
        __syncthreads();
        if (tid == 0) {
            float r0 = ((s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3])) +
                       ((s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]));
            float r1 = ((s_sq[8] + s_sq[9]) + (s_sq[10] + s_sq[11])) +
                       ((s_sq[12] + s_sq[13]) + (s_sq[14] + s_sq[15]));
            float r2 = ((s_sq[16] + s_sq[17]) + (s_sq[18] + s_sq[19])) +
                       ((s_sq[20] + s_sq[21]) + (s_sq[22] + s_sq[23]));
            float r3 = ((s_sq[24] + s_sq[25]) + (s_sq[26] + s_sq[27])) +
                       ((s_sq[28] + s_sq[29]) + (s_sq[30] + s_sq[31]));
            const std::size_t sq_off = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * 4u + std::size_t(by);
            o_sq_part[sq_off] = (r0 + r1) + (r2 + r3);
        }
        if (snap_state_base && leap_snap_hit(snaps, t)) {
            float* snap_h = snap_state_base + std::size_t(h) * kRawFp16HeadFloats +
                            leap_snap_off(snap_stride, snaps, t);
            uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
            snp[g] = s0;
        }
        if (t + 1 < rows) {
            __syncthreads();
        }
    }
    sp[g] = s0;
}

// Tail kernel: grid=(v_heads, rows), block=128. Strictly sums o_sq_part as (p0+p1)+(p2+p3).
template <bool WRITE_PH128>
__global__ void __launch_bounds__(128, 4)
leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel(
    const float* __restrict__ o_raw,
    const float* __restrict__ o_sq_part,
    float* __restrict__ out_p,
    const float* __restrict__ z_p,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ q8_p,
    int v_heads, int rows,
    float eps, bool output_sigmoid) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const std::size_t sq_base = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * 4u;
    const float p0 = o_sq_part[sq_base + 0u];
    const float p1 = o_sq_part[sq_base + 1u];
    const float p2 = o_sq_part[sq_base + 2u];
    const float p3 = o_sq_part[sq_base + 3u];
    const float sum = (p0 + p1) + (p2 + p3);
    const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
    const float o_val = o_raw[out_base + uint32_t(tid)];
    const float z_val = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * std::size_t(kHeadDim) + std::size_t(tid)];
    const float on_val = o_norm[tid];
    const float val = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps) * on_val *
                      dev_output_gate(z_val, output_sigmoid);
    if constexpr (!WRITE_PH128) {
        out_p[out_base + uint32_t(tid)] = val;
    } else {
        if (out_p) out_p[out_base + uint32_t(tid)] = val;
        if (q8_p) {
            __shared__ float s_out[kHeadDim];
            __shared__ float s_ph_amax[32];
            __shared__ uint32_t s_ph_lsum[32];
            s_out[tid] = val;
            __syncthreads();
            const float4* const so4 = reinterpret_cast<const float4*>(s_out);
            float4 qv{};
            if (tid < 32) {
                qv = so4[tid];
                float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
                am = fmaxf(am, fabsf(qv.z));
                am = fmaxf(am, fabsf(qv.w));
                s_ph_amax[tid] = am;
            }
            __syncthreads();
            float amax = 0.0f;
            if (tid < 32) {
                float am = 0.0f;
                for (int k = 0; k < 32; ++k) am = fmaxf(am, s_ph_amax[k]);
                amax = am;
            }
            __syncthreads();
            if (tid < 32) {
                const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
                auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                    int q = __float2int_rn(v * inv);
#else
                    int q = int(rintf(v * inv));
#endif
                    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    return uint32_t(q + 128);
                };
                uint32_t packed = 0x80808080u;
                uint32_t lsum = 4u * 128u;
                if (amax > 0.0f) {
                    uint32_t b = q_byte(qv.x); packed = b; lsum = b;
                    b = q_byte(qv.y); packed |= (b << 8); lsum += b;
                    b = q_byte(qv.z); packed |= (b << 16); lsum += b;
                    b = q_byte(qv.w); packed |= (b << 24); lsum += b;
                }
                s_ph_lsum[tid] = lsum;
                auto* base_u8 = static_cast<uint8_t*>(q8_p);
                const uint32_t dst_u32_off = (uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t h_sum = 128u * 128u;
                if (amax > 0.0f) {
                    uint32_t s = 0u;
                    for (int k = 0; k < 32; ++k) s += s_ph_lsum[k];
                    h_sum = s;
                }
                auto* base_u8 = static_cast<uint8_t*>(q8_p);
                const uint32_t ph_tot = uint32_t(rows);
                const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const uint32_t h_slot = uint32_t(t) * uint32_t(v_heads) + uint32_t(h);
                const uint32_t sc_off = ph_tot * d_inner;
                const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

inline const GdnSplitWs* musa_gdn_split_ws(int v_heads, int k_heads, void* stream = nullptr) noexcept {
    if (v_heads < 0 || v_heads > kMaxSplitVHeads || k_heads <= 0 || k_heads > kMaxSplitKHeads) {
        return nullptr;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::atomic<GdnSplitWs*> ws_by_dev[8]{};
    static GdnSplitWs ws_storage[8]{};
    if (GdnSplitWs* p = ws_by_dev[dev].load(std::memory_order_acquire)) return p;
    if (stream && leap_gdn_stream_is_capturing(stream)) return nullptr;
    static std::atomic<bool> ws_lock{false};
    while (ws_lock.exchange(true, std::memory_order_acquire)) {
        while (ws_lock.load(std::memory_order_relaxed)) {}
    }
    GdnSplitWs* p = ws_by_dev[dev].load(std::memory_order_relaxed);
    if (!p) {
        constexpr std::size_t kHeadRedBytes = sizeof(GdnSplitHeadRed) * std::size_t(kMaxSplitVHeads);
        constexpr std::size_t kQkBarBytes = sizeof(std::uint32_t) * 16u * std::size_t(kMaxSplitKHeads);
        constexpr std::size_t kOScratchBytes =
            sizeof(float) * std::size_t(kMaxSplitVHeads) * std::size_t(kMaxSplitRows) * std::size_t(kHeadDim);
        constexpr std::size_t kTotalBytes = kHeadRedBytes + kQkBarBytes + kOScratchBytes;
        void* raw = nullptr;
        if (cudaMalloc(&raw, kTotalBytes) == cudaSuccess && raw != nullptr) {
            const cudaError_t merr = stream
                ? cudaMemsetAsync(raw, 0, kTotalBytes, as_stream(stream))
                : cudaMemset(raw, 0, kTotalBytes);
            const cudaError_t serr = (merr == cudaSuccess)
                ? (stream ? cudaStreamSynchronize(as_stream(stream)) : cudaDeviceSynchronize())
                : merr;
            if (serr == cudaSuccess) {
                auto* base = static_cast<std::uint8_t*>(raw);
                ws_storage[dev].head_red = reinterpret_cast<GdnSplitHeadRed*>(base);
                ws_storage[dev].qk_bar = reinterpret_cast<std::uint32_t*>(base + kHeadRedBytes);
                ws_storage[dev].o_scratch = reinterpret_cast<float*>(base + kHeadRedBytes + kQkBarBytes);
                p = &ws_storage[dev];
                ws_by_dev[dev].store(p, std::memory_order_release);
            } else {
                (void)cudaFree(raw);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    ws_lock.store(false, std::memory_order_release);
    return p;
}

#if defined(__MUSA_BUILD__)
// Wave X64 D1-H: 2-Kernel zero-barrier, zero-atomic, zero-shfl Split-V=2/4 Raw-FP16 GDN.
// Kernel 1 computes independent V-tiles (S=2: 64 rows/CTA x 256T; S=4: 32 rows/CTA x 128T),
// preserving d_parity 2-bank ping-pong and rows==2 alt_base snap writeback. Raw o_t and per-tile
// partial sum-of-squares are written to GdnSplitWs with zero cross-CTA synchronization.
template <int V_SPLITS>
__global__ void __launch_bounds__((V_SPLITS == 2) ? 256 : 128, 4)
leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    GdnSplitHeadRed* __restrict__ head_red,
    float* __restrict__ o_scratch,
    int k_heads, int v_heads,
    float eps) {
    static_assert(V_SPLITS == 2 || V_SPLITS == 4, "Split-V 2K requires V_SPLITS in {2, 4}");
    constexpr int kTileRows = kHeadDim / V_SPLITS;
    constexpr float kInvSqrtHeadDim = 0.08838834764831845f;

    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int h = int(blockIdx.x) / V_SPLITS;
    const int tile = int(blockIdx.x) % V_SPLITS;
    const int hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    const int tid = int(threadIdx.x);
    const int local_row = tid >> 2;
    const int g = tid & 3;
    const int row = tile * kTileRows + local_row;
    const int k_off0 = g << 3;
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);

    struct Splitv2kK1ParkArgs {
        const float* qkv_p;
        const float* dec_p;
        const float* shr_p;
        float* state_h;
        float* alt_base;
        GdnSplitHeadRed* head_red;
        float* o_scratch;
        uint32_t row_n;
        int first;
        int row_cnt;
        int h;
        int hk;
        int tile;
        int k_heads;
        int v_heads;
        unsigned snaps;
        float eps;
    };
    static_assert(sizeof(Splitv2kK1ParkArgs) <= 112,
                  "Splitv2kK1ParkArgs exceeds 112 B SMEM budget");

    alignas(8) __shared__ unsigned char s_park_raw[sizeof(Splitv2kK1ParkArgs)];
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kTileRows];
    __shared__ float s_red0[kTileRows];
    __shared__ float s_red1[kTileRows];
    __shared__ float s_qk_red[32];
    __shared__ float s_denom[2];

    const int first = seq4_first(seqs4, s);
    const int row_cnt = seq4_rows(seqs4, s);
    float* bank0 = seq4_state(seqs4, s);
    float* bank1 = seq4_snap(seqs4, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    const unsigned snaps = (row_cnt == 2 && alt_base != nullptr) ? 1u : 0u;
    float* state_h = cur_base + std::size_t(h) * kRawFp16HeadFloats;

    if (tid == 0) {
        auto& pa = *reinterpret_cast<Splitv2kK1ParkArgs*>(s_park_raw);
        pa.qkv_p = qkv + std::size_t(first) * row_n;
        pa.dec_p = decay + std::size_t(first) * std::size_t(v_heads);
        pa.shr_p = share + std::size_t(first) * std::size_t(v_heads);
        pa.state_h = state_h;
        pa.alt_base = alt_base;
        pa.head_red = head_red;
        pa.o_scratch = o_scratch;
        pa.row_n = row_n;
        pa.first = first;
        pa.row_cnt = row_cnt;
        pa.h = h;
        pa.hk = hk;
        pa.tile = tile;
        pa.k_heads = k_heads;
        pa.v_heads = v_heads;
        pa.snaps = snaps;
        pa.eps = eps;
    }
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    uint4 s1 = sp[4 + g];
    uint4 s2 = sp[8 + g];
    uint4 s3 = sp[12 + g];
    __syncthreads();

#pragma unroll 1
    for (int t = 0; t < (*reinterpret_cast<const __volatile__ Splitv2kK1ParkArgs*>(s_park_raw)).row_cnt; ++t) {
        const __volatile__ auto& pa =
            *reinterpret_cast<const Splitv2kK1ParkArgs*>(s_park_raw);
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        {
            const float* qkv_t = pa.qkv_p + uint32_t(t) * pa.row_n;
            const int hk_p = pa.hk;
            const int kh_p = pa.k_heads;
            if constexpr (V_SPLITS == 2) {
                if (tid < kHeadDim) {
                    q_raw = qkv_t[hk_p * kHeadDim + tid];
                    s_q[tid] = q_raw * q_raw;
                } else {
                    k_raw = qkv_t[(hk_p + kh_p) * kHeadDim + (tid - kHeadDim)];
                    s_k[tid - kHeadDim] = k_raw * k_raw;
                }
            } else {
                q_raw = qkv_t[hk_p * kHeadDim + tid];
                k_raw = qkv_t[(hk_p + kh_p) * kHeadDim + tid];
                s_q[tid] = q_raw * q_raw;
                s_k[tid] = k_raw * k_raw;
            }
            if (tid < kTileRows) {
                s_v[tid] = qkv_t[(2 * kh_p + pa.h) * kHeadDim + pa.tile * kTileRows + tid];
            }
        }
        __syncthreads();

        if (tid < 16) {
            s_qk_red[tid] = musa_fold_sum128_lane(s_q, tid);
        } else if (tid < 32) {
            s_qk_red[tid] = musa_fold_sum128_lane(s_k, tid - 16);
        }
        __syncthreads();

        if (tid < 2) {
            const float* b = s_qk_red + (tid << 4);
            float r0 = 0.0f, r1 = 0.0f;
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const float* hb = b + half * 8;
                const float q0 = (hb[0] + hb[1]) + (hb[2] + hb[3]);
                const float q1 = (hb[4] + hb[5]) + (hb[6] + hb[7]);
                if (half == 0) r0 = q0 + q1;
                else           r1 = q0 + q1;
            }
            s_denom[tid] = sqrtf((r0 + r1) + pa.eps);
        }
        __syncthreads();

        if constexpr (V_SPLITS == 2) {
            if (tid < kHeadDim) {
                s_q[tid] = (q_raw / s_denom[0]) * kInvSqrtHeadDim;
            } else {
                s_k[tid - kHeadDim] = k_raw / s_denom[1];
            }
        } else {
            s_q[tid] = (q_raw / s_denom[0]) * kInvSqrtHeadDim;
            s_k[tid] = k_raw / s_denom[1];
        }
        __syncthreads();

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
#endif
        const float dc = pa.dec_p[std::size_t(t) * std::size_t(pa.v_heads) + pa.h];
        const float sh = pa.shr_p[std::size_t(t) * std::size_t(pa.v_heads) + pa.h];
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);

        if (g == 0)      s_red0[local_row] = pred;
        else if (g == 2) s_red1[local_row] = pred;
        __syncthreads();
        if (g == 1)      s_red0[local_row] = s_red0[local_row] + pred;
        else if (g == 3) s_red1[local_row] = s_red1[local_row] + pred;
        __syncthreads();
        pred = s_red0[local_row] + s_red1[local_row];

        const float delta = (s_v[local_row] - pred) * sh;
        float o = 0.0f;
        if (pa.v_heads > 0) {
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        }
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        asm volatile("" ::: "memory");
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        asm volatile("" ::: "memory");
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);

        __syncthreads();
        if (g == 0)      s_red0[local_row] = o;
        else if (g == 2) s_red1[local_row] = o;
        __syncthreads();
        if (g == 1)      s_red0[local_row] = s_red0[local_row] + o;
        else if (g == 3) s_red1[local_row] = s_red1[local_row] + o;
        __syncthreads();

        const int global_row = pa.first + t;
        if (tid < kTileRows) {
            const float o_val = s_red0[tid] + s_red1[tid];
            const std::size_t o_off = (std::size_t(global_row) * std::size_t(pa.v_heads) + std::size_t(pa.h)) * std::size_t(kHeadDim) + std::size_t(pa.tile * kTileRows + tid);
            pa.o_scratch[o_off] = o_val;
            s_v[tid] = o_val * o_val;
        }
        __syncthreads();
        if (tid == 0) {
            float psum = 0.0f;
            constexpr int kChunks = kTileRows / 32;
            for (int c = 0; c < kChunks; ++c) {
                const float* p = s_v + c * 32;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float u_lo = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                    const float u_hi = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                    const float bj = u_lo + u_hi;
                    if (j == 0)      b0 = bj;
                    else if (j == 1) b1 = bj;
                    else if (j == 2) b2 = bj;
                    else             b3 = bj;
                }
                psum += (b0 + b2) + (b1 + b3);
            }
            GdnSplitHeadRed* head_red = pa.head_red;
            const int h = pa.h;
            const int tile = pa.tile;
            head_red[h].part_sq[global_row][tile] = psum;
        }
        {
            float* alt_base = pa.alt_base;
            const unsigned snaps = pa.snaps;
            if (alt_base != nullptr && leap_snap_hit(snaps, t)) {
                const int row_s = pa.tile * kTileRows + local_row;
                float* snap_h = alt_base + std::size_t(pa.h) * kRawFp16HeadFloats;
            uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row_s) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
                snp[12 + g] = s3;
            }
        }
        if (t + 1 < pa.row_cnt) __syncthreads();
    }

    const __volatile__ auto& pa_end =
        *reinterpret_cast<const Splitv2kK1ParkArgs*>(s_park_raw);
    const int row_w = pa_end.tile * kTileRows + local_row;
    uint4* sp_w = reinterpret_cast<uint4*>(pa_end.state_h) + std::size_t(row_w) * 16u;
    sp_w[g] = s0;
    sp_w[4 + g] = s1;
    sp_w[8 + g] = s2;
    sp_w[12 + g] = s3;
}

// Kernel 2: Lightweight RMSNorm + output gate + optional PH128/Q8 writeback (0-shfl, 0-atomic, 0-slc).
template <int V_SPLITS, bool WRITE_Q8, bool WRITE_PH128>
__global__ void __launch_bounds__(128, 4)
leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel(
    const GdnSplitHeadRed* __restrict__ head_red,
    const float* __restrict__ o_scratch,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_xq,
    int v_heads,
    int total_rows,
    float eps,
    bool output_sigmoid) {
    static_assert(V_SPLITS == 2 || V_SPLITS == 4, "Split-V 2K K2 requires V_SPLITS in {2, 4}");
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    const int h = int(blockIdx.x);
    const int global_row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const std::size_t o_off = (std::size_t(global_row) * std::size_t(v_heads) + std::size_t(h)) * std::size_t(kHeadDim) + std::size_t(tid);
    const float* psq = head_red[h].part_sq[global_row];
    float ss = 0.0f;
    if constexpr (V_SPLITS == 2) {
        ss = psq[0] + psq[1];
    } else {
        ss = (psq[0] + psq[1]) + (psq[2] + psq[3]);
    }
    const float inv_rms = herd::musa_math::rsqrtf_fast(ss / float(kHeadDim) + eps);
    const float o_val = o_scratch[o_off];
    const float z_val = z_base[std::size_t(global_row) * z_row_stride + std::size_t(h) * std::size_t(kHeadDim) + std::size_t(tid)];
    const float val = o_val * inv_rms * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
    const uint32_t out_base = uint32_t(global_row) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
    if constexpr (!WRITE_PH128) {
        out[out_base + tid] = val;
    } else {
        if (out != nullptr) out[out_base + tid] = val;
    }

    if constexpr (WRITE_PH128) {
        if (out_xq != nullptr) {
            __shared__ float s_out[kHeadDim];
            __shared__ union {
                float amax[32];
                std::uint32_t lsum[32];
            } s_ph;
            s_out[tid] = val;
            __syncthreads();
            float4 qv{};
            if (tid < 32) {
                qv = reinterpret_cast<const float4*>(s_out)[tid];
                float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
                am = fmaxf(am, fabsf(qv.z));
                am = fmaxf(am, fabsf(qv.w));
                s_ph.amax[tid] = am;
            }
            __syncthreads();
            float amax = 0.0f;
            if (tid < 32) {
                float am = 0.0f;
                for (int k = 0; k < 32; ++k) am = fmaxf(am, s_ph.amax[k]);
                amax = am;
            }
            __syncthreads();
            if (tid < 32) {
                const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
                auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                    int q = __float2int_rn(v * inv);
#else
                    int q = int(rintf(v * inv));
#endif
                    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    return uint32_t(q + 128);
                };
                uint32_t packed = 0x80808080u;
                uint32_t lsum = 4u * 128u;
                if (amax > 0.0f) {
                    uint32_t b = q_byte(qv.x);
                    packed = b;
                    lsum = b;
                    b = q_byte(qv.y);
                    packed |= (b << 8);
                    lsum += b;
                    b = q_byte(qv.z);
                    packed |= (b << 16);
                    lsum += b;
                    b = q_byte(qv.w);
                    packed |= (b << 24);
                    lsum += b;
                }
                s_ph.lsum[tid] = lsum;
                auto* base_u8 = static_cast<uint8_t*>(out_xq);
                const uint32_t dst_u32_off = (uint32_t(global_row) * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t h_sum = 128u * 128u;
                if (amax > 0.0f) {
                    uint32_t s = 0u;
                    for (int k = 0; k < 32; ++k) s += s_ph.lsum[k];
                    h_sum = s;
                }
                auto* base_u8 = static_cast<uint8_t*>(out_xq);
                const uint32_t ph_tot = uint32_t(total_rows);
                const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const uint32_t h_slot = uint32_t(global_row) * uint32_t(v_heads) + uint32_t(h);
                const uint32_t sc_off = ph_tot * d_inner;
                const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
            }
        }
    } else if constexpr (WRITE_Q8) {
        if (out_xq != nullptr) {
            __shared__ float s_val[kHeadDim];
            __shared__ float s_qred[8];
            s_val[tid] = val;
            __syncthreads();
            if (tid < 4) {
                const float* p = s_val + tid * 32;
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float a0 = p[j], a1 = p[j + 16], a2 = p[j + 8], a3 = p[j + 24];
                    const float b0 = p[j + 4], b1 = p[j + 20], b2 = p[j + 12], b3 = p[j + 28];
                    const float am_lo = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                    const float am_hi = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
                    const float amj = fmaxf(am_lo, am_hi);
                    const float qs_lo = (a0 + a1) + (a2 + a3);
                    const float qs_hi = (b0 + b1) + (b2 + b3);
                    const float qsj = qs_lo + qs_hi;
                    if (j == 0)      { m0 = amj; q0 = qsj; }
                    else if (j == 1) { m1 = amj; q1 = qsj; }
                    else if (j == 2) { m2 = amj; q2 = qsj; }
                    else             { m3 = amj; q3 = qsj; }
                }
                s_qred[tid] = fmaxf(fmaxf(m0, m2), fmaxf(m1, m3));
                s_qred[4 + tid] = (q0 + q2) + (q1 + q3);
            }
            __syncthreads();
            const int b = tid >> 5;
            const float amax = s_qred[b];
            const float qsum = s_qred[4 + b];
            auto* blocks = static_cast<LeapQ8Block*>(out_xq) + out_base / 32;
            const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
            const float fs = strata::kernels::q8_1_finite(qsum);
            blocks[b].qs[tid & 31] = q_i;
            if ((tid & 31) == 0) {
                blocks[b].d = static_cast<unsigned short>(__half_as_ushort(__float2half(d_q)));
                blocks[b].s = static_cast<unsigned short>(__half_as_ushort(__float2half(fs)));
            }
        }
    }
}
#endif

template <int V_SPLITS, int BLOCK_T, bool USE_SEQS, bool WRITE_Q8, bool HAS_SNAP>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    SeqBatch seqs,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, int rows_in,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in,
    GdnSplitHeadRed* __restrict__ head_red,
    float* __restrict__ o_scratch) {
    static_assert(V_SPLITS == 1 || V_SPLITS == 2 || V_SPLITS == 4, "V_SPLITS must be 1, 2, or 4");
    static_assert(BLOCK_T == 256 || BLOCK_T == 512, "BLOCK_T must be 256 or 512");
    static_assert(!USE_SEQS || V_SPLITS == 1, "USE_SEQS requires V_SPLITS == 1");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    constexpr int kRowsPerPass = BLOCK_T / 16;
    constexpr int kPasses = kRowsPerCta / kRowsPerPass;
    constexpr int kWarpsPerSub = kRowsPerCta / 32;
    static_assert(kRowsPerCta % kRowsPerPass == 0 && kPasses >= 1, "Invalid split-V geometry");

    const int h = int(blockIdx.x);
    const int sub_v = (V_SPLITS == 1) ? 0 : int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int local_r = tid >> 4;
    const int g = tid & 15;
    const int k_off = g * 8;
    const int v0 = sub_v * kRowsPerCta;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    int rows = rows_in;
    unsigned snaps = snaps_in;
    float* state_h = nullptr;
    float* snap_state_h = nullptr;
    const float* qkv_p = qkv;
    const float* dec_p = decay;
    const float* shr_p = share;
    float* out_p = out;
    const float* z_p = z_base;
    void* q8_p = out_q8;

    if constexpr (USE_SEQS) {
        const int s = int(blockIdx.y);
        if (s >= seqs.n) return;
        const int first = seqs.first[s];
        rows = seqs.rows[s];
        state_h = seqs.state[s] + std::size_t(h) * kRawFp16HeadFloats;
        if constexpr (HAS_SNAP) {
            snap_state_h = seqs.snap[s] ? (seqs.snap[s] + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
            snaps = seqs.snap[s] ? 1u : 0u;
        }
        qkv_p = qkv + std::size_t(first) * row_n;
        dec_p = decay + std::size_t(first) * std::size_t(v_heads);
        shr_p = share + std::size_t(first) * std::size_t(v_heads);
        out_p = out + std::size_t(first) * d_inner;
        z_p = z_base + std::size_t(first) * z_row_stride;
        if constexpr (WRITE_Q8) {
            q8_p = static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32;
        }
    } else {
        (void)seqs;
        state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        if constexpr (HAS_SNAP) {
            snap_state_h = snap_state ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
        }
    }
    if constexpr (!HAS_SNAP) {
        (void)snap_state;
        (void)snap_stride;
        (void)snaps;
        (void)snap_state_h;
    }
    if constexpr (!WRITE_Q8) {
        (void)q8_p;
    }
    if constexpr (V_SPLITS == 1) {
        (void)head_red;
        (void)o_scratch;
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_o_sub[kMaxSplitRows][kRowsPerCta];
    __shared__ float s_warp[4];
    __shared__ bool s_is_last;

    for (int t0 = 0; t0 < rows; t0 += kMaxSplitRows) {
        const int rem = rows - t0;
        const int tile_rows = (rem < kMaxSplitRows) ? rem : kMaxSplitRows;

        if (tile_rows == 1) {
            const float* const qkv_t = qkv_p + std::size_t(t0) * row_n;
            if constexpr (BLOCK_T >= 384) {
                if (tid < kHeadDim) {
                    s_q[tid] = qkv_t[hk * kHeadDim + tid];
                } else if (tid < 2 * kHeadDim) {
                    s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                } else if (tid < 2 * kHeadDim + kRowsPerCta) {
                    const int lv = tid - 2 * kHeadDim;
                    s_v[lv] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + lv)];
                }
            } else {
                if (tid < kHeadDim) {
                    s_q[tid] = qkv_t[hk * kHeadDim + tid];
                } else if (tid < 2 * kHeadDim) {
                    s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                }
                if (tid < kRowsPerCta) {
                    s_v[tid] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + tid)];
                }
            }
            __syncthreads();

            const float dc = dec_p[std::size_t(t0) * std::size_t(v_heads) + h];
            const float sh = shr_p[std::size_t(t0) * std::size_t(v_heads) + h];
            __half2* const sh_h2 = reinterpret_cast<__half2*>(state_h);

#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                const int lv = p * kRowsPerPass + local_r;
                const int row = v0 + lv;
                uint4* const sp = reinterpret_cast<uint4*>(sh_h2) + std::size_t(row) * 16u;
                uint4 s_reg = sp[g];

                float pred = raw_fp16_dot8_decay(s_reg, dc, s_k + k_off);
                pred += __shfl_xor_sync(0xffffffffu, pred, 1);
                pred += __shfl_xor_sync(0xffffffffu, pred, 2);
                pred += __shfl_xor_sync(0xffffffffu, pred, 4);
                pred += __shfl_xor_sync(0xffffffffu, pred, 8);

                const float delta = (s_v[lv] - pred) * sh;
                float o = 0.0f;
                s_reg = raw_fp16_update8_dotq(s_reg, dc, delta, s_k + k_off, s_q + k_off, o);
                o += __shfl_xor_sync(0xffffffffu, o, 1);
                o += __shfl_xor_sync(0xffffffffu, o, 2);
                o += __shfl_xor_sync(0xffffffffu, o, 4);
                o += __shfl_xor_sync(0xffffffffu, o, 8);

                sp[g] = s_reg;
                if constexpr (HAS_SNAP) {
                    if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, snaps, t0)) {
                        uint4* const snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                        snp[g] = s_reg;
                    }
                }
                if (g == 0) s_o_sub[0][lv] = o;
            }
            __syncthreads();
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                const int lv = p * kRowsPerPass + local_r;
                const int row = v0 + lv;
                uint4* const sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
                uint4 s_reg = sp[g];

                for (int ti = 0; ti < tile_rows; ++ti) {
                    if (p > 0 || ti > 0) __syncthreads();
                    const int t = t0 + ti;
                    const float* const qkv_t = qkv_p + std::size_t(t) * row_n;
                    if constexpr (BLOCK_T >= 384) {
                        if (tid < kHeadDim) {
                            s_q[tid] = qkv_t[hk * kHeadDim + tid];
                        } else if (tid < 2 * kHeadDim) {
                            s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                        } else if (tid < 2 * kHeadDim + kRowsPerCta) {
                            const int vl = tid - 2 * kHeadDim;
                            s_v[vl] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + vl)];
                        }
                    } else {
                        if (tid < kHeadDim) {
                            s_q[tid] = qkv_t[hk * kHeadDim + tid];
                        } else if (tid < 2 * kHeadDim) {
                            s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                        }
                        if (tid < kRowsPerCta) {
                            s_v[tid] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + tid)];
                        }
                    }
                    __syncthreads();

                    const float dc = dec_p[std::size_t(t) * std::size_t(v_heads) + h];
                    const float sh = shr_p[std::size_t(t) * std::size_t(v_heads) + h];

                    float pred = raw_fp16_dot8_decay(s_reg, dc, s_k + k_off);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 1);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 2);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 4);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 8);

                    const float delta = (s_v[lv] - pred) * sh;
                    float o = 0.0f;
                    s_reg = raw_fp16_update8_dotq(s_reg, dc, delta, s_k + k_off, s_q + k_off, o);
                    o += __shfl_xor_sync(0xffffffffu, o, 1);
                    o += __shfl_xor_sync(0xffffffffu, o, 2);
                    o += __shfl_xor_sync(0xffffffffu, o, 4);
                    o += __shfl_xor_sync(0xffffffffu, o, 8);

                    if (g == 0) s_o_sub[ti][lv] = o;
                    if constexpr (HAS_SNAP) {
                        if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, snaps, t)) {
                            uint4* const snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                            snp[g] = s_reg;
                        }
                    }
                }
                sp[g] = s_reg;
            }
            __syncthreads();
        }

        if constexpr (V_SPLITS == 1) {
            for (int ti = 0; ti < tile_rows; ++ti) {
                const int t = t0 + ti;
                float o_val = 0.0f;
                if (tid < kHeadDim) {
                    o_val = s_o_sub[ti][tid];
                    float o_sq = o_val * o_val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
                    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
                }
                __syncthreads();

                const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
                if (tid < kHeadDim) {
                    const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                    const float z_val = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out_p[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
                if (ti + 1 < tile_rows || t0 + tile_rows < rows) __syncthreads();
            }
        } else {
            // V_SPLITS in {2, 4}: host guarantees rows <= kMaxSplitRows (single tile, t0 == 0).
            for (int t = 0; t < tile_rows; ++t) {
                if (tid < kRowsPerCta) {
                    const float ov = s_o_sub[t][tid];
                    o_scratch[(std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim +
                              std::size_t(v0 + tid)] = ov;
                    float sq = ov * ov;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    if ((tid & 31) == 0) {
                        head_red[h].part_sq[t][sub_v * kWarpsPerSub + (tid >> 5)] = sq;
                    }
                }
            }

            __syncthreads();
            if (tid == 0) {
                __musa_barrier_slc();
                const std::uint32_t prev = atomicAdd(&head_red[h].arrived, 1u);
                s_is_last = (prev == static_cast<std::uint32_t>(V_SPLITS - 1));
                if (s_is_last) __musa_barrier_slc();
            }
            __syncthreads();
            if (!s_is_last) return;

            for (int t = 0; t < tile_rows; ++t) {
                const volatile float* const o_src =
                    o_scratch + (std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim;
                const volatile float* const psq = head_red[h].part_sq[t];
                const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
                if (tid < kHeadDim) {
                    const float o_val = o_src[tid];
                    const float sum_o = (psq[0] + psq[1]) + (psq[2] + psq[3]);
                    const float z_val = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out_p[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
            }

            __syncthreads();
            if (tid == 0) {
                head_red[h].arrived = 0u;
                __musa_barrier_slc();
            }
            return;
        }
    }
}

template <int V_SPLITS, int BLOCK_T, bool MULTI_ROW, bool WRITE_Q8, bool HAS_SNAP>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 3 : 2)
leap_q4_gdn_fp16_splitv_mega_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state_fp16,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_past,
    float* __restrict__ snap_state,
    std::size_t snap_stride,
    unsigned snaps_p,
    unsigned snaps_s,
    GdnSplitHeadRed* __restrict__ head_red,
    std::uint32_t* __restrict__ qk_bar,
    float* __restrict__ o_scratch) {
    static_assert(V_SPLITS == 1 || V_SPLITS == 2 || V_SPLITS == 4, "V_SPLITS must be 1, 2, or 4");
    static_assert(BLOCK_T == 256 || BLOCK_T == 512, "BLOCK_T must be 256 or 512");
    constexpr int kRows = MULTI_ROW ? 2 : 1;
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    constexpr int kRowsPerPass = BLOCK_T / 16;
    constexpr int kPasses = kRowsPerCta / kRowsPerPass;
    constexpr int kWarpsPerSub = kRowsPerCta / 32;
    static_assert(kRowsPerCta % kRowsPerPass == 0 && kPasses >= 1, "Invalid split-V mega geometry");

    const int h = int(blockIdx.x);
    const int sub_v = (V_SPLITS == 1) ? 0 : int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int peers = v_heads / k_heads;
    const int local_r = tid >> 4;
    const int g = tid & 15;
    const int k_off = g * 8;
    const int v0 = sub_v * kRowsPerCta;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim) + d_inner;
    const unsigned sn_p = (HAS_SNAP && snap_past) ? snaps_p : 0u;
    const unsigned sn_s = (HAS_SNAP && snap_state) ? snaps_s : 0u;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    if constexpr (!HAS_SNAP) {
        (void)snap_past;
        (void)snap_state;
        (void)snap_stride;
        (void)snaps_p;
        (void)snaps_s;
        (void)sn_p;
        (void)sn_s;
    }
    if constexpr (!WRITE_Q8) {
        (void)out_q8;
    }
    if constexpr (V_SPLITS == 1) {
        (void)head_red;
        (void)o_scratch;
    }

    __shared__ float s_q[kRows][kHeadDim];
    __shared__ float s_k[kRows][kHeadDim];
    __shared__ float s_v[kRows][kRowsPerCta];
    __shared__ float s_o_sub[kRows][kRowsPerCta];
    __shared__ float s_dc[kRows];
    __shared__ float s_sh[kRows];
    __shared__ float sw_q[4];
    __shared__ float sw_k[4];
    __shared__ float sw_q1[4];
    __shared__ float sw_k1[4];
    __shared__ float s_warp[4];
    __shared__ bool s_is_last_v;
    __shared__ bool s_is_last_qk;

    // ---- Phase 1: Read-only q/k Conv4+SiLU+L2, exclusive v-slice Conv4+past write, tid==0 dc/sh ----
    // No s_ps0/1/2 SMEM bloat; isolated scope guarantees zero live-range overlap with Phase 2 s_reg.
    {
        float y0 = 0.0f;
        float y1 = 0.0f;
        if (tid < 2 * kHeadDim) {
            const int cc = (tid < kHeadDim)
                ? (hk * kHeadDim + tid)
                : ((k_heads + hk) * kHeadDim + (tid - kHeadDim));
            const float* const wc = conv_w + std::size_t(cc) * 4u;
            const float* const st_in = past + std::size_t(cc) * 3u;
            const float p0 = st_in[0];
            const float p1 = st_in[1];
            const float p2 = st_in[2];
            const float v0_in = qkv_gate[cc];
            const float sum0 = fmaf(v0_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
            y0 = sum0 * dev_sigmoid(sum0);
            float sq0 = y0 * y0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq0 += __shfl_xor_sync(0xffffffffu, sq0, off);
            if ((tid & 31) == 0) {
                if (tid < kHeadDim) sw_q[tid >> 5] = sq0;
                else sw_k[(tid - kHeadDim) >> 5] = sq0;
            }
            if constexpr (MULTI_ROW) {
                const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                const float sum1 = fmaf(v1_in, wc[3], fmaf(v0_in, wc[2], fmaf(p2, wc[1], __fmul_rn(p1, wc[0]))));
                y1 = sum1 * dev_sigmoid(sum1);
                float sq1 = y1 * y1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
                if ((tid & 31) == 0) {
                    if (tid < kHeadDim) sw_q1[tid >> 5] = sq1;
                    else sw_k1[(tid - kHeadDim) >> 5] = sq1;
                }
            }
        } else if constexpr (BLOCK_T >= 384) {
            if (tid < 2 * kHeadDim + kRowsPerCta) {
                const int lv = tid - 2 * kHeadDim;
                const int cc = (2 * k_heads + h) * kHeadDim + (v0 + lv);
                const float* const wc = conv_w + std::size_t(cc) * 4u;
                float* const st_io = past + std::size_t(cc) * 3u;
                const float p0 = st_io[0];
                const float p1 = st_io[1];
                const float p2 = st_io[2];
                const float v0_in = qkv_gate[cc];
                const float sum0 = fmaf(v0_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
                s_v[0][lv] = sum0 * dev_sigmoid(sum0);
                if constexpr (HAS_SNAP) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* const dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = p1;
                        dst[1] = p2;
                        dst[2] = v0_in;
                    }
                }
                if constexpr (MULTI_ROW) {
                    const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                    const float sum1 = fmaf(v1_in, wc[3], fmaf(v0_in, wc[2], fmaf(p2, wc[1], __fmul_rn(p1, wc[0]))));
                    s_v[1][lv] = sum1 * dev_sigmoid(sum1);
                    if constexpr (HAS_SNAP) {
                        if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 1)) {
                            float* const dst = sp_p + std::size_t(cc) * 3u;
                            dst[0] = p2;
                            dst[1] = v0_in;
                            dst[2] = v1_in;
                        }
                    }
                    st_io[0] = p2;
                    st_io[1] = v0_in;
                    st_io[2] = v1_in;
                } else {
                    st_io[0] = p1;
                    st_io[1] = p2;
                    st_io[2] = v0_in;
                }
            }
        }
        __syncthreads();

        if (tid < kHeadDim) {
            const float ss0 = (sw_q[0] + sw_q[1]) + (sw_q[2] + sw_q[3]);
            s_q[0][tid] = (y0 * rsqrtf(ss0 + eps)) * q_scale;
            if constexpr (MULTI_ROW) {
                const float ss1 = (sw_q1[0] + sw_q1[1]) + (sw_q1[2] + sw_q1[3]);
                s_q[1][tid] = (y1 * rsqrtf(ss1 + eps)) * q_scale;
            }
        } else if (tid < 2 * kHeadDim) {
            const int c = tid - kHeadDim;
            const float ss0 = (sw_k[0] + sw_k[1]) + (sw_k[2] + sw_k[3]);
            s_k[0][c] = y0 * rsqrtf(ss0 + eps);
            if constexpr (MULTI_ROW) {
                const float ss1 = (sw_k1[0] + sw_k1[1]) + (sw_k1[2] + sw_k1[3]);
                s_k[1][c] = y1 * rsqrtf(ss1 + eps);
            }
        }

        if constexpr (BLOCK_T < 384) {
            if (tid < kRowsPerCta) {
                const int cc = (2 * k_heads + h) * kHeadDim + (v0 + tid);
                const float* const wc = conv_w + std::size_t(cc) * 4u;
                float* const st_io = past + std::size_t(cc) * 3u;
                const float p0 = st_io[0];
                const float p1 = st_io[1];
                const float p2 = st_io[2];
                const float v0_in = qkv_gate[cc];
                const float sum0 = fmaf(v0_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
                s_v[0][tid] = sum0 * dev_sigmoid(sum0);
                if constexpr (HAS_SNAP) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* const dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = p1;
                        dst[1] = p2;
                        dst[2] = v0_in;
                    }
                }
                if constexpr (MULTI_ROW) {
                    const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                    const float sum1 = fmaf(v1_in, wc[3], fmaf(v0_in, wc[2], fmaf(p2, wc[1], __fmul_rn(p1, wc[0]))));
                    s_v[1][tid] = sum1 * dev_sigmoid(sum1);
                    if constexpr (HAS_SNAP) {
                        if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 1)) {
                            float* const dst = sp_p + std::size_t(cc) * 3u;
                            dst[0] = p2;
                            dst[1] = v0_in;
                            dst[2] = v1_in;
                        }
                    }
                    st_io[0] = p2;
                    st_io[1] = v0_in;
                    st_io[2] = v1_in;
                } else {
                    st_io[0] = p1;
                    st_io[1] = p2;
                    st_io[2] = v0_in;
                }
            }
        }

        // Single-thread scalar gate computation eliminates 256x-512x SFU contention.
        if (tid == 0) {
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const float* const ba_t = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
                const float raw_b = ba_t[h];
                const float raw_a = ba_t[v_heads + h];
                const float g_val = raw_a + dt[h];
                s_dc[t] = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
                s_sh[t] = dev_sigmoid(raw_b);
            }
        }
        __syncthreads();
    }

    // ---- Phase 2: 16T/row 1x uint4/pass Raw-FP16 recurrence (0 syncs inside pass loop) ----
    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    __half2* const sh_h2 = reinterpret_cast<__half2*>(state_h);
    float* const snap_state_h = (HAS_SNAP && snap_state)
        ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
    if constexpr (!HAS_SNAP) {
        (void)snap_state_h;
    }

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
        const int lv = p * kRowsPerPass + local_r;
        const int row = v0 + lv;
        uint4* const sp = reinterpret_cast<uint4*>(sh_h2) + std::size_t(row) * 16u;
        uint4 s_reg = sp[g];

#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float dc = s_dc[t];
            const float sh = s_sh[t];
            float pred = raw_fp16_dot8_decay(s_reg, dc, s_k[t] + k_off);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred += __shfl_xor_sync(0xffffffffu, pred, 4);
            pred += __shfl_xor_sync(0xffffffffu, pred, 8);

            const float delta = (s_v[t][lv] - pred) * sh;
            float o = 0.0f;
            s_reg = raw_fp16_update8_dotq(s_reg, dc, delta, s_k[t] + k_off, s_q[t] + k_off, o);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            o += __shfl_xor_sync(0xffffffffu, o, 8);

            if (g == 0) s_o_sub[t][lv] = o;
            if constexpr (HAS_SNAP) {
                if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, sn_s, t)) {
                    uint4* const snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                    snp[g] = s_reg;
                }
            }
        }
        sp[g] = s_reg;
    }
    __syncthreads();

    // ---- Phase 3: Write o_scratch/part_sq + merged dual-role spin-free last-arriver ----
    if constexpr (V_SPLITS > 1) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            if (tid < kRowsPerCta) {
                const float ov = s_o_sub[t][tid];
                o_scratch[(std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim +
                          std::size_t(v0 + tid)] = ov;
                float sq = ov * ov;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((tid & 31) == 0) {
                    head_red[h].part_sq[t][sub_v * kWarpsPerSub + (tid >> 5)] = sq;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        __musa_barrier_slc();
        bool last_v = true;
        if constexpr (V_SPLITS > 1) {
            const std::uint32_t pv = atomicAdd(&head_red[h].arrived, 1u);
            last_v = (pv == static_cast<std::uint32_t>(V_SPLITS - 1));
        }
        const std::uint32_t pqk = atomicAdd(&qk_bar[hk * 16], 1u);
        const bool last_qk = (pqk == static_cast<std::uint32_t>(peers * V_SPLITS - 1));
        s_is_last_v = last_v;
        s_is_last_qk = last_qk;
        if ((V_SPLITS > 1 && last_v) || last_qk) {
            __musa_barrier_slc();
        }
    }
    __syncthreads();
    if (!s_is_last_v && !s_is_last_qk) return;

    if (s_is_last_v) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
            const float* const qg_t = qkv_gate + std::size_t(t) * qg_stride;
            if constexpr (V_SPLITS == 1) {
                float o_val = 0.0f;
                if (tid < kHeadDim) {
                    o_val = s_o_sub[t][tid];
                    float o_sq = o_val * o_val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
                    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
                }
                __syncthreads();
                if (tid < kHeadDim) {
                    const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                    const float z_val = qg_t[std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
                if constexpr (MULTI_ROW) {
                    if (t + 1 < kRows) __syncthreads();
                }
            } else {
                const volatile float* const o_src =
                    o_scratch + (std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim;
                const volatile float* const psq = head_red[h].part_sq[t];
                if (tid < kHeadDim) {
                    const float o_val = o_src[tid];
                    const float sum_o = (psq[0] + psq[1]) + (psq[2] + psq[3]);
                    const float z_val = qg_t[std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
            }
        }
    }

    if (s_is_last_qk) {
        // Re-read unmodified past[q/k] from hot SLC, write snap_past[q/k] first, then overwrite past[q/k].
        if (tid < 2 * kHeadDim) {
            const int cc = (tid < kHeadDim)
                ? (hk * kHeadDim + tid)
                : ((k_heads + hk) * kHeadDim + (tid - kHeadDim));
            float* const st_io = past + std::size_t(cc) * 3u;
            float r0 = st_io[0];
            float r1 = st_io[1];
            float r2 = st_io[2];
            const float v0_in = qkv_gate[cc];
            r0 = r1;
            r1 = r2;
            r2 = v0_in;
            if constexpr (HAS_SNAP) {
                if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                    float* const dst = sp_p + std::size_t(cc) * 3u;
                    dst[0] = r0;
                    dst[1] = r1;
                    dst[2] = r2;
                }
            }
            if constexpr (MULTI_ROW) {
                const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                r0 = r1;
                r1 = r2;
                r2 = v1_in;
                if constexpr (HAS_SNAP) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 1)) {
                        float* const dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = r0;
                        dst[1] = r1;
                        dst[2] = r2;
                    }
                }
            }
            st_io[0] = r0;
            st_io[1] = r1;
            st_io[2] = r2;
        }
    }

    __syncthreads();
    if (tid == 0) {
        if constexpr (V_SPLITS > 1) {
            if (s_is_last_v) head_red[h].arrived = 0u;
        }
        if (s_is_last_qk) qk_bar[hk * 16] = 0u;
        __musa_barrier_slc();
    }
}

template <int V_SPLITS, int BLOCK_T>
inline void dispatch_musa_gdn_splitv_flags(
    const float* qkv, const float* decay, const float* share,
    float* state_fp16, const SeqBatch& seqs,
    float* out, const float* z_base, std::size_t z_row_stride,
    const float* o_norm, void* out_q8,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* snap_state, std::size_t snap_stride, unsigned snaps,
    bool has_snap,
    GdnSplitHeadRed* head_red, float* o_scratch,
    dim3 grid, hipStream_t st) {
    const bool write_q8 = (out_q8 != nullptr);
    if constexpr (BLOCK_T == 256) {
        if (write_q8) {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, true, true><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, true, false><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        } else {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, false, true><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, false, false><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        }
    } else {
        if (write_q8) {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, true, true><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, true, false><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        } else {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, false, true><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, false, false><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        }
    }
}

inline void launch_musa_gdn_splitv(
    int mode,
    const float* qkv, const float* decay, const float* share,
    float* state_fp16, const SeqBatch& seqs,
    float* out, const float* z_base, std::size_t z_row_stride,
    const float* o_norm, void* out_q8,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* snap_state, std::size_t snap_stride, unsigned snaps,
    const GdnSplitWs* ws, hipStream_t st) {
    const bool has_snap = (snap_state != nullptr && snaps != 0u);
    const int eff_mode = (mode >= 2 && ws != nullptr && rows <= kMaxSplitRows) ? mode : 1;
    if (eff_mode == 3) {
        dispatch_musa_gdn_splitv_flags<4, 256>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, ws->head_red, ws->o_scratch, dim3(static_cast<unsigned>(v_heads), 4u), st);
    } else if (eff_mode == 2) {
        dispatch_musa_gdn_splitv_flags<2, 512>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, ws->head_red, ws->o_scratch, dim3(static_cast<unsigned>(v_heads), 2u), st);
    } else if (eff_mode == 4) {
        dispatch_musa_gdn_splitv_flags<4, 512>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, ws->head_red, ws->o_scratch, dim3(static_cast<unsigned>(v_heads), 4u), st);
    } else {
        dispatch_musa_gdn_splitv_flags<1, 512>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, nullptr, nullptr, dim3(static_cast<unsigned>(v_heads), 1u), st);
    }
}

template <int V_SPLITS, int BLOCK_T, bool MULTI_ROW>
inline void dispatch_musa_gdn_splitv_mega_flags(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* past, const float* dt, const float* a, float* state_fp16,
    const float* o_norm, float* out, void* out_q8,
    int k_heads, int v_heads, float eps, bool output_sigmoid,
    float* snap_past, float* snap_state, std::size_t snap_stride,
    unsigned snaps_p, unsigned snaps_s,
    const GdnSplitWs* ws, dim3 grid, hipStream_t st) {
    const bool write_q8 = (out_q8 != nullptr);
    const bool has_snap = ((snap_past != nullptr && snaps_p != 0u) || (snap_state != nullptr && snaps_s != 0u));
    if (write_q8) {
        if (has_snap) {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, true, true><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        } else {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, true, false><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        }
    } else {
        if (has_snap) {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, false, true><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        } else {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, false, false><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        }
    }
}

inline void launch_musa_gdn_splitv_mega(
    int mode,
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* past, const float* dt, const float* a, float* state_fp16,
    const float* o_norm, float* out, void* out_q8,
    int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* snap_past, float* snap_state, std::size_t snap_stride,
    unsigned snaps_p, unsigned snaps_s,
    const GdnSplitWs* ws, hipStream_t st) {
    const unsigned vh = static_cast<unsigned>(v_heads);
    if (rows == 2) {
        if (mode == 3) {
            dispatch_musa_gdn_splitv_mega_flags<4, 256, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else if (mode == 2) {
            dispatch_musa_gdn_splitv_mega_flags<2, 512, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 2u), st);
        } else if (mode == 4) {
            dispatch_musa_gdn_splitv_mega_flags<4, 512, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else {
            dispatch_musa_gdn_splitv_mega_flags<1, 512, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 1u), st);
        }
    } else {
        if (mode == 3) {
            dispatch_musa_gdn_splitv_mega_flags<4, 256, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else if (mode == 2) {
            dispatch_musa_gdn_splitv_mega_flags<2, 512, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 2u), st);
        } else if (mode == 4) {
            dispatch_musa_gdn_splitv_mega_flags<4, 512, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else {
            dispatch_musa_gdn_splitv_mega_flags<1, 512, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 1u), st);
        }
    }
}

// === HERD_MUSA_GDN_SEQS8_INLINE_L2 (dead kernels: leap_q4_conv_norm_gates_seqs8*_nol2_kernel) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:8938-8988) ===
// Wave X21-A: seqs8 conv+norm+gates kernels that skip q/k L2 norm (paired with INLINE_L2_QK=true
// in the seqs8 state kernel). Exact past/snap & v/alpha/beta semantics preserved.
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_nol2_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    leap_q4_conv_norm_gates_seq_body<false, true>(
        qkv_gate, beta_alpha, conv_w, conv8_past(conv8, seq), conv8_snap(conv8, seq), nullptr,
        seq8_first(seqs8, seq), seq8_rows(seqs8, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv8_past(conv8, seq);
    float* bank1 = conv8_snap(conv8, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq8_rows(seqs8, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false, true>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq8_first(seqs8, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

// === HERD_MUSA_GDN_R34_SNAPS (dead helper: musa_gdn_seqs4_all_rows2) (STRIP_LOSER_OFF, features/leapquant-v3/src/gdn_leap.hip:12776-12782) ===
static inline bool musa_gdn_seqs4_all_rows2(const SeqBatch& seqs) noexcept {
    if (seqs.n <= 0) return false;
    for (int s = 0; s < seqs.n; ++s) {
        if (seqs.rows[s] != 2) return false;
    }
    return true;
}

// === HERD_MUSA_PLE_FUSED_GATE_CONV (secondary verify branch) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:847-853) ===
    if (ple_fused_on && plan.n >= 2) {
        herd::leapquant::leap_q4_ple_gate_norm_conv_verify(plan, ple_ws,
            e->ple_k_, e->ple_v_, strata::poly::fp(b.ple_norm_key), strata::poly::fp(b.ple_norm_query),
            strata::poly::fp(b.ple_norm_conv), strata::poly::fp(b.ple_conv1d), e->r_,
            e->n_embd_, e->hc_, e->ple_conv_k_, e->ple_dil_, e->rms_eps_, e->st_);
        return;
    }

// === HERD_GDN_INT8_EF_MP / HERD_ROCM_GDN_PF_CHUNK / HERD_ROCM_GDN_PF_STRIDED_FUSE (install_qwen4_seams startup log branches) (STRIP_LOSER_OFF, features/leapquant-v3/src/seams_qwen4.cpp:1867-1875) ===
    } else if (rocm_ef_mp) {
        std::fprintf(stderr, "[herd] leapquant-v3: Qwen4 GDN I4-EF state active (%zu B/row, %zu B/head)\n",
                     herd::leapquant::GdnI4EfRowLayout::kRowBytes,
                     herd::leapquant::GdnI4EfRowLayout::bytes_for_rows(
                         herd::leapquant::GdnI4EfRowLayout::kRowDim));
    } else if (!leap_enabled && (rocm_pf_chunk || rocm_pf_fuse)) {
        std::fprintf(stderr, "[herd] leapquant-v3: Qwen4 ROCm GDN prefill active (chunk=%d strided_fuse=%d)\n",
                     rocm_pf_chunk ? 1 : 0, rocm_pf_fuse ? 1 : 0);
