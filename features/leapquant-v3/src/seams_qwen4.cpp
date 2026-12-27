#include <atomic>
#include <cuda_runtime.h>
// Qwen4 compact GDN state port.  The codec and kernel are shared with Qwen35;
// only the architecture binding, PLE verification state, and output gate differ.
#include "qwen4.hpp"
#include "qwen4_kernels.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#include "gdn_mma.hpp"
namespace strata::poly {
bool gdn_mma_step_sigmoid(float*, float*, float*, const float*, const float*, float*,
                          const float*, const float*, float*, int, int, int, int, float, void*, bool)
    __attribute__((weak));
}
#endif
#include "mmq.hpp"
#include "runtime.hpp"
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <herd_kv/qwen4_cache_binding.hpp>
#include <leapquant/gdn_leap_gpu.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#include <dlfcn.h>
extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept __attribute__((weak));
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_rN(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r8(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_seqs4(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept;
#endif
#if defined(STRATA_USE_HIP)
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_seqs8(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept;
#endif
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
extern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept;
extern "C" __attribute__((weak)) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_u4_dense_decode_from_hamax_r2(
    const void* wo_p, float wo_scale, int n_in, int n_out,
    const float* x, const float* head_amax, float* y, int rows, void* stream) noexcept;
#endif
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((weak)) bool herd_imma_has_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_has_staged_gdn_wo_r2(const void* wo) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_staged_gdn_wo_r2(
    const void* wo, float out_scale, const float* raw, const float* ss, const float* norm,
    const float* z, std::size_t z_stride, bool output_sigmoid, float* y, float eps,
    void* scratch, void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_u4_dense_gdn_scale_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_scaled, const float* ss, float* y,
    int rows, float eps, void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_u4_dense_gdn_scale_gate_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_raw, const float* ss, const float* o_norm,
    const float* z_base, std::size_t z_row_stride, bool output_sigmoid,
    float* y, int rows, float eps, void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_rec_state_banks(
    const void* engine, float** out_cur_base, float** out_alt_base) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_packed_dparity_ptr(
    const void* engine, const std::uint8_t** out_d_parity) noexcept;
namespace {
std::atomic<bool> g_q4_rec_pingpong_ready{false};
} // namespace
extern "C" __attribute__((visibility("default"))) bool herd_leapquant_qwen4_rec_pingpong_ready() noexcept {
    return g_q4_rec_pingpong_ready.load(std::memory_order_acquire);
}
extern "C" __attribute__((visibility("default"))) bool herd_leapquant_qwen4_dparity_ready() noexcept {
    return g_q4_rec_pingpong_ready.load(std::memory_order_acquire);
}
namespace {
const std::uint8_t* resolve_packed_dparity_ptr(const void* engine) noexcept {
    using PackedDParityFn = bool (*)(const void*, const std::uint8_t**) noexcept;
    static const PackedDParityFn cached_fn = []() noexcept -> PackedDParityFn {
        if (&herd_imma_packed_dparity_ptr != nullptr) return &herd_imma_packed_dparity_ptr;
        return reinterpret_cast<PackedDParityFn>(dlsym(RTLD_DEFAULT, "herd_imma_packed_dparity_ptr"));
    }();
    const PackedDParityFn fn =
        (&herd_imma_packed_dparity_ptr != nullptr) ? &herd_imma_packed_dparity_ptr : cached_fn;
    const std::uint8_t* d_parity = nullptr;
    return (fn != nullptr && fn(engine, &d_parity)) ? d_parity : nullptr;
}
} // namespace
#endif

namespace {
struct Q4RecSiblingTreeState {
    const void* engine = nullptr;
    int rows = 0;
};
thread_local Q4RecSiblingTreeState g_q4_rec_sibling_tree{};

inline bool q4_rec_sibling_tree_is_armed(const void* engine, int rows) noexcept {
    return engine != nullptr &&
           g_q4_rec_sibling_tree.engine == engine &&
           g_q4_rec_sibling_tree.rows == rows &&
           (rows == 3 || rows == 4);
}
} // namespace

extern "C" __attribute__((visibility("default"))) bool herd_q4_rec_sibling_tree_arm(
    const void* engine, int rows) noexcept {
    if (engine == nullptr || (rows != 3 && rows != 4)) {
        g_q4_rec_sibling_tree = {};
        return false;
    }
    g_q4_rec_sibling_tree.engine = engine;
    g_q4_rec_sibling_tree.rows = rows;
    return true;
}

extern "C" __attribute__((visibility("default"))) void herd_q4_rec_sibling_tree_disarm(
    const void* engine) noexcept {
    if (engine == nullptr || g_q4_rec_sibling_tree.engine == engine) {
        g_q4_rec_sibling_tree = {};
    }
}

namespace herd::batch_copy {
bool in_cohort(const strata::poly::Engine&) __attribute__((weak));
}

namespace herd::leapquant::detail {
void set_batch_verifier_state(const VerifyBatch* device, int slots, int rows);
void get_batch_verifier_state(const VerifyBatch*& device, int& slots, int& rows);
} // namespace herd::leapquant::detail

#if defined(STRATA_USE_HIP)
namespace herd::leapquant {
extern void leap_gdn_conv4_silu_strided(const float* x, int x_stride, float* state, const float* w,
                                        float* out, int channels, int rows, void* stream);
extern void leap_gdn_prefill_fp32_strided(float* qkv, const float* beta_alpha, int gate_stride,
                                          float* alpha_out, float* beta_out,
                                          const float* dt, const float* a, float* state,
                                          const float* z, int z_stride, const float* o_norm, float* out,
                                          int heads, int keys, int rows, float eps, void* stream,
                                          void* workspace, bool output_sigmoid);
extern void leap_gdn_step_fp32_strided(float* qkv, const float* beta_alpha, int gate_stride,
                                       float* alpha_out, float* beta_out,
                                       const float* dt, const float* a, float* state,
                                       const float* z, int z_stride, const float* o_norm, float* out,
                                       int heads, int keys, int rows, float eps, void* stream,
                                       bool output_sigmoid);
}  // namespace herd::leapquant
#endif

namespace {
using strata::poly::Qwen4;
using herd::leapquant::Config;
using herd::leapquant::PleVerifyPlan;
using herd::leapquant::VerifyBatch;
using herd::leapquant::kPackedHeadFloats;

Config qwen4_cfg() {
    Config cfg = herd::leapquant::parse_config_from_env();
    cfg.output_sigmoid = true;
    return cfg;
}

void check_geometry(const Qwen4* e) {
    if (e->s_dim_ != herd::leapquant::kHeadDim) {
        std::fprintf(stderr, "leapquant-v3: Qwen4 requires s_dim=128, got %d\n", e->s_dim_);
        std::abort();
    }
}

#if defined(STRATA_USE_HIP)
static bool parse_rocm_gdn_bool_env(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid %s=%s (expected unset, \"\", 0, or 1)\n", name, v);
    std::abort();
}

bool rocm_gdn_raw_fp16_env() {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_ROCM_GDN_RAW_FP16");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant-v3: invalid HERD_ROCM_GDN_RAW_FP16='%s' (expected 0 or 1)\n",
                     v);
        std::abort();
    }();
    return env_on;
}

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

bool rocm_gdn_pf_chunk_env() {
    static const bool env_on = parse_rocm_gdn_bool_env("HERD_ROCM_GDN_PF_CHUNK");
    return env_on;
}

bool rocm_gdn_pf_strided_fuse_env() {
    static const bool env_on = parse_rocm_gdn_bool_env("HERD_ROCM_GDN_PF_STRIDED_FUSE");
    return env_on;
}
#endif

bool musa_gdn_raw_fp16_enabled(const Qwen4* e) {
#if defined(__MUSA_BUILD__)
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_RAW_FP16");
        return !(v && v[0] == '0');
    }();
    if (!env_on || !e) return false;
    return e->s_dim_ == herd::leapquant::kHeadDim &&
           e->v_heads_ >= 16 && e->k_heads_ > 0 &&
           (e->v_heads_ % e->k_heads_ == 0) &&
           e->opt_.batch <= 16 &&
           (e->opt_.batch <= 1 || e->split_);
#elif defined(STRATA_USE_HIP)
    if (!rocm_gdn_raw_fp16_env() || !e) return false;
    return e->s_dim_ == herd::leapquant::kHeadDim &&
           e->v_heads_ >= 16 && e->k_heads_ > 0 &&
           (e->v_heads_ % e->k_heads_ == 0) &&
           e->opt_.batch <= 16;
#else
    (void)e;
    return false;
#endif
}

// True when a Qwen4 quantized/custom GDN state mode precludes batch-verifier kernels.
bool qwen4_quantized_gdn_blocks_verifier(const Qwen4* e) {
#if defined(STRATA_USE_HIP)
    return rocm_gdn_raw_fp16_env() || rocm_gdn_int8_ef_mp_env() || musa_gdn_raw_fp16_enabled(e);
#else
    return musa_gdn_raw_fp16_enabled(e);
#endif
}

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

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
// Wave L2A (#4) + Wave L4A + Wave R4: Zero-coupling runtime probe via ELF weak symbol direct link
// (with dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense") fallback for dynamic loading,
// avoiding -rdynamic requirements on static-linked binaries) so GDN raw-FP16 kernels
// skip dead Q8_1 quantization of e->gated_ ONLY when b.wo is repacked as U4 dense.
// Fails closed (false) when grouped-moe is not linked/loaded, b.wo is non-U4, or HERD_MUSA_GDN_SKIP_WO_Q8=0.
bool musa_gdn_skip_wo_q8(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8");
        return !(v && v[0] == '0');
    }();
    // Wave M10-A2: Align with grouped-moe/src/seams.cpp (`is_gdn_gated` drops e->q8_ for all n < 32),
    // eliminating 30-layer dead Q8_1 writes (1.11 MB/beat) and lowering GDN VGPR on B=8 (n=5..8)!
    if (!env_on || !e || n < 1 || n > 31) return false;
    if (!b.wo.p || (b.wo.n_in != 4096 && b.wo.n_in != 2048) || b.wo.n_out < 1024) return false;
    if (!e->gated_ || (reinterpret_cast<std::uintptr_t>(e->gated_) & 15u) != 0u) return false;
    using HasU4DenseFn = bool (*)(const void*) noexcept;
    static const HasU4DenseFn has_u4_dense = []() noexcept -> HasU4DenseFn {
        if (&herd_imma_has_u4_dense != nullptr) return &herd_imma_has_u4_dense;
        return reinterpret_cast<HasU4DenseFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));
    }();
    return has_u4_dense != nullptr && has_u4_dense(b.wo.p);
}

// Wave M1 (O-07 / P0-1) + Wave R4: Zero-barrier fusion of 30-layer GDN conv4+SiLU+past+alpha/beta into
// grouped-moe imma_mixed2 epilogue via zero-coupling weak C ABI. Default ON; set =0 to disable.
bool musa_gdn_fuse_conv_epilogue_enabled() noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    return env_on;
}
#endif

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

#if defined(__MUSA_BUILD__)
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
#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
using CanPerHead128WoFn = bool (*)(const void*, int, int, int) noexcept;
using ArmPendingPerHead128Fn = void (*)(const void*, void*, int, int, void*) noexcept;

CanPerHead128WoFn resolve_can_perhead128_wo() noexcept {
    static const CanPerHead128WoFn fn = []() noexcept -> CanPerHead128WoFn {
        if (&herd_imma_can_perhead128_wo != nullptr) return &herd_imma_can_perhead128_wo;
        return reinterpret_cast<CanPerHead128WoFn>(dlsym(RTLD_DEFAULT, "herd_imma_can_perhead128_wo"));
    }();
    return fn;
}

ArmPendingPerHead128Fn resolve_arm_pending_perhead128() noexcept {
    static const ArmPendingPerHead128Fn fn = []() noexcept -> ArmPendingPerHead128Fn {
        if (&herd_imma_arm_pending_perhead128 != nullptr) return &herd_imma_arm_pending_perhead128;
        return reinterpret_cast<ArmPendingPerHead128Fn>(dlsym(RTLD_DEFAULT, "herd_imma_arm_pending_perhead128"));
    }();
    return fn;
}

struct Q4Ph128Decision {
    bool use = false;
    ArmPendingPerHead128Fn arm = nullptr;
};

Q4Ph128Decision q4_ph128_decide(const Qwen4* e, const Qwen4::Block& b, int n,
                                bool raw_wo_q8_null, bool extra_ok, int max_rows) {
    Q4Ph128Decision d;
    if (!extra_ok || !raw_wo_q8_null || e->opt_.dump || !e->q8_ ||
        n < 1 || n > max_rows ||
        e->v_heads_ * e->s_dim_ != int(b.wo.n_in)) {
        return d;
    }
    const CanPerHead128WoFn can_ph128 = resolve_can_perhead128_wo();
    const ArmPendingPerHead128Fn arm_ph128 = resolve_arm_pending_perhead128();
    if (can_ph128 != nullptr && arm_ph128 != nullptr &&
        can_ph128(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n)) {
        d.use = true;
        d.arm = arm_ph128;
    }
    return d;
}
#endif

#if defined(__MUSA_BUILD__)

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
#endif

std::size_t q4_layer_gdn_floats(const Qwen4* e) {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (musa_gdn_raw_fp16_enabled(e)) {
        return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * herd::leapquant::kRawFp16HeadFloats;
    }
#endif
#if defined(STRATA_USE_HIP)
    if (rocm_gdn_i4ef_active(e)) {
        const std::size_t rows = std::size_t(e->s_dim_);
        const std::size_t per_head_bytes = herd::leapquant::GdnI4EfRowLayout::bytes_for_rows(rows);
        return std::size_t(3) * e->conv_dim_ +
               std::size_t(e->v_heads_) * (per_head_bytes / sizeof(float));
    }
#endif
    return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * kPackedHeadFloats;
}

std::atomic<int> g_qwen4_max_window{0};

bool qwen4_need_repair(int window) {
    int prev = g_qwen4_max_window.load(std::memory_order_relaxed);
    while (window > prev &&
           !g_qwen4_max_window.compare_exchange_weak(prev, window, std::memory_order_relaxed)) {}
    return window < prev;
}

int q4_gdn_layer_index(const Qwen4* e, const Qwen4::Block& b) {
    int idx = 0;
    for (int il = e->lo_; il < e->hi_; ++il) {
        if (!e->runs(il) || !e->blocks_[il].gdn) continue;
        if (&e->blocks_[il] == &b) return idx;
        ++idx;
    }
    std::fprintf(stderr, "leapquant-v3: Qwen4 GDN block lookup failed\n");
    std::abort();
}

struct PendingPleSlot {
    int seq = -1;
    std::int64_t anchor_pos = 0;
    int drafts = 0;
    std::int32_t tokens[3] = {};
};

struct PendingPleBatch {
    const Qwen4* engine = nullptr;
    int slots = 0;
    std::array<PendingPleSlot, VerifyBatch::kMax> slot{};
};

thread_local PendingPleBatch q4_ple_pending;

std::size_t q4_ple_ws_offset(const Qwen4& e, bool v2) {
    if (v2) {
        return herd::leapquant::leap_gdn_verify_bytes_v2(e.n_gdn_, e.v_heads_, e.conv_dim_) / sizeof(float);
    }
    const std::size_t stride =
        herd::leapquant::leap_gdn_verify_bytes(e.opt_.batch, e.v_heads_, e.conv_dim_) / sizeof(float);
    return stride * std::size_t(e.n_gdn_);
}

struct DeviceGuard {
    int prev = -1;
    bool switched = false;
    explicit DeviceGuard(int target) noexcept {
        if (target < 0) return;
        if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            if (cudaSetDevice(target) == cudaSuccess) switched = true;
            else (void)cudaGetLastError();
        }
    }
    ~DeviceGuard() noexcept {
        if (switched) {
            (void)cudaSetDevice(prev);
            (void)cudaGetLastError();
        }
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

std::size_t (*rec_orig)(const Qwen4*) = nullptr;
void (*gdn_orig)(Qwen4*, Qwen4::Block&, int) = nullptr;
void (*save_orig)(Qwen4*, int, std::int64_t, std::uint8_t*) = nullptr;

bool q4_bypass_to_upstream(const Qwen4* e) {
#if defined(STRATA_USE_HIP)
    return !qwen4_cfg().enabled && !musa_gdn_raw_fp16_enabled(e) &&
           !rocm_gdn_int8_ef_mp_env() &&
           !rocm_gdn_pf_chunk_env() && !rocm_gdn_pf_strided_fuse_env();
#else
    (void)e;
    return false;
#endif
}

std::size_t recurrent(const Qwen4* e) {
    if (q4_bypass_to_upstream(e)) return rec_orig(e);
#if defined(STRATA_USE_HIP)
    if (!qwen4_cfg().enabled && !musa_gdn_raw_fp16_enabled(e) && !rocm_gdn_int8_ef_mp_env())
        return rec_orig(e);
#endif
    if (e->n_gdn_) check_geometry(e);
#if defined(__MUSA_BUILD__)
    if (e->n_gdn_ && musa_gdn_raw_fp16_enabled(e)) {
        // Prewarm the per-device GDN barriers and split-V workspace on the engine's own GPU at load
        // time so both GPU0 and GPU1 immediately hit the fused split-V path even on cold Graph capture.
        DeviceGuard dev_guard(e->device_);
        herd::leapquant::leap_gdn_raw_fp16_prewarm_barrier(e->k_heads_, nullptr);
    }
#endif
    const std::size_t gdn = std::size_t(e->n_gdn_) * q4_layer_gdn_floats(e);
    const std::size_t ple = e->has_ple_ && e->runs(e->ple_layer_)
        ? std::size_t(e->ple_hist_len_) * e->hc_dim_ : 0;
    return gdn + ple;
}

void step(const float* qkv, const float* alpha, const float* beta, const float* dt,
          const float* a, float* state, const float* z, const float* norm, float* out,
          int dim, int heads, int keys, int rows, float eps, void* stream,
          float* snap = nullptr, std::size_t stride = 0, unsigned snaps = 0,
          void* out_q8 = nullptr) {
    herd::leapquant::leap_gdn_step(const_cast<float*>(qkv), const_cast<float*>(alpha),
        const_cast<float*>(beta), dt, a, state, z, norm, out, dim, heads, keys, rows, eps,
        stream, snap, stride, snaps, qwen4_cfg(), out_q8);
}
void (*prepare_ple_orig)(Qwen4*, const std::int32_t*, int, bool, bool) = nullptr;
void (*ple_orig)(Qwen4*, Qwen4::Block&, int) = nullptr;
void (*dtor_orig)(Qwen4*) = nullptr;

// Lock-free hot-path cache of pre-allocated FP32 prefill workspaces keyed by Qwen4*.
// Eliminates per-layer spinlock + hipStreamIsCapturing + malloc checks across 30 GDN layers.
// A monotonic generation counter invalidates every thread's TLS cache on realloc or destroy.
struct PrefillSlot {
    const Qwen4* engine = nullptr;
    void* ptr = nullptr;
    std::size_t bytes = 0;
    std::uint64_t gen = 0;
    int device = -1;
};
struct PrefillSlotLock {
    std::atomic<bool> flag{false};
    void lock() noexcept {
        while (flag.exchange(true, std::memory_order_acquire)) {
            while (flag.load(std::memory_order_relaxed)) {}
        }
    }
    void unlock() noexcept { flag.store(false, std::memory_order_release); }
};
struct PrefillSlotGuard {
    PrefillSlotLock& lock;
    explicit PrefillSlotGuard(PrefillSlotLock& l) noexcept : lock(l) { lock.lock(); }
    ~PrefillSlotGuard() noexcept { lock.unlock(); }
    PrefillSlotGuard(const PrefillSlotGuard&) = delete;
    PrefillSlotGuard& operator=(const PrefillSlotGuard&) = delete;
};
PrefillSlotLock g_q4_pf_lock;
std::atomic<std::uint64_t> g_q4_pf_gen{1};
thread_local PrefillSlot g_q4_pf_tls{};

std::vector<PrefillSlot>& q4_pf_slots() {
    static std::vector<PrefillSlot> slots;
    return slots;
}

PrefillSlot acquire_q4_prefill_slot(const Qwen4* e) {
    const std::size_t need = herd::leapquant::leap_gdn_prefill_state_workspace_bytes(e->v_heads_);
    const std::uint64_t fast_gen = g_q4_pf_gen.load(std::memory_order_acquire);
    if (g_q4_pf_tls.gen == fast_gen && g_q4_pf_tls.engine == e &&
        g_q4_pf_tls.ptr && g_q4_pf_tls.bytes >= need) {
        return g_q4_pf_tls;
    }
    PrefillSlot found{};
    void* stale_ptr = nullptr;
    int stale_dev = -1;
    {
        PrefillSlotGuard guard(g_q4_pf_lock);
        auto& slots = q4_pf_slots();
        for (auto& s : slots) {
            if (s.engine == e) {
                if (s.bytes < need) {
                    DeviceGuard dev_guard(e->device_);
                    void* next_ptr = herd::leapquant::leap_gdn_alloc_prefill_workspace(e->v_heads_);
                    stale_ptr = s.ptr;
                    stale_dev = s.device;
                    s.ptr = next_ptr;
                    s.bytes = need;
                    s.device = e->device_;
                    g_q4_pf_gen.fetch_add(1, std::memory_order_acq_rel);
                }
                found = s;
                break;
            }
        }
        if (!found.ptr) {
            DeviceGuard dev_guard(e->device_);
            void* p = herd::leapquant::leap_gdn_alloc_prefill_workspace(e->v_heads_);
            found = {e, p, need, 0, e->device_};
            slots.push_back(found);
        }
        found.gen = g_q4_pf_gen.load(std::memory_order_acquire);
    }
    if (stale_ptr) {
        DeviceGuard dev_guard(stale_dev);
        if (e->st_) herd::leapquant::leap_gdn_stream_sync(e->st_);
        herd::leapquant::leap_gdn_free_prefill_workspace(stale_ptr);
    }
    g_q4_pf_tls = found;
    return found;
}

void q4_dtor(Qwen4* e) {
    if (!e) {
        if (dtor_orig) dtor_orig(e);
        return;
    }
    // Run upstream destructor first so Engine::~Engine() synchronizes and destroys e->st_
    // before we free any prefill workspace that may still be in flight on that stream.
    if (dtor_orig) dtor_orig(e);
    if (g_q4_pf_tls.engine == e) g_q4_pf_tls = {};
    void* to_free = nullptr;
    int to_free_dev = -1;
    {
        PrefillSlotGuard guard(g_q4_pf_lock);
        auto& slots = q4_pf_slots();
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].engine == e) {
                to_free = slots[i].ptr;
                to_free_dev = slots[i].device;
                slots[i] = slots.back();
                slots.pop_back();
                g_q4_pf_gen.fetch_add(1, std::memory_order_acq_rel);
                break;
            }
        }
    }
    if (to_free) {
        DeviceGuard dev_guard(to_free_dev);
        herd::leapquant::leap_gdn_free_prefill_workspace(to_free);
    }
}

void prepare_ple_q4(Qwen4* e, const std::int32_t* tokens, int n, bool async_stream, bool direct_metal) {
    if (q4_bypass_to_upstream(e)) {
        prepare_ple_orig(e, tokens, n, async_stream, direct_metal);
        return;
    }
#if defined(STRATA_USE_HIP)
    if (!qwen4_cfg().enabled && !musa_gdn_raw_fp16_enabled(e)) {
        prepare_ple_orig(e, tokens, n, async_stream, direct_metal);
        return;
    }
#endif
    const bool cohort = herd::batch_copy::in_cohort && herd::batch_copy::in_cohort(*e);
    if (!cohort || !e->rows_of_ || !e->has_ple_ || !e->runs(e->ple_layer_) || n <= 0) {
        prepare_ple_orig(e, tokens, n, async_stream, direct_metal);
        return;
    }

    // Upstream prepare_ple only checks r - 1 in rows_of_ and writes every row
    // into ple_ring_. Pre-seeding current tokens lets multi-draft rows (r - 2)
    // see their intra-step history, then restoring the ring keeps rejected
    // drafts out of ple_ring_ until settle_batch_verifier commits them.
    struct SavedRing {
        int seq = -1;
        std::array<std::int32_t, Qwen4::kPleRing> ring{};
    };
    std::array<SavedRing, VerifyBatch::kMax> saved{};
    int n_saved = 0;

    PendingPleBatch pending{};
    pending.engine = e;
    for (int r = 0; r < n;) {
        const int seq = e->rows_of_[r].seq;
        if (pending.slots >= VerifyBatch::kMax) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 PLE cohort exceeds %d slots\n", VerifyBatch::kMax);
            std::abort();
        }
        auto& ps = pending.slot[size_t(pending.slots++)];
        ps.seq = seq;
        ps.anchor_pos = e->rows_of_[r].pos;

        bool already_saved = false;
        for (int i = 0; i < n_saved; ++i) {
            if (saved[size_t(i)].seq == seq) { already_saved = true; break; }
        }
        if (!already_saved) {
            saved[size_t(n_saved)].seq = seq;
            saved[size_t(n_saved)].ring = e->ple_ring_[size_t(seq)];
            ++n_saved;
        }

        int m = 0;
        while (r + m < n && e->rows_of_[r + m].seq == seq) {
            const std::int64_t p = e->rows_of_[r + m].pos;
            const std::int32_t tok = e->image_at(p) ? e->ple_img_ : tokens[r + m];
            if (m > 0) {
                if (ps.drafts >= 3) {
                    std::fprintf(stderr, "leapquant-v3: Qwen4 PLE slot exceeds 3 drafts\n");
                    std::abort();
                }
                ps.tokens[ps.drafts++] = tok;
            }
            e->ple_ring_[size_t(seq)][size_t(p & (Qwen4::kPleRing - 1))] = tok;
            ++m;
        }
        r += m;
    }

    // Restore original pre-step ring before prepare_ple_orig reads anchor predecessors,
    // wait: anchor (m == 0) reads (p0 - 1, p0 - 2), which never aliases (p0 + 0..3) mod 16.
    // Still, keep prepare_ple_orig synced and restore after hashing + upload launch.
    prepare_ple_orig(e, tokens, n, async_stream, direct_metal);

    for (int i = 0; i < n_saved; ++i) {
        e->ple_ring_[size_t(saved[size_t(i)].seq)] = saved[size_t(i)].ring;
    }
    // Commit ONLY anchor tokens (always kept) to ple_ring_; draft tokens commit in settle.
    for (int i = 0, row = 0; i < pending.slots; ++i) {
        const auto& ps = pending.slot[size_t(i)];
        const std::int32_t tok = e->image_at(ps.anchor_pos) ? e->ple_img_ : tokens[row];
        e->ple_ring_[size_t(ps.seq)][size_t(ps.anchor_pos & (Qwen4::kPleRing - 1))] = tok;
        row += 1 + ps.drafts;
    }
    q4_ple_pending = pending;
}

struct Q4RecStateBanks {
    float* cur_base = nullptr;
    float* alt_base = nullptr;
    bool overridden = false;
};

inline Q4RecStateBanks resolve_q4_rec_state_banks(const Qwen4* e) noexcept {
    Q4RecStateBanks b{};
#if defined(__MUSA_BUILD__)
    if (!e || e->rows_of_ != nullptr || e->state_ == nullptr) return b;
    using BanksFn = bool (*)(const void*, float**, float**) noexcept;
    static const BanksFn cached_fn = []() noexcept -> BanksFn {
        if (herd_imma_rec_state_banks != nullptr) return &herd_imma_rec_state_banks;
        return reinterpret_cast<BanksFn>(dlsym(RTLD_DEFAULT, "herd_imma_rec_state_banks"));
    }();
    const BanksFn fn = (herd_imma_rec_state_banks != nullptr) ? &herd_imma_rec_state_banks : cached_fn;
    if (fn != nullptr) {
        float* cur = nullptr;
        float* alt = nullptr;
        if (fn(e, &cur, &alt) && cur != nullptr && alt != nullptr) {
            b.cur_base = cur;
            b.alt_base = alt;
            b.overridden = true;
        }
    }
#else
    (void)e;
#endif
    return b;
}

inline float* q4_bank_cur_ptr(const Qwen4* e, const Q4RecStateBanks& banks, float* p) noexcept {
    if (!p) return nullptr;
    return banks.overridden ? (banks.cur_base + (p - e->state_)) : p;
}

inline float* q4_bank_snap_ptr(const Qwen4* e, const Q4RecStateBanks& banks, float* p) noexcept {
    if (!p || !e->snap_bits_) return nullptr;
    float* const base = banks.overridden ? banks.alt_base : e->snap_at_;
    return base ? (base + (p - e->state_)) : nullptr;
}

void ple_q4(Qwen4* e, Qwen4::Block& b, int n) {
    if (q4_bypass_to_upstream(e)) {
        ple_orig(e, b, n);
        return;
    }
#if defined(STRATA_USE_HIP)
    if (!qwen4_cfg().enabled && !musa_gdn_raw_fp16_enabled(e)) {
        ple_orig(e, b, n);
        return;
    }
#endif
    const VerifyBatch* graph_verifier = nullptr;
    int graph_slots = 0;
    int chain_rows = 0;
    herd::leapquant::detail::get_batch_verifier_state(graph_verifier, graph_slots, chain_rows);
    const bool cohort = herd::batch_copy::in_cohort && herd::batch_copy::in_cohort(*e);
    if (!chain_rows && !graph_verifier && !cohort) {
#if defined(__MUSA_BUILD__)
        const Q4RecStateBanks banks = resolve_q4_rec_state_banks(e);
        const unsigned sibling_req_mask = (n == 3) ? 0x3u : ((n == 4) ? 0x7u : 0u);
        const bool sibling_ple = !e->rows_of_ && b.ple_hist != nullptr &&
            q4_rec_sibling_tree_is_armed(e, n) &&
            e->ple_conv_k_ == 4 && e->ple_dil_ == 3 &&
            sibling_req_mask != 0u &&
            (e->snap_bits_ & sibling_req_mask) == sibling_req_mask &&
            q4_bank_snap_ptr(e, banks, b.ple_hist) != nullptr;
        if ((banks.overridden || sibling_ple) && !e->rows_of_ && b.ple_hist != nullptr) {
            if (!e->recording_) {
                if (e->ple_prepared_rows_ >= n) {
                    if (e->ple_wait_needed_) {
                        if (e->ev_ple_) {
                            (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(e->st_),
                                                      static_cast<cudaEvent_t>(e->ev_ple_), 0);
                        } else {
                            herd::leapquant::leap_gdn_stream_sync(e->ple_stream_);
                        }
                        e->ple_wait_needed_ = false;
                    }
                    e->ple_prepared_rows_ -= n;
                } else {
                    e->prepare_ple(e->tok_, n, false);
                    e->ple_prepared_rows_ = 0;
                }
            }
            e->lin_pair(b.ple_key, b.ple_value, e->ple_emb_, e->ple_k_, e->ple_v_, n, nullptr);
            strata::poly::q4_ple_gate_norm(e->ple_k_, e->ple_v_, e->r_,
                strata::poly::fp(b.ple_norm_key), strata::poly::fp(b.ple_norm_query),
                strata::poly::fp(b.ple_norm_conv), e->ple_gated_, e->ple_conv_in_,
                e->n_embd_, e->hc_, n, e->rms_eps_, e->st_);
            float* const ple_hist_cur = q4_bank_cur_ptr(e, banks, b.ple_hist);
            float* const ple_hist_snap = q4_bank_snap_ptr(e, banks, b.ple_hist);
            if (sibling_ple) {
                herd::leapquant::leap_q4_ple_conv_res_sibling_bar_safe(
                    e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d),
                    ple_hist_cur, e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_,
                    n, e->st_, ple_hist_snap, e->rec_n_, e->snap_bits_);
            } else if (musa_ple_conv_bar_fix_enabled() &&
                e->ple_conv_k_ == 4 && e->ple_dil_ == 3 &&
                (n < 32 || (ple_hist_snap != nullptr && e->snap_bits_ != 0u))) {
                herd::leapquant::leap_q4_ple_conv_res_bar_safe(
                    e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d),
                    ple_hist_cur, e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_,
                    n, e->st_, ple_hist_snap, e->rec_n_, e->snap_bits_);
            } else {
                strata::poly::q4_ple_conv_res(e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d),
                    ple_hist_cur, e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_,
                    n, e->st_, ple_hist_snap, e->rec_n_, e->snap_bits_);
            }
            return;
        }
        if (e->rows_of_ != nullptr && b.ple_hist != nullptr && n >= 1 && n <= 16) {
            const std::uint8_t* const d_parity = resolve_packed_dparity_ptr(e);
            if (d_parity != nullptr) {
                herd::leapquant::SeqBatch batch;
                batch.n = 0;
                bool valid_seq_rows = true;
                int i = 0;
                for (int m; i < n && batch.n < 8; i += m) {
                    const int seq = e->rows_of_[i].seq;
                    m = (i + 1 < n && e->rows_of_[i + 1].seq == seq) ? 2 : 1;
                    if (i + m < n && e->rows_of_[i + m].seq == seq) {
                        valid_seq_rows = false;
                        break;
                    }
                    float* snap = e->rows_of_[i].snap;
                    batch.first[batch.n] = i;
                    batch.rows[batch.n] = m;
                    batch.state[batch.n] = e->seq_state(seq, b.ple_hist);
                    batch.snap[batch.n] = snap ? (snap + (b.ple_hist - e->state_)) : nullptr;
                    ++batch.n;
                }
                if (valid_seq_rows && i == n && batch.n >= 1 && batch.n <= 8) {
                    if (!e->recording_) {
                        if (e->ple_prepared_rows_ >= n) {
                            if (e->ple_wait_needed_) {
                                if (e->ev_ple_) {
                                    (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(e->st_),
                                                              static_cast<cudaEvent_t>(e->ev_ple_), 0);
                                } else {
                                    herd::leapquant::leap_gdn_stream_sync(e->ple_stream_);
                                }
                                e->ple_wait_needed_ = false;
                            }
                            e->ple_prepared_rows_ -= n;
                        } else {
                            e->prepare_ple(e->tok_, n, false);
                            e->ple_prepared_rows_ = 0;
                        }
                    }
                    e->lin_pair(b.ple_key, b.ple_value, e->ple_emb_, e->ple_k_, e->ple_v_, n, nullptr);
                    strata::poly::q4_ple_gate_norm(e->ple_k_, e->ple_v_, e->r_,
                        strata::poly::fp(b.ple_norm_key), strata::poly::fp(b.ple_norm_query),
                        strata::poly::fp(b.ple_norm_conv), e->ple_gated_, e->ple_conv_in_,
                        e->n_embd_, e->hc_, n, e->rms_eps_, e->st_);
                    if (batch.n <= 4) {
                        herd::leapquant::leap_q4_ple_conv_res_seqs4_dparity(
                            e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d),
                            batch, d_parity, e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_, e->st_);
                    } else {
                        herd::leapquant::leap_q4_ple_conv_res_seqs8_dparity(
                            e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d),
                            batch, d_parity, e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_, e->st_);
                    }
                    return;
                }
            }
        }
#endif
        ple_orig(e, b, n);
        return;
    }

    if (!e->recording_) {
        if (e->ple_prepared_rows_ >= n) {
            if (e->ple_wait_needed_) {
                herd::leapquant::leap_gdn_stream_sync(e->ple_stream_);
                e->ple_wait_needed_ = false;
            }
            e->ple_prepared_rows_ -= n;
        } else {
            e->prepare_ple(e->tok_, n, false);
            e->ple_prepared_rows_ = 0;
        }
    }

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
        strata::poly::q4_ple_gate_norm(e->ple_k_, e->ple_v_, e->r_,
            strata::poly::fp(b.ple_norm_key), strata::poly::fp(b.ple_norm_query),
            strata::poly::fp(b.ple_norm_conv), e->ple_gated_, e->ple_conv_in_,
            e->n_embd_, e->hc_, n, e->rms_eps_, e->st_);
        herd::leapquant::leap_q4_ple_conv_res_verify_device(dev_plan, graph_slots, ple_ws,
            e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d), e->r_,
            e->hc_dim_, e->ple_conv_k_, e->ple_dil_, e->st_, v2);
        return;
    }

    PleVerifyPlan plan{};
    for (int i = 0; i < n;) {
        const int seq = e->rows_of_[i].seq;
        const bool paired = i + 1 < n && e->rows_of_[i + 1].seq == seq;
        if (plan.n == PleVerifyPlan::kMax || (paired && i + 2 < n && e->rows_of_[i + 2].seq == seq)) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 V1 PLE verifier requires <= 8 slots and <= 1 draft/slot\n");
            std::abort();
        }
        plan.hist[plan.n] = e->seq_state(seq, b.ple_hist);
        if (paired) plan.offers |= 1u << plan.n;
        ++plan.n;
        i += 1 + paired;
    }
    float* ple_ws = e->step_snap_ + q4_ple_ws_offset(*e, false);
    if (ple_fused_on && plan.n >= 2) {
        herd::leapquant::leap_q4_ple_gate_norm_conv_verify(plan, ple_ws,
            e->ple_k_, e->ple_v_, strata::poly::fp(b.ple_norm_key), strata::poly::fp(b.ple_norm_query),
            strata::poly::fp(b.ple_norm_conv), strata::poly::fp(b.ple_conv1d), e->r_,
            e->n_embd_, e->hc_, e->ple_conv_k_, e->ple_dil_, e->rms_eps_, e->st_);
        return;
    }
    strata::poly::q4_ple_gate_norm(e->ple_k_, e->ple_v_, e->r_,
        strata::poly::fp(b.ple_norm_key), strata::poly::fp(b.ple_norm_query),
        strata::poly::fp(b.ple_norm_conv), e->ple_gated_, e->ple_conv_in_,
        e->n_embd_, e->hc_, n, e->rms_eps_, e->st_);
    herd::leapquant::leap_q4_ple_conv_res_verify(plan, ple_ws,
        e->ple_conv_in_, e->ple_gated_, strata::poly::fp(b.ple_conv1d), e->r_,
        e->hc_dim_, e->ple_conv_k_, e->ple_dil_, e->st_, false);
}

void gdn(Qwen4* e, Qwen4::Block& b, int n) {
    if (q4_bypass_to_upstream(e)) {
        gdn_orig(e, b, n);
        return;
    }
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
#endif
    if (std::getenv("HERD_SEAM_TRACE")) {
        static thread_local bool traced = false;
        if (!traced) {
            std::fprintf(stderr, "[herd-leapquant] Qwen4 GDN hit rows=%d\n", n);
            traced = true;
        }
    }
    const auto cfg = qwen4_cfg();
    const bool need_repair = qwen4_need_repair(cfg.window);
    const VerifyBatch* graph_verifier = nullptr;
    int graph_slots = 0;
    int chain_rows = 0;
    herd::leapquant::detail::get_batch_verifier_state(graph_verifier, graph_slots, chain_rows);

    const bool q_wo = b.wo.p && b.wo.type != strata::poly::kTypeF32 && b.wo.type != strata::poly::kTypeBF16 &&
                      !(e->mmq_ && n >= strata::poly::kStageRows &&
                        strata::poly::Mmq::fits(int(b.wo.type), b.wo.n_out, b.wo.n_in)) &&
                      (e->d_inner_ % 32 == 0);
    void* const wo_q8 = q_wo ? e->q8_ : nullptr;

    const bool raw_fp16 = musa_gdn_raw_fp16_enabled(e);
    const bool int8_state = musa_gdn_int8_state_enabled(e);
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
    const Q4RecStateBanks rec_banks = resolve_q4_rec_state_banks(e);
    float* const cur_past = q4_bank_cur_ptr(e, rec_banks, b.past);
    float* const snap_past = q4_bank_snap_ptr(e, rec_banks, b.past);
    float* const cur_s = q4_bank_cur_ptr(e, rec_banks, b.s);
    float* const snap_s = q4_bank_snap_ptr(e, rec_banks, b.s);

    if (!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p &&
#if defined(STRATA_USE_HIP)
        !rocm_gdn_i4ef_active(e) &&
#endif
        e->s_dim_ == herd::leapquant::kHeadDim && n < 16) {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
        if (raw_fp16 &&
#if defined(__MUSA_BUILD__)
            ((n >= 1 && n <= 4) || (n >= 5 && n <= 8 && musa_gdn_fuse_conv_r8_enabled())) &&
#else
            (n >= 1 && n <= 4) &&
#endif
            musa_gdn_fuse_conv_epilogue_enabled() &&
            herd::leapquant::leap_q4_gdn_raw_fp16_conv_epilogue_allowed()) {
            using GdnMixedConvFn = bool (*)(
                const void*, float, int, int,
                const void*, float, int, int,
                const float*, float*,
                const float*, float*, float*,
                const float*, const float*, float*, float*,
                int, int,
                float*, std::size_t, unsigned,
                void*) noexcept;
            using GdnMixedConvRnFn = bool (*)(
                const void*, float, int, int,
                const void*, float, int, int,
                const float*, int, float*,
                const float*, float*, float*,
                const float*, const float*, float*, float*,
                int, int,
                float*, std::size_t, unsigned,
                void*) noexcept;
            static const GdnMixedConvFn gdn_mixed2_conv_r1 = []() noexcept -> GdnMixedConvFn {
                if (herd_imma_gdn_mixed2_conv_gates_r1 != nullptr) return &herd_imma_gdn_mixed2_conv_gates_r1;
                return reinterpret_cast<GdnMixedConvFn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r1"));
            }();
            static const GdnMixedConvFn gdn_mixed2_conv_r2 = []() noexcept -> GdnMixedConvFn {
                if (herd_imma_gdn_mixed2_conv_gates_r2 != nullptr) return &herd_imma_gdn_mixed2_conv_gates_r2;
                return reinterpret_cast<GdnMixedConvFn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r2"));
            }();
            static const GdnMixedConvRnFn gdn_mixed2_conv_rN = []() noexcept -> GdnMixedConvRnFn {
                if (herd_imma_gdn_mixed2_conv_gates_rN != nullptr) return &herd_imma_gdn_mixed2_conv_gates_rN;
                return reinterpret_cast<GdnMixedConvRnFn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_rN"));
            }();
            static const GdnMixedConvRnFn gdn_mixed2_conv_r8 = []() noexcept -> GdnMixedConvRnFn {
                if (herd_imma_gdn_mixed2_conv_gates_r8 != nullptr) return &herd_imma_gdn_mixed2_conv_gates_r8;
                return reinterpret_cast<GdnMixedConvRnFn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r8"));
            }();
            bool fused_ok = false;
            if (n == 1 || n == 2) {
                const GdnMixedConvFn fn = (n == 1)
                    ? (herd_imma_gdn_mixed2_conv_gates_r1 != nullptr ? &herd_imma_gdn_mixed2_conv_gates_r1 : gdn_mixed2_conv_r1)
                    : (herd_imma_gdn_mixed2_conv_gates_r2 != nullptr ? &herd_imma_gdn_mixed2_conv_gates_r2 : gdn_mixed2_conv_r2);
                fused_ok = (fn != nullptr) && fn(
                    b.wqkv_gate.p, b.wqkv_gate.scale, int(b.wqkv_gate.n_in), int(b.wqkv_gate.n_out),
                    b.beta_alpha.p, b.beta_alpha.scale, int(b.beta_alpha.n_in), int(b.beta_alpha.n_out),
                    e->xn_, e->qkv_gate_,
                    strata::poly::fp(b.conv), cur_past, e->qkv_,
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), e->alpha_, e->beta_,
                    e->k_heads_, e->v_heads_,
                    snap_past,
                    e->rec_n_, e->snap_bits_, e->st_);
            } else {
                const GdnMixedConvRnFn fn = (n <= 4)
                    ? (herd_imma_gdn_mixed2_conv_gates_rN != nullptr ? &herd_imma_gdn_mixed2_conv_gates_rN : gdn_mixed2_conv_rN)
                    : (herd_imma_gdn_mixed2_conv_gates_r8 != nullptr ? &herd_imma_gdn_mixed2_conv_gates_r8 : gdn_mixed2_conv_r8);
                fused_ok = (fn != nullptr) && fn(
                    b.wqkv_gate.p, b.wqkv_gate.scale, int(b.wqkv_gate.n_in), int(b.wqkv_gate.n_out),
                    b.beta_alpha.p, b.beta_alpha.scale, int(b.beta_alpha.n_in), int(b.beta_alpha.n_out),
                    e->xn_, n, e->qkv_gate_,
                    strata::poly::fp(b.conv), cur_past, e->qkv_,
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), e->alpha_, e->beta_,
                    e->k_heads_, e->v_heads_,
                    snap_past,
                    e->rec_n_, e->snap_bits_, e->st_);
            }
            if (fused_ok) {
                void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
#if defined(__MUSA_BUILD__)
                const unsigned sibling_req_mask = (n == 3) ? 0x3u : ((n == 4) ? 0x7u : 0u);
                if (!int8_state && raw_wo_q8 == nullptr &&
                    q4_rec_sibling_tree_is_armed(e, n) &&
                    snap_s != nullptr && sibling_req_mask != 0u &&
                    (e->snap_bits_ & sibling_req_mask) == sibling_req_mask) {
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_sibling_rN(
                        e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                        cur_s, strata::poly::fp(b.o_norm), e->gated_,
                        e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                        snap_s, e->rec_n_, e->snap_bits_, cfg.output_sigmoid);
                    e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                    return;
                }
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
#endif
#if defined(__MUSA_BUILD__)
                const Q4Ph128Decision ph128 =
                    q4_ph128_decide(e, b, n, raw_wo_q8 == nullptr, musa_wo_perhead128_enabled(), 16);
#elif defined(STRATA_USE_HIP)
                const Q4Ph128Decision ph128 =
                    q4_ph128_decide(e, b, n, raw_wo_q8 == nullptr, true, 16);
#else
                const Q4Ph128Decision ph128{};
#endif
                const bool use_ph128 = ph128.use;
                void* const gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;
                float* const gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;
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
                if (n == 1) {
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_r1(
                        e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                        cur_s, strata::poly::fp(b.o_norm), gdn_out_fp32, gdn_out_q,
                        e->s_dim_, e->v_heads_, e->k_heads_, e->rms_eps_, e->st_,
                        snap_s,
                        e->rec_n_, e->snap_bits_, cfg.output_sigmoid, use_ph128);
                } else {
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_rN(
                        e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                        cur_s, strata::poly::fp(b.o_norm), gdn_out_fp32, gdn_out_q,
                        e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                        snap_s,
                        e->rec_n_, e->snap_bits_, cfg.output_sigmoid, use_ph128);
                }
                if (use_ph128) {
                    ph128.arm(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
                }
                e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                return;
            }
        }
#endif
        const strata::poly::Dev* ws[2] = {&b.wqkv_gate, &b.beta_alpha};
        float* ys[2] = {e->qkv_gate_, e->beta_alpha_};
        if (!e->lin_mixed(ws, ys, 2, n)) {
            e->lin(b.wqkv_gate, e->xn_, e->qkv_gate_, n, e->xq_);
            e->lin(b.beta_alpha, e->xn_, e->beta_alpha_, n, e->xq_);
        }
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
        if (raw_fp16) {
            void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
            herd::leapquant::leap_q4_gdn_raw_fp16_decode_fused(
                e->qkv_gate_, e->beta_alpha_, strata::poly::fp(b.conv), cur_past,
                e->qkv_, e->alpha_, e->beta_, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                cur_s, strata::poly::fp(b.o_norm), e->gated_, raw_wo_q8,
                e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                snap_past,
                snap_s,
                e->rec_n_, e->snap_bits_, cfg.output_sigmoid);
            e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
            return;
        }
#endif
#if defined(STRATA_USE_HIP)
        if (rocm_gdn_i4ef_active(e)) {
            std::fprintf(stderr, "leapquant-v3: refusing FP32 leap_q4_gdn_decode_fused with HERD_GDN_INT8_EF_MP=1\n");
            std::abort();
        }
#endif
        herd::leapquant::leap_q4_gdn_decode_fused(
            e->qkv_gate_, e->beta_alpha_, strata::poly::fp(b.conv), cur_past,
            e->qkv_, e->alpha_, e->beta_, strata::poly::fp(b.dt), strata::poly::fp(b.a),
            cur_s, strata::poly::fp(b.o_norm), e->gated_, wo_q8,
            e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
            snap_past,
            snap_s,
            e->rec_n_, e->snap_bits_, cfg, need_repair);
        e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);
        return;
    }

    const bool cohort =
#if !defined(STRATA_GPU_METAL)
        (chain_rows != 0) || (herd::batch_copy::in_cohort && herd::batch_copy::in_cohort(*e));
#else
        false;
#endif
    const bool fused_seqs =
        !cohort && e->rows_of_ && n <= strata::poly::SeqStates::kMax &&
        e->s_dim_ == herd::leapquant::kHeadDim;
    const bool packed_proj = b.wqkv_gate.p && b.beta_alpha.p && (cohort || fused_seqs);

#if defined(STRATA_USE_HIP)
    // Wave R12-C: ROCm HIP multi-seq (n in 2..16, seqs.n in 1..8) O-07 fusion for b4/b8_r16.
    // Fuses wqkv_gate(U4) + beta_alpha(U8) + per-seq conv4+SiLU+past/snap via isolated tail CTA (<= 64 VGPR),
    // paired with leap_q4_gdn_raw_fp16_state_only_seqs8 (INLINE_L2_QK=true, rsqrtf), eliminating 30 conv launches/step!
    // Falls back cleanly to seqs4 (for n <= 8, conv.n <= 4) or standard lin_mixed + step_seqs_fused when disabled/rejected.
    if (n >= 2 && n <= 16 && packed_proj && fused_seqs && raw_fp16 &&
        musa_gdn_fuse_conv_epilogue_enabled() &&
        herd::leapquant::leap_q4_gdn_raw_fp16_conv_epilogue_allowed()) {
        strata::poly::SeqStates conv, delta;
        bool valid_seq_rows = true;
        int covered_rows = 0;
        for (int i = 0, m; i < n && conv.n < strata::poly::SeqStates::kMax; i += m) {
            const int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            if (i + m < n && e->rows_of_[i + m].seq == seq) {
                valid_seq_rows = false;
                break;
            }
            float* snap = e->rows_of_[i].snap;
            conv.first[conv.n] = delta.first[delta.n] = i;
            conv.rows[conv.n] = delta.rows[delta.n] = m;
            conv.state[conv.n] = e->seq_state(seq, b.past);
            conv.snap[conv.n] = snap ? snap + (b.past - e->state_) : nullptr;
            delta.state[delta.n] = e->seq_state(seq, b.s);
            delta.snap[delta.n] = snap ? snap + (b.s - e->state_) : nullptr;
            ++conv.n;
            ++delta.n;
            covered_rows += m;
        }
        if (valid_seq_rows && covered_rows == n && conv.n >= 1 && conv.n <= 8) {
            using GdnMixedConvSeqs8Fn = bool (*)(
                const void*, float, int, int,
                const void*, float, int, int,
                const float*, int, float*,
                const float*,
                int, const int*, const int*,
                float* const*, float* const*,
                float*,
                const float*, const float*, float*, float*,
                int, int,
                void*) noexcept;
            static const GdnMixedConvSeqs8Fn gdn_mixed2_conv_seqs8 = []() noexcept -> GdnMixedConvSeqs8Fn {
                if (herd_imma_gdn_mixed2_conv_gates_seqs8 != nullptr) return &herd_imma_gdn_mixed2_conv_gates_seqs8;
                return reinterpret_cast<GdnMixedConvSeqs8Fn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_seqs8"));
            }();
            const GdnMixedConvSeqs8Fn fn =
                (herd_imma_gdn_mixed2_conv_gates_seqs8 != nullptr)
                    ? &herd_imma_gdn_mixed2_conv_gates_seqs8
                    : gdn_mixed2_conv_seqs8;
            if (fn != nullptr && fn(
                    b.wqkv_gate.p, b.wqkv_gate.scale, int(b.wqkv_gate.n_in), int(b.wqkv_gate.n_out),
                    b.beta_alpha.p, b.beta_alpha.scale, int(b.beta_alpha.n_in), int(b.beta_alpha.n_out),
                    e->xn_, n, e->qkv_gate_,
                    strata::poly::fp(b.conv),
                    conv.n, conv.first, conv.rows, conv.state, conv.snap,
                    e->qkv_,
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), e->alpha_, e->beta_,
                    e->k_heads_, e->v_heads_,
                    e->st_)) {
                herd::leapquant::SeqBatch batch;
                batch.n = conv.n;
                std::copy(conv.first, conv.first + conv.n, batch.first);
                std::copy(conv.rows, conv.rows + conv.n, batch.rows);
                std::copy(delta.state, delta.state + delta.n, batch.state);
                std::copy(delta.snap, delta.snap + delta.n, batch.snap);
                void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
                const Q4Ph128Decision ph128 =
                    q4_ph128_decide(e, b, n, raw_wo_q8 == nullptr, true, 16);
                const bool use_ph128 = ph128.use;
                void* const gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;
                float* const gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;
                herd::leapquant::leap_q4_gdn_raw_fp16_state_only_seqs8(
                    e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                    batch, strata::poly::fp(b.o_norm), gdn_out_fp32, gdn_out_q,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                    cfg.output_sigmoid, use_ph128);
                if (use_ph128) {
                    ph128.arm(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
                }
                e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                return;
            }
        }
    }
#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    // Wave M10-S4B + Wave R4: Multi-seq (n in 2..8, seqs.n <= 4) O-07 fusion for B=2/4/8.
    // Fuses wqkv_gate(U4) + beta_alpha(U8) + per-seq conv4+SiLU+past/snap into 1 launch, paired with
    // leap_q4_gdn_raw_fp16_state_only_seqs4 (INLINE_L2_QK=true), eliminating 30 conv launches/beat!
    if (raw_fp16 && fused_seqs && packed_proj && n >= 2 && n <= 8 &&
        musa_gdn_fuse_conv_epilogue_enabled() &&
        herd::leapquant::leap_q4_gdn_raw_fp16_conv_epilogue_allowed()) {
        strata::poly::SeqStates conv, delta;
        bool valid_seq_rows = true;
        for (int i = 0, m; i < n && conv.n < strata::poly::SeqStates::kMax; i += m) {
            const int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            if (i + m < n && e->rows_of_[i + m].seq == seq) {
                valid_seq_rows = false;
                break;
            }
            float* snap = e->rows_of_[i].snap;
            conv.first[conv.n] = delta.first[delta.n] = i;
            conv.rows[conv.n] = delta.rows[delta.n] = m;
            conv.state[conv.n] = e->seq_state(seq, b.past);
            conv.snap[conv.n] = snap ? snap + (b.past - e->state_) : nullptr;
            delta.state[delta.n] = e->seq_state(seq, b.s);
            delta.snap[delta.n] = snap ? snap + (b.s - e->state_) : nullptr;
            ++conv.n;
            ++delta.n;
        }
        if (valid_seq_rows && conv.n >= 1 && conv.n <= 4) {
            using GdnMixedConvSeqs4Fn = bool (*)(
                const void*, float, int, int,
                const void*, float, int, int,
                const float*, int, float*,
                const float*,
                int, const int*, const int*,
                float* const*, float* const*,
                float*,
                const float*, const float*, float*, float*,
                int, int,
                void*) noexcept;
            static const GdnMixedConvSeqs4Fn gdn_mixed2_conv_seqs4 = []() noexcept -> GdnMixedConvSeqs4Fn {
                if (herd_imma_gdn_mixed2_conv_gates_seqs4 != nullptr) return &herd_imma_gdn_mixed2_conv_gates_seqs4;
                return reinterpret_cast<GdnMixedConvSeqs4Fn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_seqs4"));
            }();
            const GdnMixedConvSeqs4Fn fn =
                (herd_imma_gdn_mixed2_conv_gates_seqs4 != nullptr)
                    ? &herd_imma_gdn_mixed2_conv_gates_seqs4
                    : gdn_mixed2_conv_seqs4;
#if defined(__MUSA_BUILD__)
            const std::uint8_t* const d_parity = resolve_packed_dparity_ptr(e);
            if (d_parity != nullptr) {
                if (fn != nullptr && fn(
                        b.wqkv_gate.p, b.wqkv_gate.scale, int(b.wqkv_gate.n_in), int(b.wqkv_gate.n_out),
                        b.beta_alpha.p, b.beta_alpha.scale, int(b.beta_alpha.n_in), int(b.beta_alpha.n_out),
                        e->xn_, n, e->qkv_gate_,
                        strata::poly::fp(b.conv),
                        conv.n, conv.first, conv.rows, conv.state, conv.snap,
                        e->qkv_,
                        strata::poly::fp(b.dt), strata::poly::fp(b.a), e->alpha_, e->beta_,
                        e->k_heads_, e->v_heads_,
                        e->st_)) {
                    herd::leapquant::SeqBatch batch;
                    batch.n = conv.n;
                    std::copy(conv.first, conv.first + conv.n, batch.first);
                    std::copy(conv.rows, conv.rows + conv.n, batch.rows);
                    std::copy(delta.state, delta.state + delta.n, batch.state);
                    std::copy(delta.snap, delta.snap + delta.n, batch.snap);
                    void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
                    const Q4Ph128Decision ph128 =
                        q4_ph128_decide(e, b, n, raw_wo_q8 == nullptr, musa_wo_perhead128_enabled(), 16);
                    const bool use_ph128 = ph128.use;
                    void* const gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;
                    float* const gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(
                        e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                        batch, d_parity, strata::poly::fp(b.o_norm), gdn_out_fp32, gdn_out_q,
                        e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                        cfg.output_sigmoid, use_ph128);
                    if (use_ph128) {
                        ph128.arm(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
                    }
                    e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                    return;
                }
            } else
#endif
            if (fn != nullptr && fn(
                    b.wqkv_gate.p, b.wqkv_gate.scale, int(b.wqkv_gate.n_in), int(b.wqkv_gate.n_out),
                    b.beta_alpha.p, b.beta_alpha.scale, int(b.beta_alpha.n_in), int(b.beta_alpha.n_out),
                    e->xn_, n, e->qkv_gate_,
                    strata::poly::fp(b.conv),
                    conv.n, conv.first, conv.rows, conv.state, conv.snap,
                    e->qkv_,
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), e->alpha_, e->beta_,
                    e->k_heads_, e->v_heads_,
                    e->st_)) {
                herd::leapquant::SeqBatch batch;
                batch.n = conv.n;
                std::copy(conv.first, conv.first + conv.n, batch.first);
                std::copy(conv.rows, conv.rows + conv.n, batch.rows);
                std::copy(delta.state, delta.state + delta.n, batch.state);
                std::copy(delta.snap, delta.snap + delta.n, batch.snap);
                void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
#if defined(__MUSA_BUILD__)
                const Q4Ph128Decision ph128 =
                    q4_ph128_decide(e, b, n, raw_wo_q8 == nullptr, musa_wo_perhead128_enabled(), 16);
#else
                const Q4Ph128Decision ph128{};
#endif
                const bool use_ph128 = ph128.use;
                void* const gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;
                float* const gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;
                herd::leapquant::leap_q4_gdn_raw_fp16_state_only_seqs4(
                    e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                    batch, strata::poly::fp(b.o_norm), gdn_out_fp32, gdn_out_q,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                    cfg.output_sigmoid, use_ph128);
                if (use_ph128) {
                    ph128.arm(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
                }
                e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                return;
            }
        }
    }
#endif

    float* proj = e->proj_;
    float* z = e->z_;
    float* alpha = e->alpha_;
    float* beta = e->beta_;
    int proj_stride = 0;
    const float* alpha_in = nullptr;
    const float* beta_in = nullptr;
    int gate_stride = 0;
    static const bool prof_gdn = [] {
        const char* v = std::getenv("HERD_MUSA_PROFILE_GDN");
        return v && v[0] == '1';
    }();
    static std::atomic<int> prof_gdn_cnt[17]{};
    bool do_pg = false;
    if (prof_gdn && (n == 4 || n == 8 || n == 16)) {
        cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(static_cast<cudaStream_t>(e->st_), &cstat) == cudaSuccess &&
            cstat == cudaStreamCaptureStatusNone) {
            do_pg = (prof_gdn_cnt[n].fetch_add(1, std::memory_order_relaxed) == 5);
        }
    }
    cudaEvent_t pgev[6]{};
    if (do_pg) {
        for (int k = 0; k < 6; ++k) (void)cudaEventCreate(&pgev[k]);
        (void)cudaEventRecord(pgev[0], static_cast<cudaStream_t>(e->st_));
    }
    if (packed_proj) {
        const strata::poly::Dev* ws[2] = {&b.wqkv_gate, &b.beta_alpha};
        float* ys[2] = {e->qkv_gate_, e->beta_alpha_};
        if (!e->lin_mixed(ws, ys, 2, n)) {
            e->lin(b.wqkv_gate, e->xn_, e->qkv_gate_, n, e->xq_);
            e->lin(b.beta_alpha, e->xn_, e->beta_alpha_, n, e->xq_);
        }
        if (do_pg) (void)cudaEventRecord(pgev[1], static_cast<cudaStream_t>(e->st_));
        proj = e->qkv_gate_;
        z = e->qkv_gate_ + e->conv_dim_;
        proj_stride = e->conv_dim_ + e->d_inner_;
        alpha_in = e->beta_alpha_ + e->v_heads_;
        beta_in = e->beta_alpha_;
        gate_stride = 2 * e->v_heads_;
    } else {
        if (b.wqkv_gate.p) {
            e->lin(b.wqkv_gate, e->xn_, e->qkv_gate_, n, e->xq_);
            if (n == 1) {
                proj = e->qkv_gate_;
                z = e->qkv_gate_ + e->conv_dim_;
            } else {
                strata::poly::q4_split_2d(e->qkv_gate_, e->proj_, e->z_, e->conv_dim_, e->d_inner_, n, e->st_);
            }
        } else {
            e->lin_pair(b.wqkv, b.wz, e->xn_, e->proj_, e->z_, n, e->xq_);
        }
        if (b.beta_alpha.p) {
            e->lin(b.beta_alpha, e->xn_, e->beta_alpha_, n, e->xq_);
            if (n == 1) {
                beta = e->beta_alpha_;
                alpha = e->beta_alpha_ + e->v_heads_;
            } else {
                strata::poly::q4_split_2d(e->beta_alpha_, e->beta_, e->alpha_, e->v_heads_, e->v_heads_, n, e->st_);
            }
        } else {
            e->lin_pair(b.alpha, b.beta, e->xn_, e->alpha_, e->beta_, n, e->xq_);
        }
    }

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
#endif

#if !defined(STRATA_GPU_METAL)
    if (chain_rows) {
        if (qwen4_quantized_gdn_blocks_verifier(e)) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 v2 chain verifier is incompatible with quantized GDN state\n");
            std::abort();
        }
        if (n != chain_rows) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 v2 plan has %d rows, forward has %d\n", chain_rows, n);
            std::abort();
        }
        const int layer = q4_gdn_layer_index(e, b);
        const std::size_t stride =
            herd::leapquant::leap_gdn_verify_bytes(VerifyBatch::kMax, e->v_heads_, e->conv_dim_) / sizeof(float);
        float* records = e->step_snap_ + stride * std::size_t(layer);
        if (n == graph_slots) {
            herd::leapquant::leap_gdn_verify_layer_device(graph_verifier + layer, graph_slots, records,
                proj, strata::poly::fp(b.conv), e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                strata::poly::fp(b.a), z, strata::poly::fp(b.o_norm), e->gated_,
                e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, cfg, wo_q8,
                proj_stride, alpha_in, beta_in, gate_stride);
        } else {
            auto* virtual_heads = reinterpret_cast<herd::leapquant::PackedHead*>(
                e->step_snap_ + stride * std::size_t(e->n_gdn_));
            herd::leapquant::leap_gdn_verify_layer_device_v2(graph_verifier + layer, graph_slots, records,
                virtual_heads, proj, strata::poly::fp(b.conv), e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                strata::poly::fp(b.a), z, strata::poly::fp(b.o_norm), e->gated_,
                e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, cfg, wo_q8,
                proj_stride, alpha_in, beta_in, gate_stride);
        }
        e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);
        return;
    }

    if (herd::batch_copy::in_cohort && herd::batch_copy::in_cohort(*e)) {
        if (qwen4_quantized_gdn_blocks_verifier(e)) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 cohort verifier is incompatible with quantized GDN state\n");
            std::abort();
        }
        if (graph_verifier) {
            const int layer = q4_gdn_layer_index(e, b);
            const std::size_t stride =
                herd::leapquant::leap_gdn_verify_bytes(e->opt_.batch, e->v_heads_, e->conv_dim_) / sizeof(float);
            herd::leapquant::leap_gdn_verify_layer_device(graph_verifier + layer, graph_slots,
                e->step_snap_ + stride * std::size_t(layer), proj, strata::poly::fp(b.conv),
                e->qkv_, alpha, beta, strata::poly::fp(b.dt), strata::poly::fp(b.a), z,
                strata::poly::fp(b.o_norm), e->gated_, e->v_heads_, e->k_heads_, e->rms_eps_,
                e->st_, cfg, wo_q8, proj_stride, alpha_in, beta_in, gate_stride);
            e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);
            return;
        }
        VerifyBatch batch{};
        for (int i = 0; i < n;) {
            const int seq = e->rows_of_[i].seq;
            const bool paired = i + 1 < n && e->rows_of_[i + 1].seq == seq;
            if (batch.n == VerifyBatch::kMax || (paired && i + 2 < n && e->rows_of_[i + 2].seq == seq)) {
                std::fprintf(stderr, "leapquant-v3: Qwen4 cohort verifier requires <= 8 slots and <= 1 draft/slot\n");
                std::abort();
            }
            batch.past[batch.n] = e->seq_state(seq, b.past);
            batch.state[batch.n] = e->seq_state(seq, b.s);
            if (paired) batch.offers |= 1u << batch.n;
            ++batch.n;
            i += 1 + paired;
        }
        const std::size_t stride = batch.offers
            ? herd::leapquant::leap_gdn_verify_bytes(e->opt_.batch, e->v_heads_, e->conv_dim_) / sizeof(float)
            : 0;
        float* workspace = batch.offers
            ? e->step_snap_ + stride * std::size_t(q4_gdn_layer_index(e, b))
            : nullptr;
        herd::leapquant::leap_gdn_verify_layer(batch, workspace, proj, strata::poly::fp(b.conv),
            e->qkv_, alpha, beta, strata::poly::fp(b.dt), strata::poly::fp(b.a), z,
            strata::poly::fp(b.o_norm), e->gated_, e->v_heads_, e->k_heads_, e->rms_eps_,
            e->st_, cfg, wo_q8, proj_stride, alpha_in, beta_in, gate_stride);
        e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);
        return;
    }
#endif

    if (e->rows_of_) {
        strata::poly::SeqStates conv, delta;
        for (int i = 0, m; i < n && conv.n < strata::poly::SeqStates::kMax; i += m) {
            const int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            float* snap = e->rows_of_[i].snap;
            conv.first[conv.n] = delta.first[delta.n] = i;
            conv.rows[conv.n] = delta.rows[delta.n] = m;
            conv.state[conv.n] = e->seq_state(seq, b.past);
            conv.snap[conv.n] = snap ? snap + (b.past - e->state_) : nullptr;
            delta.state[delta.n] = e->seq_state(seq, b.s);
            delta.snap[delta.n] = snap ? snap + (b.s - e->state_) : nullptr;
            ++conv.n; ++delta.n;
        }
        if (n <= strata::poly::SeqStates::kMax) {
            herd::leapquant::SeqBatch batch;
            batch.n = conv.n;
            std::copy(conv.first, conv.first + conv.n, batch.first);
            std::copy(conv.rows, conv.rows + conv.n, batch.rows);
            std::copy(delta.state, delta.state + delta.n, batch.state);
            std::copy(delta.snap, delta.snap + delta.n, batch.snap);
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
            if (raw_fp16) {
                void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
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
                const Q4Ph128Decision ph128{};
                const std::uint8_t* const d_parity = nullptr;
#endif
                const bool use_ph128 = ph128.use;
                if (packed_proj) {
                    void* const gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;
                    float* const gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;
                    if (do_pg) cudaEventRecord(pgev[2], static_cast<cudaStream_t>(e->st_));
                    herd::leapquant::leap_q4_gdn_raw_fp16_step_seqs_fused(
                        e->qkv_gate_, e->beta_alpha_, strata::poly::fp(b.conv), conv.state, conv.snap,
                        e->qkv_, e->alpha_, e->beta_, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                        batch, strata::poly::fp(b.o_norm), gdn_out_fp32,
                        e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                        cfg.output_sigmoid, gdn_out_q, use_ph128, d_parity);
                    if (do_pg) cudaEventRecord(pgev[3], static_cast<cudaStream_t>(e->st_));
#if defined(__MUSA_BUILD__)
                    if (use_ph128) {
                        ph128.arm(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
                    }
#endif
                } else {
                    strata::poly::conv4_silu_seqs(proj, conv, strata::poly::fp(b.conv), e->qkv_, e->conv_dim_, e->st_);
                    for (int s_idx = 0; s_idx < batch.n; ++s_idx) {
                        const int i = batch.first[s_idx];
                        const int m = batch.rows[s_idx];
                        const std::size_t c = std::size_t(i) * e->conv_dim_, h = std::size_t(i) * e->v_heads_,
                                           d = std::size_t(i) * e->d_inner_;
                        void* q8_s = raw_wo_q8
                            ? static_cast<void*>(static_cast<char*>(raw_wo_q8) + (d / 32) * 36)
                            : nullptr;
                        herd::leapquant::leap_gdn_raw_fp16_step(
                            e->qkv_ + c, alpha + h, beta + h, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                            batch.state[s_idx], z + d, strata::poly::fp(b.o_norm), e->gated_ + d,
                            e->s_dim_, e->v_heads_, e->k_heads_, m, e->rms_eps_, e->st_,
                            batch.snap[s_idx], 0u, batch.snap[s_idx] ? 1u : 0u, cfg.output_sigmoid, q8_s);
                    }
                }
                e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                if (do_pg) {
                    (void)cudaEventRecord(pgev[4], static_cast<cudaStream_t>(e->st_));
                    (void)cudaEventSynchronize(pgev[4]);
                    float t_proj=0, t_step=0, t_wo=0, t_tot=0;
                    (void)cudaEventElapsedTime(&t_proj, pgev[0], pgev[1]);
                    (void)cudaEventElapsedTime(&t_step, pgev[2], pgev[3]);
                    (void)cudaEventElapsedTime(&t_wo, pgev[3], pgev[4]);
                    (void)cudaEventElapsedTime(&t_tot, pgev[0], pgev[4]);
                    std::fprintf(stderr, "[herd-prof-gdn] n=%d seqs=%d raw_wo_q8=%d: tot=%.3fms (proj=%.3fms step_conv+rec=%.3fms wo=%.3fms)\n",
                                 n, batch.n, raw_wo_q8 != nullptr ? 1 : 0, t_tot, t_proj, t_step, t_wo);
                    for (int k = 0; k < 6; ++k) (void)cudaEventDestroy(pgev[k]);
                }
                return;
            }
#endif
            if (packed_proj) {
                herd::leapquant::leap_q4_gdn_step_seqs_fused(
                    e->qkv_gate_, e->beta_alpha_, strata::poly::fp(b.conv), conv.state, conv.snap,
                    e->qkv_, e->alpha_, e->beta_, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                    batch, strata::poly::fp(b.o_norm), e->gated_,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, cfg, wo_q8, need_repair);
            } else {
                strata::poly::conv4_silu_seqs(proj, conv, strata::poly::fp(b.conv), e->qkv_, e->conv_dim_, e->st_);
                herd::leapquant::leap_gdn_step_seqs(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                    strata::poly::fp(b.a), batch, z, strata::poly::fp(b.o_norm), e->gated_,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, cfg, wo_q8, need_repair);
            }
            e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);
            return;
        }
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
        if (raw_fp16 && packed_proj && n <= 16) {
            // Wave R5-B: Sequence-boundary chunked fused GDN (<= SeqStates::kMax rows per chunk,
            // never splitting a 2-row sequence) after a single 16-row packed lin_pair projection!
            void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
            const std::size_t qkv_gate_stride = std::size_t(e->conv_dim_ + e->d_inner_);
            const std::size_t beta_alpha_stride = std::size_t(2 * e->v_heads_);
            int row0 = 0;
            while (row0 < n) {
                strata::poly::SeqStates conv_c{};
                herd::leapquant::SeqBatch batch_c{};
                int chunk_rows = 0;
                int i = row0;
                while (i < n && conv_c.n < strata::poly::SeqStates::kMax) {
                    const int seq = e->rows_of_[i].seq;
                    const int m = (i + 1 < n && e->rows_of_[i + 1].seq == seq) ? 2 : 1;
                    if (chunk_rows > 0 && chunk_rows + m > strata::poly::SeqStates::kMax) break;
                    float* snap = e->rows_of_[i].snap;
                    conv_c.first[conv_c.n] = i - row0;
                    conv_c.rows[conv_c.n] = m;
                    conv_c.state[conv_c.n] = e->seq_state(seq, b.past);
                    conv_c.snap[conv_c.n] = snap ? snap + (b.past - e->state_) : nullptr;
                    batch_c.first[batch_c.n] = i - row0;
                    batch_c.rows[batch_c.n] = m;
                    batch_c.state[batch_c.n] = e->seq_state(seq, b.s);
                    batch_c.snap[batch_c.n] = snap ? snap + (b.s - e->state_) : nullptr;
                    ++conv_c.n;
                    ++batch_c.n;
                    chunk_rows += m;
                    i += m;
                }
                void* q8_c = raw_wo_q8
                    ? static_cast<void*>(static_cast<char*>(raw_wo_q8) +
                                         ((std::size_t(row0) * std::size_t(e->d_inner_)) / 32u) * 36u)
                    : nullptr;
                herd::leapquant::leap_q4_gdn_raw_fp16_step_seqs_fused(
                    e->qkv_gate_ + std::size_t(row0) * qkv_gate_stride,
                    e->beta_alpha_ + std::size_t(row0) * beta_alpha_stride,
                    strata::poly::fp(b.conv), conv_c.state, conv_c.snap,
                    e->qkv_ + std::size_t(row0) * std::size_t(e->conv_dim_),
                    e->alpha_ + std::size_t(row0) * std::size_t(e->v_heads_),
                    e->beta_ + std::size_t(row0) * std::size_t(e->v_heads_),
                    strata::poly::fp(b.dt), strata::poly::fp(b.a),
                    batch_c, strata::poly::fp(b.o_norm),
                    e->gated_ + std::size_t(row0) * std::size_t(e->d_inner_),
                    e->s_dim_, e->v_heads_, e->k_heads_, chunk_rows, e->rms_eps_, e->st_,
                    cfg.output_sigmoid, q8_c);
                row0 += chunk_rows;
            }
            e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
            return;
        }
#endif
        for (int i = 0, m; i < n; i += m) {
            const int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            float* snap = e->rows_of_[i].snap;
            const std::size_t c = std::size_t(i) * e->conv_dim_, h = std::size_t(i) * e->v_heads_,
                               d = std::size_t(i) * e->d_inner_;
            strata::poly::conv4_silu(proj + c, e->seq_state(seq, b.past), strata::poly::fp(b.conv),
                e->qkv_ + c, e->conv_dim_, m, e->st_,
                snap ? snap + (b.past - e->state_) : nullptr, e->rec_n_, snap ? 1u : 0u);
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
            if (raw_fp16) {
                herd::leapquant::leap_gdn_raw_fp16_step(
                    e->qkv_ + c, alpha + h, beta + h, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                    e->seq_state(seq, b.s), z + d, strata::poly::fp(b.o_norm), e->gated_ + d,
                    e->s_dim_, e->v_heads_, e->k_heads_, m, e->rms_eps_, e->st_,
                    snap ? snap + (b.s - e->state_) : nullptr, e->rec_n_, snap ? 1u : 0u,
                    cfg.output_sigmoid, nullptr);
                continue;
            }
#endif
            step(e->qkv_ + c, alpha + h, beta + h, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                e->seq_state(seq, b.s), z + d, strata::poly::fp(b.o_norm), e->gated_ + d,
                e->s_dim_, e->v_heads_, e->k_heads_, m, e->rms_eps_, e->st_,
                snap ? snap + (b.s - e->state_) : nullptr, e->rec_n_, snap ? 1u : 0u);
        }
        e->lin(b.wo, e->gated_, e->ao_, n);
        return;
    }

    strata::poly::conv4_silu(proj, cur_past, strata::poly::fp(b.conv), e->qkv_, e->conv_dim_, n, e->st_,
        snap_past, e->rec_n_, e->snap_bits_);
    if (n >= 32 && !e->snap_bits_ && !e->recording_) {
        const auto slot = acquire_q4_prefill_slot(e);
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
        if (raw_fp16) {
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
                herd::leapquant::leap_gdn_raw_fp16_to_fp32(cur_s, state_fp32, e->v_heads_, e->s_dim_, e->st_);
                herd::leapquant::leap_gdn_prefill_fp32(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                    strata::poly::fp(b.a), state_fp32, z, strata::poly::fp(b.o_norm), e->gated_,
                    e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, wy_ws, cfg.output_sigmoid);
                herd::leapquant::leap_gdn_fp32_to_raw_fp16(state_fp32, cur_s, e->v_heads_, e->s_dim_, e->st_);
            }
            e->lin(b.wo, e->gated_, e->ao_, n);
            return;
        }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (e->gdn_mma_.enabled() && strata::poly::gdn_mma_step_sigmoid) {
            auto* state_fp32 = static_cast<float*>(slot.ptr);
            herd::leapquant::leap_gdn_materialize(cur_s, state_fp32, e->v_heads_, e->s_dim_, e->st_);
            if (strata::poly::gdn_mma_step_sigmoid(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                    strata::poly::fp(b.a), state_fp32, z, strata::poly::fp(b.o_norm), e->gated_,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, false)) {
                herd::leapquant::leap_gdn_upgrade_from_fp32(state_fp32, cur_s, e->v_heads_, e->s_dim_, cfg, e->st_);
                e->lin(b.wo, e->gated_, e->ao_, n);
                return;
            }
        }
#endif
        herd::leapquant::leap_gdn_prefill_with_workspace(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
            strata::poly::fp(b.a), cur_s, z, strata::poly::fp(b.o_norm), e->gated_,
            e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, cfg, slot.ptr, slot.bytes);
        e->lin(b.wo, e->gated_, e->ao_, n);
    } else {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
        if (raw_fp16) {
            void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
            herd::leapquant::leap_gdn_raw_fp16_step(
                e->qkv_, alpha, beta, strata::poly::fp(b.dt), strata::poly::fp(b.a), cur_s,
                z, strata::poly::fp(b.o_norm), e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n,
                e->rms_eps_, e->st_, snap_s,
                e->rec_n_, e->snap_bits_, cfg.output_sigmoid, raw_wo_q8);
            e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
            return;
        }
#endif
        (void)raw_fp16;
        step(e->qkv_, alpha, beta, strata::poly::fp(b.dt), strata::poly::fp(b.a), cur_s,
            z, strata::poly::fp(b.o_norm), e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n,
            e->rms_eps_, e->st_, snap_s,
            e->rec_n_, e->snap_bits_, wo_q8);
        e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);
    }
}

void save(Qwen4* e, int il, std::int64_t pos, std::uint8_t* dst) {
    if (q4_bypass_to_upstream(e)) {
        save_orig(e, il, pos, dst);
        return;
    }
#if defined(STRATA_USE_HIP)
    if (!qwen4_cfg().enabled && !musa_gdn_raw_fp16_enabled(e) && !rocm_gdn_int8_ef_mp_env()) {
        save_orig(e, il, pos, dst);
        return;
    }
#endif
    const auto& b = e->blocks_[il];
    if (b.has_ple && b.ple_hist) {
        const std::size_t ple_n = std::size_t(e->ple_hist_len_) * e->hc_dim_;
        herd::leapquant::leap_gdn_d2h_async(dst + std::size_t(b.ple_hist - e->state_) * sizeof(float),
            b.ple_hist, ple_n * sizeof(float), e->st_);
        const int n_prev = e->ple_ngram_ - 1;
        std::int32_t prev[8];
        const auto& rg = e->ple_ring_[std::size_t(e->bound_)];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = pos >= s + 1 ? rg[std::size_t((pos - (s + 1)) & (Qwen4::kPleRing - 1))] : e->ple_eos_;
        std::memcpy(dst + e->state_n_ * sizeof(float) + e->ple_extra_off_, prev,
                    std::size_t(n_prev) * sizeof(std::int32_t));
    }
    if (b.past) {
        const std::size_t floats = q4_layer_gdn_floats(e);
        herd::leapquant::leap_gdn_d2h_async(dst + std::size_t(b.past - e->state_) * sizeof(float),
            b.past, floats * sizeof(float), e->st_);
    }
    if (!b.gdn && b.idx_block > 0 && b.idx_raw_ring) {
        auto* edst = dst + e->state_n_ * sizeof(float) + b.extra_off;
        const std::size_t row_b = std::size_t(e->idx_dim_) * sizeof(float);
        const int tail = int(pos % b.idx_block);
        std::memset(edst, 0, std::size_t(b.idx_block - 1) * row_b);
        for (int k = 0; k < tail; ++k) {
            const std::int64_t p = pos - tail + k;
            const int slot = int(p & (Qwen4::kIdxRawRing - 1));
            herd::leapquant::leap_gdn_d2h_async(edst + std::size_t(k) * row_b,
                b.idx_raw_ring + std::size_t(slot) * e->idx_dim_, row_b, e->st_);
        }
    }
    herd::leapquant::leap_gdn_stream_sync(e->st_);
}

template <class KeepFn>
void settle_q4_common(Qwen4& e, const int* slots, int count, std::uint32_t offers_or_mask,
                      std::uint32_t kept_or_mask, std::size_t stride, KeepFn&& keep_layers, bool v2) {
    if (!kept_or_mask) return;
    const std::size_t layer_floats = q4_layer_gdn_floats(&e);
    int gdn_idx = 0;
    for (int il = e.lo_; il < e.hi_;) {
        if (!e.runs(il) || !e.blocks_[size_t(il)].gdn) { ++il; continue; }
        const auto& first_b = e.blocks_[size_t(il)];
        const int first_gdn = gdn_idx;
        VerifyBatch batch{};
        batch.n = count;
        batch.offers = offers_or_mask;
        for (int i = 0; i < count; ++i) {
            batch.past[i] = e.seq_state(slots[i], first_b.past);
            batch.state[i] = e.seq_state(slots[i], first_b.s);
        }
        int layers = 0;
        const float* base_past = first_b.past;
        while (il < e.hi_) {
            if (!e.runs(il) || !e.blocks_[size_t(il)].gdn) { ++il; continue; }
            const auto& b = e.blocks_[size_t(il)];
            if (static_cast<std::size_t>(b.past - base_past) != std::size_t(layers) * layer_floats) break;
            ++layers;
            ++gdn_idx;
            ++il;
        }
        keep_layers(batch, e.step_snap_ + stride * std::size_t(first_gdn), layers, layer_floats);
    }

    if (e.has_ple_ && e.runs(e.ple_layer_)) {
        PleVerifyPlan ple{};
        ple.n = count;
        ple.offers = offers_or_mask;
        for (int i = 0; i < count; ++i) {
            ple.hist[i] = e.seq_state(slots[i], e.blocks_[size_t(e.ple_layer_)].ple_hist);
        }
        const float* ple_ws = e.step_snap_ + q4_ple_ws_offset(e, v2);
        herd::leapquant::leap_q4_ple_keep(ple, ple_ws, kept_or_mask, e.hc_dim_, e.ple_hist_len_, e.st_, v2);

        if (q4_ple_pending.engine == &e && q4_ple_pending.slots == count) {
            for (int i = 0; i < count; ++i) {
                const int kept_i = v2 ? int((kept_or_mask >> (2 * i)) & 3u)
                                      : int((kept_or_mask >> i) & 1u);
                const auto& ps = q4_ple_pending.slot[size_t(i)];
                if (ps.seq == slots[i] && kept_i > 0 && kept_i <= ps.drafts) {
                    for (int d = 0; d < kept_i; ++d) {
                        const std::int64_t p = ps.anchor_pos + 1 + d;
                        e.ple_ring_[size_t(ps.seq)][size_t(p & (Qwen4::kPleRing - 1))] = ps.tokens[d];
                    }
                }
            }
        }
        q4_ple_pending.engine = nullptr;
    }
}
} // namespace

namespace herd::leapquant {
#if defined(STRATA_USE_HIP)
bool rocm_gdn_quantized_state_active() {
    return rocm_gdn_raw_fp16_env() || rocm_gdn_int8_ef_mp_env();
}
#endif
extern "C" __attribute__((visibility("default"))) bool herd_leapquant_qwen4_uses_custom_gdn_state() noexcept {
#if defined(STRATA_USE_HIP)
    return qwen4_cfg().enabled || rocm_gdn_quantized_state_active();
#else
    return qwen4_cfg().enabled;
#endif
}
#if !defined(STRATA_GPU_METAL)
void prepare_batch_verifier(Qwen4& e, VerifyBatch* host, VerifyBatch* device,
                            const int* seqs, int slots, unsigned offers) {
    if (qwen4_quantized_gdn_blocks_verifier(&e)) {
        std::fprintf(stderr, "leapquant-v3: Qwen4 prepare_batch_verifier is incompatible with quantized GDN state\n");
        std::abort();
    }
    int gdn_idx = 0;
    for (int il = e.lo_; il < e.hi_; ++il) {
        const auto& b = e.blocks_[size_t(il)];
        if (!e.runs(il) || !b.gdn) continue;
        auto& batch = host[gdn_idx++];
        batch.n = slots;
        batch.offers = offers;
        for (int i = 0; i < slots; ++i) {
            batch.past[i] = e.seq_state(seqs[i], b.past);
            batch.state[i] = e.seq_state(seqs[i], b.s);
        }
    }
    int n_batches = e.n_gdn_;
    if (e.has_ple_ && e.runs(e.ple_layer_)) {
        auto* ple = reinterpret_cast<PleVerifyPlan*>(host + e.n_gdn_);
        *ple = PleVerifyPlan{};
        ple->n = slots;
        ple->offers = offers;
        for (int i = 0; i < slots; ++i)
            ple->hist[i] = e.seq_state(seqs[i], e.blocks_[size_t(e.ple_layer_)].ple_hist);
        ++n_batches;
    }
    strata::poly::copy2(host, device, n_batches * int(sizeof(VerifyBatch) / 4), nullptr, nullptr, 0, e.st_);
    detail::set_batch_verifier_state(device, slots, 0);
}

void prepare_batch_verifier_v2(Qwen4& e, VerifyBatch* host, VerifyBatch* device,
    const int* slots, int count, std::uint32_t offers_packed) {
    if (qwen4_quantized_gdn_blocks_verifier(&e)) {
        std::fprintf(stderr, "leapquant-v3: Qwen4 prepare_batch_verifier_v2 is incompatible with quantized GDN state\n");
        std::abort();
    }
    if (count < 1 || count > VerifyBatch::kMax || (offers_packed >> (2 * count)) ||
        e.opt_.batch < 2 || !e.step_snap_) {
        std::fprintf(stderr, "leapquant-v3: invalid Qwen4 v2 verifier arena or plan\n");
        std::abort();
    }
    const int offers = __builtin_popcount(offers_packed & 0x5555u) +
                       2 * __builtin_popcount(offers_packed & 0xaaaau);
    if (offers > VerifyBatch::kMax) {
        std::fprintf(stderr, "leapquant-v3: Qwen4 v2 plan exceeds eight drafts\n");
        std::abort();
    }
    prepare_batch_verifier(e, host, device, slots, count, offers_packed);
    detail::set_batch_verifier_state(device, count, count + offers);
}
#endif

void settle_batch_verifier(Qwen4& e, const int* slots, int count, unsigned offers, unsigned kept) {
    if (qwen4_quantized_gdn_blocks_verifier(&e)) {
        std::fprintf(stderr, "leapquant-v3: Qwen4 settle_batch_verifier is incompatible with quantized GDN state\n");
        std::abort();
    }
    const std::size_t stride = leap_gdn_verify_bytes(e.opt_.batch, e.v_heads_, e.conv_dim_) / sizeof(float);
    const auto cfg = qwen4_cfg();
    settle_q4_common(e, slots, count, offers, kept, stride,
        [&](const VerifyBatch& batch, const float* records, int layers, std::size_t layer_floats) {
            leap_gdn_verify_keep_layers(batch, records, kept, e.v_heads_, e.k_heads_, layers,
                                        layer_floats, stride, e.st_, cfg);
        }, false);
}

void settle_batch_verifier_v2(Qwen4& e, const int* slots, int count,
    std::uint32_t offers_packed, std::uint32_t kept_packed) {
    if (qwen4_quantized_gdn_blocks_verifier(&e)) {
        std::fprintf(stderr, "leapquant-v3: Qwen4 settle_batch_verifier_v2 is incompatible with quantized GDN state\n");
        std::abort();
    }
    if (!kept_packed) return;
    if (count < 1 || count > VerifyBatch::kMax || e.opt_.batch < 2 || !e.step_snap_) {
        std::fprintf(stderr, "leapquant-v3: invalid Qwen4 v2 verifier arena or slot count\n");
        std::abort();
    }
    const std::size_t stride = leap_gdn_verify_bytes(VerifyBatch::kMax, e.v_heads_, e.conv_dim_) / sizeof(float);
    const auto cfg = qwen4_cfg();
    settle_q4_common(e, slots, count, offers_packed, kept_packed, stride,
        [&](const VerifyBatch& batch, const float* records, int layers, std::size_t layer_floats) {
            leap_gdn_verify_keep_layers_v2(batch, records, kept_packed, e.v_heads_, e.k_heads_,
                                           layers, layer_floats, stride, e.st_, cfg);
        }, true);
}

void preflight_qwen4_seams() {
#if defined(STRATA_USE_HIP)
    (void)rocm_gdn_raw_fp16_env();
    (void)rocm_gdn_int8_ef_mp_env();
    (void)rocm_gdn_pf_chunk_env();
    (void)rocm_gdn_pf_strided_fuse_env();
    if (rocm_gdn_int8_ef_mp_env() && rocm_gdn_raw_fp16_env()) {
        std::fprintf(stderr,
                     "leapquant-v3: HERD_GDN_INT8_EF_MP=1 is incompatible with HERD_ROCM_GDN_RAW_FP16=1\n");
        std::abort();
    }
    if (rocm_gdn_int8_ef_mp_env() && musa_gdn_int8_state_enabled()) {
        std::fprintf(stderr,
                     "leapquant-v3: HERD_GDN_INT8_EF_MP=1 is incompatible with HERD_MUSA_GDN_INT8_STATE=1\n");
        std::abort();
    }
#endif
}

int install_qwen4_seams() {
    const bool leap_enabled = herd::leapquant::parse_config_from_env().enabled;
#if defined(STRATA_USE_HIP)
    const bool rocm_raw_fp16 = rocm_gdn_raw_fp16_env();
    const bool rocm_ef_mp = rocm_gdn_int8_ef_mp_env();
    const bool rocm_pf_chunk = rocm_gdn_pf_chunk_env();
    const bool rocm_pf_fuse = rocm_gdn_pf_strided_fuse_env();
    if (!leap_enabled && !rocm_raw_fp16 && !rocm_ef_mp && !rocm_pf_chunk && !rocm_pf_fuse) return 0;
#else
    if (!leap_enabled) return 0;
#endif
    struct Entry { const char* symbol; void* replacement; void** origin; };
    const Entry entries[] = {
        {"_ZNK6strata4poly5Qwen416recurrent_floatsEv", reinterpret_cast<void*>(&recurrent), reinterpret_cast<void**>(&rec_orig)},
        {"_ZN6strata4poly5Qwen43gdnERNS1_5BlockEi", reinterpret_cast<void*>(&gdn), reinterpret_cast<void**>(&gdn_orig)},
        {"_ZN6strata4poly5Qwen410save_layerEilPh", reinterpret_cast<void*>(&save), reinterpret_cast<void**>(&save_orig)},
        {"_ZN6strata4poly5Qwen411prepare_pleEPKiibb", reinterpret_cast<void*>(&prepare_ple_q4), reinterpret_cast<void**>(&prepare_ple_orig)},
        {"_ZN6strata4poly5Qwen43pleERNS1_5BlockEi", reinterpret_cast<void*>(&ple_q4), reinterpret_cast<void**>(&ple_orig)},
        {"_ZN6strata4poly5Qwen4D1Ev", reinterpret_cast<void*>(&q4_dtor), reinterpret_cast<void**>(&dtor_orig)},
    };
    for (const auto& entry : entries) {
        void* target = herd::resolve(entry.symbol);
        if (!target) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 symbol missing: %s\n", entry.symbol);
            std::abort();
        }
        if (!herd::add_for("leapquant-v3", entry.symbol, target, entry.replacement, entry.origin, nullptr)) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 seam registration failed\n");
            std::abort();
        }
    }
#if defined(__MUSA_BUILD__)
    g_q4_rec_pingpong_ready.store(true, std::memory_order_release);
#endif
#if defined(STRATA_USE_HIP)
    if (rocm_raw_fp16) {
        std::fprintf(stderr, "[herd] leapquant-v3: Qwen4 sigmoid GDN Raw-FP16 0-KL state active (%zu B/head)\n",
                     herd::leapquant::kRawFp16HeadFloats * sizeof(float));
    } else if (rocm_ef_mp) {
        std::fprintf(stderr, "[herd] leapquant-v3: Qwen4 GDN I4-EF state active (%zu B/row, %zu B/head)\n",
                     herd::leapquant::GdnI4EfRowLayout::kRowBytes,
                     herd::leapquant::GdnI4EfRowLayout::bytes_for_rows(
                         herd::leapquant::GdnI4EfRowLayout::kRowDim));
    } else if (!leap_enabled && (rocm_pf_chunk || rocm_pf_fuse)) {
        std::fprintf(stderr, "[herd] leapquant-v3: Qwen4 ROCm GDN prefill active (chunk=%d strided_fuse=%d)\n",
                     rocm_pf_chunk ? 1 : 0, rocm_pf_fuse ? 1 : 0);
    } else
#endif
    std::fprintf(stderr, "[herd] leapquant-v3: Qwen4 sigmoid GDN compact state active (+ batch verify, %zu B/head)\n",
                 herd::leapquant::kPackedHeadBytes);
    return int(std::size(entries)) + herd::qwen4_cache::register_allocator("leapquant-v3");
}
} // namespace herd::leapquant
