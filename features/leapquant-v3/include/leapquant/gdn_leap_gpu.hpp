#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly { class Qwen35; class Qwen4; }

namespace herd::leapquant {

// LQV8HEAD encodes Eq.7-smoothed residuals in aligned 16-key tiles. The
// smoothing factors belong to key rows, reduced across each slice of 32
// output rows. Each four-key group shares a scale. Signed nine-bit codes
// use a byte tile and a separate, compact sign plane.
inline constexpr std::uint64_t kPackMagic = 0x4C51563848454144ull;  // "LQV8HEAD"
inline constexpr int kHeadDim = 128;
inline constexpr int kMaxRank = 4;
inline constexpr int kDecodeSlices = 4;
inline constexpr int kDecodeRows = kHeadDim / kDecodeSlices;
inline constexpr int kMaxWindow = 16;
inline constexpr int kGroupDim = 4;
inline constexpr int kGroupsPerRow = kHeadDim / kGroupDim;

// Uncompressed native FP32 head state geometry (for materialize / upgrade_from_fp32).
inline constexpr std::size_t kFp32HeadFloats = std::size_t(kHeadDim) * std::size_t(kHeadDim);
inline constexpr std::size_t kFp32HeadBytes = kFp32HeadFloats * sizeof(float);

// FP16 bit pattern for a NaN, stored in the codec so a corrupt or non-finite
// input group is observable instead of being silently zeroed.
inline constexpr std::uint16_t kHalfNanBits = 0x7e00u;

struct alignas(8) PackedHeadHeader {
    std::uint64_t magic;
    std::uint32_t j_count;
    std::uint32_t rank;
};

struct PackedJournalEntry {
    std::uint16_t k[kHeadDim];  // FP16 normalized key
    std::uint16_t d[kHeadDim];  // FP16 journal delta; commit uses the FP32 current delta
};

// residual[j][i] holds the low byte of a signed nine-bit code.
// residual_sign[j][i / 16] holds its high bit at i % 16. group_scale[j][g] is the
// IEEE-754 half bit pattern for its group of adjacent keys. Reconstruction
// multiplies the code by the group scale and by the per-key smooth factor.
// A non-finite scale (kHalfNanBits) marks a group
// that received non-finite input; readers propagate NaN instead of clipping.
struct PackedHead {
    PackedHeadHeader hdr;
    std::uint8_t residual[kHeadDim][kHeadDim];
    std::uint16_t group_scale[kHeadDim][kGroupsPerRow];
    std::uint16_t smooth[kDecodeSlices][kHeadDim];
    float comp_u[kMaxRank][kHeadDim];
    float comp_v[kMaxRank][kHeadDim];
    // The Wth token is consumed directly by the boundary commit.
    PackedJournalEntry journal[kMaxWindow - 1];
    float decay[kMaxWindow - 1];
    std::uint16_t residual_sign[kHeadDim][kHeadDim / 16];  // one sign bit per nine-bit code
    std::uint32_t arrivals;  // CTA completion counter; zero between decode steps
};

inline constexpr std::size_t kPackedHeadBytes = sizeof(PackedHead);
inline constexpr std::size_t kPackedHeadFloats = kPackedHeadBytes / sizeof(float);

static_assert(sizeof(PackedHeadHeader) == 16, "PackedHeadHeader must be 16 bytes");
static_assert(sizeof(PackedJournalEntry) == 512, "PackedJournalEntry must be 512 bytes");
static_assert(sizeof(PackedHead::group_scale) == std::size_t(kHeadDim) * kGroupsPerRow * 2,
              "group_scale must be 2 bytes per (row, group)");
static_assert(offsetof(PackedHead, hdr) == 0, "hdr offset mismatch");
static_assert(offsetof(PackedHead, residual) == 16, "residual offset mismatch");
static_assert(offsetof(PackedHead, group_scale) == 16400, "group_scale offset mismatch");
static_assert(offsetof(PackedHead, journal) % 16 == 0, "journal keys must be vector aligned");
static_assert(kPackedHeadBytes == 39504, "PackedHead must retain its compact aligned stride");
static_assert(kPackedHeadBytes % 16 == 0, "PackedHead must be 16-byte aligned");
static_assert(kPackedHeadBytes <= kFp32HeadBytes, "PackedHead must fit inside native FP32 slot");

struct Config {
    bool enabled = false;
    int window = kMaxWindow;  // [1, kMaxWindow]
    int rank = kMaxRank;      // [0, kMaxRank]
    bool output_sigmoid = false; // Qwen4 uses sigmoid(z); Qwen35 uses z*sigmoid(z)
};

// Parse HERD_LEAP (unset/""/"0"/"off"/"none" => disabled; "1"/"on" => enabled; else fail-closed abort),
// plus optional HERD_LEAP_WINDOW ([1,16]) and HERD_LEAP_RANK ([0,4]).
Config parse_config_from_env();

// Mirrors strata::poly::SeqStates layout without requiring upstream headers.
struct SeqBatch {
    static constexpr int kMax = 32;
    int n = 0;
    int first[kMax] = {};
    int rows[kMax] = {};
    float* state[kMax] = {};
    float* snap[kMax] = {};
};

// Compact-stride compressed-state replacement for strata::poly::gdn_step (dim == 128).
// Each head slot occupies kPackedHeadFloats floats.  Zero-initialized slots
// upgrade in place to LQV8HEAD without reading past kPackedHeadFloats; non-zero slots
// lacking kPackMagic fail-closed by poisoning outputs with NaN.
void leap_gdn_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* s,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg,
    void* out_q8 = nullptr);

// Fused Qwen4 single-stream decode/verify path (n < 16): reads strided qkv_gate
// and beta_alpha directly, performs conv4+SiLU (updating past & snap_past),
// Q/K L2 norm, alpha/beta gates, compact PackedHead recurrence (updating state
// & snap_state), RMSNorm*o_norm*sigmoid(z), and optional Q8_1 quantization.
void leap_q4_gdn_decode_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* past,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    float* state,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_past,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg,
    bool need_repair = true);

// Compact-stride compressed-state replacement for strata::poly::gdn_step_seqs (dim == 128).
void leap_gdn_step_seqs(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg,
    void* out_q8 = nullptr,
    bool need_repair = true);

// Fused Qwen4 multi-sequence decode path (eliminates 2x q4_split_2d + conv4_silu_seqs):
// reads strided qkv_gate [rows][conv_dim + d_inner] and beta_alpha [rows][2 * n_head]
// directly, performs conv4+SiLU (updating past & optional past_snap), Q/K L2 norm,
// alpha/beta gates, compact PackedHead recurrence, RMSNorm*o_norm*sigmoid(z), and optional out_q8.
void leap_q4_gdn_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg,
    void* out_q8 = nullptr,
    bool need_repair = true);

// One verifier's slot order for all layers. Rows are packed in slot order:
// an anchor for every slot and a second row only for bits in offers.
struct VerifyBatch {
    static constexpr int kMax = 8;
    int n = 0;
    unsigned offers = 0;
    float* past[kMax] = {};   // [channels][3], in upstream conv4 order
    float* state[kMax] = {};  // [heads][kPackedHeadFloats]
};

// PLE conv_in history plan for Qwen4 batched speculative verification.
struct PleVerifyPlan {
    static constexpr int kMax = VerifyBatch::kMax;
    int n = 0;
    std::uint32_t offers = 0;
    float* hist[kMax] = {};
};
static_assert(sizeof(PleVerifyPlan) <= sizeof(VerifyBatch),
              "PleVerifyPlan must fit in a trailing VerifyBatch slot");

// A transaction reserves this many bytes per layer for max_offers (<= 8),
// not per live slot. Use channels = (2 * keys + heads) * kHeadDim.
// A 16-byte-aligned caller-owned arena holds one region per GDN layer. Do
// not reuse a region until its preceding transaction is settled on stream.
std::size_t leap_gdn_verify_bytes(int max_offers, int heads, int channels);

// Run conv4 + compact GDN for an entire layer. Anchors are committed in
// place; offered rows produce normal outputs but only stage their update.
// qkv, alpha and beta are mutable work arrays, as in leap_gdn_step_seqs.
// The workspace must fit popcount(batch.offers) records; null when none.
void leap_gdn_verify_layer(const VerifyBatch& batch, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8 = nullptr, int proj_stride = 0, const float* alpha_in = nullptr,
    const float* beta_in = nullptr, int gate_stride = 0);

// Graph variant: batch resides in device memory. Its pointers, offer mask and
// row offsets can change before replay; only the number of live slots is fixed.
void leap_gdn_verify_layer_device(const VerifyBatch* batch, int slots, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8 = nullptr, int proj_stride = 0, const float* alpha_in = nullptr,
    const float* beta_in = nullptr, int gate_stride = 0);

// Settle a layer using the same batch, workspace, stream and config as
// verify_layer. A bit in kept (a subset of offers) publishes row two.
// Reject/cancel/EOS after the anchor discard the staged row without touching
// live state. Capture and reuse graphs only with matching masks/pointers.
void leap_gdn_verify_keep(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, void* stream, const Config& cfg);

// Settle contiguous compact layers in one launch; pointers name the first layer.
void leap_gdn_verify_keep_layers(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, int layers, std::size_t layer_floats, std::size_t workspace_floats,
    void* stream, const Config& cfg);

// V2 reuses VerifyBatch's layout; offers is now a two-bit draft count per
// active slot. Slot rows stay contiguous (anchor first). Both the plan upload
// and layer launches are stream ordered; prepare before forward/capture and
// clear with the existing clear_batch_verifier() after forward. Draft counts
// are device inputs and do not specialize the captured kernel sequence.
void prepare_batch_verifier_v2(strata::poly::Qwen35&, VerifyBatch* host, VerifyBatch* device,
    const int* slots, int count, std::uint32_t offers_packed);
void settle_batch_verifier_v2(strata::poly::Qwen35&, const int* slots, int count,
    std::uint32_t offers_packed, std::uint32_t kept_packed);
void prepare_batch_verifier(strata::poly::Qwen4&, VerifyBatch* host, VerifyBatch* device,
    const int* slots, int count, unsigned offers);
void settle_batch_verifier(strata::poly::Qwen4&, const int* slots, int count,
    unsigned offers, unsigned kept);
void prepare_batch_verifier_v2(strata::poly::Qwen4&, VerifyBatch* host, VerifyBatch* device,
    const int* slots, int count, std::uint32_t offers_packed);
void settle_batch_verifier_v2(strata::poly::Qwen4&, const int* slots, int count,
    std::uint32_t offers_packed, std::uint32_t kept_packed);

// Full V2 arena for opt_.batch >= 2: eight deferred records per layer,
// followed by one reusable layer of four virtual slots.
std::size_t leap_gdn_verify_bytes_v2(int layers, int heads, int channels);

// `virtual_heads` points at the one-layer tail of the arena, and `workspace`
// at this layer's eight records. Device plans may change before graph replay
// as long as their slot count is unchanged. The value variant binds eager rows.
void leap_gdn_verify_layer_v2(const VerifyBatch& batch, float* workspace, PackedHead* virtual_heads,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8 = nullptr, int proj_stride = 0, const float* alpha_in = nullptr,
    const float* beta_in = nullptr, int gate_stride = 0);
void leap_gdn_verify_layer_device_v2(const VerifyBatch* batch, int slots, float* workspace,
    PackedHead* virtual_heads, const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8 = nullptr, int proj_stride = 0, const float* alpha_in = nullptr,
    const float* beta_in = nullptr, int gate_stride = 0);
void leap_gdn_verify_keep_layers_v2(const VerifyBatch& batch, const float* workspace, std::uint32_t kept_packed,
    int heads, int keys, int layers, std::size_t layer_floats, std::size_t workspace_floats,
    void* stream, const Config& cfg);

// Qwen4 PLE conv1d + residual for multi-slot speculative verification.
// Anchors commit in-place to hist[slot]; draft conv_in rows stage in ple_ws
// ([max_drafts][channels]) and only advance hist[slot] on leap_q4_ple_keep.
void leap_q4_ple_conv_res_verify(const PleVerifyPlan& plan, float* ple_ws,
    const float* conv_in, const float* gated, const float* w_conv, float* hidden,
    int channels, int conv_k, int dil, void* stream, bool v2);
void leap_q4_ple_conv_res_verify_device(const PleVerifyPlan* plan, int slots, float* ple_ws,
    const float* conv_in, const float* gated, const float* w_conv, float* hidden,
    int channels, int conv_k, int dil, void* stream, bool v2);
void leap_q4_ple_gate_norm_conv_verify(const PleVerifyPlan& plan, float* ple_ws,
    const float* ple_k, const float* ple_v, const float* w_nk, const float* w_nq, const float* w_nc,
    const float* w_conv, float* hidden, int n_embd, int hc, int conv_k, int dil, float eps, void* stream);
void leap_q4_ple_gate_norm_conv_verify_device(const PleVerifyPlan* plan, int slots, float* ple_ws,
    const float* ple_k, const float* ple_v, const float* w_nk, const float* w_nq, const float* w_nc,
    const float* w_conv, float* hidden, int n_embd, int hc, int conv_k, int dil, float eps, void* stream);
void leap_q4_ple_keep(const PleVerifyPlan& plan, const float* ple_ws, std::uint32_t kept_packed,
    int channels, int hist_len, void* stream, bool v2);

// Chunkwise WY prefill: FP32 through the full prompt block and a single
// compact encode at the boundary. The FP32 primitive uses caller-owned
// workspace and is capture-safe; the compact wrapper uses one shared buffer.
std::size_t leap_gdn_prefill_workspace_bytes(int heads);
std::size_t leap_gdn_prefill_state_workspace_bytes(int heads);
void* leap_gdn_alloc_prefill_workspace(int heads);
void leap_gdn_free_prefill_workspace(void* ptr) noexcept;
void leap_gdn_prefill_fp32(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                           float* state, const float* z, const float* o_norm, float* out,
                          int heads, int keys, int rows, float eps, void* stream, void* workspace,
                          bool output_sigmoid);
void leap_gdn_prefill_raw_fp16(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                               float* raw_fp16_state, float* fp32_state_scratch,
                               const float* z, const float* o_norm, float* out,
                               int heads, int keys, int rows, float eps, void* stream, void* workspace,
                               bool output_sigmoid);
void leap_gdn_prefill_with_workspace(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                                     float* compact, const float* z, const float* o_norm, float* out,
                                     int heads, int keys, int rows, float eps, void* stream, const Config& cfg,
                                     void* state_and_workspace, std::size_t bytes);
void leap_gdn_prefill(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                     float* compact, const float* z, const float* o_norm, float* out,
                     int heads, int keys, int rows, float eps, void* stream, const Config& cfg);

// Decompress compact [v_heads][kPackedHeadFloats] LQV8HEAD state into separate
// [v_heads][128][128] FP32 buffer dst_fp32.  src_compact and dst_fp32 must not alias.
void leap_gdn_materialize(
    const float* src_compact,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream);

// Compress full [v_heads][128][128] FP32 state src_fp32 into separate compact
// [v_heads][kPackedHeadFloats] LQV8HEAD buffer dst_compact.  src_fp32 and dst_compact
// must not alias.
void leap_gdn_upgrade_from_fp32(
    const float* src_fp32,
    float* dst_compact,
    int v_heads,
    int dim,
    const Config& cfg,
    void* stream);

// Wave K (Black Magic 1 + Road 2A) / Wave R1-B (ROCm HIP): Native Raw-FP16 32-CTA x 512T
// register-resident 0-LMEM GDN path (0-KL IEEE-754 binary16 state, 8192 floats = 32 KiB/head).
// Exposed unconditionally alongside leap_gdn_prefill_raw_fp16 so CUDA builds share the layout check.
constexpr std::size_t kRawFp16HeadFloats = kHeadDim * kHeadDim / 2;

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave X61: 128x128 INT8 + per-8 thread-private FP16 scale layout inside the 32 KiB/head slot
// ([0, 16384) int8_t matrix + [16384, 20480) 512x4 binary16 scales = 20480 B/head, -37.5% BW, 0-barrier).
constexpr std::size_t kInt8RowScaleOffset = kHeadDim * kHeadDim;
constexpr std::size_t kInt8Per8ScaleBytes = 512u * 4u * sizeof(unsigned short);
constexpr std::size_t kRawInt8HeadBytes = kInt8RowScaleOffset + kInt8Per8ScaleBytes;

void leap_gdn_raw_fp16_to_fp32(
    const float* src_fp16,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream);

#if defined(__MUSA_BUILD__)
void leap_gdn_raw_fp16_prewarm_barrier(int k_heads, void* stream = nullptr);
#endif

void leap_gdn_fp32_to_raw_fp16(
    const float* src_fp32,
    float* dst_fp16,
    int v_heads,
    int dim,
    void* stream);

void leap_gdn_int8_to_fp32(
    const float* src_int8,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream);

void leap_gdn_fp32_to_int8(
    const float* src_fp32,
    float* dst_int8,
    int v_heads,
    int dim,
    void* stream);

void leap_q4_gdn_raw_fp16_decode_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* past,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_past,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid);

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept;

void leap_q4_gdn_raw_fp16_state_only_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    bool write_ph128 = false);

void leap_q4_gdn_raw_fp16_state_only_r1(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    bool write_ph128 = false);

// Wave X94 (2B-1): Standalone FIXED_ROWS=2 raw-FP16 GDN state-only step emitting
// per-head amax[t * v_heads + h] alongside FP32 output (0-ULP, +0 B SMEM, 0 atomics).
void leap_q4_gdn_raw_fp16_state_only_hamax_r2(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* head_amax_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid);

// Wave M10-S4B: Multi-seq (seqs.n <= 4) raw-FP16 GDN state-only step with inline Q/K L2 norm
// (pairs with grouped-moe imma_mixed2_gdn_conv_gates_seqs4_rN_kernel, eliminating 30 conv launches/beat!).
void leap_q4_gdn_raw_fp16_state_only_seqs4(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128 = false);

// Wave R12-C: Multi-seq (seqs.n <= 8) raw-FP16 GDN state-only step with inline Q/K L2 norm
// (pairs with grouped-moe imma_mixed2_u4u8_prequant_gdn_conv_seqs8, eliminating 30 conv launches/step on b8_r16!).
void leap_q4_gdn_raw_fp16_state_only_seqs8(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128 = false);
#endif

#if defined(__MUSA_BUILD__)
// Wave X11-A: Zero-cold-record 4-Byte d_parity 2-Bank state ping-pong for packed_tiktok (0-ULP).
// Legacy 16-arg leap_q4_gdn_raw_fp16_state_only_seqs4 above remains strictly untouched.
void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128 = false);

// Wave X11-A: GPU0 1-layer PLE ple_hist 4-Byte d_parity 2-Bank ping-pong (keeps rec_n_ 3-state sync 0-ULP).
void leap_q4_ple_conv_res_seqs4_dparity(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    void* stream);

// Wave X20-B: 8-slot PLE ple_hist 4-byte d_parity 2-bank ping-pong for max_g in (4..8].
void leap_q4_ple_conv_res_seqs8_dparity(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    void* stream);

// Wave X93: Barrier-safe (.has_barrier=true) 0-ULP single-seq PLE conv_res (eliminates GPU0 node#18 SplitKick).
void leap_q4_ple_conv_res_bar_safe(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    float* hist,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    int rows,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps);

// Wave X96 (Campaign 3 Stage 2, O-24): Standalone sibling-tree (.has_barrier=true, 0-ULP)
// single-seq PLE conv_res kernel (conv_k=4, dil=3, rows in {3, 4}, parent = {-1, 0, 0[, 0]}).
void leap_q4_ple_conv_res_sibling_bar_safe(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    float* hist,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    int rows,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps);

// Wave X96 (Campaign 3 Stage 2, O-24): Standalone sibling-tree raw-FP16 GDN state-only step
// for FIXED_ROWS in {3, 4} (parent = {-1, 0, 0[, 0]}, SLC reload from snap_slot[0], +0 VGPR, +0 VRAM).
void leap_q4_gdn_raw_fp16_state_only_sibling_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid);

// Wave M10-Q3: Zero-atomic, zero-SLC-barrier 1-pass Split-V (V2=64x512T, V4=128x256T) GDN state kernel.
// Emits pre-scaled `o * o_norm * gate(z)` (1x exact expf, 0 redundant 64x z/expf in wo) plus 4x32-row
// partial sum-of-squares `ss_out[rows, v_heads, 4]` for scalar `inv_rms` scaling inside wo.
void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* ss_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    int v_splits);
#if defined(__MUSA_BUILD__)
// X102: two tokens, 32 heads of 128 values. Caller checks the scratch
// layout and the availability of the matching gated WO path before launch.
void leap_q4_gdn_raw_fp16_state_only_staged_r2(
    const float* qkv, const float* decay, const float* share, float* state,
    float* raw, float* squares, int k_heads, float eps, void* stream,
    float* snap_state, std::size_t snap_stride, unsigned snaps);

// Wave X100: Strict-equivalent 64x256T raw-FP16 head32 v-split producer for rows==2.
// Returns false without launching when disabled or ineligible. Emits unnormalized output plus
// ss_out[rows, v_heads, 4] for the exact gdn-scale wo consumer.
bool leap_q4_gdn_raw_fp16_state_only_vsplit2_256_r2(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* ss_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid);
#endif
#endif

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    bool output_sigmoid,
    void* out_q8 = nullptr,
    bool write_ph128 = false,
    const std::uint8_t* d_parity = nullptr);

void leap_gdn_raw_fp16_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* state_fp16,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    void* out_q8 = nullptr);
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
struct GdnI4EfRowLayout {
    static constexpr int kRowDim = 128;
    static constexpr std::size_t kStateQBytes = 128;  // 8 x uint4 (int8)
    static constexpr std::size_t kErrFbBytes = 64;    // 8 x uint2 (int4 EF)
    static constexpr std::size_t kScaleBytes = 4;     // float
    static constexpr std::size_t kRowBytes = kStateQBytes + kErrFbBytes + kScaleBytes;  // 196
    static constexpr std::size_t bytes_for_rows(std::size_t n_rows) noexcept {
        return n_rows * kRowBytes;
    }
};

// Wide16 per-row-128 I4_EF GDN state update (196 B/row: 128B i8 + 64B i4 EF + 4B fp32 scale).
// Retired experimental opt-in (priv=0, lds=0 on gfx1030).
void leap_gdn_i4ef_r128_step(
    void* state_q_i8_w16,
    void* err_fb_i4_w8,
    float* row_scales,
    const float* upd_fp32,
    float decay,
    int n_rows,
    void* stream = nullptr);

// Conversion helpers between [heads][128][128] FP32 state and the packed
// per-row I4-EF state layout (196 B/row).  Used for prefill and batched rows,
// where the WY recurrence runs on the FP32 scratch state.
void leap_gdn_i4ef_to_fp32(
    const void* src_i4ef,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream = nullptr);

void leap_gdn_fp32_to_i4ef(
    const float* src_fp32,
    void* dst_i4ef,
    int v_heads,
    int dim,
    void* stream = nullptr);
#endif

// Spinlock-guarded one-layer FP32 device buffer with a fixed WY coefficient tail.
// A graph using the FP32 matrix can pin the base address for replay.
bool leap_gdn_stream_is_capturing(void* stream);
float* leap_gdn_fp32_scratch_acquire(int v_heads, int dim, void* stream = nullptr);
void leap_gdn_fp32_scratch_release(void* stream);

// Stream-ordered Device-to-Host memcpy helper (keeps seams.cpp free of HIP headers).
void leap_gdn_d2h_async(void* dst_host, const void* src_dev, std::size_t bytes, void* stream);

// Block until the stream completes; fail-closed if called while the stream is capturing
// (HIP graph capture forbids synchronization). Exists so seams.cpp stays HIP-header free.
void leap_gdn_stream_sync(void* stream);

}  // namespace herd::leapquant
