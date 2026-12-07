#pragma once

#include "attention_gpu.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace strata::poly { class Engine; }

namespace herd::vmm { class VmmBlock; }

namespace herd::hachi {

// Native four-argument Engine::step already calls this through its seam.
// A replacement step must call it once before building or replaying graph keys.
void prepare_batch_step(strata::poly::Engine& engine, const int* slots, int count, const int32_t* guesses);
void prepare_batch_step_v2(strata::poly::Engine& engine, const int* slots, int count, uint32_t offers_packed);
bool multi_draft_active_v2(const strata::poly::Engine& engine);

// Runtime configuration for GPU HachiWare V5 (Shao et al., EMNLP 2026) structural
// KV compression inside the single Softmax KV owner (features/turboquant-kv).
//   - SCB head (scb_head): middle history [sink, seal_end - recent) is column-centered
//     (d_mu_k[256], d_mu_v[256], +2 KiB/layer) and projected in the whitened top-r
//     Gram eigenspace (only the NoPE suffix for K) into symmetric per-row
//     INT8 factors (A_K_q, A_K_scale, B_K) and (A_V_q, A_V_scale, B_V) with independent
//     K/V ranks (scb_rank_k, scb_rank_v <= 256), where B = V * col_scale and A has
//     unit-RMS columns across all r dimensions. The post-RoPE prefix has its own
//    separate plane and never enters the eigensolve.
//     Setting scb_head == -1 disables SCB cleanly (for EB-only ablation).
//   - EB head (eb_head): middle history rows are scored by tiled strict-causal
//     observation-window softmax (sum across observations of max within each GQA
//     group, followed by 5-tap AvgPool1d) when rotated queries are supplied, or by
//     static KV energy fallback otherwise. Selected rows are physically gathered into
//     compact self-contained EB arrays, decoupling [0, seal_end) from original KV planes
//     so callers can VMM hole-punch 2 MiB chunks from chunk 0 immediately upon sealing.
//     Setting eb_head == -1 disables EB cleanly (for SCB-only ablation).
//   - Runtime routing-control (auto_route): with both heads enabled, compares
//     relative regrets from SCB explained variance and EB retained score mass.
//     This is not the paper's offline semantic calibration (design §7.1–7.2).
//   - Exact sink [0, sink) and exact recent [sink + mid_len, seal_end) are copied into
//     self-contained d_exact_* buffers; post-seal tail [seal_end, vis) is read live.
//
// Pure C++ header: intentionally carries no HIP headers and passes stream as void*
// so pure C++ translation units (such as seams.cpp) can include it directly.
struct Config {
    bool enabled = false;
    int min_seal_keys = 512;
    int sink = 64;
    int recent = 128;
    int scb_rank_k = 80;
    int scb_rank_v = 96;
    // Zero uses observation-gated 30–50% retention (50% without observations).
    // Positive ratios are explicit and bypass adaptation.
    float eb_keep_ratio = 0.0f;
    int scb_head = 0;
    int eb_head = 1;
    // Runtime per-layer routing-control. Default false for programmatic callers
    // and fixed-head unit tests; parse_config_from_env() sets it to true when
    // HERD_HACHI_AUTO_ROUTE is unset and both HERD_HACHI_SCB_HEAD and HERD_HACHI_EB_HEAD
    // are unset, or honors explicit HERD_HACHI_AUTO_ROUTE=0|1.
    bool auto_route = false;
};

// Model RoPE geometry. K and Q already carry positional rotation.
// theta_scale remains part of the caller ABI and geometry compatibility check.
struct RoPEParams {
    int n_rot = 0;
    float theta_scale = 0.0f;

    static RoPEParams from_freq_base(int n_rot_in, float freq_base) noexcept {
        RoPEParams rp;
        rp.n_rot = n_rot_in;
        rp.theta_scale = (n_rot_in > 0 && freq_base > 0.0f)
                             ? std::pow(freq_base, -2.0f / float(n_rot_in))
                             : 0.0f;
        return rp;
    }

    constexpr bool active() const noexcept {
        return n_rot > 0 && n_rot <= 256 && (n_rot & 1) == 0 &&
               theta_scale > 0.0f && theta_scale < 1.0f;
    }
};

inline constexpr bool rope_params_active(const RoPEParams& rp) noexcept {
    return rp.active();
}

// Parses HERD_HACHI (unset/""/"0"/"off"/"none" => disabled; "1"/"on" => enabled;
// any other value => fail-closed abort) and optional overrides:
//   HERD_HACHI_MIN_KEYS   (>= 128)
//   HERD_HACHI_RANK       (1..256; backward-compatible override for both K and V ranks)
//   HERD_HACHI_RANK_K     (1..256; overrides scb_rank_k)
//   HERD_HACHI_RANK_V     (1..256; overrides scb_rank_v)
//   HERD_HACHI_SINK       (>= 0)
//   HERD_HACHI_RECENT     (>= 16)
//   HERD_HACHI_EB_KEEP    ((0, 1]; otherwise uses observation-gated retention)
//   HERD_HACHI_EB_RATIO   (legacy name for HERD_HACHI_EB_KEEP)
//   HERD_HACHI_SCB_HEAD   (-1..1; -1 disables SCB)
//   HERD_HACHI_EB_HEAD    (-1..1; -1 disables EB)
//   HERD_HACHI_AUTO_ROUTE (0/off/none or 1/on; when unset, true iff both HEAD envs unset)
Config parse_config_from_env();

// Byte stride of the mixed-precision post-RoPE prefix.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int rope_code_bytes(int dims) noexcept { return (dims / 128) * 64 + dims % 128; }

// SCB rows are packed in panels of 32: [panel][rank word][row][byte].
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr size_t factor_code_offset(int row, int rank, int dim) noexcept {
    return ((size_t(row / 32) * ((rank + 3) / 4) + dim / 4) * 32 + row % 32) * 4 + dim % 4;
}
constexpr size_t factor_code_bytes(int rows, int rank) noexcept {
    return ((size_t(rows) + 31) / 32) * ((rank + 3) / 4) * 128;
}

constexpr size_t rope_payload_bytes(int rows, int dims) noexcept {
    return dims == 64 ? factor_code_bytes(rows, dims) : size_t(rows) * rope_code_bytes(dims);
}

struct DecodeWorkspace;

struct LayerState {
    // Batched immutable banks are views into one slot allocation. Copying a
    // sequence shares its LayerStates, and the last layer releases the slab.
    std::shared_ptr<vmm::VmmBlock> slab;
    bool sealed = false;
    int64_t seal_end = 0;
    int64_t initial_seal_end = 0;  // immutable graph split geometry
    int sink = 0;
    int mid_len = 0;
    int scb_rank_k = 0;
    int scb_rank_v = 0;
    int scb_head = 0;
    int eb_head = 1;
    int eb_kept = 0;
    int exact_recent = 0;
    herd::turbo3::KvCodec codec = herd::turbo3::KvCodec::kSaw4K4V;

    // V5 diagnostics (recorded by seal_layer for trace logging).
    float ev_k = 0.0f;
    float ev_v = 0.0f;
    float eb_mass = 0.0f;
    float eb_mass_scb_head = 0.0f;
    float eb_mass_eb_head = 0.0f;
    int rope_n_rot = 0;
    float rope_theta_scale = 0.0f;

    // High-water capacities (preserved across reset() for HIP Graph replay safety).
    int cap_mid = 0;
    int cap_rank_k = 0;
    int cap_rank_v = 0;
    int cap_eb = 0;
    int cap_exact = 0;
    int eb_k_code_stride = 0;       // bytes per kept row (single EB head)
    int eb_k_scale_stride = 0;      // uint16_t count per kept row (single EB head)
    int eb_v_block_stride = 0;      // bytes per kept row (single EB head)
    int eb_v_scale_stride = 0;      // uint16_t count per kept row (single EB head)
    int cap_eb_k_code_stride = 0;
    int cap_eb_k_scale_stride = 0;
    int cap_eb_v_block_stride = 0;
    int cap_eb_v_scale_stride = 0;
    int exact_k_code_stride = 0;    // bytes per full row (all kv_heads) for sink+recent
    int exact_k_scale_stride = 0;   // uint16_t count per full row (all kv_heads)
    int exact_v_block_stride = 0;   // bytes per full row (all kv_heads)
    int exact_v_scale_stride = 0;   // uint16_t count per full row (all kv_heads)
    int cap_exact_k_code_stride = 0;
    int cap_exact_k_scale_stride = 0;
    int cap_exact_v_block_stride = 0;
    int cap_exact_v_scale_stride = 0;

    // Compact whitened INT8 SCB buffers (1 B/elem + 2 B FP16 scale per mid row).
    // d_vk / d_vv store scaled right bases B = V * col_scale; d_ak_q / d_av_q store
    // unit-RMS whitened INT8 projections A = (X - mu) * V / col_scale.
    float* d_vk = nullptr;           // [(256 - rope_n_rot) * scb_rank_k], row-major [d][r]
    float* d_vv = nullptr;           // [256 * scb_rank_v], row-major [d][r]
    int8_t* d_ak_q = nullptr;        // INT8 [mid_len * scb_rank_k], panel-major
    uint16_t* d_ak_scale = nullptr;  // FP16 [mid_len]
    int8_t* d_av_q = nullptr;        // INT8 [mid_len * scb_rank_v], panel-major
    uint16_t* d_av_scale = nullptr;  // FP16 [mid_len]
    // FP32[256] each. The NoPE mean occupies the first (256 - rope_n_rot)
    // K entries; the remaining entries are seal-time finite-input checks.
    float* d_mu_k = nullptr;
    float* d_mu_v = nullptr;

    // Self-contained compact EB buffers (ONLY eb_kept rows of the single eb_head).
    int32_t* d_eb_rows = nullptr;      // [eb_kept] sorted physical row indices in [sink, sink + mid_len)
    uint8_t* d_eb_k_codes = nullptr;   // [eb_kept * eb_k_code_stride]
    uint16_t* d_eb_k_scales = nullptr; // [eb_kept * eb_k_scale_stride] (nullptr if stride == 0)
    uint8_t* d_eb_v_blocks = nullptr;  // [eb_kept * eb_v_block_stride]
    uint16_t* d_eb_v_scales = nullptr; // [eb_kept * eb_v_scale_stride] (nullptr if stride == 0)

    // Self-contained exact sink [0, sink) + recent [sink + mid_len, seal_end) buffers (~101 KiB/layer).
    uint8_t* d_exact_k_codes = nullptr;
    uint16_t* d_exact_k_scales = nullptr;
    uint8_t* d_exact_v_blocks = nullptr;
    uint16_t* d_exact_v_scales = nullptr;

    // Transient partials leased from the bounded decode pool and shared by layers
    // sealed on the same device/stream. Retained across reset for graph replay.
    std::shared_ptr<DecodeWorkspace> decode_workspace;
    int* d_seal_end = nullptr;    // stream-ordered cutoff for recorded decodes

    // Post-RoPE SCB K prefix: complete 128-wide groups use packed nibbles
    // (retaining original bytes and frame for SAW); a partial group uses INT8
    // in the original coordinates. Each group has one FP16 scale.
    uint8_t* d_rope_codes = nullptr;
    uint16_t* d_rope_scales = nullptr;
    int cap_rope_dims = 0;

    LayerState() = default;
    ~LayerState();
    LayerState(const LayerState&) = delete;
    LayerState& operator=(const LayerState&) = delete;
    LayerState(LayerState&& other) noexcept;
    LayerState& operator=(LayerState&& other) noexcept;

    // Exact live GPU bytes for persistent KV, excluding shared decode scratch.
    size_t allocated_bytes() const;
    // Bytes in this stream's shared slice (not a per-layer allocation), or zero.
    size_t decode_workspace_bytes() const noexcept;
    // Marks sealed metadata invalid while preserving allocated GPU buffers for reuse
    // (HIP Graph capture/replay safe: never calls hipFree).
    void reset();
    // Reopen only an exact-recent suffix; the prefix, pointers, and graph
    // split geometry are unchanged. Must run on the decode stream.
    void rewind_recent(int64_t pos, void* stream);
    // Frees all device allocations and resets metadata and capacities.
    void release();
};

// An unsuccessful seal may be retried at a later complete BO frontier only
// if the physical VRAM admission check declined it.
enum class SealDecline { Other, VramBudget };

struct SealRetry {
    int64_t next_end = 0;
    bool ready(int64_t end) const noexcept { return end >= next_end; }
};

// First exclusive row count that wholly covers one more backing object.
constexpr size_t next_punch_boundary(size_t seal_end, size_t row_bytes, size_t bo_bytes) {
    const size_t byte_boundary = (seal_end * row_bytes / bo_bytes + 1) * bo_bytes;
    return byte_boundary / row_bytes + (byte_boundary % row_bytes != 0);
}

// Seals middle history [cfg.sink, seal_end - cfg.recent) of one Full-Attention layer
// across all 3 supported KV layouts (kSaw4K4V v2, kTurbo4K3V, kTurbo3V).
// When obs_q_rot != nullptr && obs_q_count > 0, obs_q_rot holds rotated observation
// queries in cache K domain with shape [obs_q_count, heads, dim], enabling strict-causal
// observation-window EB scoring (max across GQA, sum across observations, and 5-tap AvgPool1d).
// obs_pos_start < 0 defaults to int(seal_end) - min(obs_q_count, 16).
// rope_params (default inactive) enables Split-RoPE K storage when active.
bool seal_layer(LayerState& st, const int8_t* k_codes, const uint16_t* k_scales,
                const unsigned char* v_blocks, const uint16_t* v_scales,
                int dim, int kv_heads, int64_t seal_end,
                herd::turbo3::KvCodec codec, const Config& cfg, void* stream,
                const float* obs_q_rot = nullptr, int obs_q_count = 0,
                int heads = 16, float scale = 0.0625f,
                const RoPEParams& rope_params = RoPEParams{},
                int obs_pos_start = -1, SealDecline* declined = nullptr, size_t graph_tail_rows = 4096);

struct SealInput {
    LayerState* state;
    const int8_t* k;
    const uint16_t* ks;
    const unsigned char* v;
    const uint16_t* vs;
    RoPEParams rope;
    const float* obs;
    int obs_count, obs_start;
    SealDecline declined = SealDecline::Other;
    bool succeeded = false;
    size_t graph_tail_rows = 4096;
};

struct SealSlot {
    SealInput* inputs;
    size_t count;
    int64_t end;
};

// Owner-stream exclusive. The feature keeps one set per engine; callers
// without an engine can let seal_cohort create a set for the call.
class SealProjectionStreams {
public:
    static constexpr unsigned lanes = 4;
    SealProjectionStreams() = default;
    ~SealProjectionStreams();
    SealProjectionStreams(const SealProjectionStreams&) = delete;
    SealProjectionStreams& operator=(const SealProjectionStreams&) = delete;

    void reserve(unsigned count);
    void* stream(unsigned lane) const { return streams_[lane - 1]; }
    void join(void* owner, unsigned pending);

private:
    std::array<void*, lanes - 1> streams_{};
    std::array<void*, lanes - 1> done_{};
};

// Finish reading each slot's dense backing before retire can unmap it. Scratch
// is borrowed only until return and must not alias KV or observations.
using SealRetire = void (*)(void*, size_t slot, size_t slab_bytes);
void seal_cohort(const SealSlot* slots, size_t count, int dim, int kv_heads,
                 turbo3::KvCodec codec, const Config& cfg, void* stream, int heads,
                 float scale, SealRetire retire, void* context,
                 float* scratch = nullptr, size_t scratch_floats = 0,
                 SealProjectionStreams* projection = nullptr, bool use_vmm = true);

// Single-slot entry used by VMM quality and lifetime tests.
size_t seal_slot(SealInput* inputs, size_t count, int dim, int kv_heads, int64_t end,
                 turbo3::KvCodec codec, const Config& cfg, void* stream, int heads, float scale);

// Decodes tokens rows of attention using the sealed SCB/EB state merged with exact
// sink [0, sink) and exact recent/tail [sink + mid_len, vis).
// Supports both host pos (at == nullptr) and device-resident recorded position
// (at != nullptr, HIP Graph capture/replay safe).
// For up to eight query tokens and eight query heads per KV head, Split-K
// shares each cache scan across the group. Capture and replay on the owning
// seal stream and serialize submissions there, as for shared KV writes. Other
// streams and layers without a scratch lease use the one-CTA-per-query path.
// Split-K launch sizing is fixed by the seal, not by whether the frontier
// comes from the host or the device. At the same frontier, eager and captured
// submissions on the owning stream use the same reduction tree.
// Query must already be in the cache's K domain (128-pt Rademacher WHT rotated for
// SAW v2 and Turbo4K3V, unrotated for Q8/Turbo3V), matching attend_split_k_decode().
// Both Q and cached K already carry the model's positional RoPE. Decode never
// applies a position-dependent rotation.
// Sealed RoPE geometry is stored in LayerState (rope_params is accepted for signature
// symmetry and validated if active).
bool decode_layer(const LayerState& st, const float* query,
                  const int8_t* k_codes, const uint16_t* k_scales,
                  const unsigned char* v_blocks, const uint16_t* v_scales,
                  float* output, int dim, int heads, int kv_heads,
                  int64_t pos, int tokens, bool whole, float scale,
                  const long long* at, int max_keys,
                  herd::turbo3::KvCodec codec, void* stream,
                  const RoPEParams& rope_params = RoPEParams{});

struct DecodeSlot {
    const LayerState* seal;
    turbo3::Turbo3SeqsRow rows;
};

// Group independent causal rows in one prepare/scan/merge on the owning stream.
// Scratch can reuse dense attention's score arena after its merge. Returns false
// before dispatch when the seal or scratch cannot use the grouped fast path.
bool decode_slots(const DecodeSlot* slots, int count, float* scratch, size_t scratch_floats,
                  float scale, void* stream);

// The grouped decode plan is filled on host and read by graph nodes through
// a stable device address. A zero rank denotes an unused row in a mixed cohort.
struct SkinnySources {
    const int8_t* k;
    const uint16_t* ks;
    const unsigned char* v;
    const uint16_t* vs;
};
struct SkinnySlot {
    SkinnySources live, exact, eb;
    const float* query;
    float* output;
    const long long* at;
    int room, delta, rank, sink, mid, scb, eb_head, kept;
    const int* cutoff;
    const int32_t* eb_rows;
    const float* vk;
    const float* vv;
    const float* mu_k;
    const float* mu_v;
    const int8_t* ak;
    const int8_t* av;
    const uint8_t* rope;
    const uint16_t* aks;
    const uint16_t* avs;
    const uint16_t* rs;
    float* exact_out;
    float* factor_out;
    float* prepared;
    float* exact_query;
    int exact_splits, compact_splits, factor_splits;
};
struct SkinnyCohort { SkinnySlot row[turbo3::Turbo3Seqs::kMax]; };
struct SkinnyLaunch {
    int splits[3] = {};
};
bool plan_decode_slots(const DecodeSlot* slots, int count, float* scratch, size_t scratch_floats,
                       void* stream, SkinnyCohort& cohort, SkinnyLaunch& launch, int& queries);
void decode_slots_device(const SkinnyCohort* cohort, int queries, SkinnyLaunch launch,
                         float scale, void* stream);

// True when the compact middle is self-contained for both physical heads.
inline bool can_safely_punch(const LayerState& st, int kv_heads) noexcept {
    const bool scb_enabled = st.scb_rank_v > 0 && (st.scb_rank_k > 0 || st.rope_n_rot == 256) &&
                             st.scb_head >= 0 && st.scb_head < kv_heads;
    const bool eb_enabled = st.eb_kept > 0 && st.eb_head >= 0 && st.eb_head < kv_heads;
    return st.sealed && st.mid_len > 0 && scb_enabled && eb_enabled &&
           kv_heads == 2 && st.scb_head != st.eb_head;
}

// Writes only [map_begin, map_end) in the already-mapped original KV planes.
// Exact sink/recent and retained EB are copied verbatim; SCB rows are
// reconstructed and re-encoded. When EB dropped rows, middle ranges are
// rejected before writing: dense attention has no per-head absence mask.
// Uncompressed heads are not written in the middle; target planes are not read.
bool unseal_layer(const LayerState& st, void* k_codes_mut, uint16_t* k_scales_mut,
                  unsigned char* v_blocks_mut, uint16_t* v_scales_mut,
                  int dim, int kv_heads, herd::turbo3::KvCodec codec,
                  size_t map_begin, size_t map_end, void* stream,
                  const RoPEParams& rope_params = RoPEParams{});

// Diagnostic / unit-test helpers exposing the exact 128-pt Rademacher WHT pair
// (T_fwd = (1/sqrt(128)) * D_s2 * H_128 * D_s1, T_inv = T_fwd^T) on [rows, 256] FP32.
void wht_forward_256(float* x, int rows, void* stream);
void wht_inverse_256(float* x, int rows, void* stream);

}  // namespace herd::hachi
