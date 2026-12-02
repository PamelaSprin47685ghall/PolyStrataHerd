#pragma once

#include "attention_gpu.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace herd::hachi {

// Runtime configuration for GPU HachiWare V5 (Shao et al., EMNLP 2026) structural
// KV compression inside the single Softmax KV owner (features/turboquant-kv).
//   - SCB head (scb_head): middle history [sink, seal_end - recent) is column-centered
//     (d_mu_k[256], d_mu_v[256], +2 KiB/layer) and projected in the whitened top-r
//     Gram eigenspace (optionally Pre-RoPE on [0..n_rot) for K) into symmetric per-row
//     INT8 factors (A_K_q, A_K_scale, B_K) and (A_V_q, A_V_scale, B_V) with independent
//     K/V ranks (scb_rank_k, scb_rank_v <= 256), where B = V * col_scale and A has
//     unit-RMS columns across all r dimensions.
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
    float eb_keep_ratio = 0.50f;
    int scb_head = 0;
    int eb_head = 1;
    // Runtime per-layer routing-control. Default false for programmatic callers
    // and fixed-head unit tests; parse_config_from_env() sets it to true when
    // HERD_HACHI_AUTO_ROUTE is unset and both HERD_HACHI_SCB_HEAD and HERD_HACHI_EB_HEAD
    // are unset, or honors explicit HERD_HACHI_AUTO_ROUTE=0|1.
    bool auto_route = false;
};

// Pre-RoPE SVD geometry. Upstream Qwen35 exposes `int n_rot_` and
// `float theta_scale_ = powf(rope.freq_base, -2.0f / n_rot_)` (no freq_base /
// freq_scale / yarn fields on Qwen35; multi-axis is detected via axes != nullptr).
// Active iff n_rot > 0 && n_rot <= 256 && (n_rot % 2 == 0) && theta_scale > 0 &&
// theta_scale < 1. Neox pairing is (j, j + n_rot/2), j in [0, n_rot/2),
// turn = p * theta_scale^j; forward y[j] = x0*cos - x1*sin,
// y[j+half] = x0*sin + x1*cos; inverse x0 = y0*cos + y1*sin,
// x1 = -y0*sin + y1*cos. Dims [n_rot..255] are untouched NoPE.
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
//   HERD_HACHI_EB_RATIO   ((0, 1])
//   HERD_HACHI_SCB_HEAD   (-1..1; -1 disables SCB)
//   HERD_HACHI_EB_HEAD    (-1..1; -1 disables EB)
//   HERD_HACHI_AUTO_ROUTE (0/off/none or 1/on; when unset, true iff both HEAD envs unset)
Config parse_config_from_env();

struct DecodeWorkspace;

struct LayerState {
    bool sealed = false;
    int64_t seal_end = 0;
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
    float* d_vk = nullptr;           // [256 * scb_rank_k], row-major [d][r]
    float* d_vv = nullptr;           // [256 * scb_rank_v], row-major [d][r]
    int8_t* d_ak_q = nullptr;        // INT8 [mid_len * scb_rank_k], row-major [i][r]
    uint16_t* d_ak_scale = nullptr;  // FP16 [mid_len]
    int8_t* d_av_q = nullptr;        // INT8 [mid_len * scb_rank_v], row-major [i][r]
    uint16_t* d_av_scale = nullptr;  // FP16 [mid_len]
    // V5: exactly +2048 B/layer for centered SCB column means (FP32[256] each).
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
    // Frees all device allocations and resets metadata and capacities.
    void release();
};

// Seals middle history [cfg.sink, seal_end - cfg.recent) of one Full-Attention layer
// across all 3 supported KV layouts (kSaw4K4V v2, kTurbo4K3V, kTurbo3V).
// When obs_q_rot != nullptr && obs_q_count > 0, obs_q_rot holds rotated observation
// queries in cache K domain with shape [obs_q_count, heads, dim], enabling strict-causal
// observation-window EB scoring (max across GQA, sum across observations, and 5-tap AvgPool1d).
// obs_pos_start < 0 defaults to int(seal_end) - min(obs_q_count, 16).
// rope_params (default inactive) enables Pre-RoPE K SVD + hybrid decode when active.
bool seal_layer(LayerState& st, const int8_t* k_codes, const uint16_t* k_scales,
                const unsigned char* v_blocks, const uint16_t* v_scales,
                int dim, int kv_heads, int64_t seal_end,
                herd::turbo3::KvCodec codec, const Config& cfg, void* stream,
                const float* obs_q_rot = nullptr, int obs_q_count = 0,
                int heads = 16, float scale = 0.0625f,
                const RoPEParams& rope_params = RoPEParams{},
                int obs_pos_start = -1);

// Decodes tokens rows of attention using the sealed SCB/EB state merged with exact
// sink [0, sink) and exact recent/tail [sink + mid_len, vis).
// Supports both host pos (at == nullptr) and device-resident recorded position
// (at != nullptr, HIP Graph capture/replay safe).
// For split decode, capture and replay on the owning seal stream and serialize
// submissions there, as for shared KV writes. Other streams and layers without
// a scratch lease use the one-CTA-per-query-head path.
// Query must already be in the cache's K domain (128-pt Rademacher WHT rotated for
// SAW v2 and Turbo4K3V, unrotated for Q8/Turbo3V), matching attend_split_k_decode().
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

// True when the compact middle is self-contained for both physical heads.
inline bool can_safely_punch(const LayerState& st, int kv_heads) noexcept {
    const bool scb_enabled = st.scb_rank_k > 0 && st.scb_rank_v > 0 &&
                             st.scb_head >= 0 && st.scb_head < kv_heads;
    const bool eb_enabled = st.eb_kept > 0 && st.eb_head >= 0 && st.eb_head < kv_heads;
    return st.sealed && st.mid_len > 0 && scb_enabled && eb_enabled &&
           kv_heads == 2 && st.scb_head != st.eb_head;
}

// Writes only [map_begin, map_end) in the already-mapped original KV planes.
// Lossless ranges: exact sink [0, sink) and exact recent
// [seal_end - exact_recent, seal_end). The middle is not a lossless dense
// prefix: SCB rows are reconstructed and re-encoded, dropped EB rows become
// encoded zeros, and retained EB rows are copied verbatim. Uncompressed heads
// are not written within the middle. Does not read the target KV planes.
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
