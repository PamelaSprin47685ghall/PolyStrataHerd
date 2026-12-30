#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly { struct RopeYarn; }

namespace herd::saw4 {

// Herd-SAW-S4/v2 (H128 Rademacher WHT + G128 + MSE clipping, 528 B/layer/token @ kv_heads == 2):
//   - K and V are stored symmetrically in the exact 128-pt Rademacher WHT frame used by
//     Turbo4/Turbo3: T_fwd = (1/sqrt(128)) * D_s2 * H_128 * D_s1 (apply s1, WHT128, s2/sqrt(128)),
//     with inverse T_inv = T_fwd^T = (1/sqrt(128)) * D_s1 * H_128 * D_s2.
//   - Each 256-dim physical head splits into kSawScalesPerHead == 2 half-heads of
//     kSawGroupDim == 128 dims (half 0 = dims 0..127, half 1 = dims 128..255).
//   - Code plane: 128 packed signed 4-bit code bytes per physical head (low nibble first,
//     range [-7, 7], nibble 0x8 reserved/forbidden).
//   - Scale plane: 2 IEEE-754 binary16 scales per physical head (4 B/head), indexed as
//     scales[(row * kv_heads + kh) * kSawScalesPerHead + half].
//   - Non-finite input in any half-head fails closed by writing FP16 +Inf sentinel 0x7c00
//     to that half's scale and zero codes for that half.
//
// Device pointers and stream follow turbo3_gpu.hpp / turbo4_gpu.hpp conventions so pure C++
// translation units (such as seams.cpp) can include this header without HIP headers.
constexpr int kHeadDim = 256;
constexpr int kSawGroupDim = 128;
constexpr int kSawScalesPerHead = 2;
constexpr int kHadamardBlock = kSawGroupDim;
constexpr int kGroup = kSawGroupDim;
constexpr int kCodesBytesPerHead = 128;
constexpr int kScaleBytesPerGroup = 2;
constexpr int kScaleBytesPerHead = kSawScalesPerHead * kScaleBytesPerGroup;
// Wave K (Black Magic 2): 128-slot (2x64) H128-FP16 hot-tail ring buffer for QSA KV.
// Keeping 2x kHotTailBlock slots guarantees window(t<=8) crossing a 64-token boundary
// + keep() rollback can never overwrite unarchived rows in the previous 64-token block.
constexpr int kHotTailBlock = 64;
constexpr int kHotTailSlots = 128;

inline constexpr int row_code_bytes(int width) noexcept {
    return (width / kSawGroupDim) * (kCodesBytesPerHead / kSawScalesPerHead);
}

inline constexpr int row_scale_count(int width) noexcept {
    return width / kSawGroupDim;
}

inline constexpr int row_scale_bytes(int width) noexcept {
    return (width / kSawGroupDim) * kScaleBytesPerGroup;
}

// Validates a host-resident SAW-S4/v2 plane (K or V) before Engine::cover() or any H2D copy.
// Rejects any non-positive, zero, Inf, or NaN FP16 half-head scale (only [0x0001, 0x7bff]
// allowed across all rows * kv_heads * 2 scales) and any reserved S4 nibble 0x8 (-8).
bool validate_host_plane(const uint8_t* codes, const uint16_t* scales,
                         int kv_heads, int rows) noexcept;

// Same validation when scales live in an unaligned byte buffer (e.g. saved archive payload).
bool validate_host_plane_bytes(const uint8_t* codes, const uint8_t* scale_bytes,
                               int kv_heads, int rows) noexcept;

// Encodes rows consecutive post-RoPE K rows ([rows, width], width % 128 == 0) using
// 128-pt Rademacher WHT (T_fwd), per-half-head G128 FP16 scales with fixed 4-candidate
// (3 peak-anchored + 1 rms-anchored) MSE-optimal clipping, and zero-LUT uniform signed
// 4-bit codes in [-7, 7].
// When at is non-null, it is a device pointer to the first destination row (ignoring pos).
void store_key(const float* input, void* k_codes, uint16_t* k_scales, int width,
               int64_t pos, int rows, const long long* at, void* stream,
               int64_t ring_mask = 0);

void store_inkling(const float* input, void* codes, uint16_t* scales, int width,
                   int64_t pos, int rows, const long long* at, void* stream);

// Encodes rows consecutive V rows ([rows, width], width % 128 == 0) using the exact same
// 128-pt Rademacher WHT (T_fwd) + G128 MSE-optimal uniform S4 codec as store_key.
void store_value(const float* input, void* v_codes, uint16_t* v_scales, int width,
                 int64_t pos, int rows, const long long* at, void* stream,
                 int64_t ring_mask = 0);

// Destination K or V caches of up to kMax sequences, matching Turbo4RowCaches / RowCaches::kMax.
struct RowCaches {
    static constexpr int kMax = 32;
    void* codes[kMax] = {};
    uint16_t* scales[kMax] = {};
};
using Saw4RowCaches = RowCaches;

// Multi-sequence K/V store in one launch. input is [rows, width] and at[2 * r] is
// sequence r's destination row (the engine's pairing), producing bytes identical to
// store_key() / store_value() called per sequence.
void store_key_rows(const float* input, const RowCaches& caches, int width,
                    int rows, const long long* at, void* stream,
                    int64_t ring_mask = 0);

void store_value_rows(const float* input, const RowCaches& caches, int width,
                      int rows, const long long* at, void* stream,
                      int64_t ring_mask = 0);

// The graph variant reads destination pointers at replay, not capture.
void store_rows_device(const float* input, const RowCaches* caches, int width,
                       int rows, const long long* at, void* stream,
                       int64_t ring_mask = 0);

// Applies the forward 128-pt Rademacher WHT (T_fwd = (1/sqrt(128)) * D_s2 * H_128 * D_s1)
// in place to rows consecutive rows of width floats (width > 0 and width % 128 == 0,
// e.g. n_head * 256). Because T_fwd is orthogonal (T_fwd^T * T_fwd = I),
// (T_fwd q) . (T_fwd k) == q . k.
void rotate_query_h128(float* x, int width, int rows, void* stream);

// Native in-place quantized QSA idx_pool store/score (FP32 / Q4G32 / Q8G16).
struct Q4IdxSeqsPtrs {
    static constexpr int kMax = RowCaches::kMax;
    float* raw_ring[kMax] = {};
    void* pool[kMax] = {};
};

void q4_idx_store_pool_quant(const float* idx_kraw, const float* w_k_norm,
                             float* idx_raw_ring, void* idx_pool,
                             int idx_dim, int idx_block, int n_rot,
                             float theta_scale, int sections,
                             int64_t pos, int64_t turn0, int rows, float eps,
                             int idx_pool_fmt, void* stream,
                             const long long* at = nullptr,
                             const int32_t* block_axes = nullptr);

void q4_idx_store_pool_seqs_quant(const float* idx_kraw, const float* w_k_norm,
                                  const Q4IdxSeqsPtrs& seqs, const long long* at,
                                  int idx_dim, int idx_block, int n_rot,
                                  float theta_scale, int sections, int rows,
                                  float eps, int idx_pool_fmt, void* stream);

void q4_qsa_score_quant(const float* idx_q, const void* idx_pool,
                        float* score, int score_stride, int max_blocks,
                        int idx_heads, int idx_dim, int idx_block,
                        int64_t pos, int rows, int idx_pool_fmt,
                        void* stream, const long long* at = nullptr);

#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
// Encodes post-RoPE K and unrotated V into contiguous single-sequence KV planes
// in a single launch, replacing separate store_key() + store_value() launches.
void store_kv(const float* k, const float* v, void* k_codes, uint16_t* k_scales,
              void* v_codes, uint16_t* v_scales, int width, int64_t pos, int rows,
              const long long* at, void* stream, int64_t ring_mask = 0);
// Encodes post-RoPE K and unrotated V with the same device row indices (at[2*r])
// and independent row caches / device plans, replacing two identical SAW4 store launches.
void store_kv_rows(const float* k, const float* v, const RowCaches& kc, const RowCaches& vc,
                   int width, int rows, const long long* at, void* stream,
                   int64_t ring_mask = 0);
void store_kv_rows_device(const float* k, const float* v, const RowCaches* kc, const RowCaches* vc,
                          int width, int rows, const long long* at, void* stream,
                          int64_t ring_mask = 0);
#endif

#if defined(__MUSA_BUILD__)
// Wave G6: 1-launch 21-CTA x 256T 5-in-1 QSA prep on MUSA mp_21:
// fuses Q head_norm_rope+rotate_h128 (blks 0..N_HEAD-1), K head_norm_rope+SAW4 encode (blks N_HEAD..N_HEAD+N_KV-1),
// V SAW4 encode (blks N_HEAD+N_KV..N_HEAD+2*N_KV-1), and optional QSA idx_store_pool (blk N_HEAD+2*N_KV).
// Supports (n_head, n_kv) in {(16, 2), (8, 1)}; unsupported shapes fail-closed.
struct Q4IdxRowPtrs {
    static constexpr int kMax = RowCaches::kMax;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};

void q4_prep_5in1_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm,
                       float* q_out,
                       void* k_codes, uint16_t* k_scales,
                       void* v_codes, uint16_t* v_scales,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool, int idx_block,
                       int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                       float eps, const long long* at, void* stream,
                       uint16_t* hot_k = nullptr, uint16_t* hot_v = nullptr,
                       int n_head = 16, int n_kv = 2,
                       int idx_pool_fmt = 0, int64_t ring_mask = 0);

void q4_prep_5in1_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm,
                              float* q_out,
                              void* k_codes, uint16_t* k_scales,
                              void* v_codes, uint16_t* v_scales,
                              const float* idx_kraw, const float* idx_k_norm,
                              float* idx_raw_ring, float* idx_pool, int idx_block,
                              int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                              int rows, float eps, const long long* at, void* stream,
                              uint16_t* hot_k = nullptr, uint16_t* hot_v = nullptr,
                              int n_head = 16, int n_kv = 2,
                              int idx_pool_fmt = 0, int64_t ring_mask = 0);

void q4_prep_5in1_rows_device_musa(const float* qg, const float* kraw, const float* vraw,
                                   const float* q_norm, const float* k_norm,
                                   float* q_out,
                                   const RowCaches* kc, const RowCaches* vc,
                                   const float* idx_kraw, const float* idx_k_norm,
                                   const Q4IdxRowPtrs& idx_rows, int idx_block,
                                   int n_rot, float theta_scale, float eps,
                                   int rows, const long long* at, void* stream,
                                   int n_head = 16, int n_kv = 2,
                                   int idx_pool_fmt = 0, int64_t ring_mask = 0);

void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm,
                                 float* q_out,
                                 const RowCaches& kc, const RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Q4IdxRowPtrs& idx_rows, int idx_block,
                                 int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head = 16, int n_kv = 2,
                                 int idx_pool_fmt = 0, int64_t ring_mask = 0);

// Wave K (Black Magic 2): 128-slot H128-FP16 hot-tail maintenance & dual-speed hybrid attention.
// - saw4_flush_hot_range_musa: batch-quantizes [first, first+rows) from hot_k/hot_v into SAW4 planes
//   (used before q4save / Hachi seal / sparse or q4rows transitions).
// - saw4_fill_hot_from_kv_musa: rotates post-RoPE K and raw V into H128-FP16 hot_k/hot_v ring slots
//   for the trailing <=128 rows written by prefill q4store.
// - saw4_restore_hot_from_saw_musa: dequantizes trailing SAW4 rows (still in H128 basis) into hot_k/hot_v
//   after q4load so subsequent decode and 64-block archival remain 100% consistent.
void saw4_flush_hot_range_musa(const uint16_t* hot_k, const uint16_t* hot_v,
                               void* k_codes, uint16_t* k_scales,
                               void* v_codes, uint16_t* v_scales,
                               int kv_heads, int64_t first, int rows, void* stream);

void saw4_fill_hot_from_kv_musa(const float* k, const float* v,
                                uint16_t* hot_k, uint16_t* hot_v,
                                int kv_heads, int64_t pos, int rows,
                                const long long* at, void* stream);

void saw4_restore_hot_from_saw_musa(const void* k_codes, const uint16_t* k_scales,
                                    const void* v_codes, const uint16_t* v_scales,
                                    uint16_t* hot_k, uint16_t* hot_v,
                                    int kv_heads, int64_t first, int rows, void* stream);

// Zero-branch-in-loop two-segment hybrid attention on MUSA:
//   [0, cold_end) reads SAW4 (cold_end = n & ~63); [cold_end, n) reads FP16 hot[idx & 127].
void attend_saw4_hot_tail_musa(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                               const uint8_t* v_blocks, const uint16_t* v_scales,
                               const uint16_t* hot_k, const uint16_t* hot_v,
                               float* output, int heads, int kv_heads,
                               int64_t pos, int tokens, bool whole, float scale, void* stream,
                               float* score, int score_stride,
                               const long long* at, int max_keys, bool exact_saw = false,
                               const float* qg_gate = nullptr, void* ph128_out = nullptr,
                               bool* out_ph128_done = nullptr);

void attend_saw4_selected_hot_tail_musa(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                                        const uint8_t* v_blocks, const uint16_t* v_scales,
                                        const uint16_t* hot_k, const uint16_t* hot_v,
                                        const int32_t* ids, const int32_t* counts, int capacity,
                                        int64_t total_pos, int total_rows, const long long* at,
                                        float* output, int heads, int kv_heads, int tokens, float scale,
                                        float* score, size_t score_floats, void* stream,
                                        const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                        bool* out_ph128_done = nullptr, int split_room_hint = -1);

// Wave CDM-15B: 0-SMEM 2-row-shared QSA indexer score + 0-atomic 4-bit radix topk (2,120 B SMEM).
void q4_qsa_score_musa(const float* idx_q, const float* idx_pool,
                       float* score, int score_stride, int max_blocks,
                       int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, const long long* at, void* stream,
                       int idx_pool_fmt = 0);

void q4_qsa_topk_musa(const float* score, int score_stride,
                      int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                      int top_blocks, int idx_block,
                      int64_t pos, int rows, const long long* at, void* stream);

// Prewarm per-device multi-CTA radix top-k workspace (called from q4alloc / init; zero malloc in decode/graph).
void prewarm_qsa_topk_ws(int dev) noexcept;

// Batched multi-sequence QSA score & top-k on MUSA (up to 8 slots, single launch family).
struct Q4QsaScoreSeqsRow {
    const float* idx_q = nullptr;
    const void* idx_pool = nullptr;
    float* score = nullptr;
    const long long* at = nullptr;
    int64_t pos = 0;
    int rows = 0;
    int score_stride = 0;
    int max_blocks = 0;
};
struct Q4QsaScoreSeqs {
    static constexpr int kMax = 8;
    int n = 0;
    Q4QsaScoreSeqsRow row[kMax];
};

struct Q4QsaTopkSeqsRow {
    const float* score = nullptr;
    int32_t* sel_ids = nullptr;
    int32_t* sel_count = nullptr;
    const long long* at = nullptr;
    int64_t pos = 0;
    int rows = 0;
    int score_stride = 0;
    int sel_cap = 0;
};
struct Q4QsaTopkSeqs {
    static constexpr int kMax = 8;
    int n = 0;
    Q4QsaTopkSeqsRow row[kMax];
};

void q4_qsa_score_seqs_musa(const Q4QsaScoreSeqs& seqs,
                            int idx_heads, int idx_dim, int idx_block,
                            int idx_pool_fmt, void* stream);

void q4_qsa_topk_seqs_musa(const Q4QsaTopkSeqs& seqs,
                           int top_blocks, int idx_block, void* stream);

// Wave X138 (Campaign 3): Standalone O-24 sparse QSA sibling-tree scorer + topk (root-only idx_pool + self_slot).
void q4_qsa_score_sibling_tree_musa(const float* idx_q, const float* idx_pool,
                                    float* score, int score_stride, int max_blocks,
                                    int idx_heads, int idx_dim, int idx_block,
                                    int64_t base_pos, int rows, const long long* at, void* stream,
                                    int idx_pool_fmt = 0);

void q4_qsa_topk_sibling_tree_musa(const float* score, int score_stride,
                                   int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                                   int top_blocks, int idx_block,
                                   int64_t base_pos, int rows, const long long* at, void* stream);
#endif

#if defined(__HIP_PLATFORM_AMD__)
// Engine::run_direct sets both flags; step_replay's fallback sets neither.
inline const strata::poly::RopeYarn* capture_yarn(const strata::poly::RopeYarn* planned,
                                                 bool recording, bool direct) {
    return recording && !direct ? planned : nullptr;
}

// Capture-only text YaRN + SAW, for 256-dim heads, in the device-plan path.
// at[2*r+1] is the RoPE turn. Q input includes an untouched sigmoid gate.
void rotate_query_yarn_h128(const float* input, const float* norm, float* output,
                            int heads, int n_rot, float theta_scale, float eps, int rows,
                            const long long* at, const strata::poly::RopeYarn& yarn, void* stream);

// >4K QSA prefill tiled scorer (BM_q=32, BN=64, BK=8) and 3-pass 11-bit coalesced wide radix top-k.
bool q4_qsa_score_prefill_rocm(const float* idx_q, const float* idx_pool,
                               float* score, int score_stride, int max_blocks,
                               int idx_heads, int idx_dim, int idx_block,
                               int64_t pos, int rows, const long long* at, void* stream);

bool q4_qsa_topk_wide_rocm(const float* score, int score_stride,
                           int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                           int top_blocks, int idx_block,
                           int64_t pos, int rows, const long long* at, void* stream);
#endif

// Reference dequantization for K/V planes: decodes rows physical rows starting at first,
// applying inverse 128-pt Rademacher WHT (T_inv = T_fwd^T = (1/sqrt(128)) * D_s1 * H_128 * D_s2)
// by default (set inverse_wht = false to read back rotated-domain values directly).
void gather_key(const void* codes, const uint16_t* scales, float* output, int width,
                int64_t first, int rows, void* stream, bool inverse_wht = true);

void gather_value(const void* codes, const uint16_t* scales, float* output, int width,
                  int64_t first, int rows, void* stream, bool inverse_wht = true);

}  // namespace herd::saw4

#if defined(__MUSA_BUILD__)
extern "C" void herd_musa_prewarm_qsa_topk_ws(int dev) noexcept;
#endif
