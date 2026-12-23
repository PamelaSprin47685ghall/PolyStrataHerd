#pragma once

#include <cstddef>
#include <cstdint>

namespace herd::qsa_fp16 {

inline constexpr int kFp16RecordFloats = 258;
inline constexpr int kFp16MaxSplits = 64;

struct Fp16RowCaches {
    static constexpr int kMax = 32;
    uint16_t* ptr[kMax] = {};
};

struct Fp16IdxRowPtrs {
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {};
    float* pool[kMax] = {};
};

struct Fp16SeqsRow {
    const float* q = nullptr;
    float* out = nullptr;
    const uint16_t* k_fp16 = nullptr;
    const uint16_t* v_fp16 = nullptr;
    const long long* at = nullptr;
    int keys = 0;
    int second_room = 0;
    int room_change = 1;
    int tokens = 0;
    float* score = nullptr;
    int score_stride = 0;
    int row_base = 0;

    int room(int row) const noexcept {
        return (second_room > 0 && row >= room_change) ? second_room : keys;
    }

    int max_room() const noexcept {
        return (tokens > 0) ? room(tokens - 1) : keys;
    }
};

struct Fp16Seqs {
    static constexpr int kMax = 32;
    int n = 0;
    Fp16SeqsRow row[kMax];
};

// Token-independent split partitioner (MTP == NoDraft 0-ULP parity):
//   - bound <= 64 -> 1 (0-merge direct path)
//   - bound > 64  -> uniform step-64 up to clamped max_splits (<= kFp16MaxSplits)
int calc_fp16_splits(int bound, int max_splits) noexcept;

// Unrotated FP16 QSA prep: Q/K RMSNorm + RoPE (no orthogonal rotation) + direct FP16 K/V store + QSA idx_store_pool
// (+ optional fused idx_q 4-head RMSNorm + RoPE).
void q4_prep_fp16_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm,
                       float* q_out,
                       uint16_t* k_fp16, uint16_t* v_fp16,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool,
                       int idx_block, int n_rot, float theta_scale,
                       long long pos, long long turn0, float eps,
                       const long long* at, void* stream,
                       int n_head = 16, int n_kv = 2,
                       const float* idx_qraw = nullptr, const float* idx_q_norm = nullptr,
                       float* idx_q_out = nullptr, int idx_heads = 0);

void q4_prep_fp16_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm,
                              float* q_out,
                              uint16_t* k_fp16, uint16_t* v_fp16,
                              const float* idx_kraw, const float* idx_k_norm,
                              float* idx_raw_ring, float* idx_pool,
                              int idx_block, int n_rot, float theta_scale,
                              long long pos, long long turn0, int rows, float eps,
                              const long long* at, void* stream,
                              int n_head = 16, int n_kv = 2,
                              const float* idx_qraw = nullptr, const float* idx_q_norm = nullptr,
                              float* idx_q_out = nullptr, int idx_heads = 0,
                              bool idx_q_last_only = false);

void q4_prep_fp16_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm,
                                 float* q_out,
                                 const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Fp16IdxRowPtrs& idx_rows,
                                 int idx_block, int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head = 16, int n_kv = 2,
                                 const float* idx_qraw = nullptr, const float* idx_q_norm = nullptr,
                                 float* idx_q_out = nullptr, int idx_heads = 0);

// Unrotated FP32 -> FP16 KV plane stores (single-sequence and multi-sequence rows_of_).
void store_fp16_musa(const float* k_in, const float* v_in,
                     uint16_t* k_fp16, uint16_t* v_fp16,
                     int width, int64_t pos, int rows,
                     const long long* at, void* stream);

void store_fp16_rows_musa(const float* k_in, const float* v_in,
                          const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                          int width, int rows,
                          const long long* at, void* stream);

// Zero-shuffle, zero-ballot, zero-atomics, 4-Cluster (<= 2,960 B SMEM) unrotated FP16 FlashDecoding.
// Supports optional Wave X4-A PerHead128 fused sigmoid+quant output on both splits==1 direct and splits>1 merge.
void attend_fp16_dense_musa(const float* query,
                            const uint16_t* k_fp16, const uint16_t* v_fp16,
                            float* output, int heads, int kv_heads,
                            int64_t pos, int tokens, bool whole, float scale, void* stream,
                            float* score, int score_stride,
                            const long long* at, int max_keys,
                            const float* qg_gate = nullptr, void* ph128_out = nullptr,
                            bool* out_ph128_done = nullptr);

void attend_fp16_selected_musa(const float* query,
                               const uint16_t* k_fp16, const uint16_t* v_fp16,
                               const int32_t* ids, const int32_t* counts, int capacity,
                               int64_t total_pos, int total_rows, const long long* at,
                               float* output, int heads, int kv_heads, int tokens, float scale,
                               float* score, size_t score_floats, void* stream,
                               const float* qg_gate = nullptr, void* ph128_out = nullptr,
                               bool* out_ph128_done = nullptr);

void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads,
                           float scale, void* stream,
                           const float* qg_gate = nullptr, void* ph128_out = nullptr,
                           int ph128_total_rows = 0, bool* out_ph128_done = nullptr);

// Campaign 3: 1-Step Top-2/Top-3 Sibling-Tree MTP (rows == 3 or rows == 4, default OFF + fail-closed).
// Standalone O-24 kernels with decoupled RoPE turn_pos (row 0: base_turn, row r>=1: base_turn + 1)
// vs KV write slot (row r: base_pos + r) and sibling-isolated attention mask.
void q4_prep_fp16_sibling_tree_musa(const float* qg, const float* kraw, const float* vraw,
                                    const float* q_norm, const float* k_norm,
                                    float* q_out,
                                    uint16_t* k_fp16, uint16_t* v_fp16,
                                    const float* idx_kraw, const float* idx_k_norm,
                                    float* idx_raw_ring, float* idx_pool,
                                    int idx_block, int n_rot, float theta_scale,
                                    long long base_pos, long long base_turn, int rows, float eps,
                                    const long long* at, void* stream,
                                    int n_head = 16, int n_kv = 2,
                                    const float* idx_qraw = nullptr, const float* idx_q_norm = nullptr,
                                    float* idx_q_out = nullptr, int idx_heads = 0);

void store_fp16_sibling_tree_musa(const float* k_in, const float* v_in,
                                  uint16_t* k_fp16, uint16_t* v_fp16,
                                  int width, int64_t base_pos, int rows,
                                  const long long* at, const long long* kv_slots, void* stream);

void attend_fp16_dense_sibling_tree_musa(const float* query,
                                         const uint16_t* k_fp16, const uint16_t* v_fp16,
                                         float* output, int heads, int kv_heads,
                                         int64_t base_pos, int tokens, float scale, void* stream,
                                         float* score, int score_stride,
                                         const long long* at, int max_keys,
                                         const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                         bool* out_ph128_done = nullptr);

void attend_fp16_selected_sibling_tree_musa(const float* query,
                                            const uint16_t* k_fp16, const uint16_t* v_fp16,
                                            const int32_t* ids, const int32_t* counts, int capacity,
                                            int64_t base_pos, int total_rows, const long long* at,
                                            float* output, int heads, int kv_heads, int tokens, float scale,
                                            float* score, size_t score_floats, void* stream,
                                            const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                            bool* out_ph128_done = nullptr);

struct Fp16SiblingCompactArgs {
    static constexpr int kMaxLayers = 24;
    int n_layers = 0;
    uint16_t* k_fp16[kMaxLayers] = {};
    uint16_t* v_fp16[kMaxLayers] = {};
    float* idx_raw_ring[kMaxLayers] = {};
    float* idx_pool[kMaxLayers] = {};
    const float* idx_k_norm[kMaxLayers] = {};
    int idx_block[kMaxLayers] = {};
};

void compact_kv_fp16_sibling_tree_musa(const Fp16SiblingCompactArgs& args,
                                       int width, int64_t base_pos, int64_t dst_turn,
                                       int hit_branch, int n_rot, float theta_scale,
                                       float eps, void* stream);

}  // namespace herd::qsa_fp16
