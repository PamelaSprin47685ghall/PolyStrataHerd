#pragma once

#include <cstddef>
#include <vector>

namespace herd::bfla {
// BFLA V5 (paper: Wu et al., arXiv:2605.12193v2) selection geometry. One block
// is 2 x 32-token sub-blocks = 64 tokens: a 64-token block spans 4096 token
// embeddings per (block, sub-block, physical head) as FP16 means, i.e.
// 2x256x2 B = 1024 B per 64 tokens per physical head == 2048 B / 128 tokens /
// physical head (Sage A1.5 = 2 physical heads -> 8 MiB at 262k tokens per
// layer, 80 MiB over 10 layers). One single 32-token partial FP32 accumulator
// per layer/physical head stays live to close each block incrementally; a
// per-plan transient FP32 score buffer is allocated lazily (q_win*heads*k_m).
constexpr int kBlockSize = 64;
constexpr int kSubBlockSize = 32;
constexpr int kSubBlocksPerBlock = kBlockSize / kSubBlockSize;
constexpr int kQueryAlign = 16;
// Eq. 9-10 K_nom clamp: nominal kept keys = min(V_m, max(K_min, min(K_max,
// ceil(eta * V_m)))). eta is Config::ratio and defaults to 1/3.
constexpr int kMinKeys = 2048;
constexpr int kMaxKeys = 32768;

struct KeySpan { int k0; int m; };
struct Config {
    bool enabled = false;
    float ratio = 1.0f / 3.0f;
    int min_keys = 2048;
    int sink_blocks = 4;
    int recent_blocks = 8;
    int protected_tail = 128;
};
Config parse_config_from_env();

struct LayerIndex {
    void* d_sub_means = nullptr;
    float* d_active_sum = nullptr;
    mutable float* d_scores = nullptr;
    int cap_blocks = 0;
    int kv_heads = 0;
    int indexed = 0;
    mutable int cap_scores = 0;
    LayerIndex() = default;
    ~LayerIndex();
    LayerIndex(const LayerIndex&) = delete;
    LayerIndex& operator=(const LayerIndex&) = delete;
    LayerIndex(LayerIndex&&) noexcept;
    LayerIndex& operator=(LayerIndex&&) noexcept;
    void reset();
    void ensure_capacity(int max_context, int kv_heads_in);
    void invalidate_from(int pos);
    size_t allocated_bytes() const;
};
void update_index_f32(LayerIndex&, const float* k, int pos, int n, int kv_heads, int dim, void* stream);

// Strictly-causal sparse plan. `queries` must point at the query row whose
// absolute position is `q_start_pos`, and the following rows up to and
// including the row at `q_anchor_pos` are the past-4 query window
// [max(q_start_pos, q_anchor_pos-3), q_anchor_pos]. A shape, alignment, or
// non-finite failure returns false (caller must keep the dense path). The
// scoring kernel reads only query rows <= q_anchor_pos and only key
// prototypes of completed 64-token blocks strictly before q_anchor_pos, so no
// future query or key exists in the selection. Chunks with a different tail
// length therefore keep the same sparse/dense decision for the same prefix
// and anchor when protected_tail == 0;。，。Selection selects a total of
// k_m = ceil(K_nom / 64) blocks (mandatory sink blocks 4, recent blocks 8 and
// the current block are inside k_m), then per-head top-1 guaranteed by
// kv-head interleaving and remaining by descending max_h p_h(b), where
// p_h(b) is the per-head softmax of the logsumexp score over the past-4
// query window and both sub-prototypes.
// Seam integration for editor.p5_seams: pass q_start_pos = max(cur-3, pos),
// queries = e->q_ + size_t(q_start_pos - pos) * heads * dim, q_anchor_pos = cur
// (must be aligned with kQueryAlign), q_chunk_end = cur + seg (seg <=
// kQueryAlign). The planner reads at most 4 query rows and no key after cur.
// Note: score_means outputs one S_{h,b} per (h, b) after logsumexp over the
// q_win past-4 rows and both sub-prototypes; idx.d_scores is the transient
// per-plan FP32 score buffer.
bool plan_prefill_spans_f32(const LayerIndex&, const Config&, const float* queries,
    int q_start_pos, int q_anchor_pos, int q_chunk_end, int heads, int kv_heads, int dim,
    std::vector<KeySpan>& out_spans, int* out_kept_blocks, int* out_total_blocks, void* stream);
}
