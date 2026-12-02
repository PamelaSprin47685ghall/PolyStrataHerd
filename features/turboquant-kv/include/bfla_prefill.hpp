#pragma once

#include <cstddef>
#include <vector>

namespace herd::bfla {
// Two 32-token prototypes per 64-token block, per physical head. Each
// prototype stores 256 signed bytes and one FP32 step (260 bytes). A single
// partial-sub-block FP32 sum per layer preserves incremental reduction order.
constexpr int kPrototypeBytes = 260;
constexpr int kBlockSize = 64;
constexpr int kSubBlockSize = 32;
constexpr int kSubBlocksPerBlock = kBlockSize / kSubBlockSize;
constexpr int kQueryAlign = 16;
constexpr int sparse_prompt_rows(int rows, int protected_tail) {
    return rows > protected_tail ? rows - protected_tail : 0;
}
// Eq. 9-10 K_nom clamp: nominal kept keys = min(V_m, max(K_min, min(K_max,
// ceil(eta * V_m)))). eta is Config::ratio and defaults to 1/3.
constexpr int kMinKeys = 2048;
constexpr int kMaxKeys = 32768;

struct KeySpan { int k0; int m; };
struct Config {
    bool enabled = false;
    float ratio = 1.0f / 3.0f;
    int min_keys = kMinKeys;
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
// future query or key exists in the selection. The caller excludes protected
// tail queries before requesting a plan. Selection chooses a total of
// max(k_m, mandatory) blocks with k_m = ceil(K_nom / 64). The sink, recent and
// current blocks consume this budget first, then the planner takes each head's
// top block in KV-head-interleaved order while there is room, and fills the
// remainder by descending max_h p_h(b), where
// p_h(b) is the per-head softmax of the logsumexp score over the past-4
// query window and both sub-prototypes.
// The score workspace holds one float per (query head, complete prefix block).
bool plan_prefill_spans_f32(const LayerIndex&, const Config&, const float* queries,
    int q_start_pos, int q_anchor_pos, int q_chunk_end, int heads, int kv_heads, int dim,
    std::vector<KeySpan>& out_spans, int* out_kept_blocks, int* out_total_blocks, void* stream);
}
