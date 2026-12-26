#pragma once

#include <cstddef>
#include <cstdint>

namespace herd::bfla {
// Two 32-token prototypes per 64-token block, per physical head. Each
// prototype stores 256 signed bytes and one FP32 step (260 bytes). A single
// partial-sub-block FP32 sum per layer preserves incremental reduction order.
constexpr int kPrototypeBytes = 260;
constexpr int kBlockSize = 64;
constexpr int kSubBlockSize = 32;
constexpr int kSubBlocksPerBlock = kBlockSize / kSubBlockSize;
constexpr int kQueryAlign = 16;
constexpr int kQueryGroup = 128;

// Clip local work against an absolute request frontier, not an eval-slice end.
constexpr int sparse_prompt_end(int first, int end, int terminus, int tail) {
    const int limit = terminus - tail;
    return limit < first ? first : limit < end ? limit : end;
}

// The protocol supplies an absolute end at admission, after conversation
// resume. Layers may visit the same slice repeatedly or out of order, so
// lookups never advance a cursor. Reset/copy/restore cancel this admission.
class PromptFrontier {
    int64_t first_ = 0, end_ = 0;
public:
    void admit(int64_t resumed, int64_t end, int64_t capacity) {
        reset();
        if (resumed >= 0 && end > resumed && end <= capacity) {
            first_ = resumed;
            end_ = end;
        }
    }
    void reset() { first_ = end_ = 0; }
    bool contains(int first, int end) const {
        return first >= first_ && end <= end_ && first < end;
    }
    int terminus(int first, int end) const { return contains(first, end) ? int(end_) : end; }
};
// Eq. 9-10 K_nom clamp: nominal kept keys = min(V_m, max(K_min, min(K_max,
// ceil(eta * V_m)))). eta is Config::ratio and defaults to 1/3.
constexpr int kMinKeys = 2048;
constexpr int kMaxKeys = 32768;

struct Config {
    bool enabled = false;
    float ratio = 1.0f / 3.0f;
    int min_keys = kMinKeys;
    int sink_blocks = 4;
    int recent_blocks = 8;
    int protected_tail = 128;
    int dense_pct = 90;  // HERD_BFLA_DENSE_PCT in [50, 95], default 90
    bool rd_comp = false;   // HERD_BFLA_RD_COMP (default OFF)
    float rd_tau = 0.96f;   // HERD_BFLA_RD_TAU in (0.5, 1.0), default 0.96
};
Config parse_config_from_env();

struct LayerIndex {
    void* d_sub_means = nullptr;
    float* d_active_sum = nullptr;
    float* d_query_tail = nullptr;
    int query_tail_end = -1;
    int query_tail_rows = 0;
    int query_heads = 0;
    int cap_blocks = 0;
    int max_blocks = 0;
    int kv_heads = 0;
    int indexed_rows = 0;  // [0, indexed_rows) includes any partial sub-block
    LayerIndex() = default;
    ~LayerIndex();
    LayerIndex(const LayerIndex&) = delete;
    LayerIndex& operator=(const LayerIndex&) = delete;
    LayerIndex(LayerIndex&&) noexcept;
    LayerIndex& operator=(LayerIndex&&) noexcept;
    void reset();
    // Set geometry without allocating VRAM. Reserve at most the indexed
    // extent (rounded up geometrically), not the admitted context limit.
    void ensure_capacity(int max_context, int kv_heads_in);
    void reserve_rows(int end, void* stream);
    void invalidate_from(int pos);
    // Own the last three raw post-RoPE queries for the next contiguous slice.
    void remember_queries(const float* query, int end, int rows, int heads, void* stream);
    size_t allocated_bytes() const;
};
void update_index_f32(LayerIndex&, const float* k, int pos, int n, int kv_heads, int dim, void* stream);
void gather_q8_keys(const int8_t* codes, const uint16_t* scales, float* out,
                    int first, int rows, int kv_heads, void* stream);

// The caller supplies retained post-RoPE keys in bounded batches. Production
// reads the resident cache for the gap and uses fresh FP32 keys for the new tile.
template<class ReadKeys>
void catch_up_index(LayerIndex& idx, int pos, int end, int batch_rows, int heads, int dim,
                    void* stream, ReadKeys read_keys) {
    idx.invalidate_from(pos);
    idx.reserve_rows(end, stream);
    while (idx.indexed_rows < pos) {
        const int first = idx.indexed_rows;
        const int n = pos - first < batch_rows ? pos - first : batch_rows;
        update_index_f32(idx, read_keys(first, n), first, n, heads, dim, stream);
    }
}

// Device storage is caller-owned; reuse it on the same stream after attention
// consumes the packed row map. row_capacity is the full visible row count.
struct DevicePlan {
    int* count;
    int* rows;
    int row_capacity;
    int sparse_rows;  // exact finite-plan count; count may instead be row_capacity
};
// One causal support shared by a physical SAW4 query block. IDs are sorted;
// the final block can be partial. The batch reads back only the key count.
struct GroupPlan {
    const int* blocks = nullptr;
    int keys = 0;
};
// One readback per slice. Bit r opts row r out of the shared support.
struct GroupRoute {
    unsigned long long dense_rows[kQueryGroup / 64];
    int keys;
    bool dense(int row) const { return (dense_rows[row / 64] >> (row % 64)) & 1; }
};

template<class Attend>
void attend_group_runs(GroupRoute route, const int* blocks, int first, int end, Attend attend) {
    if (!route.keys || route.keys == end) {
        attend(first, end - first, nullptr);
        return;
    }
    const GroupPlan plan{blocks, route.keys};
    for (int r = 0, n = end - first; r < n;) {
        const bool dense = route.dense(r);
        int last = r + 1;
        while (last < n && route.dense(last) == dense) ++last;
        attend(first + r, last - r, dense ? nullptr : &plan);
        r = last;
    }
}

size_t group_plan_words(int end);
size_t group_workspace_words(int end, int heads);
bool plan_prefill_group(const LayerIndex&, const Config&, const float* query,
    int query_pos, int anchor, int end, int heads, int kv_heads, int prompt_end,
    int* plan, GroupRoute* route, int* workspace, size_t workspace_words, void* stream);

size_t plan_workspace_words(int visible_rows, int heads);
// Returns false for a host-known dense route. Otherwise the stream receives a
// packed, sorted row map; non-finite scores select all visible rows on-device.
// Scores use only the last four queries through the aligned anchor and only
// completed key blocks strictly before it. The protected suffix stays dense.
bool plan_prefill_rows_f32(const LayerIndex&, const Config&, const float* queries,
    int q_start_pos, int q_anchor_pos, int q_chunk_end, int heads, int kv_heads, int dim,
    int prompt_end, int* workspace, size_t workspace_words, DevicePlan&, void* stream,
    bool continue_query_tail = false);
}
