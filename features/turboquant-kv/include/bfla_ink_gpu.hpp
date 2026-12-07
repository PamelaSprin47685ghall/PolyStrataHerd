#pragma once
#include <cuda_runtime_api.h>
#include <herd_kv/contract.hpp>
#include <vector>

namespace herd::bfla_ink {
inline constexpr int head_width = 128;
enum class Result { ok, bad_head_dim, swa_unsupported, invalid, stale, capture_active,
                    graph_live, vmm_failure, cuda_failure };
struct Visit {
    kv::SeqKey sequence;
    unsigned visit_slot;
    kv::Epoch commit_epoch;
    kv::Digest image;
};
// All tensors are device FP32, contiguous, row then head then component.
// q/r are already clipped and log-scaled. gate contains logits, sink one
// logit per query/head. Image ranges are device ranges in absolute positions;
// every image key that is causally visible is retained, never a future key.
struct Attention {
    const float *q, *r, *relative_bias, *sink, *gate, *k, *v;
    float* output;
    const kv::Range* image_spans;
    int image_count, first_position, rows, heads, kv_heads, head_dim, relative_dim,
        relative_extent, capacity;
    // When nonzero, k and v point to Inkling packed rows, not FP32.
    int layout = 0;
    const long long* device_positions = nullptr;
    // Optional stream-ordered workspace; allows Hachi to split long keys.
    float* decode_work = nullptr;
    std::size_t decode_work_floats = 0;
};
struct Policy {
    int local_rows;
    float block_log_margin, subblock_log_margin;
    // Zero retains the exact per-key selector. Otherwise rank and retain
    // this many remote 32-row tiles, in addition to mandatory tiles.
    int remote_tiles = 0;
};
// Non-owning scratch, rows * heads * (first_position + rows) floats.
// Optional retained_mass has rows * heads entries and includes the sink.
struct Scratch {
    float* logits;
    float* retained_mass;
    // Summary mode uses the same backing allocation but needs an explicit bound.
    std::size_t floats = 0;
};
struct Snapshot { Visit visit; };

// One instance per engine. Owner serializes calls. Only committed identity is
// saved; logits and selection scratch are recalculated, never restored.
class Index {
public:
    Result on_commit(const Visit& next);
    Result on_rollback(const Visit& next, std::uint64_t keep_pos);
    Result on_image_change(const Visit& next);
    void on_reset(kv::SeqKey sequence);
    Result save(const Visit& visit, Snapshot& out) const;
    Result load(const Visit& next, const Snapshot& saved);
    // Query interval must end at or before the exclusive committed frontier.
    // Crossing it returns invalid without enqueueing attention.
    Result attend(const Visit& visit, const Attention& args, Policy policy,
                  Scratch scratch, cudaStream_t stream) const;
private:
    const Visit* find(const Visit& visit) const;
    Result replace(const Visit& next);
    std::vector<Visit> slots_;
};

// Common geometry validation for the no-RoPE Hachi path as well.
Result validate(const Attention& args) noexcept;
// Exact-score block selection with a conservative softmax mass bound.
Result attend_bounded(const Index&, const Visit&, const Attention&, cudaStream_t);
} // namespace herd::bfla_ink
