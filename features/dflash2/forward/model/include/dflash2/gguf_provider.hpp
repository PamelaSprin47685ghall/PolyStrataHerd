#pragma once

#include <dflash2/model.hpp>
#include <dflash2/projection.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace herd::dflash2 {

class Loader;

// MatrixProvider over a real DFlash2 Q4_K_M checkpoint. Every project() applies
// the GGUF matrix on the auxiliary HIP stream, synchronizes it, and copies the
// result back to `y`; the caller's model::forward remains CPU-only. Each matrix
// maps to one of the 55 checkpoint tensors (fc.weight, plus ten per layer).
//
// One provider is not thread-safe: all projections share one activation
// staging buffer and one stream. Construct one per concurrent forward.
class GgufMatrixProvider final : public MatrixProvider {
public:
    // `checkpoint` must outlive the provider. Throws std::invalid_argument when
    // a required tensor, type or shape is not the Qwen3.6 DFlash2 geometry.
    explicit GgufMatrixProvider(const Loader& checkpoint);
    ~GgufMatrixProvider() override;
    GgufMatrixProvider(const GgufMatrixProvider&) = delete;
    GgufMatrixProvider& operator=(const GgufMatrixProvider&) = delete;

    // Enqueue a projection between device-resident buffers on this provider's
    // stream. The caller owns both buffers until the stream completes.
    void project_device(Matrix matrix, int layer, const float* x, float* y,
                        int rows, int input_width, int output_width) const;
    void* stream() const noexcept { return stream_; }

    // Reused only by synchronous forward_gpu on this non-thread-safe provider.
    // Each slot grows on demand and remains valid until the provider is destroyed.
    void* forward_workspace(size_t slot, size_t bytes) const;

    // A constant host buffer (a layer's norm, rope scale or convolution base)
    // uploaded once and returned as a device pointer. The pair (host, bytes)
    // identifies the buffer: the same pair always returns the same device copy,
    // so the first round uploads and every later round is a lookup. The copy is
    // synchronous, so the returned pointer is visible to every stream at once.
    // The caller must keep `host` alive for the provider's lifetime; the model
    // weights it points into already outlive it.
    const float* constant(const float* host, size_t bytes) const;

    void project(Matrix matrix, int layer, const float* x, float* y,
                 int rows, int input_width, int output_width) const override;

    // --- immutable-prefix cache ------------------------------------------
    //
    // Every round re-projected the same committed prefix: the context
    // projection once, and the Key and Value projection of every prefix row in
    // every layer. A prefix row depends on (layer, absolute position, row
    // content) and on nothing the round itself changes, so a row already
    // projected can be kept. This cache keeps it across rounds, which is what
    // turns a full-prefix projection into one for the rows a round added.
    //
    // A round may reuse rows only when its prefix carries the same generation
    // (`revision`) and its positions continue the stored run. A rolled-back
    // history, a new request that happens to start at the same position, or a
    // gap would otherwise alias two different rows; anything uncertain is a full
    // recompute, which is what the uncached path did on every round. The rows
    // cached here are the Key and Value projections only: attention's rotary and
    // key normalization run inside the attention kernel from the absolute
    // positions, so they are not part of a cached row.
    struct PrefixPlan {
        int reuse = 0;      // leading prefix rows this round may take from the cache
        int compute = 0;    // rows [reuse, rows) this round must project
        int shift = 0;      // rows the cache must drop from its head
        int source = 0;     // buffer index holding the reusable rows, before a move
        int target = 0;     // buffer index this round writes
        bool move = false;  // the caller must copy `reuse` rows from source to target
        bool reset = true;  // nothing is reusable: `compute` is the whole prefix
    };

    // Decide what this round can reuse. It never rewrites a row the cache holds,
    // so a round that fails before prefix_commit() leaves the cache exactly as it
    // was. It does grow the storage, and drops it when the row width changes,
    // because those buffers are this object's memory rather than a caller's.
    PrefixPlan prefix_plan(const int64_t* positions, int rows, uint64_t revision,
                           int hidden, int kv_width) const;

    // Copy the reusable rows from the source buffer into the target buffer on
    // this provider's stream. Call it before the round writes a new row, and only
    // when plan.move is set. Same stream as every projection, so no later read
    // can observe a half-moved prefix.
    void prefix_move(const PrefixPlan& plan) const;

    // Publish the rows this round projected. Call it only after every row in
    // [0, rows) is in the target buffer; a later round then plans against it.
    void prefix_commit(const PrefixPlan& plan, int rows, int64_t first_position,
                       uint64_t revision) const;

    // Row pointers of a planned buffer, `layer` in 0..5. Rows [0, rows) are the
    // prefix and rows [rows, rows + 8) are free for the current block, so
    // attention reads one contiguous span. The caller owns none of this memory.
    float* prefix_keys(int buffer, int layer) const;
    float* prefix_vals(int buffer, int layer) const;
    int prefix_capacity() const noexcept { return prefix_.capacity; }

private:
    struct Entry {
        const Projection* projection = nullptr;
        int input = 0;
        int output = 0;
    };
    const Entry& entry(Matrix matrix, int layer) const;

    std::unique_ptr<Projection> owned_[55];
    // Context at 0; then Output, Query, Key, Value, AttnConv, FfnConv, Gate,
    // Up, Down for each layer, matching the tensor order of the checkpoint.
    std::array<Entry, 1 + 9 * 6> entries_{};
    void* stream_ = nullptr;
    float* device_x_ = nullptr;
    float* device_y_ = nullptr;
    int max_rows_ = 0;
    mutable std::array<void*, 22> workspace_{};
    mutable std::array<size_t, 22> workspace_bytes_{};
    // Constants uploaded once by constant(): one entry per distinct (host, bytes)
    // pair. Grown on the first forward, unchanged afterwards.
    struct Constant {
        const float* host = nullptr;
        size_t bytes = 0;
        float* device = nullptr;
    };
    mutable std::vector<Constant> constants_{};

    // The cached prefix: two buffers per layer so a shifted round writes the
    // moved rows elsewhere instead of shifting them in place, which a
    // device-to-device copy with overlapping source and destination does not
    // define. `count` rows starting at absolute position `base` are live in
    // `which`; `revision` names the generation they belong to.
    struct PrefixCache {
        int capacity = 0;       // rows per buffer
        int which = 0;          // buffer index holding the live rows
        int count = 0;          // live rows
        int64_t base = 0;       // absolute position of live row 0
        uint64_t revision = 0;  // generation of the live rows; 0: none
        int kv = 0;             // floats per row
        float* keys[2][6] = {};
        float* vals[2][6] = {};
    };
    mutable PrefixCache prefix_{};
    void ensure_prefix_storage(int needed_rows, int kv_width) const;
    void release_prefix_storage() const noexcept;
};

}  // namespace herd::dflash2
