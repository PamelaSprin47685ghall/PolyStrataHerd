#pragma once

#include <dflash2/model.hpp>
#include <dflash2/projection.hpp>

#include <array>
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

    void project(Matrix matrix, int layer, const float* x, float* y,
                 int rows, int input_width, int output_width) const override;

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
};

}  // namespace herd::dflash2
