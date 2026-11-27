#pragma once
#include <cstdint>
#include <vector>

namespace herd::dflash2 {
// Diagnostic GPU primitives. Inputs and outputs are host memory.
// Scores must be finite; ties use ascending token ID.
struct SelectorGpuResult {
    std::vector<int32_t> candidates;
    std::vector<float> projection;
};
// Batched device-native result: every buffer is row-major over `rows`.
// `logits` carries the raw logit of each selected candidate, so the caller
// never needs a host copy of the whole vocabulary on this path.
struct SelectorGpuBatch {
    std::vector<int32_t> ids;       // rows * k
    std::vector<float> logits;      // rows * k
    std::vector<float> projection;  // rows * rank
};
class SelectorGpuContext {
public:
    SelectorGpuContext(const float* weights, int rank, int hidden_size, int vocab, int top_k);
    ~SelectorGpuContext();
    SelectorGpuContext(const SelectorGpuContext&) = delete;
    SelectorGpuContext& operator=(const SelectorGpuContext&) = delete;
    SelectorGpuResult prepare(const float* logits, const float* hidden);
    // Runs top-k, the raw-logit gather and the projection for all `rows` on
    // device buffers written by the target's own output matrix product. Every
    // kernel is queued on `stream` so it orders after that product, and only
    // the small results travel back to the host.
    SelectorGpuBatch prepare_many(const float* device_logits, const float* device_hidden,
        int rows, void* stream);
private:
    struct Impl;
    Impl* impl_;
};
SelectorGpuResult selector_gpu_prepare(const float* logits, int vocab, int top_k,
    const float* projection_weights, int rank, int hidden_size, const float* hidden);
}
