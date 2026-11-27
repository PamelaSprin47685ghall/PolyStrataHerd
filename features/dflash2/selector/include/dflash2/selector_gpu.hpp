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
class SelectorGpuContext {
public:
    SelectorGpuContext(const float* weights, int rank, int hidden_size, int vocab, int top_k);
    ~SelectorGpuContext();
    SelectorGpuContext(const SelectorGpuContext&) = delete;
    SelectorGpuContext& operator=(const SelectorGpuContext&) = delete;
    SelectorGpuResult prepare(const float* logits, const float* hidden);
private:
    struct Impl;
    Impl* impl_;
};
SelectorGpuResult selector_gpu_prepare(const float* logits, int vocab, int top_k,
    const float* projection_weights, int rank, int hidden_size, const float* hidden);
}
