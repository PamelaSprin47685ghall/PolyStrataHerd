#pragma once
#include <cstdint>
#include <functional>
#include <vector>
#include <dflash2/selector.hpp>

namespace herd::dflash2 {
class TargetTokenIO;
class GgufMatrixProvider;
struct ModelWeights;

// Number of most recent contiguous prefix rows that can be visible to any
// block query. A zero window disables the limit; absolute positions
// must remain unchanged when the caller takes this suffix.
int visible_prefix_rows(int context_rows, int sliding_window);

// Synchronous, uncached diagnostic. Context and positions cover the complete
// target prefix before first_position; prefix feature order is [row, 8, 2048].
// Returned tokens are unverified proposals; target verification is mandatory.
std::vector<SelectorStep> propose_diagnostic(TargetTokenIO& target,
    const ModelWeights& weights, const GgufMatrixProvider& matrices,
    const Selector& selector, const float* features, int context_rows,
    const int64_t* context_positions, int32_t anchor, int64_t first_position,
    int block_rows, float temperature, const float* uniforms = nullptr,
    uint64_t revision = 0);

// Callback seam for testing block and selector orchestration independently of
// a loaded target. Each callback must return row-major data of the given shape.
struct ProposalOps {
    std::function<std::vector<float>(const std::vector<int32_t>&)> embeddings;
    std::function<std::vector<float>(const std::vector<float>&, const std::vector<int64_t>&)> forward;
    std::function<std::vector<float>(const float*, int)> logits;
};
std::vector<SelectorStep> select_proposals(const ProposalOps&, const Selector&,
    int32_t anchor, int64_t first_position, int block_rows,
    float temperature, const float* uniforms = nullptr);
}
