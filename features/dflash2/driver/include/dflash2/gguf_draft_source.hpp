#pragma once
#include <dflash2/draft_session.hpp>
#include <dflash2/gguf_provider.hpp>
#include <dflash2/gguf_weights.hpp>
#include <dflash2/loader.hpp>
#include <dflash2/prefix_context.hpp>
#include <dflash2/selector.hpp>
#include <dflash2/selector_gpu.hpp>
#include <memory>

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace herd::dflash2 {

class TargetTokenIO;

// The real Q4_K_M DFlash2 drafter behind a DraftSession: it builds the block
// from the target's own embeddings and output matrix, runs the six drafter
// layers on the GPU, and selects one token per position.
//
// It is a DraftSource, so a missing prefix or an unusable block yields an empty
// proposal and generation continues one token at a time. A failure inside the
// drafter is not swallowed: a broken checkpoint or a lost device must not turn
// into a silent slowdown that looks like a poor acceptance rate.
//
// One instance owns its checkpoint mapping, projections, stream and RNG, so it
// must not be used from two sequences concurrently. The target engine it reads
// embeddings and logits from must be idle and must not be rebinding: the calls
// land on the engine's own stream.
class GgufDraftSource final : public DraftSource {
public:
    // Target features for the block that starts at `position`: contiguous rows
    // ending at position-1, as PrefixContext requires, with `taps` and `hidden`
    // set to the target's geometry. Called once per step. A view that omits the
    // layout is refused, so a mis-strided prefix never reaches the GPU.
    using PrefixProvider = std::function<PrefixContext(int64_t position)>;

    struct Config {
        float temperature = 0.0f;  // 0 selects greedily, matching a greedy target
        int top_k = 16;            // selector shortlist width, from the checkpoint
        uint64_t seed = 0x5dece1fe5eedull;
    };

    // `checkpoint` is the DFlash2 Q4_K_M GGUF. `target` must outlive this object
    // and is used only through TargetTokenIO. Throws std::invalid_argument when
    // the checkpoint is not the Qwen3.6 DFlash2 geometry, when the provider is
    // empty, or when the configuration is out of range.
    GgufDraftSource(TargetTokenIO& target, const std::string& checkpoint,
                    PrefixProvider provider);
    GgufDraftSource(TargetTokenIO& target, const std::string& checkpoint,
                    PrefixProvider provider, Config config);

    // Returns at most max_rows guesses after `anchor`; empty when the prefix is
    // unusable or the drafter offers nothing. `position` is the anchor's own
    // absolute position, so the block starts there.
    std::vector<int32_t> propose(int32_t anchor, int64_t position, int max_rows) override;

private:
    Loader loader_;
    ModelWeights weights_;
    GgufMatrixProvider matrices_;
    Selector selector_;
    std::shared_ptr<SelectorGpuContext> selector_gpu_;
    TargetTokenIO& target_;
    PrefixProvider provider_;
    float temperature_;
    std::mt19937_64 rng_;
    // One uniform per block row; sized once so a step allocates nothing.
    std::vector<float> uniforms_;
};

}  // namespace herd::dflash2
