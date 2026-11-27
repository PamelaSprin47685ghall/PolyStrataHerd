#include <dflash2/proposal.hpp>
#include <dflash2/draft_output.hpp>
#include <dflash2/forward_gpu.hpp>
#include <dflash2/gguf_provider.hpp>
#include <stdexcept>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace herd::dflash2 {
std::vector<SelectorStep> propose_diagnostic(TargetTokenIO& target,
    const ModelWeights& weights, const GgufMatrixProvider& matrices,
    const Selector& selector, const float* features, int context_rows,
    const int64_t* context_positions, int32_t anchor, int64_t first,
    int rows, float temperature, const float* uniforms, const uint64_t revision) {
    if (weights.hidden != 2048 || weights.taps != 8 || weights.layers.size() != 6 ||
        context_rows < 0 || (context_rows && (!features || !context_positions)))
        throw std::invalid_argument("DFlash2 proposal: invalid model or context");
    if (first < context_rows)
        throw std::invalid_argument("DFlash2 proposal: invalid prefix positions");
    for (int i = 0; i < context_rows; ++i)
        if (context_positions[i] != first - context_rows + i)
            throw std::invalid_argument("DFlash2 proposal: prefix must be contiguous and precede the block");
    // Context projections are row-local. Every query position is at or after
    // first, so positions <= first-window are invisible to all block queries.
    // Do not upload or project them, but retain the original absolute positions.
    const int visible = visible_prefix_rows(context_rows, weights.sliding_window);
    const int skipped = context_rows - visible;
    const float* visible_features = visible ? features + size_t(skipped) * weights.taps * weights.hidden : nullptr;
    const int64_t* visible_positions = visible ? context_positions + skipped : nullptr;
    using Clock = std::chrono::steady_clock;
    const bool profile = std::getenv("HERD_DFLASH2_PROFILE") != nullptr;
    double embeddings_ms = 0, forward_ms = 0, logits_ms = 0;
    const auto start = profile ? Clock::now() : Clock::time_point{};
    ProposalOps ops;
    ops.embeddings = [&](const std::vector<int32_t>& ids) {
        std::vector<float> out(ids.size() * 2048);
        const auto begin = profile ? Clock::now() : Clock::time_point{};
        target.embeddings(ids.data(), int(ids.size()), out.data());
        if (profile) embeddings_ms += std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
        return out;
    };
    ops.forward = [&](const std::vector<float>& embeddings, const std::vector<int64_t>& pos) {
        const auto begin = profile ? Clock::now() : Clock::time_point{};
        auto result = forward_gpu(weights, matrices, visible_features, visible, visible_positions,
                           embeddings.data(), int(pos.size()), pos.data(), revision);
        if (profile) forward_ms += std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
        return result;
    };
    ops.logits = [&](const float* hidden, int n) {
        const auto begin = profile ? Clock::now() : Clock::time_point{};
        auto result = target.logits(hidden, n);
        if (profile) logits_ms += std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
        return result;
    };
    auto result = select_proposals(ops, selector, anchor, first, rows, temperature, uniforms);
    if (profile) {
        const double total = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        std::fprintf(stderr, "[draft-stage] prefix=%d embeddings=%.3f forward=%.3f logits=%.3f selector_other=%.3f total=%.3f ms\n", visible, embeddings_ms, forward_ms, logits_ms, total-embeddings_ms-forward_ms-logits_ms, total);
    }
    return result;
}
}
