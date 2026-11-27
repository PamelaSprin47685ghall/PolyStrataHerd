#include <dflash2/proposal.hpp>
#include <limits>
#include <stdexcept>

namespace herd::dflash2 {
int visible_prefix_rows(int context_rows, int sliding_window) {
    if (context_rows < 0 || sliding_window < 0)
        throw std::invalid_argument("DFlash2 proposal: invalid prefix window");
    if (sliding_window == 0 || context_rows < sliding_window) return context_rows;
    return sliding_window - 1;
}

std::vector<SelectorStep> select_proposals(const ProposalOps& ops, const Selector& selector,
    int32_t anchor, int64_t first, int rows, float temperature, const float* uniforms) {
    constexpr int hidden = 2048, vocab = 248320, mask = 248077;
    if (!ops.embeddings || !ops.forward || !ops.logits || anchor < 0 || anchor >= vocab ||
        first < 0 || rows < 2 || rows > 8 || first > std::numeric_limits<int64_t>::max() - rows + 1)
        throw std::invalid_argument("DFlash2 proposal: invalid operations or block");
    std::vector<int32_t> ids(rows, mask);
    ids[0] = anchor;
    std::vector<int64_t> positions(rows);
    for (int i = 0; i < rows; ++i) positions[i] = first + i;
    auto embeddings = ops.embeddings(ids);
    if (embeddings.size() != size_t(rows) * hidden)
        throw std::runtime_error("DFlash2 proposal: bad embedding shape");
    auto state = ops.forward(embeddings, positions);
    if (state.size() != size_t(rows) * hidden)
        throw std::runtime_error("DFlash2 proposal: bad forward shape");
    // Official DFlash selects the last block_size-1 hidden rows, not the
    // anchor row: output row i predicts the token at first+i+1.
    const float* candidate_states = state.data() + hidden;
    // A batched accelerator reads the target's own device logits, so the host
    // copy of the whole vocabulary is never materialised on that path.
    std::vector<float> logits;
    const float* host_logits = nullptr;
    if (!selector.has_prepare_batch()) {
        logits = ops.logits(candidate_states, rows - 1);
        if (logits.size() != size_t(rows - 1) * vocab)
            throw std::runtime_error("DFlash2 proposal: bad logits shape");
        host_logits = logits.data();
    }
    return selector.select(candidate_states, host_logits, rows - 1, anchor, temperature, uniforms);
}
}
