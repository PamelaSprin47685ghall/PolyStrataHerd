#pragma once
#include <dflash2/loader.hpp>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace herd::dflash2 {
struct SelectorStep {
    std::vector<int32_t> candidates;
    std::vector<float> scores;
    // Empty for greedy selection; otherwise categorical probabilities.
    std::vector<float> probabilities;
    int32_t token;
};

// CPU reference for the DFlash2 selector. Views must outlive this object.
// Random inputs are independent uniforms in [0,1); one per position is
// required when temperature is positive. The returned distribution is the
// draft probability needed by a sampling verifier.
class Selector {
public:
    Selector(const TensorView& projection, const TensorView& predecessor,
             const TensorView& successor, int top_k);
    std::vector<SelectorStep> select(const float* hidden, const float* logits,
        int positions, int32_t anchor, float temperature,
        const float* uniforms = nullptr) const;
    using Prepare = std::function<void(const float*, const float*, std::vector<int32_t>&, std::vector<float>&)>;
    void set_prepare(Prepare prepare) { prepare_ = std::move(prepare); }
    // Batched accelerator result for one whole proposal. Every buffer is
    // row-major over positions, and `logits` carries the raw logit of each
    // selected candidate so this path never needs the host vocabulary copy.
    struct Batch {
        int positions = 0;
        std::vector<int32_t> ids;       // positions * top_k
        std::vector<float> logits;      // positions * top_k
        std::vector<float> projection;  // positions * rank
    };
    using PrepareBatch = std::function<void(const float* hidden, int positions, Batch&)>;
    void set_prepare_batch(PrepareBatch prepare) { prepare_batch_ = std::move(prepare); }
    bool has_prepare_batch() const { return bool(prepare_batch_); }
    const std::vector<float>& projection_weights() const { return projection_weights_; }
    int rank() const { return rank_; }
    int hidden_size() const { return hidden_; }
    int vocab() const { return vocab_; }
private:
    Prepare prepare_;
    PrepareBatch prepare_batch_;
    TensorView predecessor_, successor_;
    std::vector<float> projection_weights_;
    int hidden_, rank_, vocab_, top_k_;
};
}
