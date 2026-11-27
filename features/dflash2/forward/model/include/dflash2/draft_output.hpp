#pragma once
#include <cstdint>
#include <vector>
#include <dflash2/forward_gpu.hpp>

namespace strata::poly { class Engine; }
namespace herd::dflash2 {
// Uses the target engine's real token table and output matrix. This diagnostic
// interface is synchronous and requires exclusive access to the engine.
class TargetTokenIO {
public:
    explicit TargetTokenIO(strata::poly::Engine& engine);
    void embeddings(const int32_t* ids, int rows, float* output) const;
    std::vector<float> logits(const float* hidden, int rows) const;
private:
    strata::poly::Engine& engine_;
};

}
