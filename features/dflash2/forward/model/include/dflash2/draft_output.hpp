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
    ~TargetTokenIO();
    TargetTokenIO(const TargetTokenIO&) = delete;
    TargetTokenIO& operator=(const TargetTokenIO&) = delete;
    void embeddings(const int32_t* ids, int rows, float* output) const;
    std::vector<float> logits(const float* hidden, int rows) const;
    // Uploads the hidden rows and runs the output matrix product on the device,
    // then hands back the device pointers instead of copying the whole
    // vocabulary to the host. The caller must queue its own work on the
    // returned stream: that is where the product was enqueued.
    void logits_device(const float* hidden, int rows, const float** device_logits,
        const float** device_hidden, void** stream) const;
private:
    strata::poly::Engine& engine_;
    // Device scratch owned here for the lifetime of the object: a proposal
    // carries at most seven rows, so both buffers are allocated once. A fresh
    // hipMalloc/hipFree pair per round would synchronise the device twice on
    // the draft critical path.
    float* device_hidden_ = nullptr;
    float* device_logits_ = nullptr;
};

}
