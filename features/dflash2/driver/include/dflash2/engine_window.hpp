#pragma once
#include <dflash2/window_driver.hpp>
#include <functional>
#include <vector>

namespace strata::poly { class Engine; }

namespace herd::dflash2 {
// Adapts one currently bound Engine sequence. The sampler is the caller's
// ordinary sampler, including its RNG and token-history updates. It receives
// the host logits row and vocabulary size. Do not call eval_picks() for this
// window: that mode leaves logits on the device instead of copying them.
// The caller must not rebind/reset the engine while a window is unsettled.
class EngineWindow final : public TargetWindow {
public:
    using Sampler = std::function<int32_t(const float*, int)>;
    // Show a matched guess, add it to the sampler's history and return false
    // when generation must stop. The callback is required.
    using Accepted = std::function<bool(int32_t)>;
    // Answers whether a token ends the sequence. The engine header exposes no
    // end-token accessor, so the caller supplies the test from the same source
    // it uses for ordinary decoding. Required: a model with several end ids
    // needs all of them, and an empty callback would silently commit one.
    using Ends = std::function<bool(int32_t)>;
    // Optional replacement for Engine::window, for example a target-layer
    // capture that itself evaluates the same window. It must leave the engine
    // in the identical unsettled state as Engine::window.
    using Evaluate = std::function<void(const int32_t*, int)>;
    EngineWindow(strata::poly::Engine& engine, Sampler sampler, Accepted accepted, Ends ends,
                 Evaluate evaluate = {});
    int64_t position() const override;
    int64_t max_context() const override;
    int max_window() const override;
    void window(const int32_t* tokens, int count) override;
    int32_t pick(int row) override;
    void keep(int count) override;
    bool accepted(int32_t token) override;
    bool is_end(int32_t token) const override { return ends_(token); }
    // False between window() and keep(), i.e. the engine holds uncommitted KV
    // rows. Destroying or discarding the adapter in that state leaves the bound
    // sequence dirty; the caller must settle or reset the engine first.
    bool settled() const noexcept { return rows_ == 0; }
private:
    strata::poly::Engine& engine_;
    Sampler sampler_;
    Accepted accepted_;
    Ends ends_;
    Evaluate evaluate_;
    int rows_ = 0;
};
}
