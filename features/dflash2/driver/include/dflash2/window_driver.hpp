#pragma once
#include <cstdint>
#include <vector>

namespace herd::dflash2 {
// Engine::window evaluates the anchor and guesses without advancing position.
// pick(row) must apply the same sampler and history as ordinary decoding.
// Engine::keep commits at least the anchor and restores recurrent state.
class TargetWindow {
public:
    virtual ~TargetWindow() = default;
    virtual int64_t position() const = 0;
    virtual int64_t max_context() const = 0;
    virtual int max_window() const = 0;
    virtual void window(const int32_t* tokens, int count) = 0;
    virtual int32_t pick(int row) = 0;
    virtual void keep(int count) = 0;
    // Called once per accepted guess, after its target row matched and before
    // the next row is sampled. The implementation appends the token to the
    // sampler's history, exactly as showing a decoded token does: a sampler
    // with a repetition, frequency or presence penalty that cannot see an
    // accepted guess scores the next row against the wrong history, and with a
    // window the answer diverges from the same tokens decoded one at a time.
    // The anchor is not passed: ordinary decoding has already shown it before
    // the window, so only the guesses after it are new history.
    // Show the matched token and add it to sampling history. Return false if
    // output must stop (cancellation or length limit). That token was shown,
    // but must not be committed or emitted again.
    virtual bool accepted(int32_t token) = 0;
    // True for every token that ends the sequence. Qwen3.6 carries several
    // end-of-sequence ids and the ordinary decoder tests them as a list, so a
    // single id would let a window commit a token that already ends the answer.
    // Acceptance stops at the first one: committing tokens past it would keep
    // decoding a finished sequence. False for everything means the model has
    // no end token.
    virtual bool is_end(int32_t token) const = 0;
};

struct Verification {
    int accepted;          // accepted guesses after the anchor
    // First target token not already committed. The caller emits and feeds it
    // unless already_shown is true; sampling it again would advance the RNG twice.
    int32_t next_token;
    // True on EOS or when accepted() requests a stop. EOS is not yet shown;
    // a callback stop has already shown next_token, as indicated below.
    bool finished;
    // True when accepted() already showed next_token and requested a stop.
    bool already_shown;
};

// Own one driver per bound sequence. The target and its sampler must not be
// accessed concurrently. A failed target operation makes this binding unusable:
// callers must restore or replace the engine before creating a new driver.
// A callback-requested stop also spends the binding. To resume the same
// sequence with a new driver, preserve sampler history and use the already
// shown, uncommitted token as its next anchor without showing it again.
class WindowDriver {
public:
    explicit WindowDriver(TargetWindow& target) : target_(target) {}
    Verification verify(int32_t anchor, const std::vector<int32_t>& candidates);
    bool poisoned() const noexcept { return poisoned_; }
    // The bound window, for a caller that must size a guess by the context
    // left. It grants no extra right to touch the engine between window() and
    // keep(): only violate() is replaced, and the settled() contract stands.
    TargetWindow& target() noexcept { return target_; }
    const TargetWindow& target() const noexcept { return target_; }
private:
    TargetWindow& target_;
    bool poisoned_ = false;
};
}
