#include <dflash2/window_driver.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace herd::dflash2 {
Verification WindowDriver::verify(int32_t anchor, const std::vector<int32_t>& candidates) {
    if (poisoned_) throw std::logic_error("dflash2 target window: binding is poisoned");
    const int64_t pos = target_.position();
    const int64_t limit = target_.max_context();
    const int max_window = target_.max_window();
    if (candidates.size() > 7 || max_window < 1 || candidates.size() >= size_t(max_window) ||
        pos < 0 || limit < pos || int64_t(candidates.size()) + 1 > limit - pos)
        throw std::invalid_argument("dflash2 target window: invalid length or context");
    std::vector<int32_t> tokens;
    tokens.reserve(candidates.size() + 1);
    tokens.push_back(anchor);
    tokens.insert(tokens.end(), candidates.begin(), candidates.end());
    // Even a failed window may have changed GPU/recurrent state. Never guess
    // whether it is safe to continue after an exception or contract violation.
    poisoned_ = true;
    // HERD_DFLASH2_PROFILE measures the half of a round the drafter does not
    // own: the target's own forward over the whole window plus the pick and the
    // keep. Without it, the only round costs on record are the draft stage's,
    // and a break-even comparison prices the window by inference instead of by
    // measurement. The clock runs only when the variable is set, so a normal
    // round pays one getenv per window.
    const bool profile = std::getenv("HERD_DFLASH2_PROFILE") != nullptr;
    using Clock = std::chrono::steady_clock;
    const auto begin = profile ? Clock::now() : Clock::time_point{};
    target_.window(tokens.data(), int(tokens.size()));
    const double window_ms = profile
        ? std::chrono::duration<double, std::milli>(Clock::now() - begin).count() : 0.0;
    if (target_.position() != pos) throw std::logic_error("dflash2 target window: window advanced position");
    int accepted = 0;
    int32_t next = target_.pick(0);
    // A matched end token is not committed: it stops the sequence, so the
    // caller emits it and stops instead of feeding it back for another row.
    // Every end token counts, not the first one the model happens to list.
    while (accepted < int(candidates.size()) && next == candidates[accepted] && !target_.is_end(next)) {
        // The guess becomes committed history before the next row is sampled,
        // as it would if the same token had been decoded and shown on its own.
        if (!target_.accepted(candidates[accepted])) {
            target_.keep(accepted + 1);
            if (target_.position() != pos + accepted + 1)
                throw std::logic_error("dflash2 target window: keep advanced wrong number of rows");
            // The engine is settled, but the shown token is still absent from
            // it. To resume this sequence, use that token as the next anchor and
            // retain the sampler history; do not emit it again.
            if (profile)
                std::fprintf(stderr, "[draft-window] rows=%d guessed=%d accepted=%d verify=%.3f total=%.3f ms early=1\n",
                             int(tokens.size()), int(candidates.size()), accepted, window_ms,
                             std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
            return {accepted, next, true, true};
        }
        ++accepted;
        next = target_.pick(accepted);
    }
    target_.keep(accepted + 1);
    if (target_.position() != pos + accepted + 1)
        throw std::logic_error("dflash2 target window: keep advanced wrong number of rows");
    poisoned_ = false;
    if (profile)
        std::fprintf(stderr, "[draft-window] rows=%d guessed=%d accepted=%d verify=%.3f total=%.3f ms\n",
                     int(tokens.size()), int(candidates.size()), accepted, window_ms,
                     std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
    return {accepted, next, target_.is_end(next), false};
}
}
