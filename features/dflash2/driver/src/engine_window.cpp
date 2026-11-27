#include <dflash2/engine_window.hpp>
#include <engine.hpp>
#include <stdexcept>
#include <utility>

namespace herd::dflash2 {
EngineWindow::EngineWindow(strata::poly::Engine& engine, Sampler sampler, Accepted accepted,
                           Ends ends, Evaluate evaluate)
    : engine_(engine), sampler_(std::move(sampler)), accepted_(std::move(accepted)),
      ends_(std::move(ends)), evaluate_(std::move(evaluate)) {
    if (!sampler_) throw std::invalid_argument("dflash2 engine window: missing sampler");
    // A missing end test cannot be defaulted to "no end token": the model has
    // several, and a window that commits one keeps decoding a finished answer.
    if (!ends_) throw std::invalid_argument("dflash2 engine window: missing end-token test");
    // A missing history callback would sample every later row of the window
    // against a history that lacks the guesses accepted before it. That is a
    // silent divergence from ordinary decoding, so refuse it up front.
    if (!accepted_) throw std::invalid_argument("dflash2 engine window: missing accepted-token history");
}
int64_t EngineWindow::position() const { return engine_.pos(); }
int64_t EngineWindow::max_context() const { return engine_.max_context(); }
int EngineWindow::max_window() const { return engine_.max_window(); }
void EngineWindow::window(const int32_t* tokens, int count) {
    if (rows_ || !tokens || count < 1 || count > engine_.max_window())
        throw std::logic_error("dflash2 engine window: invalid or unsettled window");
    // Mark unsettled first: an exception from the target may leave its state dirty.
    rows_ = count;
    if (evaluate_) evaluate_(tokens, count);
    else engine_.window(tokens, count);
}
int32_t EngineWindow::pick(int row) {
    if (row < 0 || row >= rows_) throw std::out_of_range("dflash2 engine window: invalid logit row");
    return sampler_(engine_.logits_of(row), engine_.n_vocab());
}
void EngineWindow::keep(int count) {
    if (count < 1 || count > rows_) throw std::logic_error("dflash2 engine window: invalid keep count");
    engine_.keep(count);
    rows_ = 0;
}
bool EngineWindow::accepted(const int32_t token) { return accepted_(token); }
}
