#include <dflash2/gguf_draft_source.hpp>
#include <dflash2/draft_output.hpp>
#include <dflash2/proposal.hpp>

#include <stdexcept>
#include <cstdlib>
#include <cstring>

namespace herd::dflash2 {

GgufDraftSource::GgufDraftSource(TargetTokenIO& target, const std::string& checkpoint,
                                PrefixProvider provider)
    : GgufDraftSource(target, checkpoint, std::move(provider), Config{}) {}

GgufDraftSource::GgufDraftSource(TargetTokenIO& target, const std::string& checkpoint,
                                PrefixProvider provider, const Config config)
    : loader_(checkpoint),
      weights_(assemble_model_weights(loader_)),
      matrices_(loader_),
      selector_(loader_.tensor("selector_hidden.weight"),
                loader_.tensor("selector_predecessor.weight"),
                loader_.tensor("selector_successor.weight"), config.top_k),
      target_(target),
      provider_(std::move(provider)),
      temperature_(config.temperature),
      rng_(config.seed) {
    const char* backend = std::getenv("HERD_DFLASH2_SELECTOR");
    if (backend && std::strcmp(backend, "gpu") == 0) {
        selector_gpu_ = std::make_shared<SelectorGpuContext>(selector_.projection_weights().data(),
            selector_.rank(), selector_.hidden_size(), selector_.vocab(), config.top_k);
        selector_.set_prepare([gpu = selector_gpu_](const float* logits, const float* hidden,
                              std::vector<int32_t>& ids, std::vector<float>& projection) {
            auto result = gpu->prepare(logits, hidden);
            ids = std::move(result.candidates);
            projection = std::move(result.projection);
        });
    }
    if (!provider_) throw std::invalid_argument("DFlash2 draft source: missing prefix provider");
    if (!(temperature_ >= 0.0f) || temperature_ > 100.0f)
        throw std::invalid_argument("DFlash2 draft source: temperature must be 0..100");
    // The selector's view is only as good as the model's own geometry; a
    // checkpoint that assembles but disagrees here would index past a row.
    if (weights_.hidden != 2048 || weights_.taps != 8 || weights_.layers.size() != 6)
        throw std::invalid_argument("DFlash2 draft source: checkpoint is not the Qwen3.6 drafter");
}

std::vector<int32_t> GgufDraftSource::propose(const int32_t anchor, const int64_t position,
                                              const int max_rows) {
    const int rows = block_rows_for_guesses(max_rows);
    const PrefixContext prefix = provider_(position);
    std::string why;
    if (!usable_prefix(prefix, position, weights_.taps, weights_.hidden, &why)) {
        // No draft, not an error: the caller then decodes one token at a time.
        // The reason is reported through the provider's own diagnostics; an
        // exception here would abort a generation that can proceed without it.
        return {};
    }
    const float* uniforms = nullptr;
    if (temperature_ > 0.0f) {
        // select() wants one uniform per candidate position, and a fixed
        // sequence keeps two runs of the same text comparable.
        uniforms_.resize(size_t(rows - 1));
        for (int i = 0; i < rows - 1; ++i)
            uniforms_[size_t(i)] = static_cast<float>(rng_() >> 40) * (1.0f / 16777216.0f);
        uniforms = uniforms_.data();
    }
    const std::vector<SelectorStep> steps = propose_diagnostic(
        target_, weights_, matrices_, selector_, prefix.features, prefix.rows,
        prefix.positions, anchor, position, rows, temperature_, uniforms);
    std::vector<int32_t> guesses;
    guesses.reserve(size_t(max_rows));
    for (const SelectorStep& step : steps) {
        if (int(guesses.size()) == max_rows) break;
        guesses.push_back(step.token);
    }
    return guesses;
}
}
