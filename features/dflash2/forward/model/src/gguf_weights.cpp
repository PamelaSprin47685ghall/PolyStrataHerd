#include <dflash2/gguf_weights.hpp>
#include <dflash2/loader.hpp>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace herd::dflash2 {
namespace {

// Copy one F32 tensor after checking that its declared shape, payload length
// and contents are all what the reference model expects. A quantized tensor or
// a differently sized one is a configuration error, not a value to coerce.
std::vector<float> f32_values(const Loader& checkpoint, const std::string& name,
                              std::size_t expected) {
    const TensorView& view = checkpoint.tensor(name);
    if (view.type != 0)  // GGML_TYPE_F32
        throw std::invalid_argument("DFlash2 weights: " + name + " is not F32");
    std::size_t elements = 1;
    for (const uint64_t dimension : view.shape) {
        if (dimension == 0 || elements > SIZE_MAX / dimension)
            throw std::invalid_argument("DFlash2 weights: invalid shape for " + name);
        elements *= static_cast<std::size_t>(dimension);
    }
    if (elements != expected)
        throw std::invalid_argument("DFlash2 weights: " + name + " has " +
                                    std::to_string(elements) + " values, expected " +
                                    std::to_string(expected));
    if (view.bytes != elements * sizeof(float))
        throw std::invalid_argument("DFlash2 weights: " + name + " has an inconsistent byte count");
    if (!view.data)
        throw std::runtime_error("DFlash2 weights: " + name + " has no mapped payload");
    std::vector<float> values(expected);
    std::memcpy(values.data(), view.data, view.bytes);
    for (const float value : values)
        if (!std::isfinite(value))
            throw std::invalid_argument("DFlash2 weights: " + name + " contains a non-finite value");
    return values;
}

} // namespace

ModelWeights assemble_model_weights(const Loader& checkpoint) {
    ModelWeights model;
    // The geometry is fixed by the Qwen3.6 DFlash2 checkpoint the loader
    // validates; keep these in step with ModelWeights' defaults.
    if (model.hidden != 2048 || model.intermediate != 6144 || model.query_heads != 32 ||
        model.kv_heads != 8 || model.head_dim != 128 || model.taps != 8 ||
        model.group_size != 16 || model.kernel != 2)
        throw std::logic_error("DFlash2 weights: ModelWeights defaults no longer match the layout");

    const std::size_t hidden = static_cast<std::size_t>(model.hidden);
    const std::size_t conv_base = std::size_t(2) * std::size_t(model.kernel) * hidden;
    model.context_norm = f32_values(checkpoint, "enc.output_norm.weight", hidden);
    model.output_norm = f32_values(checkpoint, "output_norm.weight", hidden);
    model.layers.clear();
    model.layers.reserve(6);
    for (int layer = 0; layer < 6; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        LayerWeights weights;
        weights.attention_norm = f32_values(checkpoint, prefix + "attn_norm.weight", hidden);
        weights.ffn_norm = f32_values(checkpoint, prefix + "ffn_norm.weight", hidden);
        weights.query_norm = f32_values(checkpoint, prefix + "attn_q_norm.weight",
                                        static_cast<std::size_t>(model.head_dim));
        weights.key_norm = f32_values(checkpoint, prefix + "attn_k_norm.weight",
                                      static_cast<std::size_t>(model.head_dim));
        weights.attention_conv_base = f32_values(checkpoint, prefix + "attn_conv_base", conv_base);
        weights.ffn_conv_base = f32_values(checkpoint, prefix + "ffn_conv_base", conv_base);
        model.layers.push_back(std::move(weights));
    }
    return model;
}

} // namespace herd::dflash2
