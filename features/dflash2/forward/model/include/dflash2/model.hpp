#pragma once

#include <cstdint>
#include <vector>

namespace herd::dflash2 {

enum class Matrix { Context, AttnConv, Query, Key, Value, Output, FfnConv, Gate, Up, Down };

// Applies a checkpoint matrix to a row-major matrix: y = x * W^T.
// Implementations must check that the requested dimensions match the actual
// weights. Context uses layer=-1; every other matrix uses layer 0..layers-1.
class MatrixProvider {
public:
    virtual ~MatrixProvider() = default;
    virtual void project(Matrix matrix, int layer, const float* x, float* y,
                         int rows, int input_width, int output_width) const = 0;
};

struct LayerWeights {
    std::vector<float> attention_norm, ffn_norm, query_norm, key_norm;
    // Each base stores [prepare/finish, kernel, hidden], contiguous.
    std::vector<float> attention_conv_base, ffn_conv_base;
};
struct ModelWeights {
    int hidden = 2048, intermediate = 6144, query_heads = 32, kv_heads = 8;
    int head_dim = 128, taps = 8, group_size = 16, kernel = 2;
    int sliding_window = 2048, rotary_dim = 128;
    float epsilon = 1e-6f, rope_theta = 10000000.0f;
    std::vector<float> context_norm, output_norm;
    std::vector<LayerWeights> layers;
};

// Reference forward without cache: target_hidden is [context_rows,taps*hidden],
// noisy_embedding is [block_rows,hidden], positions are absolute and supplied
// separately for the context and the proposed block. Output is final normalized
// [block_rows,hidden]. Caller owns embeddings, model head, selector, and cache.
// This function is CPU-only and has no GGUF or runtime integration.
std::vector<float> forward(const ModelWeights& model, const MatrixProvider& matrices,
                           const float* target_hidden, int context_rows,
                           const int64_t* context_positions,
                           const float* noisy_embedding, int block_rows,
                           const int64_t* block_positions);

}  // namespace herd::dflash2
