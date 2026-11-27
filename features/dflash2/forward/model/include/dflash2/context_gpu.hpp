#pragma once

namespace herd::dflash2 {
class GgufMatrixProvider;

// Enqueue the real context projection and its RMS normalization on the
// provider's stream. All pointers are device buffers and must remain valid
// until the caller synchronizes that stream. Output is [rows, hidden].
void prepare_context_gpu(const GgufMatrixProvider& provider, const float* features,
                         const float* norm_weights, float* output,
                         int rows, int hidden, int taps, float epsilon);
}
