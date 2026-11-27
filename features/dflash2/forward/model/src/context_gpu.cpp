#include <dflash2/context_gpu.hpp>
#include <dflash2/elementwise_gpu.hpp>
#include <dflash2/gguf_provider.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace herd::dflash2 {
void prepare_context_gpu(const GgufMatrixProvider& provider, const float* features,
                         const float* norm_weights, float* output,
                         int rows, int hidden, int taps, float epsilon) {
    if (!features || !norm_weights || !output || rows <= 0 || hidden <= 0 || taps <= 0 ||
        hidden > std::numeric_limits<int>::max() / taps || !(epsilon > 0) || !std::isfinite(epsilon))
        throw std::invalid_argument("DFlash2 GPU context: invalid arguments");
    provider.project_device(Matrix::Context, -1, features, output, rows, hidden * taps, hidden);
    gpu::rms_norm_heads(output, rows, 1, hidden, norm_weights, epsilon, provider.stream());
}
}
