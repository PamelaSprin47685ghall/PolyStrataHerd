#pragma once
#include <cstdint>
#include <vector>
#include <dflash2/model.hpp>
namespace herd::dflash2 {
class GgufMatrixProvider;
// Synchronous diagnostic reference; host inputs/output, GPU intermediates.
// The provider and checkpoint must outlive this call.
std::vector<float> forward_gpu(const ModelWeights&, const GgufMatrixProvider&,
 const float*, int, const int64_t*, const float*, int, const int64_t*,
 uint64_t revision = 0);
}
