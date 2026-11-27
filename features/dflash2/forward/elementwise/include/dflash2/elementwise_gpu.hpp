#pragma once

#include <cstddef>

namespace herd::dflash2::gpu {

// Device-pointer elementwise kernels for the DFlash2 forward pass. Every call
// validates its arguments, launches asynchronously on `stream` (0 = default),
// and throws std::invalid_argument / std::runtime_error on a bad argument or a
// launch error. No host synchronization is performed.

// Matches the CPU rms_norm_heads reference: per (row, head) block of `dim`
// values, x *= weight / sqrt(mean(x^2) + eps). `x` is [rows, heads, dim].
void rms_norm_heads(float* x, int rows, int heads, int dim, const float* weight,
                    float eps, void* stream);

// gate = (gate / (1 + exp(-gate))) * up, elementwise over `count` values.
void swiglu(float* gate, const float* up, std::size_t count, void* stream);

// dst += src over `count` values.
void add_inplace(float* dst, const float* src, std::size_t count, void* stream);

}  // namespace herd::dflash2::gpu
