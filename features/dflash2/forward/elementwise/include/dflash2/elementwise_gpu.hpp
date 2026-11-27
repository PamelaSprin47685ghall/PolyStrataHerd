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

// The same normalization written to a distinct buffer: out[i] is the value the
// in-place entry would have produced at x[i]. Every accumulation, the reduction
// order and the scale expression are identical, so the two entry points agree
// bit for bit. A caller that keeps a residual in `x` normalizes straight out of
// it and skips the copy into the destination.
void rms_norm_heads_into(const float* x, float* out, int rows, int heads, int dim,
                         const float* weight, float eps, void* stream);

// gate = (gate / (1 + exp(-gate))) * up, elementwise over `count` values.
void swiglu(float* gate, const float* up, std::size_t count, void* stream);

// dst += src over `count` values.
void add_inplace(float* dst, const float* src, std::size_t count, void* stream);

}  // namespace herd::dflash2::gpu
