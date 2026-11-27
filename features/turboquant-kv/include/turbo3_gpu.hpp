#pragma once

#include <cstdint>

namespace herd::turbo3 {

// Device buffers contain rows of width floats and width/128 66-byte blocks.
// at, when non-null, is a device pointer to the first destination position.
// ring wraps store positions only; gather reads consecutive physical positions.
// Calls enqueue on the supplied HIP stream and abort on invalid host arguments
// or immediate launch errors. Buffer bounds are caller-owned.
// K rows contain width int8 codes followed by width/32 FP16 scales.
void store_key(const float* input, void* cache, int width, int64_t pos, int rows,
               const long long* at, int ring, void* stream);

void store(const float* input, void* cache, int width, int64_t pos, int rows,
           const long long* at, int ring, void* stream);
void gather(const void* cache, float* output, int width, int64_t first, int rows,
            void* stream);

} // namespace herd::turbo3
