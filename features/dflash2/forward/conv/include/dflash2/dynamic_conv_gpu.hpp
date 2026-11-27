#pragma once
#include <cstddef>

namespace herd::dflash2 {
// Device pointers; launches asynchronously on the supplied HIP stream.
void grouped_dynamic_conv_gpu(const float* input, const float* dynamic, const float* base,
                              float* output, std::size_t rows, std::size_t width,
                              std::size_t group_size, std::size_t kernel, void* stream);
}
