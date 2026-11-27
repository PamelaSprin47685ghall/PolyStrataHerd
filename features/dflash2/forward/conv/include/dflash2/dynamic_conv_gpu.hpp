#pragma once
#include <cstddef>

namespace herd::dflash2 {
// Device pointers; launches asynchronously on the supplied HIP stream.
//
// `dynamic_stride` is the distance in floats between the starts of two rows of
// `dynamic`. Zero means the compact layout of `rows * kernel * (width/group_size)`
// floats. A caller that holds both halves of a projection in one buffer passes
// that buffer's row pitch instead, so no copy separates the halves. The kernel
// reads `dynamic[row*stride + t*(width/group_size) + col/group_size]`; with the
// compact stride this is the same address the compact layout names.
void grouped_dynamic_conv_gpu(const float* input, const float* dynamic, const float* base,
                              float* output, std::size_t rows, std::size_t width,
                              std::size_t group_size, std::size_t kernel, void* stream,
                              std::size_t dynamic_stride = 0);
}
