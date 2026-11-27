#pragma once

#include <cstddef>

namespace herd::dflash2 {

// DFlash2 grouped dynamic causal convolution for one independent block.
// input and output are [rows, width]; base is [kernel, width]; dynamic is
// [rows, kernel, width/group_size]. For each offset the source is row-offset,
// with zero padding before row zero. All arrays are contiguous and output
// must not overlap input, base, or dynamic. This reference does not retain a
// history across calls: the official drafter applies this operation to each
// independently proposed block.
void grouped_dynamic_conv(const float* input, const float* dynamic, const float* base,
                          float* output, std::size_t rows, std::size_t width,
                          std::size_t group_size, std::size_t kernel);

}  // namespace herd::dflash2
