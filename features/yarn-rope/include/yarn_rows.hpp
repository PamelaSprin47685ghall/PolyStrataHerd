#pragma once

#include <cstddef>

namespace herd::yarn {

// x_stride is the distance between heads, not between tokens. Both the
// input projections and the packed output contain all heads of one token
// before the next; explicit turn positions are interleaved with KV rows.
template <class Rotate>
void rotate_rows(const float* x, float* y, int x_stride, int dim, int heads,
                 int rows, const long long* turns, Rotate&& rotate) {
    const auto input_row = static_cast<std::size_t>(heads) * x_stride;
    const auto output_row = static_cast<std::size_t>(heads) * dim;
    for (int r = 0; r < rows; ++r)
        rotate(x + r * input_row, y + r * output_row, turns ? 0L : static_cast<long>(r),
               turns ? turns + 2 * r : nullptr);
}

}  // namespace herd::yarn
