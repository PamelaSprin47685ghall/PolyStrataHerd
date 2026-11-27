#include <dflash2/dynamic_conv.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace herd::dflash2 {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("DFlash2 dynamic convolution: shape overflow");
    return a * b;
}

bool overlaps(const float* a, std::size_t an, const float* b, std::size_t bn) {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    const auto as = product(an, sizeof(float));
    const auto bs = product(bn, sizeof(float));
    if (x > std::numeric_limits<std::uintptr_t>::max() - as ||
        y > std::numeric_limits<std::uintptr_t>::max() - bs)
        throw std::overflow_error("DFlash2 dynamic convolution: address overflow");
    return x < y + bs && y < x + as;
}
}  // namespace

void grouped_dynamic_conv(const float* input, const float* dynamic, const float* base,
                          float* output, std::size_t rows, std::size_t width,
                          std::size_t group_size, std::size_t kernel) {
    if (!rows || !width || !group_size || !kernel || width % group_size ||
        !input || !dynamic || !base || !output)
        throw std::invalid_argument("DFlash2 dynamic convolution: invalid shape or pointer");
    const auto groups = width / group_size;
    const auto data_size = product(rows, width);
    const auto base_size = product(kernel, width);
    const auto dynamic_size = product(product(rows, kernel), groups);
    if (overlaps(output, data_size, input, data_size) ||
        overlaps(output, data_size, base, base_size) ||
        overlaps(output, data_size, dynamic, dynamic_size))
        throw std::invalid_argument("DFlash2 dynamic convolution: output overlaps an input");
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            float sum = 0.0f;
            const auto available = row + 1 < kernel ? row + 1 : kernel;
            for (std::size_t offset = 0; offset < available; ++offset) {
                const float value = input[(row - offset) * width + col];
                sum += base[offset * width + col] * value;
                sum += dynamic[(row * kernel + offset) * groups + col / group_size] * value;
            }
            output[row * width + col] = sum;
        }
    }
}
}  // namespace herd::dflash2
