#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace herd::saw::diagnostic {

// Non-owning descriptor for the pinned PolyStrata resident Q8_0 format.
// All pointers name one physical head's row-0 base; the row strides can
// include interleaved physical heads. This is not CUDA's paged Q8 format.
struct PolyQ8ValueHead {
    const std::int8_t* codes = nullptr;
    const std::uint16_t* scale_bits = nullptr;
    std::size_t code_row_stride = 0;
    std::size_t scale_row_stride = 0;
    std::size_t rows = 0;
};
using PolyQ8Head = PolyQ8ValueHead;

// Both just carry a present finite value into the parent CTA's unchanged
// SAW online-softmax reduction. Iteration/masking happens before calling.
struct ValueLane {
    float value;
    bool valid;
};

#if defined(__HIPCC__)
__device__ __forceinline__ ValueLane load_poly_q8_value(
    const PolyQ8ValueHead& src, std::size_t row, unsigned channel) {
    // The host wrapper must bound the span, overflow-check code and scale
    // strides, and reject device-buffer aliasing before launching.
    constexpr unsigned scale_group = 32;
    const auto bits = src.scale_bits[row * src.scale_row_stride + channel / scale_group];
    const auto code = src.codes[row * src.code_row_stride + channel];
    if (bits >= 0x7c00u || code == -128) return {0.f, false};
    return {static_cast<float>(code) * __half2float(__ushort_as_half(bits)), true};
}

__device__ __forceinline__ ValueLane load_dense_f16_value(
    const std::uint16_t* values, std::size_t stride, std::size_t row, unsigned channel) {
    const auto bits = values[row * stride + channel];
    if ((bits & 0x7c00u) == 0x7c00u) return {0.f, false};
    return {__half2float(__ushort_as_half(bits)), true};
}
#endif
}  // namespace herd::saw::diagnostic
