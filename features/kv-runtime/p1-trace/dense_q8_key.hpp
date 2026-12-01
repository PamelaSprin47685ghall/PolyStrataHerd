#pragma once

#include <saw/gpu.hpp>

#include <cstddef>
#include <cstdint>

namespace herd::kv::p1 {

inline constexpr std::size_t dense_q8_key_max_rows = 128;
inline constexpr std::size_t dense_q8_key_width = 512;
inline constexpr std::size_t dense_q8_key_scale_width = dense_q8_key_width / 32;

// Private Sage diagnostic. codes/scales specify source_rows in the pinned
// native layout; native_k specifies at least start+count rows with 512 FP16
// words per row. All are device pointers to absolute row zero. One status
// per requested row (relative to start) is written on the supplied stream.
// Reject nonfinite scales and binary16 overflow; an invalid row doesn't
// commit any output. Synchronize and check every status before use.
// Matches the pinned staged dequant materialization, not necessarily the
// arithmetic of upstream's short Q8 attention dot.
hipError_t decode_native_q8_key_dense_f16(const std::int8_t* codes, const std::uint16_t* scales,
    std::size_t source_rows, std::size_t start, std::size_t count, std::uint16_t* native_k,
    herd::saw::gpu::Status* statuses, hipStream_t stream);

}  // namespace herd::kv::p1
