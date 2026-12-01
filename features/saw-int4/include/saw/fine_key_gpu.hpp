#pragma once

#include "saw/gpu.hpp"

namespace herd::saw::gpu {

// Distinct from Rows/ConstRows (one scale per 256 channels). Four FP16
// words in channel order per K row; codes and scales are separate arrays.
inline constexpr std::size_t fine_key_group_width = 64;
inline constexpr std::size_t fine_key_scale_words = channels / fine_key_group_width;
struct FineKeyRows {
    std::uint8_t* codes = nullptr;
    std::uint16_t* scales = nullptr;
    std::size_t rows = 0;
};
struct ConstFineKeyRows {
    const std::uint8_t* codes = nullptr;
    const std::uint16_t* scales = nullptr;
    std::size_t rows = 0;
};

// Input: contiguous [rows][256] post-RoPE FP32 K, to be H16-rotated.
hipError_t encode_fine_key_g64(const float* post_rope_k, FineKeyRows dest,
                               Status* statuses, hipStream_t stream);

// Decode only [start,start+count) to the native post-RoPE FP16 domain.
// native_k is pre-offset to the physical head of row zero, native_row_stride
// is in half words, and statuses[t] is relative to this span. The caller
// provides enough backing for the last requested absolute row. Encoding
// faults or a nonfinite/nonrepresentable result leave the entire row alone;
// other valid rows in the span may succeed. Fence and check every status
// before feeding the native attention kernel.
hipError_t decode_fine_key_g64_native_f16(ConstFineKeyRows source, std::size_t start,
    std::size_t count, std::uint16_t* native_k, std::size_t native_row_stride,
    Status* statuses, hipStream_t stream);

// Descriptor arrays live on host; payloads/statuses live on device. Layout
// [tokens][query_heads][256]. Query (t,h) attends to physical head
// h/(query_heads/kv_heads) over the inclusive prefix [0,start+t].
hipError_t attend_span_fine_key_g64_q8_v(const float* queries, const ConstFineKeyRows* keys_by_head,
    const diagnostic::PolyQ8ValueHead* values_by_head, std::size_t kv_heads, std::size_t query_heads,
    std::size_t start, std::size_t tokens, float* output, Status* statuses, hipStream_t stream);

}  // namespace herd::saw::gpu
