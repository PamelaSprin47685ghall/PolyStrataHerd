#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include "saw/value_precision_hip.hpp"

namespace herd::saw::gpu {
// Experimental H16 / one binary16 scale per 256-float physical head.
// Codes are contiguous [head row][128] bytes, scales [head row] uint16_t.
// A launch error is returned immediately. Consumers must synchronize the
// stream and inspect every status before publishing any output.
inline constexpr std::size_t channels = 256;
inline constexpr std::size_t code_bytes = channels / 2;
enum class Status : std::uint32_t { ok, nonfinite_input, scale_overflow, invalid_packed, no_visible_key };
struct Rows {
    std::uint8_t* codes = nullptr;
    std::uint16_t* scales = nullptr;
    std::size_t count = 0;
};
struct ConstRows {
    const std::uint8_t* codes = nullptr;
    const std::uint16_t* scales = nullptr;
    std::size_t count = 0;
};

hipError_t encode(const float* source, Rows dest, bool rotate, Status* statuses, hipStream_t stream);
hipError_t decode(ConstRows source, float* dest, bool inverse_rotate, Status* statuses, hipStream_t stream);

// Correctness baseline: a CTA for one post-RoPE query/physical head. This
// consumes only the explicit visible prefix; no recorded position logic.
hipError_t attend(const float* post_rope_query, ConstRows keys, ConstRows values,
                   std::size_t visible_rows, bool rotated_values,
                   float* result, Status* status, hipStream_t stream);

// Same CTA math as attend, once per (token, query head) in a single launch.
// Host arrays have kv_heads entries (copied at launch); their payloads and
// queries/output/statuses are on the device. Physical head h owns a contiguous
// group of query_heads / kv_heads query heads. Layouts are [token][qh][256]
// and [token][qh] for float rows and statuses, respectively. Logical query t
// sees packed rows [0,start+t] inclusive. No rewind or recordable position state.
inline constexpr std::size_t attend_span_max_kv_heads = 16;
hipError_t attend_span(const float* queries, const ConstRows* keys_by_head, const ConstRows* values_by_head,
                       std::size_t kv_heads, std::size_t query_heads, std::size_t start, std::size_t tokens,
                       bool rotated_values, float* output, Status* statuses, hipStream_t stream);
// Private preflight: contiguous source [rows][row_width], one status per
// row. No output data or quantization; consumer must fence and inspect all.
hipError_t validate_finite_rows(const float* source, std::size_t rows, std::size_t row_width,
                                Status* statuses, hipStream_t stream);

// Private quality ablation: same S4 K/causal CTA, native-domain Q8_0 V.
// The engine (not this reader) owns the Q8 writer and the V representation.
// Q8 descriptors are host arrays with device payloads, like attend_span.
hipError_t attend_span_s4_q8_v(const float* queries, const ConstRows* keys_by_head,
                              const diagnostic::PolyQ8ValueHead* values_by_head,
                              std::size_t kv_heads, std::size_t query_heads,
                              std::size_t start, std::size_t tokens,
                              float* output, Status* statuses, hipStream_t stream);
// Exactness control only: native-domain Q and native Q8_0 K/V, but the
// same GQA routing, causal support, and CTA softmax as the SAW diagnostics.
hipError_t attend_span_q8_q8(const float* queries, const diagnostic::PolyQ8Head* keys_by_head,
                              const diagnostic::PolyQ8Head* values_by_head,
                              std::size_t kv_heads, std::size_t query_heads,
                              std::size_t start, std::size_t tokens,
                              float* output, Status* statuses, hipStream_t stream);
}  // namespace herd::saw::gpu
