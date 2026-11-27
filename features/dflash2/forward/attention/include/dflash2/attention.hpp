#pragma once

#include <cstdint>

namespace herd::dflash2 {

// CPU reference for the DFlash2 Qwen3 attention block.
//
// Matrices are row-major. q is [q_len, q_heads, dim]; k and v are
// [key_len, kv_heads, dim]; output is [q_len, q_heads, dim]. The caller
// performs q/k/v projections, concatenates target-context and block keys in
// the order their positions describe, and applies the output projection.
//
// This function owns exactly these responsibilities:
//   * per-head RMS normalization of q and k (never v),
//   * NeoX-style rotary embedding of q and k,
//   * GQA head lookup: query head h reads kv head h / (q_heads / kv_heads),
//   * the DFlash2 visibility mask on the supplied positions,
//   * stable softmax and the weighted v sum.
//
// is_causal=false with a positive sliding_window is the surrounding DFlash2
// block mask: both the past and future directions are limited by the window.
// is_causal=true limits keys before the query to the window. A non-positive
// sliding_window disables the window. Positions must be non-null when the
// corresponding length is nonzero.
//
// All accumulation uses double precision in this reference. It is not a
// production kernel and does not perform dropout, attention sinks, ALiBi, or
// multimodal rotary sections. If the checkpoint uses rotary section axes, the
// caller must split those axes before calling the scalar-position utilities.
void attention(const float* q, const float* k, const float* v,
               int q_len, int key_len, int q_heads, int kv_heads, int dim,
               const float* q_norm_weight, const float* k_norm_weight,
               const int64_t* q_positions, const int64_t* k_positions,
               float eps, int rotary_dim, float rope_theta,
               bool is_causal, int sliding_window, float* output);

// Helpers used by attention() and exposed so its individual duties can be
// tested independently. Both modify x in place.
// x is [rows, heads, dim], with one RMS normalization over each dim vector.
void rms_norm_heads(float* x, int rows, int heads, int dim,
                    const float* weight, float eps);

// Applies the first rotary_dim values of every dim-wide head. rotary_dim must
// be even and no larger than dim. Positions are absolute token positions.
void apply_rope(float* x, int rows, int heads, int dim,
                const int64_t* positions, int rotary_dim, float rope_theta);

} // namespace herd::dflash2
