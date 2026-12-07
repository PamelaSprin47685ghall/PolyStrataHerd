#pragma once
#include <cstddef>
#include <cstdint>

namespace herd::ink_kv {
// Queries and relative vectors have already passed Inkling's per-head clip and
// position-dependent log scaling. K/V are decoded rows in original coordinates.
// Output includes the sink softmax contribution and the sigmoid output gate.
struct Attention {
    const float* query;
    const float* relative;
    const float* relative_bias;
    const float* sink;
    const float* gate;
    const float* keys;
    const float* values;
    float* output;
    std::int64_t first_position;
    int rows, heads, kv_heads, dim, n_rel, extent, capacity, window, ring;
};
// No allocations or synchronization; returns false before launching on unsupported
// geometry. The caller must guarantee cache visibility on the supplied stream.
bool attend_decoded(const Attention& attention, void* stream) noexcept;
bool attend_compressed(const Attention&, const void* keys, const void* values, int layout,
                       const long long* at, float* scratch, std::size_t scratch_floats, void* stream) noexcept;
// Decode the requested interval into absolute-position FP32 rows.
bool decode_fp32(const void* keys, const void* values, float* output_k, float* output_v,
                 int heads, int first, int count, int layout, void* stream) noexcept;
void store_q4k(const float* input,void* output,int width,int64_t pos,int rows,const long long* at,void* stream);
void scatter_saw(const void* keys, const uint16_t* key_scales, const void* values,
                 const uint16_t* value_scales, void* out_keys, void* out_values,
                 int width, int64_t pos, int rows, const long long* at, void* stream);
}
