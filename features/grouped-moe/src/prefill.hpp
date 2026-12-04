#pragma once

#include <strata/kernels/iq_kernels.hpp>

namespace herd::grouped_moe {

// Same planar int8 codes, FP32 scales, and row indirection as gemm_iq_i8_grouped.
// A null bounds table denotes a single dense matrix and identity row order.
bool prefill_i8(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                void* stream, const int32_t* from = nullptr, const int64_t* offsets = nullptr);

} // namespace herd::grouped_moe
