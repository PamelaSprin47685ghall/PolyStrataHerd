#include <strata/kernels/iq_kernels.hpp>
#include <strata/kernels/dp4a.hpp>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <strata/quant/strata-quant-common.h>
#define ggml_cuda_dp4a(a, b, c) STRATA_DP4A((a), (b), (c))

namespace strata::kernels {
namespace {
#include "i8_expert.cuh"
#include "i8_mma.cuh"
}
} // namespace strata::kernels

namespace herd::grouped_moe {

// Keep the engine's planar int8 image and signed tensor-core arithmetic.
// A 32-row tile keeps partial-residency experts with short, uneven cohorts
// from sharing a block with many inactive rows.
bool cuda_prefill_i8(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                     const int32_t* bounds, int experts, int max_rows, const int32_t* ids, float* y, int64_t ld,
                     void* stream, const int32_t* from, const int64_t* offsets) {
    using namespace strata::kernels;
    if (!bounds || experts < 1 || max_rows < 1 || rows < 1 || n <= 0 || n % 64 ||
        (k != 2304 && k != 1152 && k != 2048 && k != 512)) return false;
    const int chunks = (max_rows - 1) / 32 + 1;
    if (experts > 65535 / chunks || !gemm_iq_i8_takes(type, k)) return false;
    const auto* weights = static_cast<const uint8_t*>(w);
    const auto* codes = static_cast<const uint8_t*>(x);
    const auto* scales = reinterpret_cast<const float*>(codes + size_t(rows) * k);
    const auto* sums = scales + size_t(rows) * (k / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(n / 64, experts * chunks);
    // These instantiations fit in the static 48 KiB per-block limit; no
    // device attribute mutation is needed during graph capture.
#define RUN(T) case T: { \
    constexpr int bytes = I8mSmem<T, 2, 64, false>::bytes; \
    static_assert(bytes <= 48 * 1024); \
    const auto rb = iq_row_bytes(T, k); \
    i8m_kernel<T, 2, 64, false><<<grid, i8m_threads(T, 2, 64), bytes, s>>>(weights, stride, rb, n, k, codes, scales, sums, \
        bounds, chunks, ids, from, reinterpret_cast<const long long*>(offsets), y, ld); \
    break; \
}
    switch (type) {
    RUN(8); RUN(10); RUN(16); RUN(17); RUN(18); RUN(19); RUN(20); RUN(21); RUN(22); RUN(29);
    default: return false;
    }
#undef RUN
    return cudaGetLastError() == cudaSuccess;
}
} // namespace herd::grouped_moe
