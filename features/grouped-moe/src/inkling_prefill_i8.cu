#if defined(__MUSA_BUILD__)
#include "prefill.hip"

namespace herd::grouped_moe {

bool cuda_prefill_i8(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                     const int32_t* bounds, int experts, int max_rows, const int32_t* ids, float* y, int64_t ld,
                     void* stream, const int32_t* from, const int64_t* offsets) {
    return prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld, stream, from, offsets);
}

} // namespace herd::grouped_moe
#else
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

namespace {
struct PrefillCardInfo {
    int arch = 0;
    size_t shared_sm = 48 * 1024;
    bool ready = false;
};

PrefillCardInfo get_prefill_card(int dev) {
    static PrefillCardInfo cache[64];
    if (dev < 0 || dev >= 64) return {};
    if (!cache[dev].ready) {
        int maj = 0, minv = 0, smem = 48 * 1024;
#if defined(__HIPCC__)
        cache[dev].arch = 0;
        if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess) {
            cache[dev].shared_sm = static_cast<size_t>(smem);
        }
#else
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minv, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cache[dev].arch = maj * 100 + minv * 10;
        }
        if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess) {
            cache[dev].shared_sm = static_cast<size_t>(smem);
        }
#endif
        cache[dev].ready = true;
    }
    return cache[dev];
}

template <int T, int NJ, bool RAW>
bool launch_prefill_tile(const uint8_t* weights, size_t stride, size_t rb, int n, int k,
                         const uint8_t* codes, const float* scales, const float* sums,
                         const int32_t* bounds, int chunks, const int32_t* ids,
                         const int32_t* from, const int64_t* offsets, float* y, int64_t ld,
                         cudaStream_t s, const dim3& grid) {
    if constexpr (strata::kernels::I8mSmem<T, NJ, 64, RAW>::bytes <= 48 * 1024) {
        constexpr int bytes = strata::kernels::I8mSmem<T, NJ, 64, RAW>::bytes;
        strata::kernels::i8m_kernel<T, NJ, 64, RAW><<<grid, strata::kernels::i8m_threads(T, NJ, 64), bytes, s>>>(
            weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from,
            reinterpret_cast<const long long*>(offsets), y, ld);
        return cudaGetLastError() == cudaSuccess;
    } else {
        return false;
    }
}

template <int T>
bool launch_prefill_adaptive(const PrefillCardInfo& card, const uint8_t* weights, size_t stride, int n, int k,
                             const uint8_t* codes, const float* scales, const float* sums,
                             const int32_t* bounds, int experts, int max_rows, const int32_t* ids,
                             const int32_t* from, const int64_t* offsets, float* y, int64_t ld, cudaStream_t s) {
    using namespace strata::kernels;
    const size_t rb = iq_row_bytes(T, k);
    int nj = max_rows <= 16 ? 1 : max_rows <= 32 ? 2 : max_rows <= 64 ? 4 : 8;
    const auto fits_static = [&](int cand_nj, bool raw) -> size_t {
        switch (cand_nj) {
        case 1: return raw ? I8mSmem<T, 1, 64, true>::bytes : I8mSmem<T, 1, 64, false>::bytes;
        case 2: return raw ? I8mSmem<T, 2, 64, true>::bytes : I8mSmem<T, 2, 64, false>::bytes;
        case 4: return raw ? I8mSmem<T, 4, 64, true>::bytes : I8mSmem<T, 4, 64, false>::bytes;
        case 8: return raw ? I8mSmem<T, 8, 64, true>::bytes : I8mSmem<T, 8, 64, false>::bytes;
        default: return size_t(-1);
        }
    };
    while (nj > 1 && fits_static(nj, false) > 48 * 1024) nj /= 2;
    if (fits_static(nj, false) > 48 * 1024) return false;
    const auto per_sm = [&](size_t b) { return card.shared_sm / (b + 1024); };
#if defined(__HIPCC__)
    constexpr bool kCanRaw = false;
#else
    constexpr bool kCanRaw = i8m_raw_type(T);
#endif
    static const bool raw_on = [] {
        const char* v = std::getenv("STRATA_I8M_RAW");
        return v == nullptr || v[0] != '0';
    }();
    const size_t b_plain = fits_static(nj, false);
    const size_t b_raw = kCanRaw ? fits_static(nj, true) : size_t(-1);
    const bool use_raw = kCanRaw && raw_on && card.arch >= 800 && (k % 256 == 0) &&
                         (reinterpret_cast<uintptr_t>(weights) % 16 == 0) &&
                         (i8m_raw_bytes(T) % 16 != 0 || (rb % 16 == 0 && stride % 16 == 0)) &&
                         b_raw <= 48 * 1024 && per_sm(b_raw) >= per_sm(b_plain);

    const int chunks = (max_rows + 16 * nj - 1) / (16 * nj);
    if (experts > 65535 / chunks) return false;
    const dim3 grid(static_cast<unsigned>(n / 64), static_cast<unsigned>(experts * chunks));
    switch (nj) {
    case 1: return use_raw ? launch_prefill_tile<T, 1, kCanRaw>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid)
                           : launch_prefill_tile<T, 1, false>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid);
    case 2: return use_raw ? launch_prefill_tile<T, 2, kCanRaw>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid)
                           : launch_prefill_tile<T, 2, false>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid);
    case 4: return use_raw ? launch_prefill_tile<T, 4, kCanRaw>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid)
                           : launch_prefill_tile<T, 4, false>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid);
    case 8: return use_raw ? launch_prefill_tile<T, 8, kCanRaw>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid)
                           : launch_prefill_tile<T, 8, false>(weights, stride, rb, n, k, codes, scales, sums, bounds, chunks, ids, from, offsets, y, ld, s, grid);
    default: return false;
    }
}
} // namespace

// Keep the engine's planar int8 image, signed tensor-core arithmetic, and static
// <=48 KiB SMEM limit (no runtime cudaFuncSetAttribute during graph capture) while
// adapting tile width NJ and cp.async RAW staging to match upstream throughput.
bool cuda_prefill_i8(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                     const int32_t* bounds, int experts, int max_rows, const int32_t* ids, float* y, int64_t ld,
                     void* stream, const int32_t* from, const int64_t* offsets) {
    using namespace strata::kernels;
    if (!bounds || experts < 1 || max_rows < 1 || rows < 1 || n <= 0 || n % 64 ||
        (k != 2304 && k != 1152 && k != 2048 && k != 512)) return false;
    if (!gemm_iq_i8_takes(type, k)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const auto card = get_prefill_card(dev);
#if !defined(__HIPCC__)
    if (card.arch < 750) return false; // i8_mma.cuh requires sm_75+ mma.sync
#endif
    const auto* weights = static_cast<const uint8_t*>(w);
    const auto* codes = static_cast<const uint8_t*>(x);
    const auto* scales = reinterpret_cast<const float*>(codes + size_t(rows) * k);
    const auto* sums = scales + size_t(rows) * (k / 32);
    const auto s = static_cast<cudaStream_t>(stream);
#define RUN(T) case T: return launch_prefill_adaptive<T>(card, weights, stride, n, k, codes, scales, sums, bounds, experts, max_rows, ids, from, offsets, y, ld, s);
    switch (type) {
    RUN(2); RUN(6); RUN(7); RUN(8); RUN(10); RUN(11); RUN(12); RUN(13); RUN(14);
    RUN(16); RUN(17); RUN(18); RUN(19); RUN(20); RUN(21); RUN(22); RUN(23); RUN(29);
    RUN(39); RUN(40); RUN(42);
    default: return false;
    }
#undef RUN
}
} // namespace herd::grouped_moe
#endif
