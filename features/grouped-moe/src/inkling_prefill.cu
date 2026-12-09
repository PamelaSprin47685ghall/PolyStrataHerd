#include "prefill.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <strata/quant/strata-quant-common.h>

namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
bool cuda_prefill(int, const void*, size_t, int, int, const void*, int,
                  const int32_t*, int, int, float*, int, void*) {
    return false;
}
#else
namespace {
using namespace nvcuda;

// A lane decodes eight contiguous values. Preserve the FP16 rounding used
// by the engine before the FP32 tensor-core accumulation.
template<int T> __device__ void decode8(const void* src, int i, half* dst) {
    const int part = i / 32 % 8, sub = i / 8 % 4;
    if constexpr (T == 42) {
        const auto& b = static_cast<const block_q2_0*>(src)[i / 64];
        const float d = __half2float(b.d);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = i % 64 + j;
            dst[j] = __float2half(d * (int((b.qs[at / 4] >> (2 * (at % 4))) & 3) - 1));
        }
    } else if constexpr (T == 10) {
        const auto& b = static_cast<const block_q2_K*>(src)[i / 256];
        const int half_block = part / 4, bit_plane = part % 4;
        const unsigned scale = b.scales[part * 2 + sub / 2];
        const float d = __low2float(b.dm) * (scale & 15);
        const float m = __high2float(b.dm) * (scale >> 4);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned q = (b.qs[32 * half_block + 8 * sub + j] >> (2 * bit_plane)) & 3;
            dst[j] = __float2half(d * q - m);
        }
    } else if constexpr (T == 20 || T == 8) {
        using Block = std::conditional_t<T == 20, block_iq4_nl, block_q8_0>;
        const auto& b = static_cast<const Block*>(src)[i / 32];
        const float d = __half2float(b.d);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = sub * 8 + j;
            if constexpr (T == 20) dst[j] = __float2half(d * kvalues_iq4nl[(b.qs[at % 16] >> (4 * (at / 16))) & 15]);
            else dst[j] = __float2half(d * b.qs[at]);
        }
    } else if constexpr (T == 18 || T == 21) {
        uint32_t lo, hi;
        unsigned signs;
        float d;
        if constexpr (T == 18) {
            const auto& b = static_cast<const block_iq3_xxs*>(src)[i / 256];
            uint32_t meta = 0;
            const auto* m = b.qs + 64 + 4 * part;
            for (int j = 0; j < 4; ++j) meta |= uint32_t(m[j]) << (8 * j);
            lo = iq3xxs_grid[b.qs[8 * part + 2 * sub]];
            hi = iq3xxs_grid[b.qs[8 * part + 2 * sub + 1]];
            d = __half2float(b.d) * (0.5f + (meta >> 28)) * 0.5f;
            signs = ksigns_iq2xs[(meta >> (7 * sub)) & 127];
        } else {
            const auto& b = static_cast<const block_iq3_s*>(src)[i / 256];
            const unsigned h = b.qh[part] >> (2 * sub);
            lo = iq3s_grid[b.qs[8 * part + 2 * sub] | ((h & 1) << 8)];
            hi = iq3s_grid[b.qs[8 * part + 2 * sub + 1] | ((h & 2) << 7)];
            d = __half2float(b.d) * (1 + 2 * ((b.scales[part / 2] >> (4 * (part % 2))) & 15));
            signs = b.signs[4 * part + sub];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[j] = __float2half(d * ((lo >> (8 * j)) & 255) * (signs & (1u << j) ? -1.f : 1.f));
            dst[j + 4] = __float2half(d * ((hi >> (8 * j)) & 255) * (signs & (16u << j) ? -1.f : 1.f));
        }
    } else if constexpr (T == 19 || T == 29) {
        using Block = std::conditional_t<T == 19, block_iq1_s, block_iq1_m>;
        const auto& b = static_cast<const Block*>(src)[i / 256];
        unsigned high;
        float d, delta;
        if constexpr (T == 19) {
            const unsigned h = b.qh[part];
            high = h >> (3 * sub);
            d = __half2float(b.d) * (2 * ((h >> 12) & 7) + 1);
            delta = -1.f + (h & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA);
        } else {
            const auto* sc = reinterpret_cast<const uint16_t*>(b.scales);
            const unsigned bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
            const int shift = 6 * (part % 2) + 3 * (sub / 2);
            d = __half2float(__ushort_as_half(bits)) * (2 * ((sc[part / 2] >> shift) & 7) + 1);
            high = b.qh[2 * part + sub / 2] >> (4 * (sub % 2));
            delta = -1.f + (high & 8 ? -IQ1M_DELTA : IQ1M_DELTA);
        }
        const unsigned codes = iq1s_grid_gpu[b.qs[4 * part + sub] | ((high & 7) << 8)];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            dst[j] = __float2half(d * (((codes >> (8 * (j % 4) + 4 * (j / 4))) & 15) + delta));
    } else {
        using Block = std::conditional_t<T == 16, block_iq2_xxs, std::conditional_t<T == 17, block_iq2_xs, block_iq2_s>>;
        const auto& b = static_cast<const Block*>(src)[i / 256];
        uint64_t codes;
        unsigned signs, scale;
        if constexpr (T == 16) {
            const auto* qs = b.qs + 4 * part;
            const unsigned meta = unsigned(qs[2]) | (unsigned(qs[3]) << 16);
            signs = ksigns_iq2xs[(meta >> (7 * sub)) & 127];
            scale = meta >> 28;
            codes = iq2xxs_grid[(qs[sub / 2] >> (8 * (sub % 2))) & 255];
        } else if constexpr (T == 17) {
            const unsigned q = b.qs[4 * part + sub];
            signs = ksigns_iq2xs[q >> 9];
            codes = iq2xs_grid[q & 511];
            scale = (b.scales[part] >> (4 * (sub / 2))) & 15;
        } else {
            signs = b.qs[32 + 4 * part + sub];
            codes = iq2s_grid[b.qs[4 * part + sub] | (((b.qh[part] >> (2 * sub)) & 3) << 8)];
            scale = (b.scales[part] >> (4 * (sub / 2))) & 15;
        }
        const float d = __half2float(b.d) * (0.5f + scale) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            dst[j] = __float2half(d * ((codes >> (8 * j)) & 255) * (signs & (1u << j) ? -1.f : 1.f));
    }
}

template<int T> __global__ void prompt_tiles(const uint8_t* w, size_t stride, size_t rb, int k,
                                            const half* x, int ldx, const int32_t* bounds, int chunks,
                                            float* y, int ldy) {
    constexpr int M = 32, N = 64, K = 64, LD = K + 8;
    __shared__ __align__(32) half weights[N][LD], inputs[M][LD];
    __shared__ __align__(32) float result[M][N];
    const int e = blockIdx.y / chunks, begin = bounds[e] + (blockIdx.y % chunks) * M;
    const int rows = min(M, bounds[e + 1] - begin);
    if (rows <= 0) return;
    const int col = blockIdx.x * N, t = threadIdx.x, warp = t / 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sums[2];
    wmma::fill_fragment(sums[0], 0.f);
    wmma::fill_fragment(sums[1], 0.f);
    for (int off = 0; off < k; off += K) {
        for (int i = t; i < N * (K / 8); i += blockDim.x) {
            const int n = i / (K / 8), j = i % (K / 8) * 8;
            decode8<T>(w + e * stride + (col + n) * rb, off + j, &weights[n][j]);
        }
        for (int i = t; i < M * (K / 8); i += blockDim.x) {
            const int m = i / (K / 8), j = i % (K / 8) * 8;
            *reinterpret_cast<uint4*>(&inputs[m][j]) = m < rows ?
                *reinterpret_cast<const uint4*>(x + size_t(begin + m) * ldx + off + j) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < K; j += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(b, &weights[16 * warp][j], LD);
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> v;
                wmma::load_matrix_sync(v, &inputs[16 * a][j], LD);
                wmma::mma_sync(sums[a], v, b, sums[a]);
            }
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&result[0][16 * warp], sums[0], N, wmma::mem_row_major);
    wmma::store_matrix_sync(&result[16][16 * warp], sums[1], N, wmma::mem_row_major);
    __syncthreads();
    for (int i = t; i < rows * (N / 4); i += blockDim.x) {
        const int r = i / (N / 4), c = i % (N / 4) * 4;
        *reinterpret_cast<float4*>(y + size_t(begin + r) * ldy + col + c) =
            *reinterpret_cast<const float4*>(&result[r][c]);
    }
}
} // namespace

bool cuda_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int ldx,
                  const int32_t* bounds, int experts, int max_rows, float* y, int ldy, void* stream) {
    if (!bounds || experts < 1 || max_rows < 1 || n % 64 || k % 64 || ldx % 8 || ldy % 4 ||
        reinterpret_cast<uintptr_t>(y) % 16 || reinterpret_cast<uintptr_t>(x) % 16) return false;
    const int chunks = (max_rows + 31) / 32;
    if (int64_t(experts) * chunks > 65535) return false;
    const dim3 grid(n / 64, experts * chunks);
    const auto* weights = static_cast<const uint8_t*>(w);
    const auto* inputs = static_cast<const half*>(x);
    const auto s = static_cast<cudaStream_t>(stream);
#define LAUNCH(T, B, K) case T: if (k % K) return false; \
    prompt_tiles<T><<<grid, 128, 0, s>>>(weights, stride, size_t(k / K) * sizeof(B), k, inputs, ldx, bounds, chunks, y, ldy); break
    switch (type) {
    LAUNCH(8, block_q8_0, 32);
    LAUNCH(10, block_q2_K, 256);
    LAUNCH(16, block_iq2_xxs, 256);
    LAUNCH(17, block_iq2_xs, 256);
    LAUNCH(18, block_iq3_xxs, 256);
    LAUNCH(19, block_iq1_s, 256);
    LAUNCH(20, block_iq4_nl, 32);
    LAUNCH(21, block_iq3_s, 256);
    LAUNCH(22, block_iq2_s, 256);
    LAUNCH(29, block_iq1_m, 256);
    LAUNCH(42, block_q2_0, 64);
    default: return false;
    }
#undef LAUNCH
    return cudaGetLastError() == cudaSuccess;
}
#endif
} // namespace herd::grouped_moe
