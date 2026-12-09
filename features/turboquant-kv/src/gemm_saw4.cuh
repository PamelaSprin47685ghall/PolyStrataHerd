// Register-tiled FP32 prefill GEMM kernels for SAW-K4V4 v2 (H128/G128, 528 B/layer/token):
//   keys   (SCORES = true ): S[g][n][r] = alpha * sum_{h<2} s_k(row0+r, g, h) * sum_{k in half h} int4(K[row0+r][g*dim+k]) * Q[g][n][k]
//   values (SCORES = false): O[g][n][d] (+)= sum_{k<m} (s_v(row0+k, g, d>>7) * int4(V[row0+k][g*dim+d])) * W[g][n][k]
//
// Shares the 128 x 128 x 16 double-buffered LDS tiling of hip_prefill_gemm::gemm_q8.
// Per physical KV head, 256 signed 4-bit codes pack into 128 contiguous bytes (low nibble first,
// 16-byte aligned) with two IEEE-754 binary16 scales per head (G128: half 0 = dims 0..127,
// half 1 = dims 128..255), indexed as scales[(row * kv_heads + g) * 2 + half]. Each thread loads
// 8 consecutive channels via one 4-byte-aligned uint32_t load and decodes them with branchless
// arithmetic sign extension (no LUT). row0 is an arbitrary physical row base, enabling zero-copy
// BFLA spans.

#pragma once

#include "bfla_prefill.hpp"
#include "hip_prefill_gemm.cuh"

#include <herd_gpu/runtime.hpp>

#include <cstdint>
#include <type_traits>

namespace herd::turbo3 {

namespace saw4_prefill_detail {

struct ArgsSaw4 {
    const uint8_t* codes;      // [row][kv_heads][dim/2], low nibble first
    const uint16_t* scales;    // [row][kv_heads][2], IEEE-754 binary16 (2 half-head scales/head)
    long long row0;            // arbitrary physical base row
    int kv_heads;
    int head_code_bytes;       // dim / 2 (128 for dim == 256)
    int code_row_bytes;        // kv_heads * (dim / 2)
    const float* B;            // [kv_head][n][ldb]
    long long b_stride;        // cols * ldb
    int ldb;
    float* C;                  // [kv_head][n][ldc]
    long long c_stride;        // cols * ldc
    int ldc;
    int M, N, K;               // SCORES: (m, cols, dim); VALUES: (dim, cols, m)
    float alpha;
    int accumulate;
    const int* rows;           // optional mapping from packed tile index to physical row
    const int* count;          // optional device-side packed row count
    int packed_base;
};

__device__ __forceinline__ int decode_s4_nibble(uint32_t nib) {
    return static_cast<int>(nib << 28) >> 28;
}

__device__ __forceinline__ void unpack_saw4_8(uint32_t word, float scale, float* out) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (word >> (4 * i)) & 0xFu;
        out[i] = static_cast<float>(decode_s4_nibble(nib)) * scale;
    }
}

// Expand only the rows consumed by the HSS product. A fused launch stages
// K and V in disjoint score-arena ranges when the entire key tile fits.
template<bool Blocks, bool HeadMajor, bool Fused = false>
__global__ void gather_saw4_half(const uint8_t* codes, const uint16_t* scales,
    const int* __restrict__ rows, __half* out, int kv_heads, int n, int first,
    const uint8_t* v_codes = nullptr, const uint16_t* v_scales = nullptr, __half* v_out = nullptr) {
    if constexpr (Fused) if (blockIdx.y) {
        codes = v_codes;
        scales = v_scales;
        out = v_out;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i >> 5, lane = i & 31;
    const int row = head / kv_heads;
    if (row >= n) return;
    const int irow = first + row;
    const int key = Blocks ? rows[irow / bfla::kBlockSize] * bfla::kBlockSize + irow % bfla::kBlockSize
                           : rows ? rows[row] : irow;
    const size_t src = size_t(key) * kv_heads + head % kv_heads;
    const auto word = reinterpret_cast<const uint32_t*>(codes)[src * 32 + lane];
    const float scale = __half2float(__ushort_as_half(scales[src * 2 + (lane >> 4)]));
#if defined(__CUDACC__) && !defined(__HIPCC__)
    const int dst = HeadMajor ? ((head % kv_heads) * n + row) * 32 + lane : i;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        out[dst * 8 + j] = __float2half(float(decode_s4_nibble(word >> (j * 4))) * scale);
#else
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float lo = float(decode_s4_nibble(word >> (j * 8))) * scale;
        const float hi = float(decode_s4_nibble(word >> (j * 8 + 4))) * scale;
        const Half2 pair{(_Float16)lo, (_Float16)hi};
        result[2 * j] = pair[0];
        result[2 * j + 1] = pair[1];
    }
    // Contiguous physical-head planes give Tensile an unstrided channel
    // dimension for both QK and PV. The mapped legacy path stays row-major.
    const int dst = HeadMajor ? ((head % kv_heads) * n + row) * 32 + lane : i;
    reinterpret_cast<Half8*>(out)[dst] = result;
#endif
}

template<bool HeadMajor = false>
inline void launch_half_gather(const uint8_t* codes, const uint16_t* scales, const int* rows,
                               __half* out, int kv_heads, int n, hipStream_t s,
                               int first = 0, bool blocks = false) {
    const int grid = (n * kv_heads + 7) / 8;
    if (blocks) gather_saw4_half<true, HeadMajor><<<grid, 256, 0, s>>>(codes, scales, rows, out, kv_heads, n, first);
    else gather_saw4_half<false, HeadMajor><<<grid, 256, 0, s>>>(codes, scales, rows, out, kv_heads, n, first);
}

inline void launch_half_gather_kv(const uint8_t* k, const uint16_t* ks, const uint8_t* v, const uint16_t* vs,
                                  const int* blocks, __half* k16, __half* v16,
                                  int kv_heads, int n, int first, hipStream_t stream) {
    const dim3 grid((n * kv_heads + 7) / 8, 2);
    const auto gather = blocks ? gather_saw4_half<true, true, true> : gather_saw4_half<false, true, true>;
    gather<<<grid, 256, 0, stream>>>(k, ks, blocks, k16, kv_heads, n, first, v, vs, v16);
}

#if defined(__MUSA_BUILD__)
constexpr int kSaw4GemmBufs = 1;
#else
constexpr int kSaw4GemmBufs = 2;
#endif

template <bool SCORES, int BM, int BN, int BK, int kPadM>
__device__ __forceinline__ void gemm_saw4_tile(const ArgsSaw4& a, int tile_y,
    float (&As)[kSaw4GemmBufs][BK][BM + kPadM], float (&Bs)[kSaw4GemmBufs][BK][BN + kPadM]) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int g = blockIdx.z;
    const int n0 = blockIdx.x * BN;
    const int m0 = tile_y * BM;

    const float* __restrict__ B = a.B + static_cast<long long>(g) * a.b_stride;
    float* __restrict__ C = a.C + static_cast<long long>(g) * a.c_stride;
    const long long head_byte_ofs = static_cast<long long>(g) * a.head_code_bytes;

#if defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
    const int lrow = tid >> 1;
    const int lhalf = tid & 1;
#else
    const int lrow = tid & (BM - 1);
    const int lhalf = tid >> 7;
#endif
    float ra[8];
    float rb[8];

    const int bn = n0 + lrow;
    const bool b_row_ok = bn < a.N;
    const float* __restrict__ bp = B + static_cast<long long>(b_row_ok ? bn : 0) * a.ldb + 8 * lhalf;

    // Precompute A-side coordinates and invariant half-head scales (SCORES reads 2 scales
    // per key row once across all K tiles; each BK=16 tile lies inside one 128-dim half).
    const int key_m = m0 + lrow;
    const int val_d = m0 + 8 * (tid & 15);
    const bool a_ok = SCORES ? (key_m < a.M) : (val_d < a.M);

    const uint8_t* __restrict__ ap_scores = nullptr;
    [[maybe_unused]] float key_scale0 = 0.0f;
    [[maybe_unused]] float key_scale1 = 0.0f;
    if constexpr (SCORES) {
        if (a_ok) {
            const long long r = a.rows ? a.rows[key_m] : a.row0 + key_m;
            ap_scores = a.codes + r * a.code_row_bytes + head_byte_ofs + 4 * lhalf;
            const long long s_base = (r * a.kv_heads + g) * 2;
            key_scale0 = __half2float(__ushort_as_half(a.scales[s_base + 0]));
            key_scale1 = __half2float(__ushort_as_half(a.scales[s_base + 1]));
        }
    }

    [[maybe_unused]] const auto value_row = [&](int key) -> long long {
        return a.rows ? a.rows[key] : a.row0 + key;
    };
    [[maybe_unused]] const int val_byte_ofs = a_ok ? (val_d >> 1) : 0;
    [[maybe_unused]] const int val_half = m0 >> 7;

    auto load = [&](auto full_tag, int k0) {
        constexpr bool FULL = decltype(full_tag)::value;
        const int kb = k0 + 8 * lhalf;
        if constexpr (FULL) {
            const float4 x = *reinterpret_cast<const float4*>(bp + k0);
            const float4 y = *reinterpret_cast<const float4*>(bp + k0 + 4);
            rb[0] = x.x; rb[1] = x.y; rb[2] = x.z; rb[3] = x.w;
            rb[4] = y.x; rb[5] = y.y; rb[6] = y.z; rb[7] = y.w;
        } else {
            if (b_row_ok && kb + 8 <= a.K && ((a.ldb & 3) == 0)) {
                const float4 x = *reinterpret_cast<const float4*>(bp + k0);
                const float4 y = *reinterpret_cast<const float4*>(bp + k0 + 4);
                rb[0] = x.x; rb[1] = x.y; rb[2] = x.z; rb[3] = x.w;
                rb[4] = y.x; rb[5] = y.y; rb[6] = y.z; rb[7] = y.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    rb[i] = (b_row_ok && kb + i < a.K) ? bp[k0 + i] : 0.0f;
                }
            }
        }

        if constexpr (SCORES) {
            const float key_scale = ((k0 >> 7) == 0) ? key_scale0 : key_scale1;
            if constexpr (FULL) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(ap_scores + (k0 >> 1));
                unpack_saw4_8(w, key_scale, ra);
            } else {
                if (a_ok && kb + 8 <= a.K) {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(ap_scores + (k0 >> 1));
                    unpack_saw4_8(w, key_scale, ra);
                } else if (a_ok && kb < a.K) {
                    const uint8_t* p = ap_scores + (k0 >> 1);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (kb + i < a.K) {
                            const uint32_t nib = (static_cast<uint32_t>(p[i >> 1]) >> (4 * (i & 1))) & 0xFu;
                            ra[i] = static_cast<float>(decode_s4_nibble(nib)) * key_scale;
                        } else {
                            ra[i] = 0.0f;
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) ra[i] = 0.0f;
                }
            }
        } else {
            const int key = k0 + (tid >> 4);
            if constexpr (FULL) {
                const long long r = value_row(key);
                const uint32_t w = *reinterpret_cast<const uint32_t*>(
                    a.codes + r * a.code_row_bytes + head_byte_ofs + val_byte_ofs);
                const float s = __half2float(__ushort_as_half(
                    a.scales[(r * a.kv_heads + g) * 2 + val_half]));
                unpack_saw4_8(w, s, ra);
            } else {
                if (key < a.K && a_ok && val_d + 8 <= a.M) {
                    const long long r = value_row(key);
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(
                        a.codes + r * a.code_row_bytes + head_byte_ofs + val_byte_ofs);
                    const float s = __half2float(__ushort_as_half(
                        a.scales[(r * a.kv_heads + g) * 2 + val_half]));
                    unpack_saw4_8(w, s, ra);
                } else if (key < a.K && a_ok) {
                    const long long r = value_row(key);
                    const uint8_t* p = a.codes + r * a.code_row_bytes + head_byte_ofs + val_byte_ofs;
                    const float s = __half2float(__ushort_as_half(
                        a.scales[(r * a.kv_heads + g) * 2 + val_half]));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (val_d + i < a.M) {
                            const uint32_t nib = (static_cast<uint32_t>(p[i >> 1]) >> (4 * (i & 1))) & 0xFu;
                            ra[i] = static_cast<float>(decode_s4_nibble(nib)) * s;
                        } else {
                            ra[i] = 0.0f;
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) ra[i] = 0.0f;
                }
            }
        }
    };

    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 8; ++i) Bs[buf][8 * lhalf + i][lrow] = rb[i];
        if constexpr (SCORES) {
#pragma unroll
            for (int i = 0; i < 8; ++i) As[buf][8 * lhalf + i][lrow] = ra[i];
        } else {
            float* p = &As[buf][tid >> 4][8 * (tid & 15)];
            *reinterpret_cast<float4*>(p) = make_float4(ra[0], ra[1], ra[2], ra[3]);
            *reinterpret_cast<float4*>(p + 4) = make_float4(ra[4], ra[5], ra[6], ra[7]);
        }
    };

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    }

    const int tiles = (a.K + BK - 1) / BK;
    auto loop = [&](auto full_tag) {
        load(full_tag, 0);
        store(0);
        __syncthreads();
        for (int t = 0; t < tiles; ++t) {
            const int cur = kSaw4GemmBufs == 1 ? 0 : (t & 1);
            if (t + 1 < tiles) load(full_tag, (t + 1) * BK);
#pragma unroll KUNROLL
            for (int kk = 0; kk < BK; ++kk) {
                const float4 a0 = *reinterpret_cast<const float4*>(&As[cur][kk][tx * 4]);
                const float4 a1 = *reinterpret_cast<const float4*>(&As[cur][kk][64 + tx * 4]);
                const float4 b0 = *reinterpret_cast<const float4*>(&Bs[cur][kk][ty * 4]);
                const float4 b1 = *reinterpret_cast<const float4*>(&Bs[cur][kk][64 + ty * 4]);
                const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
                }
            }
            if constexpr (kSaw4GemmBufs == 1) __syncthreads();
            if (t + 1 < tiles) store(kSaw4GemmBufs == 1 ? 0 : (cur ^ 1));
            __syncthreads();
        }
    };

    const bool full_tile =
        (n0 + BN <= a.N) && (m0 + BM <= a.M) && ((a.K % BK) == 0) &&
        ((a.ldb & 3) == 0) && ((a.head_code_bytes & 3) == 0);
    if (full_tile) {
        loop(std::true_type{});
    } else {
        loop(std::false_type{});
    }

    const bool aligned_ldc = (a.ldc & 3) == 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + (j < 4 ? ty * 4 + j : 64 + ty * 4 + (j - 4));
        if (n >= a.N) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + (h == 0 ? tx * 4 : 64 + tx * 4);
            if (m >= a.M) continue;
            float* p = C + static_cast<long long>(n) * a.ldc + m;
            float4 v = make_float4(acc[h * 4 + 0][j] * a.alpha,
                                   acc[h * 4 + 1][j] * a.alpha,
                                   acc[h * 4 + 2][j] * a.alpha,
                                   acc[h * 4 + 3][j] * a.alpha);
            if (aligned_ldc && m + 3 < a.M) {
                if (a.accumulate) {
                    const float4 o = *reinterpret_cast<const float4*>(p);
                    v.x += o.x;
                    v.y += o.y;
                    v.z += o.z;
                    v.w += o.w;
                }
                *reinterpret_cast<float4*>(p) = v;
            } else {
                const float vv[4] = {v.x, v.y, v.z, v.w};
                for (int i = 0; i < 4 && m + i < a.M; ++i) {
                    p[i] = a.accumulate ? (p[i] + vv[i]) : vv[i];
                }
            }
        }
    }
}

template <bool SCORES, bool Strided = false,
          int BM = hip_prefill_gemm::BM, int BN = hip_prefill_gemm::BN,
          int BK = hip_prefill_gemm::BK, int kPadM = hip_prefill_gemm::kPadM>
__global__ void __launch_bounds__(hip_prefill_gemm::kThreads) gemm_saw4_kernel(ArgsSaw4 a) {
    if (a.count) {
        const int remaining = *a.count - a.packed_base;
        if (remaining <= 0) return;
        if constexpr (SCORES) a.M = min(a.M, remaining);
        else a.K = min(a.K, remaining);
    }
    __shared__ __attribute__((aligned(16))) float As[kSaw4GemmBufs][BK][BM + kPadM];
    __shared__ __attribute__((aligned(16))) float Bs[kSaw4GemmBufs][BK][BN + kPadM];
    if constexpr (Strided) {
        for (int tile = blockIdx.y; tile * BM < a.M; tile += gridDim.y) {
            gemm_saw4_tile<SCORES, BM, BN, BK, kPadM>(a, tile, As, Bs);
            __syncthreads();  // finish reading the final LDS buffers before the next tile
        }
    } else if (!SCORES || int(blockIdx.y) * BM < a.M) {
        gemm_saw4_tile<SCORES, BM, BN, BK, kPadM>(a, blockIdx.y, As, Bs);
    }
}

}  // namespace saw4_prefill_detail

// SCORES direction: S[g][n][r] = alpha * sum_{h<2} scale((row0+r)*kv_heads+g, h) * sum_{k in half h} int4(K[row0+r][g*128 + k/2]) * Q[g][n][k]
static inline void launch_gemm_saw4_keys(
    const uint8_t* k_codes,
    const uint16_t* k_scales,
    const float* qg32,
    float* score,
    int m,
    int cols,
    int dim,
    int kv_heads,
    int row0,
    int ldb,
    int ldc,
    float alpha,
    hipStream_t stream, const int* rows, const int* count = nullptr, int packed_base = 0,
    bool fallback_only = false) {
    if (m <= 0 || cols <= 0 || dim <= 0 || kv_heads <= 0) return;
    saw4_prefill_detail::ArgsSaw4 a{};
    a.codes = k_codes;
    a.scales = k_scales;
    a.row0 = static_cast<long long>(row0);
    a.kv_heads = kv_heads;
    a.head_code_bytes = dim >> 1;
    a.code_row_bytes = kv_heads * a.head_code_bytes;
    a.B = qg32;
    a.b_stride = static_cast<long long>(cols) * ldb;
    a.ldb = ldb;
    a.C = score;
    a.c_stride = static_cast<long long>(cols) * ldc;
    a.ldc = ldc;
    a.M = m;
    a.N = cols;
    a.K = dim;
    a.alpha = alpha;
    a.accumulate = 0;
    a.rows = rows;
    a.count = count;
    a.packed_base = packed_base;
    const int tiles = (m + hip_prefill_gemm::BM - 1) / hip_prefill_gemm::BM;
    const dim3 grid((cols + hip_prefill_gemm::BN - 1) / hip_prefill_gemm::BN,
                    fallback_only ? std::min(tiles, 16) : tiles, kv_heads);
    if (fallback_only)
        saw4_prefill_detail::gemm_saw4_kernel<true, true><<<grid, hip_prefill_gemm::kThreads, 0, stream>>>(a);
    else
        saw4_prefill_detail::gemm_saw4_kernel<true><<<grid, hip_prefill_gemm::kThreads, 0, stream>>>(a);
}

// VALUES direction: O[g][n][d] (+)= sum_{k=0}^{m-1} (scale((row0+k)*kv_heads+g, d>>7) * int4(V[row0+k][g*128 + d/2])) * W[g][n][k]
static inline void launch_gemm_saw4_values(
    const uint8_t* v_codes,
    const uint16_t* v_scales,
    const float* weight32,
    float* og,
    int dim,
    int cols,
    int m,
    int kv_heads,
    int row0,
    int ldb,
    int ldc,
    int accumulate,
    hipStream_t stream, const int* rows, const int* count = nullptr, int packed_base = 0) {
    if (m <= 0 || cols <= 0 || dim <= 0 || kv_heads <= 0) return;
    saw4_prefill_detail::ArgsSaw4 a{};
    a.codes = v_codes;
    a.scales = v_scales;
    a.row0 = static_cast<long long>(row0);
    a.kv_heads = kv_heads;
    a.head_code_bytes = dim >> 1;
    a.code_row_bytes = kv_heads * a.head_code_bytes;
    a.B = weight32;
    a.b_stride = static_cast<long long>(cols) * ldb;
    a.ldb = ldb;
    a.C = og;
    a.c_stride = static_cast<long long>(cols) * ldc;
    a.ldc = ldc;
    a.M = dim;
    a.N = cols;
    a.K = m;
    a.alpha = 1.0f;
    a.accumulate = accumulate;
    a.rows = rows;
    a.count = count;
    a.packed_base = packed_base;
    const dim3 grid((cols + hip_prefill_gemm::BN - 1) / hip_prefill_gemm::BN,
                    (dim + hip_prefill_gemm::BM - 1) / hip_prefill_gemm::BM,
                    kv_heads);
    saw4_prefill_detail::gemm_saw4_kernel<false><<<grid, hip_prefill_gemm::kThreads, 0, stream>>>(a);
}

}  // namespace herd::turbo3
