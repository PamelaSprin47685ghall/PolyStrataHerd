// The Turbo4-K product of attend_prefill_turbo4(): the same 128 x 128 x 16 tiling as
// gemm_turbo3_values(), with only its A-operand load replaced, so a thread reads the 66-byte block its eight values
// live in and unpacks 4-bit centroids instead of 3-bit ones.  No other line of the tile, the double buffering, the
// accumulator shape, the boundary branch or the epilogue differs.
//
// Arithmetic stays FP32 with FP32 sums in the same tile/step order as the Turbo3 kernel, so against the
// dequantize-then-SGEMM route the only difference is which numbers the A operand multiplies.
//
// DEFINITION (the caller must pass arguments that mean this):
//   C[n][m] (+)= alpha * sum_{k < K} K4[row0 + m][g*dim + k] * B[n][k]      M = keys, N = cols, K = dim
// This is the score orientation of upstream's hip_prefill_gemm::gemm_q8<true>: the contraction runs over dim, the free
// row axis is the key, and the A operand is the transposed K cache (a thread stages one key row's eight consecutive
// dim values into As[k][m]).  The Turbo3 value product, gemm_turbo3_values, is the opposite orientation.
//
// Row geometry: rb = width / 128 * 66 bytes, so a 512-value row is 264 bytes.  66 is even, so the block's __half
// scale stays two-byte aligned for successive rows, but 16-byte vector loads no longer apply: the indices are read
// as bytes, never as float4/uint4.

#pragma once

#include "hip_prefill_gemm.cuh"

#include <cstdint>

namespace herd::turbo4::prefill_gemm {

// 16-level Lloyd-Max for a unit-variance Gaussian source, scaled by 1/sqrt(128) to match the post-WHT component
// variance.  Computed with a 4001-point grid, 60 iterations (MSE 0.00959222, SQNR 20.18 dB).  Copied verbatim from the
// repository's own 4-bit experiment (commit 980f040) so the two experiments compare value for value; the table is not
// perfectly antisymmetric at the small end, so it must not be recomputed.
__device__ __constant__ float kCentroids4[16] = {
    -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
    -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
     0.010470113f,  0.031551077f,  0.053827894f,  0.078026885f,
     0.105005797f,  0.136559678f,  0.176638749f,  0.236085253f
};

// The key product's operands. blocks is the Turbo4 K cache: row r, 128-value group j starts at
// blocks[r * rb + j * 66]; rb = width / 128 * 66. B is the other operand [n][k].
struct ArgsKeys4 {
    const unsigned char* blocks;
    long long row0;      // the cache row of k = 0
    int width;           // kv_heads * dim
    int dim;             // values a head
    int rb;              // bytes a row: width / 128 * 66
    const float* B;
    long long b_stride;
    int ldb;             // a multiple of 4
    float* C;
    long long c_stride;
    int ldc;             // a multiple of 4
    int M, N, K;         // M = keys, N = columns, K = dim
    float alpha;
    int accumulate;
    const int* rows;
};

// O[n][d] (+)= alpha * sum_k K4[row0 + k][g*dim + d] * B[n][k], with K4 read as Turbo4 blocks in the rotated basis.
// A thread owns one cache row's eight consecutive values, and because gofs is a multiple of 128 and d a multiple
// of 8 those eight always lie in one 128-value block: one 66-byte read serves them all.
template <int BM = hip_prefill_gemm::BM, int BN = hip_prefill_gemm::BN, int BK = hip_prefill_gemm::BK,
          int kThreads = hip_prefill_gemm::kThreads, int kPadM = hip_prefill_gemm::kPadM>
__global__ void __launch_bounds__(kThreads) gemm_turbo4_keys(const ArgsKeys4 a) {
#if defined(__MUSA_BUILD__)
    constexpr int kBufs = 1;
#else
    constexpr int kBufs = 2;
#endif
    __shared__ __attribute__((aligned(16))) float As[kBufs][BK][BM + kPadM];
    __shared__ __attribute__((aligned(16))) float Bs[kBufs][BK][BN + kPadM];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int g = blockIdx.z;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const float* __restrict__ B = a.B + (long long) g * a.b_stride;
    float* __restrict__ C = a.C + (long long) g * a.c_stride;
    const int gofs = g * a.dim;   // the group's values within a cache row (a multiple of 128)

#if defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
    const int lrow = tid >> 1, lhalf = tid & 1;
#else
    const int lrow = tid & (BM - 1), lhalf = tid >> 7;
#endif
    float ra[8], rb[8];

    const int bn = n0 + lrow;
    const float* __restrict__ bp = B + (long long) (bn < a.N ? bn : 0) * a.ldb + 8 * lhalf;
    // This thread's A operand: the cache row of its key and the one block that holds its eight values.
    // This thread's A operand is one key row (its m) and the eight dim values a tile step hands it.
    const int m = m0 + lrow;
    const bool a_ok = m < a.M;

    auto load = [&](auto full_tag, int k0) {
        constexpr bool FULL = decltype(full_tag)::value;
        const int kb = k0 + 8 * lhalf;
        if (FULL || (bn < a.N && kb + 8 <= a.K)) {
            const float4 x = *reinterpret_cast<const float4*>(bp + k0);
            const float4 y = *reinterpret_cast<const float4*>(bp + k0 + 4);
            rb[0] = x.x; rb[1] = x.y; rb[2] = x.z; rb[3] = x.w;
            rb[4] = y.x; rb[5] = y.y; rb[6] = y.z; rb[7] = y.w;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) rb[i] = (bn < a.N && kb + i < a.K) ? bp[k0 + i] : 0.0f;
        }
        // The eight values are consecutive dim offsets of one 128-value block: gofs is a multiple of 128 and the
        // offset is a multiple of 8, so base + 7 <= 127 always holds and one 66-byte read serves all eight.
        const int pos_in_row = gofs + k0 + 8 * lhalf;
        const int blk = pos_in_row >> 7;
        const int base = pos_in_row & 127;
        if (FULL || (a_ok && k0 + 8 * lhalf + 8 <= a.K)) {
            // Turbo4 block: a two-byte least-squares scale, then 64 bytes of two four-bit indices (low nibble first).
            const long long r = a.rows ? a.rows[m] : a.row0 + m;
            const unsigned char* tp = a.blocks + r * (long long) a.rb + blk * 66;
            const float alpha = __half2float(*reinterpret_cast<const __half*>(tp));
            const unsigned char* q4 = tp + 2;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = base + i;
                const unsigned q = (q4[j >> 1] >> (4 * (j & 1))) & 15u;
                ra[i] = kCentroids4[q] * alpha;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) ra[i] = 0.0f;
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 8; ++i) Bs[buf][8 * lhalf + i][lrow] = rb[i];
        // The thread's eight values land in eight consecutive k rows at its own m column, so they are scalar writes.
#pragma unroll
        for (int i = 0; i < 8; ++i) As[buf][8 * lhalf + i][lrow] = ra[i];
    };

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int tiles = (a.K + BK - 1) / BK;
    auto loop = [&](auto full_tag) {
        load(full_tag, 0);
        store(0);
        __syncthreads();
        for (int t = 0; t < tiles; ++t) {
            const int cur = kBufs == 1 ? 0 : (t & 1);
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
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
            }
            if constexpr (kBufs == 1) __syncthreads();
            if (t + 1 < tiles) store(kBufs == 1 ? 0 : (cur ^ 1));
            __syncthreads();
        }
    };
    if (n0 + BN <= a.N && m0 + BM <= a.M && a.K % BK == 0) loop(std::true_type{});
    else loop(std::false_type{});

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + (j < 4 ? ty * 4 + j : 64 + ty * 4 + (j - 4));
        if (n >= a.N) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + (h == 0 ? tx * 4 : 64 + tx * 4);
            if (m >= a.M) continue;
            float* p = C + (long long) n * a.ldc + m;
            float4 v = make_float4(acc[h * 4][j] * a.alpha, acc[h * 4 + 1][j] * a.alpha,
                                   acc[h * 4 + 2][j] * a.alpha, acc[h * 4 + 3][j] * a.alpha);
            if (a.accumulate) {
                const float4 o = *reinterpret_cast<const float4*>(p);
                v.x += o.x; v.y += o.y; v.z += o.z; v.w += o.w;
            }
            if (m + 3 < a.M) *reinterpret_cast<float4*>(p) = v;
            else {
                const float vv[4] = {v.x, v.y, v.z, v.w};
                for (int i = 0; m + i < a.M && i < 4; ++i) p[i] = vv[i];
            }
        }
    }
}

// Grid: x over columns, y over the value axis, z over kv heads.  Same shape as the Turbo3 value launch, and
// kv_heads is explicit because blockIdx.z indexes the head group (a value of 1 gives one group only).
static inline void launch_gemm_turbo4_keys(const ArgsKeys4& a, int kv_heads, void* stream) {
    if (a.M <= 0 || a.N <= 0 || a.K <= 0 || kv_heads <= 0) return;
    const dim3 grid((a.N + hip_prefill_gemm::BN - 1) / hip_prefill_gemm::BN,
                    (a.M + hip_prefill_gemm::BM - 1) / hip_prefill_gemm::BM,
                    kv_heads);
    gemm_turbo4_keys<<<grid, hip_prefill_gemm::kThreads, 0, reinterpret_cast<hipStream_t>(stream)>>>(a);
}

}  // namespace herd::turbo4::prefill_gemm
