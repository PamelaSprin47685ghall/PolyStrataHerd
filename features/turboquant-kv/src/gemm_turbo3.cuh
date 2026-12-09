// The two products of attend_prefill_turbo3() as register-tiled FP32 kernels: the q8_0 K product is upstream's
// hip_prefill_gemm::gemm_q8<true> used unchanged, and the Turbo3 V product is the same 128 x 128 x 16 tiling with
// only its A-operand load replaced, so a thread reads the 50-byte block its eight values live in and unpacks
// centroids instead of int8 codes.  The value it produces is the rotated-basis V, because the rotation is
// orthogonal and the softmax weights are per-key scalars: the caller inverse-rotates once per output row.
//
// Arithmetic stays FP32 with FP32 sums in the same tile/step order as gemm_q8, so against the dequantize-then-SGEMM
// route the only difference is which numbers the A operand multiplies.

#pragma once

#include "hip_prefill_gemm.cuh"

#include <cstdint>

namespace herd::turbo3::prefill_gemm {

// Atomic Engine fa190d7 Turbo3 centroid table, the same values turbo3.hip and the CPU reference use.
__device__ __constant__ float kTurbo3Centroids[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f,
    0.021663f, 0.066822f, 0.118786f, 0.190207f
};

// The value product's operands. blocks is the Turbo3 cache: row r, 128-value group j starts at
// blocks[r * rb + j * 50]; rb = width / 128 * 50. B is the softmax's weights [group][n][ldb].
struct ArgsValues {
    const unsigned char* blocks;
    long long row0;      // the cache row of k = 0
    int width;           // kv_heads * dim
    int dim;             // values a head
    int rb;              // bytes a row: width / 128 * 50
    const float* B;
    long long b_stride;
    int ldb;             // a multiple of 4
    float* C;
    long long c_stride;
    int ldc;             // a multiple of 4
    int M, N, K;         // M = dim, N = columns, K = keys
    float alpha;
    int accumulate;
    const int* rows;
};

// O[n][d] (+)= alpha * sum_k V[row0 + k][g*dim + d] * B[n][k], with V read as Turbo3 blocks in the rotated basis.
// A thread owns one cache row's eight consecutive values, and because gofs is a multiple of 128 and d a multiple
// of 8 those eight always lie in one 128-value block: one 50-byte read serves them all.
template <int BM = hip_prefill_gemm::BM, int BN = hip_prefill_gemm::BN, int BK = hip_prefill_gemm::BK,
          int kThreads = hip_prefill_gemm::kThreads, int kPadM = hip_prefill_gemm::kPadM>
__global__ void __launch_bounds__(kThreads) gemm_turbo3_values(const ArgsValues a) {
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
    const int d = m0 + 8 * (tid & 15);
    const bool a_ok = d < a.M;
    const int gd = gofs + (a_ok ? d : 0);   // row-local first value, a multiple of 8
    const int blk = gd >> 7;                // 8 divides 128, so all eight are in this block
    const int base = gd & 127;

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
        const int key = k0 + (tid >> 4);
        if (FULL || (key < a.K && a_ok)) {
            const long long row = a.rows ? a.rows[key] : a.row0 + key;
            const unsigned char* tp = a.blocks + row * a.rb + blk * 50;
            const float norm = __half2float(*reinterpret_cast<const __half*>(tp));
            const unsigned char* qs = tp + 2;    // 32 bytes of two-bit indices
            const unsigned char* qh = tp + 34;   // 16 bytes of the third bit
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = base + i;
                const unsigned q = ((qs[j >> 2] >> (2 * (j & 3))) & 3u) |
                                   (((qh[j >> 3] >> (j & 7)) & 1u) << 2);
                ra[i] = kTurbo3Centroids[q] * norm;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) ra[i] = 0.0f;
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 8; ++i) Bs[buf][8 * lhalf + i][lrow] = rb[i];
        float* p = &As[buf][tid >> 4][8 * (tid & 15)];
        *reinterpret_cast<float4*>(p) = make_float4(ra[0], ra[1], ra[2], ra[3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(ra[4], ra[5], ra[6], ra[7]);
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

}  // namespace herd::turbo3::prefill_gemm
