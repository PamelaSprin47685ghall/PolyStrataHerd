#pragma once

// SAW4 grouped prefill consumes the same FP16 operands as the stock HSS
// path. Larger LDS tiles amortize barriers without changing the order of its
// FP32 FMAs. The tile needs no additional global or persistent scratch.
namespace herd::turbo3::saw4_prefill_detail {

__device__ __forceinline__ float fma_half_pair(unsigned a, unsigned b, float c) {
#if defined(__gfx1030__)
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,1,0]\n\t"
        "v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"
        : "+&v"(c) : "v"(a), "v"(b));
#else
    c = fmaf(__half2float(__ushort_as_half(a)), __half2float(__ushort_as_half(b)), c);
    c = fmaf(__half2float(__ushort_as_half(a >> 16)), __half2float(__ushort_as_half(b >> 16)), c);
#endif
    return c;
}

template<bool Transpose, int Cols>
__global__ void __launch_bounds__(128, 2) saw_half_gemm(
    int keys, int queries, float scale, bool accumulate,
    const __half* __restrict__ a, const __half* __restrict__ b, float* __restrict__ c) {
    constexpr int dim = 256, rows = 64, pairs = 16, lanes_m = 16, lanes_n = 8;
    constexpr int p4 = pairs / 4;
    constexpr int mr = rows / lanes_m, nr = Cols / lanes_n;
    using U32x4 = unsigned __attribute__((ext_vector_type(4)));
    __shared__ unsigned as[pairs][rows], bs[pairs][Cols];
    const int m = Transpose ? keys : dim, k = Transpose ? dim : keys;
    const int lda = Transpose ? k : m;
    const int t = threadIdx.x, row0 = int(blockIdx.x) * rows, col0 = int(blockIdx.y) * Cols;
    const int lane_m = t % lanes_m, lane_n = t / lanes_m;
    a += size_t(m) * k * blockIdx.z;
    b += size_t(queries) * k * blockIdx.z;
    c += size_t(m) * queries * blockIdx.z;
    float acc[nr][mr]{};
    // Match the ROCm gfx1030 64x32x8 HSS tile's cyclic K staggering.
    const int stagger_mask = Transpose ? 1 : 3;
    int first = (int(blockIdx.x) & stagger_mask) * 128;
    for (int walked = 0; walked < k; walked += 2 * pairs,
            first = first + 2 * pairs == k ? 0 : first + 2 * pairs) {
        if constexpr (Transpose) {
            for (int i = t; i < rows * p4; i += 128) {
                const int p = (i % p4) * 4, r = i / p4;
                U32x4 v{};
                if (r + row0 < m)
                    v = *reinterpret_cast<const U32x4*>(a + size_t(r + row0) * lda + first + p * 2);
#pragma unroll
                for (int j = 0; j < 4; ++j) as[p + j][r] = v[j];
            }
        } else {
            for (int i = t; i < rows * pairs / 2; i += 128) {
                const int p = i / (rows / 2), r = (i % (rows / 2)) * 2;
                unsigned lo = 0, hi = 0;
                const int at = first + 2 * p;
                if (at < k) {
                    const auto* src = a + size_t(at) * lda + r + row0;
                    lo = *reinterpret_cast<const unsigned*>(src);
                    hi = *reinterpret_cast<const unsigned*>(src + lda);
                }
                as[p][r] = (lo & 65535) | (hi << 16);
                as[p][r + 1] = (lo >> 16) | (hi & 0xffff0000u);
            }
        }
        for (int i = t; i < Cols * p4; i += 128) {
            const int p = (i % p4) * 4, r = i / p4, at = first + p * 2;
            U32x4 v{};
            if (at < k)
                v = *reinterpret_cast<const U32x4*>(b + size_t(r + col0) * k + at);
#pragma unroll
            for (int j = 0; j < 4; ++j) bs[p + j][r] = v[j];
        }
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < pairs; ++p) {
            unsigned u[mr], v[nr];
#pragma unroll
            for (int i = 0; i < mr; ++i) u[i] = as[p][lane_m + i * lanes_m];
#pragma unroll
            for (int j = 0; j < nr; ++j) v[j] = bs[p][lane_n + j * lanes_n];
#pragma unroll
            for (int j = 0; j < nr; ++j)
#pragma unroll
                for (int i = 0; i < mr; ++i) acc[j][i] = fma_half_pair(u[i], v[j], acc[j][i]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < nr; ++j) {
        const int col = col0 + lane_n + j * lanes_n;
#pragma unroll
        for (int i = 0; i < mr; ++i) {
            const int row = row0 + lane_m + i * lanes_m;
            if (row < m) {
                float& out = c[size_t(col) * m + row];
                const float val = scale * acc[j][i];
                out = accumulate ? val + out : val;
            }
        }
    }
}

} // namespace herd::turbo3::saw4_prefill_detail
