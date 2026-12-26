#pragma once

#include "herd_rocm_compat.cuh"
#include <cstdio>
#include <cstdlib>

namespace herd::grouped_moe {
namespace {

inline bool rocm_u4_pf_tile64_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_ROCM_U4_PF_TILE64");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (!v || !*v) return true;
#else
        if (!v || !*v) return false;
#endif
        if (v[0] == '0' && !v[1]) return false;
        if (v[0] == '1' && !v[1]) return true;
        std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_U4_PF_TILE64='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();
    return enabled;
}

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
// Each lane owns four bytes in each group of 16 K values. The high nibble
// is 16 columns after the low one, not the next byte in CompactX.
__device__ __forceinline__ void stage_u4_pf_tile64(uint32_t* sw, uint32_t* sx, uint2 w, uint4 x) {
    constexpr uint32_t mask = 0x0f0f0f0fu;
    sw[0] = w.x & mask;
    sw[4] = (w.x >> 4) & mask;
    sw[8] = w.y & mask;
    sw[12] = (w.y >> 4) & mask;
    sx[0] = x.x;
    sx[1] = x.y;
    sx[2] = x.z;
    sx[3] = x.w;
}

// One packed K128 vector per thread supplies two successive K64 tiles.
// A CTA computes all 64 x 64 results without a partial buffer or a cross-CTA reduction.
__global__ void __launch_bounds__(256, 2) rocm_u4_pf_tile64_kernel(
    const uint4* __restrict__ weights, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const uint4* __restrict__ x, const float* __restrict__ x_scales, const uint32_t* __restrict__ x_sums,
    float* __restrict__ y, int k, int n, float out_scale) {
    __shared__ uint32_t sw[2][64][17];
    __shared__ uint32_t sx[2][64][17];
    const int tid = threadIdx.x;
    const int lane = tid & 3;
    const int line = tid >> 2;
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    const int col = tid & 15;
    const int row = (tid >> 4) * 4;
    const auto* wp = weights + size_t(blockIdx.x) * (k / 128) * 256 + tid;
    const auto* xp = x + size_t(row0 + line) * (k / 16) + lane;
    uint4 packed = wp[0];
    stage_u4_pf_tile64(&sw[0][line][lane], &sx[0][line][lane * 4], make_uint2(packed.x, packed.y), xp[0]);
    __syncthreads();

    uint32_t acc[4][4]{};
#pragma unroll 1
    for (int t = 0; t < k / 64; ++t) {
        const int cur = t & 1;
        const bool more = t + 1 < k / 64;
        uint4 next_x{};
        if (more) {
            next_x = xp[(t + 1) * 4];
            if (cur) packed = wp[((t + 1) / 2) * 256];
        }
#pragma unroll 1
        for (int p = 0; p < 16; ++p) {
            uint32_t w[4], a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w[i] = sw[cur][col + i * 16][p];
                a[i] = sx[cur][row + i][p];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __dp4a(w[i], a[j], acc[i][j]);
            }
        }
        if (more) {
            const uint2 next_w = cur ? make_uint2(packed.x, packed.y) : make_uint2(packed.z, packed.w);
            stage_u4_pf_tile64(&sw[cur ^ 1][line][lane], &sx[cur ^ 1][line][lane * 4], next_w, next_x);
            __syncthreads();
        }
    }

    // Preserve the biased unsigned dot correction and the original FP32 rounding order.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = col0 + col + i * 16;
        const float ws = w_scales[c] * out_scale;
        const uint32_t wu = w_sums[c] << 7;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row0 + row + j;
            const uint32_t dot = acc[i][j] - wu - (x_sums[r] << 3) + (uint32_t(k) << 10);
            y[size_t(r) * n + c] = float(int32_t(dot)) * (ws * x_scales[r]);
        }
    }
}

inline bool try_rocm_u4_pf_tile64(const uint4* w, const float* w_scales, const uint32_t* w_sums,
                                   const uint32_t* x, const float* x_scales, const uint32_t* x_sums,
                                   float* y, int k, int n, int n_pad, int rows, float out_scale, hipStream_t stream) {
    const bool projection = k == 2048 &&
                            (n == 2048 || n == 3072 || n == 3840 || n == 4096 || n == 4608 || n == 8192 || n == 12288);
    const bool output = n == 2048 && (k == 1024 || k == 1280 || k == 1536 || k == 4096);
    if ((!projection && !output) || n != n_pad || rows < 512 || rows % 64 ||
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u)) return false;
    rocm_u4_pf_tile64_kernel<<<dim3(n / 64, rows / 64), 256, 0, stream>>>(
        w, w_scales, w_sums, reinterpret_cast<const uint4*>(x), x_scales, x_sums, y, k, n, out_scale);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        std::fprintf(stderr, "[herd-rocm] FATAL: rocm_u4_pf_tile64: %s\n", hipGetErrorString(err));
        std::abort();
    }
    return true;
}
#endif

}  // namespace
}  // namespace herd::grouped_moe
