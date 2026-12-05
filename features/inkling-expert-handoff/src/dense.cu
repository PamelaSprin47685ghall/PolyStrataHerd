#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace herd::inkling_expert {
namespace {
struct Q8Weight { half scale; uint16_t q[16]; };
struct Q8Input { half2 scale_sum; int q[8]; };
static_assert(sizeof(Q8Weight) == 34 && sizeof(Q8Input) == 36);

template<bool Aligned>
__device__ __forceinline__ int q8_dot(const Q8Weight& w, const Q8Input& x, int segment, bool odd) {
    const uint16_t* q = w.q + 4 * segment;
    int a, b;
    if constexpr (!Aligned) {
        a = q[0] | (unsigned(q[1]) << 16);
        b = q[2] | (unsigned(q[3]) << 16);
    } else if (odd) {
        a = __ldg(reinterpret_cast<const int*>(q));
        b = __ldg(reinterpret_cast<const int*>(q + 2));
    } else {
        // Even 34-byte blocks put the scale and the preceding segment's
        // last code in an aligned word at q-1. Never read past this block.
        const unsigned lo = __ldg(reinterpret_cast<const unsigned*>(q - 1));
        const unsigned hi = __ldg(reinterpret_cast<const unsigned*>(q + 1));
        a = __funnelshift_r(lo, hi, 16);
        b = (hi >> 16) | (unsigned(q[3]) << 16);
    }
    return __dp4a(b, x.q[2 * segment + 1], __dp4a(a, x.q[2 * segment], 0));
}

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
    for (int delta = 16; delta; delta /= 2) sum += __shfl_xor_sync(0xffffffff, sum, delta);
    return sum;
}

// Move the stock CTA's four warp partials into registers. Preserve each
// partial's block traversal, cross-warp addition order and final XOR tree.
template<int Warps, bool Aligned>
__global__ void q8_rows(const Q8Weight* __restrict__ w, const Q8Input* __restrict__ x,
                        float* __restrict__ y, int blocks, int rows) {
    const int lane = threadIdx.x, row = Warps * blockIdx.x + threadIdx.y;
    if (row >= rows) return;
    w += size_t(row) * blocks;
    float p[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        for (int i = lane / 4 + 8 * j; i < blocks; i += 32) {
            const float scale = __half2float(w[i].scale) * __low2float(x[i].scale_sum);
            p[j] = __fmaf_rn(scale, float(q8_dot<Aligned>(w[i], x[i], lane % 4, lane & 4)), p[j]);
        }
    }
    const float sum = warp_sum(((p[0] + p[1]) + p[2]) + p[3]);
    if (!lane) y[row] = sum;
}

// The original 1024 logical threads have independent strided accumulators.
// Time-multiplex four logical threads onto each physical thread without
// changing either the per-warp sums or the final ordered reduction.
__global__ void bf16_rows(const uint16_t* __restrict__ w, const float* __restrict__ x,
                          float* __restrict__ y, int width, int stride) {
    __shared__ float part[32];
    const int row = blockIdx.x;
    w += size_t(row) * width;
    x += size_t(row / stride) * width;
#pragma unroll
    for (int vt = threadIdx.x; vt < 1024; vt += 256) {
        float a = 0;
        for (int i = vt; i < width; i += 1024) a += __uint_as_float(uint32_t(w[i]) << 16) * x[i];
        a = warp_sum(a);
        if (threadIdx.x % 32 == 0) part[vt / 32] = a;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) a += part[i];
        y[row] = a;
    }
}
}

void dense_q8(const void* w, const void* x, float* y, int k, int n, cudaStream_t stream) {
    const auto* weight = static_cast<const Q8Weight*>(w);
    const auto* input = static_cast<const Q8Input*>(x);
    // An even block count makes every row start on a four-byte boundary.
    if (k % 64 == 0 && reinterpret_cast<uintptr_t>(w) % 4 == 0)
        q8_rows<8, true><<<(n + 7) / 8, dim3(32, 8), 0, stream>>>(weight, input, y, k / 32, n);
    else
        q8_rows<4, false><<<(n + 3) / 4, dim3(32, 4), 0, stream>>>(weight, input, y, k / 32, n);
}

void dense_bf16(const void* w, const float* x, float* y, int k, int n, int per, cudaStream_t stream) {
    bf16_rows<<<n, 256, 0, stream>>>(static_cast<const uint16_t*>(w), x, y, k, per);
}
}
