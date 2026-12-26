#include "rocm_gdn_r4.hpp"
#include "herd_rocm_compat.cuh"

#include <cmath>

namespace herd::grouped_moe {
namespace {

constexpr int rows = 4;
constexpr int dim = 128;
constexpr int wave = 32;

// A wave handles one head. Its four stripes correspond to the four waves
// of gdn_out_kernel<true>. On gfx1030 the first XOR contracts only the local
// square into the add. The opposite half therefore need not get the same sum.
__device__ __forceinline__ float stripe_sum(float x) {
    const float other = __shfl_xor_sync(0xffffffffu, x * x, 16, wave);
    float sum = fmaf(x, x, other);
#pragma unroll
    for (int step = 8; step; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step, wave);
    return __shfl_sync(0xffffffffu, sum, 0, wave);
}

template<int Heads>
__global__ void __launch_bounds__(Heads * wave) rocm_gdn_r4_pack_kernel(
    const float* __restrict__ state_out, const float* __restrict__ z,
    const float* __restrict__ norm, float eps, uint8_t* __restrict__ codes,
    float* __restrict__ scales, uint32_t* __restrict__ sums) {
    constexpr int width = Heads * dim;
    const int row = blockIdx.x;
    const int head = threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const int col = head * dim + lane;
    const int dst = row * width + col;
    __shared__ float maxima[Heads];
    __shared__ uint32_t totals[Heads];

    float values[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = state_out[dst + i * wave];
        ss += stripe_sum(values[i]);
    }
    // The pinned kernel divides before adding eps. Do not contract the
    // reciprocal power of two and eps when the mean is subnormal.
    float mean = ss / float(dim);
    asm("" : "+v"(mean));
    const float divisor = sqrtf(mean + eps);
    float peak = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = z[row * (3 * width) + col + i * wave];
        const float sigmoid = 1.0f / (1.0f + expf(-gate));
        values[i] = values[i] / divisor * norm[lane + i * wave] * sigmoid;
        peak = fmaxf(peak, fabsf(values[i]));
    }
#pragma unroll
    for (int step = 16; step; step >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step, wave));
    if (!lane) maxima[head] = peak;
    __syncthreads();

    // All heads use one scale. Each byte has a unique writer, even in a zero row.
    constexpr int red_start = Heads > 16 ? 16 : 8;
    float amax = lane < Heads ? maxima[lane] : 0.0f;
#pragma unroll
    for (int step = red_start; step; step >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step, wave));
    amax = __shfl_sync(0xffffffffu, amax, 0, wave);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = amax > 0.0f ? __float2int_rn(values[i] * inv) : 0;
        const uint8_t code = uint8_t(max(-127, min(127, q)) + 128);
        codes[dst + i * wave] = code;
        sum += code;
    }
#pragma unroll
    for (int step = 16; step; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step, wave);
    if (!lane) totals[head] = sum;
    __syncthreads();
    if (!head) {
        uint32_t total = lane < Heads ? totals[lane] : 0u;
#pragma unroll
        for (int step = red_start; step; step >>= 1) total += __shfl_xor_sync(0xffffffffu, total, step, wave);
        if (!lane) {
            scales[row] = amax * (1.0f / 127.0f);
            sums[row] = total;
        }
    }
}

}  // namespace

void rocm_gdn_r4_pack(const RocmGdnR4& p, ImmaCompactX& output) {
    const int width = p.v_heads * dim;
    auto* codes = static_cast<uint8_t*>(p.scratch);
    auto* scales = reinterpret_cast<float*>(codes + rows * width);
    auto* sums = reinterpret_cast<uint32_t*>(scales + rows);
    const float* z = p.qkv_gate + 2 * width;
    auto stream = static_cast<hipStream_t>(p.stream);
    if (p.v_heads == 10) {
        rocm_gdn_r4_pack_kernel<10><<<rows, 10 * wave, 0, stream>>>(
            p.gated, z, p.o_norm, p.eps, codes, scales, sums);
    } else if (p.v_heads == 12) {
        rocm_gdn_r4_pack_kernel<12><<<rows, 12 * wave, 0, stream>>>(
            p.gated, z, p.o_norm, p.eps, codes, scales, sums);
    } else {
        rocm_gdn_r4_pack_kernel<32><<<rows, 32 * wave, 0, stream>>>(
            p.gated, z, p.o_norm, p.eps, codes, scales, sums);
    }
    output = {reinterpret_cast<uint32_t*>(codes), scales, sums, width, rows};
}

}  // namespace herd::grouped_moe
