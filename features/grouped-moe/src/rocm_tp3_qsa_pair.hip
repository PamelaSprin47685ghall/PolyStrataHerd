#include "rocm_tp3_qsa_pair.hpp"
#include "rocm_qsa.hpp"

#include <hip/hip_fp16.h>
#include <cmath>

namespace herd::grouped_moe {
namespace {
constexpr int rows = 4;
constexpr int threads = 256;
constexpr int wave = 32;
constexpr int waves = threads / wave;
constexpr int blocks = 1024;

// Read the first position of this slot on each replay, not at capture time.
__device__ __forceinline__ long long position(const long long* at, int row) {
    return at[4 * (row >> 1)] + (row & 1);
}

__global__ void __launch_bounds__(threads) rocm_qsa_pair_store_kernel(
    const long long* __restrict__ at, const float* k, const float* v,
    uint16_t* k0, uint16_t* k1, uint16_t* v0, uint16_t* v1) {
    const int row = blockIdx.y;
    const int width = gridDim.x * threads;
    const int col = blockIdx.x * threads + threadIdx.x;
    const float* src = blockIdx.z ? v : k;
    uint16_t* cache = blockIdx.z ? (row < 2 ? v0 : v1) : (row < 2 ? k0 : k1);
    cache[position(at, row) * width + col] = __half_as_ushort(__float2half(src[row * width + col]));
}

__global__ void __launch_bounds__(threads) rocm_qsa_pair_score_kernel(
    const long long* __restrict__ at, const float* __restrict__ idx_q,
    const float* pool0, const float* pool1, float* __restrict__ score, int idx_heads, int idx_dim) {
    const int lane = threadIdx.x & (wave - 1);
    const int block = blockIdx.x * waves + threadIdx.x / wave;
    const int row = blockIdx.y;
    const int dst = row * blocks + block;
    if (block >= (position(at, row) + 1) / 4) {
        if (!lane) score[dst] = -INFINITY;
        return;
    }

    const float* pool = row < 2 ? pool0 : pool1;
    const float* query = idx_q + size_t(row) * idx_heads * idx_dim;
    const float4 k = *reinterpret_cast<const float4*>(pool + block * idx_dim + lane * 4);
    // Keep the upstream device rsqrt and the order of the four products.
    const float inv = rsqrtf(float(idx_dim));
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float4 q = *reinterpret_cast<const float4*>(query + h * 128 + lane * 4);
        float dot = k.x * q.x + k.y * q.y + k.z * q.z + k.w * q.w;
#pragma unroll
        for (int step = wave / 2; step; step >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, step, wave);
        total += dot > 0.0f ? dot : 0.0f;
    }
    if (!lane) score[dst] = total * inv;
}
}  // namespace

void rocm_qsa_pair_store(const RocmQsaPair& p, void* stream) {
    rocm_qsa_pair_store_kernel<<<dim3(p.kv_heads, rows, 2), threads, 0, static_cast<hipStream_t>(stream)>>>(
        p.at, p.k, p.v, p.keys[0], p.keys[1], p.vals[0], p.vals[1]);
    check_qsa_launch("rocm_qsa_pair_store");
}

void rocm_qsa_pair_score(const RocmQsaPair& p, void* stream) {
    rocm_qsa_pair_score_kernel<<<dim3(blocks / waves, rows), threads, 0, static_cast<hipStream_t>(stream)>>>(
        p.at, p.idx_q, p.pool[0], p.pool[1], p.score, p.idx_heads, 128);
    check_qsa_launch("rocm_qsa_pair_score");
}
}  // namespace herd::grouped_moe
