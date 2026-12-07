#pragma once
#include "ink_codec.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>

namespace herd::ink_tile {
constexpr int width = 128, warp = 32, threads = 128, keys = 8;
constexpr int decode_span = 128, max_splits = 64;
constexpr int record = width + 2;

inline int splits(int end) {
    const int count = 1 + (end - 1) / decode_span;
    return count < max_splits ? count : max_splits;
}

__device__ __forceinline__ float warp_sum(float x) {
    constexpr unsigned mask = 0xffffffffu;
    for (int step = 16; step; step >>= 1) x += __shfl_xor_sync(mask, x, step);
    return x;
}

// Four components per lane, with all four warps able to transform their own
// 128-vector independently (no block-wide transpose or barriers).
__device__ __forceinline__ void rotate(float (&x)[4], const unsigned* in, const unsigned* out) {
    using namespace ink_codec;
    const int lane = threadIdx.x % warp;
    constexpr unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y = sign(x[i], in, lane + i * warp);
        #pragma unroll
        for (int step = 1; step < warp; step <<= 1) {
            const float other = __shfl_xor_sync(mask, y, step);
            y = lane & step ? other - y : y + other;
        }
        x[i] = y;
    }
    const float a = x[0] + x[1], b = x[0] - x[1];
    const float c = x[2] + x[3], d = x[2] - x[3];
    x[0] = sign((a + c) * 0.08838834764831845f, out, lane);
    x[1] = sign((b + d) * 0.08838834764831845f, out, lane + warp);
    x[2] = sign((a - c) * 0.08838834764831845f, out, lane + 2 * warp);
    x[3] = sign((b - d) * 0.08838834764831845f, out, lane + 3 * warp);
}

__device__ __forceinline__ void update(float score, float& peak, float& mass,
                                        float& old_weight, float& weight) {
    const float m = fmaxf(peak, score);
    old_weight = mass ? __expf(peak - m) : 0.f;
    weight = __expf(score - m);
    mass = fmaf(mass, old_weight, weight);
    peak = m;
}

template<bool Rotated>
__device__ __forceinline__ void finish(float (&acc)[4], float mass, const float* gate, float* out) {
    if constexpr (Rotated) rotate(acc, ink_codec::s2, ink_codec::s1);
    const int lane = threadIdx.x % warp;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * warp;
        out[d] = (acc[i] / mass) / (1.f + expf(-gate[d]));
    }
}

template<bool Rotated>
__global__ void merge(const float* work, const float* sink, const float* gate, float* output,
                      const long long* at, int first, int heads, int capacity, int grid_splits) {
    const int h = blockIdx.x * (threads / warp) + threadIdx.x / warp;
    const int row = blockIdx.y, lane = threadIdx.x % warp;
    const long long pos = at ? at[2 * row] : static_cast<long long>(first) + row;
    if (h >= heads || pos < 0 || pos >= capacity) return;
    const int n = min(grid_splits, 1 + int(pos) / decode_span);
    const size_t head = size_t(row) * heads + h;
    float acc[4]{};
    float peak = sink[head], mass = 1.f;
    for (int i = 0; i < n; ++i) {
        const auto* part = work + (head * grid_splits + i) * record;
        const float m = fmaxf(peak, part[width]);
        const float old = __expf(peak - m), weight = __expf(part[width] - m);
        mass = fmaf(part[width + 1], weight, mass * old);
        peak = m;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(part[lane + j * warp], weight, acc[j] * old);
    }
    finish<Rotated>(acc, mass, gate + head * width, output + head * width);
}

// At most 4 heads share a physical KV head. For a prompt, increase reuse by
// giving each warp two query/head pairs (except for the one-warp decode case).
template<int Group, int QueryRows, bool Split, class Loader>
__global__ void attention(Loader cache, const float* q, const float* relative, const float* bias,
                          const float* sink, const float* gate, float* output, const long long* at,
                          int first, int rows, int heads, int kv_heads, int rel_dim, int extent,
                          int capacity, float* work, int grid_splits) {
    const int kh = blockIdx.x, row0 = blockIdx.y * QueryRows, split = blockIdx.z;
    const int lane = threadIdx.x % warp, w = threadIdx.x / warp;
    constexpr int per_warp = (Group * QueryRows + 3) / 4;
    const int last = min(rows, row0 + QueryRows) - 1;
    const long long hi = at ? at[2 * last] : static_cast<long long>(first) + last;
    if (hi < 0 || hi >= capacity) return;
    const int tiles = 1 + int(hi) / keys;
    int begin = 0, end = tiles;
    if constexpr (Split) {
        const int n = min(grid_splits, 1 + int(hi) / decode_span);
        if (split >= n) return;
        begin = int(static_cast<long long>(tiles) * split / n);
        end = int(static_cast<long long>(tiles) * (split + 1) / n);
    }
    float query[per_warp][4]{}, transformed[per_warp][4]{}, projected[per_warp][4]{},
          rel[per_warp][4]{}, acc[per_warp][4]{};
    float peak[per_warp], mass[per_warp], means[per_warp]{};
    size_t head[per_warp];
    int position[per_warp];
    bool active[per_warp];
    __shared__ float sk[keys][width], sv[keys][width];
    #pragma unroll
    for (int i = 0; i < per_warp; ++i) {
        const int pair = w + i * 4, row = row0 + pair / Group;
        head[i] = size_t(row) * heads + kh * Group + pair % Group;
        const long long p = row < rows && pair < Group * QueryRows ?
            (at ? at[2 * row] : static_cast<long long>(first) + row) : -1;
        active[i] = p >= 0 && p < capacity;
        position[i] = active[i] ? int(p) : -1;
        peak[i] = -CUDART_INF_F;
        mass[i] = 0.f;
        if (active[i]) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane + j * warp;
                query[i][j] = q[head[i] * width + d] * 0.08838834764831845f;
                transformed[i][j] = query[i][j];
                if (d < rel_dim) rel[i][j] = relative[head[i] * rel_dim + d];
            }
            if constexpr (Loader::rotate_key) rotate(transformed[i], ink_codec::s1, ink_codec::s2);
            if constexpr (!Split) { peak[i] = sink[head[i]]; mass[i] = 1.f; }
            means[i] = cache.prepare(q + head[i] * width, query[i], projected[i], lane, kh);
        }
    }
    for (int tile = begin; tile < end; ++tile) {
        const int base = tile * keys, count = min(keys, int(hi) - base + 1);
        for (int j = 0; j < count; ++j)
            cache.load(base + j, kv_heads, kh, threadIdx.x, sk[j][threadIdx.x], sv[j][threadIdx.x]);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < per_warp; ++i) if (active[i]) {
            for (int j = 0; j < count && base + j <= position[i]; ++j) {
                const int k = base + j, distance = position[i] - k;
                float score = cache.dot(k, kv_heads, kh, lane, sk[j], query[i], transformed[i], projected[i], means[i]);
                if (distance < extent) {
                    const float* rb = bias + size_t(distance) * rel_dim;
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        const int d = lane + x * warp;
                        if (d < rel_dim) score = fmaf(rel[i][x], rb[d], score);
                    }
                }
                score = warp_sum(score);
                float old, weight;
                update(score, peak[i], mass[i], old, weight);
                #pragma unroll
                for (int x = 0; x < 4; ++x) acc[i][x] = fmaf(sv[j][lane + x * warp], weight, acc[i][x] * old);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < per_warp; ++i) if (active[i]) {
        if constexpr (Split) {
            auto* part = work + (head[i] * grid_splits + split) * record;
            #pragma unroll
            for (int j = 0; j < 4; ++j) part[lane + j * warp] = acc[i][j];
            if (!lane) { part[width] = peak[i]; part[width + 1] = mass[i]; }
        } else finish<Loader::rotate_value>(acc[i], mass[i], gate + head[i] * width, output + head[i] * width);
    }
}

template<class Loader>
bool launch(Loader cache, const float* q, const float* r, const float* bias, const float* sink, const float* gate,
            float* output, const long long* at, int first, int rows, int heads, int kv_heads,
            int rel_dim, int extent, int capacity, float* work, size_t cells, cudaStream_t stream) {
    const int n = work && (at || rows == 1) ? splits(at ? capacity : first + 1) : 1;
    if (n > 1 && (!work || cells < size_t(rows) * heads * n * record)) return false;
    // Recorded multi-row calls need not be consecutive or ordered.
    const auto run = [&]<int Group>() {
        if (n > 1) {
            attention<Group, 1, true><<<dim3(kv_heads, rows, n), threads, 0, stream>>>(
                cache, q, r, bias, sink, gate, output, at, first, rows, heads, kv_heads, rel_dim, extent, capacity, work, n);
            if (cudaGetLastError() != cudaSuccess) return false;
            merge<Loader::rotate_value><<<dim3((heads + 3) / 4, rows), threads, 0, stream>>>(
                work, sink, gate, output, at, first, heads, capacity, n);
        } else if (at || rows == 1) {
            attention<Group, 1, false><<<dim3(kv_heads, rows), threads, 0, stream>>>(
                cache, q, r, bias, sink, gate, output, at, first, rows, heads, kv_heads, rel_dim, extent, capacity, nullptr, n);
        } else {
            attention<Group, 4, false><<<dim3(kv_heads, (rows + 3) / 4), threads, 0, stream>>>(
                cache, q, r, bias, sink, gate, output, nullptr, first, rows, heads, kv_heads, rel_dim, extent, capacity, nullptr, n);
        }
        return cudaGetLastError() == cudaSuccess;
    };
    switch (heads / kv_heads) {
    case 1: return run.template operator()<1>();
    case 2: return run.template operator()<2>();
    case 3: return run.template operator()<3>();
    case 4: return run.template operator()<4>();
    default: return false;
    }
}

template<int Layout>
struct Compressed {
    const void* k;
    const void* v;
    static constexpr bool rotate_key = Layout == 2 || Layout == 3, rotate_value = Layout != 0 && Layout != 5;
    __device__ float prepare(const float*, const float (&)[4], float (&)[4], int, int) const { return 0.f; }
    __device__ void load(int key, int heads, int kh, int d, float& x, float& y) const {
        if constexpr (Layout == 0) {
            const size_t off = (size_t(key) * heads + kh) * width + d;
            x = static_cast<const float*>(k)[off]; y = static_cast<const float*>(v)[off];
        } else {
            x = ink_codec::key_component<Layout>(static_cast<const uint8_t*>(k), key, heads, kh, d);
            y = ink_codec::value_component<Layout>(static_cast<const uint8_t*>(v), key, heads, kh, d);
        }
    }
    __device__ float dot(int, int, int, int lane, const float* key, const float (&q)[4],
                         const float (&transformed)[4], const float (&)[4], float) const {
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) s = fmaf((rotate_key ? transformed : q)[i], key[lane + i * warp], s);
        return s;
    }
};
}
