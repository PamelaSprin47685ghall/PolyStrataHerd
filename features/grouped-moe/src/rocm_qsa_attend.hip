#include "rocm_qsa.hpp"
#include "rocm_tp3_qsa_pair.hpp"

#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>

namespace herd::grouped_moe {
namespace {

constexpr int dim = 256;
constexpr int cells = 64;
constexpr int capacity = 2051;  // 512 complete blocks of four, then up to three tail positions.
constexpr int chunks = (capacity + cells - 1) / cells;

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int step = 16; step; step >>= 1) x += __shfl_xor_sync(0xffffffffu, x, step, 32);
    return x;
}

__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
    for (int step = 16; step; step >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, step, 32));
    return x;
}

__device__ __forceinline__ float dot8(const float4 a, const float4 b, const float2 (&k)[4]) {
    // Match the pinned gfx1030 contraction order, including the first rounded product.
    float d = fmaf(k[0].x, a.x, __fmul_rn(k[0].y, a.y));
    d = fmaf(k[1].x, a.z, d);
    d = fmaf(k[1].y, a.w, d);
    d = fmaf(k[2].x, b.x, d);
    d = fmaf(k[2].y, b.y, d);
    d = fmaf(k[3].x, b.z, d);
    d = fmaf(k[3].y, b.w, d);
    return __fadd_rn(0.0f, d);
}

// Prefetch independent V cells, not partial sums. Keep a single ordered FMA chain per head.
template<int Width, int Group>
__device__ __forceinline__ void add_values(const uint16_t* values, const size_t* offsets,
                                           const float (*weights)[Group], float (&acc)[Group]) {
    float v[Width];
#pragma unroll
    for (int i = 0; i < Width; ++i) v[i] = __half2float(__ushort_as_half(values[offsets[i]]));
#pragma unroll
    for (int i = 0; i < Width; ++i) {
#pragma unroll
        for (int h = 0; h < Group; ++h) acc[h] = fmaf(weights[i][h], v[i], acc[h]);
    }
}

template<int Group, int KvHeads>
__device__ __forceinline__ void split_chunk(
    const float* __restrict__ q, const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ counts, float scale,
    float* __restrict__ partial, float* __restrict__ maxima, float* __restrict__ sums) {
    const int chunk = blockIdx.x;
    const int kv = blockIdx.y;
    const int row = blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int first = chunk * cells;
    const int count = min(cells, counts[row] - first);
    const int head = (row * KvHeads + kv) * Group;
    const int slot = head * chunks + chunk;
    if (count <= 0) {
        if (tid < Group) {
            maxima[slot + tid * chunks] = -FLT_MAX;
            sums[slot + tid * chunks] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) float queries[Group][dim];
    __shared__ size_t offsets[cells];
    __shared__ float scores[Group][cells];
    __shared__ float weights[cells][Group];
#pragma unroll
    for (int h = 0; h < Group; ++h) queries[h][tid] = q[(head + h) * dim + tid];
    if (tid < count) {
        const int cell = ids[row * capacity + first + tid];
        offsets[tid] = (size_t(cell) * KvHeads + kv) * dim;
    }
    __syncthreads();

    for (int c = wave; c < count; c += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(keys + offsets[c] + lane * 8);
        const float2 k[4] = {__half22float2(__builtin_bit_cast(__half2, raw.x)),
                             __half22float2(__builtin_bit_cast(__half2, raw.y)),
                             __half22float2(__builtin_bit_cast(__half2, raw.z)),
                             __half22float2(__builtin_bit_cast(__half2, raw.w))};
        // Avoid keeping six queries live throughout the cell loop on gfx1030.
#pragma unroll 2
        for (int h = 0; h < Group; ++h) {
            const float4* v = reinterpret_cast<const float4*>(&queries[h][lane * 8]);
            const float s = wave_sum(dot8(v[0], v[1], k));
            if (lane == 0) scores[h][c] = s * scale;
        }
    }
    __syncthreads();
    if (wave < Group) {
        const float a = lane < count ? scores[wave][lane] : -FLT_MAX;
        const float b = lane + 32 < count ? scores[wave][lane + 32] : -FLT_MAX;
        const float m = wave_max(fmaxf(a, b));
        const float x = lane < count ? expf(a - m) : 0.0f;
        const float y = lane + 32 < count ? expf(b - m) : 0.0f;
        const float l = wave_sum(x + y);
        if (lane < count) weights[lane][wave] = x;
        if (lane + 32 < count) weights[lane + 32][wave] = y;
        if (lane == 0) {
            maxima[slot + wave * chunks] = m;
            sums[slot + wave * chunks] = l;
        }
    }
    __syncthreads();

    float acc[Group]{};
    int c = 0;
#pragma unroll 1
    for (; c + 4 <= count; c += 4) add_values<4>(vals + tid, offsets + c, weights + c, acc);
    for (; c < count; ++c) add_values<1>(vals + tid, offsets + c, weights + c, acc);
#pragma unroll
    for (int h = 0; h < Group; ++h) partial[(slot + h * chunks) * dim + tid] = acc[h];
}

template<int Group, int KvHeads>
__global__ void __launch_bounds__(dim) qsa_fp16_split(
    const float* __restrict__ q, const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ counts, float scale,
    float* __restrict__ partial, float* __restrict__ maxima, float* __restrict__ sums) {
    split_chunk<Group, KvHeads>(q, keys, vals, ids, counts, scale, partial, maxima, sums);
}

template<int Group, int KvHeads>
__global__ void __launch_bounds__(dim) qsa_fp16_pair_split(
    const float* __restrict__ q, const uint16_t* __restrict__ keys0, const uint16_t* __restrict__ vals0,
    const uint16_t* __restrict__ keys1, const uint16_t* __restrict__ vals1,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ counts, float scale,
    float* __restrict__ partial, float* __restrict__ maxima, float* __restrict__ sums) {
    // IDs refer to the slot's own cache. All other buffers use the global row.
    const bool second = blockIdx.z >= 2;
    split_chunk<Group, KvHeads>(q, second ? keys1 : keys0, second ? vals1 : vals0,
                                ids, counts, scale, partial, maxima, sums);
}

__global__ void __launch_bounds__(dim) qsa_fp16_merge(const float* __restrict__ partial,
                                                       const float* __restrict__ maxima,
                                                       const float* __restrict__ sums,
                                                       float* __restrict__ out) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    const int base = head * chunks;
    float maximum = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < chunks; ++i) {
        const float value = maxima[base + i];
        if (value > maximum) maximum = value;
    }

    // In a valid selection only the final chunk can be short. Do not fetch
    // uninitialized partials from empty chunks, including a zero-length row.
    float mass = 0.0f;
    float value = 0.0f;
#pragma unroll 4
    for (int i = 0; i < chunks; ++i) {
        const float w = sums[base + i];
        if (w > 0.0f) {
            const float alpha = expf(maxima[base + i] - maximum);
            mass = fmaf(w, alpha, mass);
            value = fmaf(partial[(base + i) * dim + d], alpha, value);
        }
    }
    out[head * dim + d] = mass > 0.0f ? value / mass : 0.0f;
}

template<int Group, int KvHeads>
void launch_pair(const RocmQsaPair& p, hipStream_t stream) {
    constexpr int total_heads = 4 * Group * KvHeads;
    constexpr int slots = total_heads * chunks;
    // TopK has consumed all four score rows before this stream reuses the buffer.
    float* maxima = p.score + slots * dim;
    float* sums = maxima + slots;
    qsa_fp16_pair_split<Group, KvHeads><<<dim3(chunks, KvHeads, 4), dim, 0, stream>>>(
        p.q, p.keys[0], p.vals[0], p.keys[1], p.vals[1], p.ids, p.count, p.scale, p.score, maxima, sums);
    check_qsa_launch("qsa_fp16_pair_split");
    qsa_fp16_merge<<<total_heads, dim, 0, stream>>>(p.score, maxima, sums, p.att);
    check_qsa_launch("qsa_fp16_merge");
}

}  // namespace

void rocm_qsa_pair_attend(const RocmQsaPair& p, void* stream) {
    const auto st = static_cast<hipStream_t>(stream);
    if (p.kv_heads == 1) launch_pair<6, 1>(p, st);
    else launch_pair<2, 2>(p, st);
}

bool try_rocm_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals,
                         strata::poly::Kvq8 kq8, strata::poly::Kvq8 vq8,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int head_dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (!q || !keys || !vals || !sel_ids || !sel_count || !out || !part_buf || kq8.codes || vq8.codes ||
        ring != 0 || head_dim != dim || sel_cap != capacity || rows < 1 || rows > 2 ||
        !((n_head == 6 && n_kv == 1) || (n_head == 4 && n_kv == 2)) ||
        (reinterpret_cast<uintptr_t>(keys) & 15u) != 0) return false;
    const size_t slots = size_t(rows) * n_head * chunks;
    if (part_floats < slots * (dim + 2)) return false;

    float* maxima = part_buf + slots * dim;
    float* sums = maxima + slots;
    const dim3 grid(chunks, n_kv, rows);
    const auto st = static_cast<hipStream_t>(stream);
    if (n_kv == 1) {
        qsa_fp16_split<6, 1><<<grid, dim, 0, st>>>(q, keys, vals, sel_ids, sel_count, scale, part_buf, maxima, sums);
    } else {
        qsa_fp16_split<2, 2><<<grid, dim, 0, st>>>(q, keys, vals, sel_ids, sel_count, scale, part_buf, maxima, sums);
    }
    check_qsa_launch("qsa_fp16_split");
    qsa_fp16_merge<<<rows * n_head, dim, 0, st>>>(part_buf, maxima, sums, out);
    check_qsa_launch("qsa_fp16_merge");
    return true;
}

}  // namespace herd::grouped_moe
