#include "attention_gpu.hpp"

#include <herd_gpu/runtime.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace herd::turbo3 {
namespace {

// Atomic Engine fa190d7: packed signs for its 128-element rotation.
__device__ __constant__ unsigned sign1[4] = {
    0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u
};
__device__ __constant__ unsigned sign2[4] = {
    0x16ACEE90u, 0x3F628FDCu, 0xB7A5357Au, 0xBEA56562u
};
// Atomic Engine fa190d7 Turbo3 centroid table.
__device__ __constant__ float centroids[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f,
     0.021663f,  0.066822f,  0.118786f,  0.190207f
};

__device__ __forceinline__ float signed_value(float x, const unsigned* signs, int i) {
    return ((signs[i >> 5] >> (i & 31)) & 1u) ? -x : x;
}

__device__ __forceinline__ float unpack(const unsigned char* block, int i) {
    // Every block starts on a two-byte boundary, even for successive rows.
    const float norm = __half2float(*reinterpret_cast<const __half*>(block));
    const unsigned index = ((block[2 + i / 4] >> (2 * (i % 4))) & 3u) |
                           (((block[34 + i / 8] >> (i % 8)) & 1u) << 2);
    return norm * centroids[index];
}


__device__ void hadamard(float* data, int lane) {
    for (int step = 1; step < 128; step <<= 1) {
        const float a = data[lane];
        const float b = data[lane ^ step];
        __syncthreads();
        data[lane] = (lane & step) ? b - a : a + b;
        __syncthreads();
    }
}

// A device position may be outside the cache, including near INT64 limits.
__device__ __forceinline__ int64_t visible_keys(int64_t pos, int64_t delta, int capacity) {
    return pos >= int64_t(capacity) - delta ? capacity :
           pos <= -delta ? 0 : pos + delta;
}

// Resident Q8-key path: 32 logical score lanes match Qwen35's per8 path.
__global__ void resident_scores(const float* query, const unsigned char* keys, float* score,
                                int heads, int kv_heads, int64_t pos, bool whole,
                                const long long* at, int max_keys, int stride, int first,
                                int total, int key_launch, float scale) {
    const int lane = threadIdx.x % 32;
    const int64_t key = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
    const int head = blockIdx.y, row = blockIdx.z;
    const int64_t base_pos = at ? *at : pos;
    const int64_t end = visible_keys(base_pos, whole ? int64_t(total) : int64_t(first) + row + 1,
                                     at ? max_keys : key_launch);
    const bool valid = key < key_launch && key < end;
#if !defined(__MUSA_BUILD__)
    if (!valid) return;
#endif
    float v = 0.0f;
    if (valid) {
        const int kh = head / (heads / kv_heads);
        const int64_t width = int64_t(kv_heads) * 256;
        const unsigned char* kr = keys + int64_t(key) * (width + width / 16);
        const int8_t* codes = reinterpret_cast<const int8_t*>(kr) + int64_t(kh) * 256;
        const __half* scales = reinterpret_cast<const __half*>(kr + width) + int64_t(kh) * 8;
        const float* q = query + (int64_t(first + row) * heads + head) * 256;
        for (int step = 0; step < 2; ++step) {
            const int j = step * 128 + lane * 4;
            const float d = __half2float(scales[j / 32]);
            for (int i = 0; i < 4; ++i) {
                const float x = float(codes[j + i]) * d;
                v += q[j + i] * x;
            }
        }
    }
#if defined(__MUSA_BUILD__)
    __shared__ float s_v[256];
    const int tid = int(threadIdx.x);
    const int base = tid - lane;
    s_v[tid] = v;
    __syncthreads();
    if (lane < 8) {
        s_v[base + lane] = (s_v[base + lane] + s_v[base + lane + 8]) +
                           (s_v[base + lane + 16] + s_v[base + lane + 24]);
    }
    __syncthreads();
    if (!lane && valid) {
        const float* p = s_v + base;
        const float sum8 = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        score[(int64_t(row) * heads + head) * stride + key] = sum8 * scale;
    }
#else
    for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
    if (!lane) score[(int64_t(row) * heads + head) * stride + key] = v * scale;
#endif
}

__global__ void resident_softmax(float* score, int heads, int64_t pos,
                                 bool whole, const long long* at, int max_keys,
                                 int stride, int first, int total) {
#if defined(__MUSA_BUILD__)
    __shared__ float s_buf[257];
#else
    __shared__ float part[8];
#endif
    const int tid = threadIdx.x, head = blockIdx.x, row = blockIdx.y;
    const int64_t p = at ? *at : pos;
    const int64_t n = visible_keys(p, whole ? int64_t(total) : int64_t(first) + row + 1,
                                   at ? max_keys : stride);
    float* weights = score + (int64_t(row) * heads + head) * stride;
    float mx = -INFINITY;
    for (int64_t j = tid; j < n; j += 256) mx = fmaxf(mx, weights[j]);
#if defined(__MUSA_BUILD__)
    s_buf[tid] = mx;
    __syncthreads();
    if (tid < 16) {
        float m = s_buf[tid];
#pragma unroll
        for (int k = 1; k < 16; ++k) m = fmaxf(m, s_buf[tid + (k << 4)]);
        s_buf[tid] = m;
    }
    __syncthreads();
    if (tid == 0) {
        float m = s_buf[0];
#pragma unroll
        for (int k = 1; k < 16; ++k) m = fmaxf(m, s_buf[k]);
        s_buf[256] = m;
    }
    __syncthreads();
    mx = s_buf[256];
    float sum = 0.0f;
    for (int64_t j = tid; j < n; j += 256) {
        weights[j] = mx == -INFINITY ? 0.0f : expf(weights[j] - mx);
        sum += weights[j];
    }
    s_buf[tid] = sum;
    __syncthreads();
    if (tid < 16) {
        float s0 = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s0 += s_buf[tid + (k << 4)];
        s_buf[tid] = s0;
    }
    __syncthreads();
    if (tid == 0) {
        float s0 = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s0 += s_buf[k];
        s_buf[256] = s0;
    }
    __syncthreads();
    sum = s_buf[256];
#else
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if ((tid & 31) == 0) part[tid / 32] = mx;
    __syncthreads();
    mx = part[0];
    for (int k = 1; k < 8; ++k) mx = fmaxf(mx, part[k]);
    __syncthreads();
    float sum = 0.0f;
    for (int64_t j = tid; j < n; j += 256) {
        weights[j] = mx == -INFINITY ? 0.0f : expf(weights[j] - mx);
        sum += weights[j];
    }
    for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31) == 0) part[tid / 32] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += part[k];
    __syncthreads();
#endif
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int64_t j = tid; j < n; j += 256) weights[j] *= inv;
}

// Turbo3 values remain in the rotated domain while accumulating; linearity
// moves the inverse transform out of the key loop. Q8 diagnostic values stay
// in their original basis.
__global__ void resident_values(const unsigned char* values, const float* score, float* output,
                                int heads, int kv_heads, int64_t pos, bool whole,
                                const long long* at, int max_keys, int stride,
                                int first, int total, bool q8_values) {
    const int tid = threadIdx.x, lane = tid % 32, share = tid / 32;
    const int head = blockIdx.x, row = blockIdx.y, group = blockIdx.z;
    const int kh = head / (heads / kv_heads);
    const int64_t width = int64_t(kv_heads) * 256;
    const int64_t p = at ? *at : pos;
    const int64_t n = visible_keys(p, whole ? int64_t(total) : int64_t(first) + row + 1,
                                   at ? max_keys : stride);
    const float* weights = score + (int64_t(row) * heads + head) * stride;
    __shared__ float partial[32][128];
    float sums[4] = {};
    for (int64_t k = share; k < n; k += 32) {
        for (int j = 0; j < 4; ++j) {
            const int d = lane + j * 32;
            float x;
            if (q8_values) {
                const unsigned char* vr = values + k * (width + width / 16);
                const int8_t* codes = reinterpret_cast<const int8_t*>(vr) + int64_t(kh) * 256;
                const __half* scales = reinterpret_cast<const __half*>(vr + width) + int64_t(kh) * 8;
                x = float(codes[group * 128 + d]) * __half2float(scales[group * 4 + d / 32]);
            } else {
                const unsigned char* block = values + (k * kv_heads + kh) * 100 + group * 50;
                x = unpack(block, d);
            }
            sums[j] += weights[k] * x;
        }
    }
    for (int j = 0; j < 4; ++j) partial[share][lane + j * 32] = sums[j];
    __syncthreads();
    if (tid < 128) {
        float sum = partial[0][tid];
        for (int s = 1; s < 32; ++s) sum += partial[s][tid];
        partial[0][tid] = q8_values ? sum : signed_value(sum, sign2, tid);
    }
    __syncthreads();
    if (!q8_values) {
        for (int step = 1; step < 128; step <<= 1) {
            float a = 0.0f, b = 0.0f;
            if (tid < 128) { a = partial[0][tid]; b = partial[0][tid ^ step]; }
            __syncthreads();
            if (tid < 128) partial[0][tid] = (tid & step) ? b - a : a + b;
            __syncthreads();
        }
    }
    if (tid < 128) {
        float sum = partial[0][tid];
        if (!q8_values) sum = signed_value(sum * 0.08838834764831845f, sign1, tid);
        output[(int64_t(first + row) * heads + head) * 256 + group * 128 + tid] = sum;
    }
}

// A workspace record is [maximum, sum, 256 unnormalized value sums].
constexpr int split_record = 258;
constexpr int split_target = 256;
// GQA: one block owns every query head that reads the same kv head, so each
// key's K codes and V row decode once into shared memory and are reused by
// all of them.  The upstream shape is heads/kv_heads == 8; larger groups keep
// the per-head split kernel instead of silently dropping work.
constexpr int kHeadsPerKvMax = 8;

__global__ void resident_fused_split(const float* query, const unsigned char* keys,
                                     const unsigned char* values, float* workspace,
                                     int heads, int kv_heads, int64_t pos, bool whole,
                                     const long long* at, int stride,
                                     int first, int total, int key_launch,
                                     int split_width, float scale) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int split = blockIdx.x, kh = blockIdx.y, row = blockIdx.z;
    const int hpb = heads / kv_heads, head0 = kh * hpb;
    const int64_t width = int64_t(kv_heads) * 256;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? total : first + int64_t(row) + 1;
    const int64_t n = visible_keys(p, delta, key_launch);
    const int64_t begin = int64_t(split) * split_width;
    const int64_t end = begin + split_width < n ? begin + split_width : n;
    __shared__ float scores[8][kHeadsPerKvMax], weights[8][kHeadsPerKvMax];
    __shared__ float old_weight[kHeadsPerKvMax], running_max[kHeadsPerKvMax];
    __shared__ float denominator[kHeadsPerKvMax];
    // One staging buffer serves both passes.  It holds the batch's decoded K
    // codes during the score pass, then the same batch's decoded V rows during
    // the value pass; the two never overlap in time, so a single 8 KiB array
    // covers both and the block's shared-memory footprint (and occupancy)
    // matches the V-only kernel it replaces.
    __shared__ float stage[8][256];
    float acc[kHeadsPerKvMax];
    if (tid < hpb) { running_max[tid] = -INFINITY; denominator[tid] = 0.0f; }
    for (int h = 0; h < hpb; ++h) acc[h] = 0.0f;
    __syncthreads();
    for (int64_t base = begin; base < end; base += 8) {
        // Decode each key's K codes once.  Every query head of this kv head
        // reads the same integers, so the per-head reload and int8 conversion
        // disappear; the scale stays a per-dim half read inside the dot.
        for (int i = 0; i < 8 && base + i < end; ++i) {
            const unsigned char* kr = keys + (base + i) * (width + width / 16);
            const int8_t* codes = reinterpret_cast<const int8_t*>(kr) + int64_t(kh) * 256;
            stage[i][tid] = float(codes[tid]);
        }
        __syncthreads();
        // One warp per key; the warp loops the block's query heads in turn.
        // The multiply-add stays ((q * code) * scale) in key/dim order, so the
        // result is bit-identical to the per-head decode it replaces.
        const int64_t key = base + warp;
        // Register-block the key's decoded codes and its eight scales once for
        // the whole head loop.  The multiply-add sequence per head stays
        // ((q[t] * code[t]) * scale[t]) in t = 0..7 order with the same
        // __shfl_xor tree, so the result is bit-identical; only the number of
        // LDS reads and half->float conversions drops eightfold.
        float kreg[8], sreg[8];
        const bool live = key < end;
        if (live) {
            for (int t = 0; t < 8; ++t) kreg[t] = stage[warp][lane + t * 32];
            const unsigned char* kr = keys + key * (width + width / 16);
            const __half* scales = reinterpret_cast<const __half*>(kr + width) + int64_t(kh) * 8;
            for (int t = 0; t < 8; ++t) sreg[t] = __half2float(scales[t]);
        }
#if defined(__MUSA_BUILD__)
        // Wave 15: zero-shfl SMEM reduction reusing the already-consumed 8 KiB stage[8][256]
        // (0 extra SMEM, 1 batched 5-step tree for all hpb<=8 heads x 8 keys, cuts >100k shfl/tok).
        __syncthreads();
        const int rbase = warp << 5;
        for (int h = 0; h < hpb; ++h) {
            float dot = 0.0f;
            if (live) {
                const float* q = query + (int64_t(first + row) * heads + head0 + h) * 256;
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    dot += (q[lane + t * 32] * kreg[t]) * sreg[t];
            }
            stage[h][tid] = dot;
        }
        __syncthreads();
        if (lane < 8) {
            for (int h = 0; h < hpb; ++h) {
                stage[h][rbase + lane] = (stage[h][rbase + lane] + stage[h][rbase + lane + 8]) +
                                         (stage[h][rbase + lane + 16] + stage[h][rbase + lane + 24]);
            }
        }
        __syncthreads();
        if (lane == 0) {
            for (int h = 0; h < hpb; ++h) {
                const float* p = stage[h] + rbase;
                const float sum8 = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                scores[warp][h] = live ? sum8 * scale : -INFINITY;
            }
        }
#else
        for (int h = 0; h < hpb; ++h) {
            float dot = 0.0f;
            if (live) {
                const float* q = query + (int64_t(first + row) * heads + head0 + h) * 256;
                for (int t = 0; t < 8; ++t)
                    dot += (q[lane + t * 32] * kreg[t]) * sreg[t];
                for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
            }
            if (lane == 0) scores[warp][h] = live ? dot * scale : -INFINITY;
        }
#endif
        __syncthreads();
        // One thread per query head keeps each head's softmax recurrence in
        // its original order; heads never share a reduction.
        if (tid < hpb) {
            const int h = tid;
            float mx = running_max[h];
            for (int i = 0; i < 8; ++i) mx = fmaxf(mx, scores[i][h]);
            old_weight[h] = running_max[h] == -INFINITY ? 0.0f : expf(running_max[h] - mx);
            float sum = denominator[h] * old_weight[h];
            for (int i = 0; i < 8; ++i) {
                weights[i][h] = scores[i][h] == -INFINITY ? 0.0f : expf(scores[i][h] - mx);
                sum += weights[i][h];
            }
            running_max[h] = mx;
            denominator[h] = sum;
        }
        // The score pass no longer needs the K codes, so decode this batch's
        // V rows into the same staging buffer.  Only the hpb softmax threads
        // were busy above; all threads fill one dim here, and the single
        // barrier below publishes both the weights and the decoded rows, so
        // the batch still costs four barriers.
        for (int i = 0; i < 8 && base + i < end; ++i) {
            const unsigned char* block = values + ((base + i) * kv_heads + kh) * 100;
            stage[i][tid] = unpack(block + (tid / 128) * 50, tid & 127);
        }
        __syncthreads();
        for (int h = 0; h < hpb; ++h) acc[h] *= old_weight[h];
        for (int i = 0; i < 8 && base + i < end; ++i)
            for (int h = 0; h < hpb; ++h) acc[h] += weights[i][h] * stage[i][tid];
        // Protect weights, scores, and the staging buffer before the next
        // batch overwrites them.
        __syncthreads();
    }
    if (tid == 0)
        for (int h = 0; h < hpb; ++h) {
            float* record = workspace + (int64_t(row) * heads + head0 + h) * stride + int64_t(split) * split_record;
            record[0] = running_max[h];
            record[1] = denominator[h];
        }
    for (int h = 0; h < hpb; ++h) {
        float* record = workspace + (int64_t(row) * heads + head0 + h) * stride + int64_t(split) * split_record;
        record[2 + tid] = acc[h];
    }
}

// Merge split softmax states with the log-sum-exp identity, then perform one
// inverse WHT per 128-value group, not one transform per key or split.
__global__ void resident_fused_merge(const float* workspace, float* output,
                                     int heads, int stride, int first, int splits) {
    const int tid = threadIdx.x, head = blockIdx.x, row = blockIdx.y;
    const float* records = workspace + (int64_t(row) * heads + head) * stride;
    __shared__ float mx, denom, rotated[256];
    if (tid == 0) {
        float m = -INFINITY;
        for (int s = 0; s < splits; ++s) m = fmaxf(m, records[int64_t(s) * split_record]);
        float sum = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float* r = records + int64_t(s) * split_record;
            if (r[1] > 0.0f) sum += r[1] * expf(r[0] - m);
        }
        mx = m; denom = sum;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* r = records + int64_t(s) * split_record;
        if (r[1] > 0.0f) sum += r[2 + tid] * expf(r[0] - mx);
    }
    rotated[tid] = signed_value(sum, sign2, tid & 127);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = rotated[tid], b = rotated[tid ^ step];
        __syncthreads();
        rotated[tid] = (tid & step) ? b - a : a + b;
        __syncthreads();
    }
    output[(int64_t(first + row) * heads + head) * 256 + tid] = denom > 0.0f
        ? signed_value(rotated[tid] * (0.08838834764831845f / denom), sign1, tid & 127)
        : 0.0f;
}

__global__ void attention_chunk_kernel(const float* query, const unsigned char* keys,
                                       const unsigned char* values, float* output,
                                       float* ml, int dim, int heads, int kv_heads,
                                       int64_t pos, int tokens, bool whole,
                                       int64_t key_first, int key_count,
                                       bool first, bool last, float scale, bool q8_values) {
    const int lane = threadIdx.x;
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int groups = dim / 128;
    const int kv_head = head / (heads / kv_heads);
    const int64_t state = static_cast<int64_t>(row) * heads + head;
    const int64_t base = state * dim;
    const int64_t limit = pos + (whole ? tokens - 1 : row);
    const int64_t distance = limit >= key_first ? limit - key_first : -1;
    const int64_t visible = distance < 0 ? 0 :
                            distance >= key_count ? key_count : distance + 1;

    extern __shared__ float shared[];
    float* q = shared;
    float* acc = q + dim;
    float* scratch = acc + dim;
    for (int g = 0; g < groups; ++g) {
        const int j = g * 128 + lane;
        q[j] = query[base + j];
        acc[j] = first ? 0.0f : output[base + j];
    }
    __syncthreads();

    float running_max = first ? -INFINITY : ml[state * 2];
    float denominator = first ? 0.0f : ml[state * 2 + 1];
    for (int64_t key = 0; key < visible; ++key) {
        const int64_t block_base = (key * kv_heads + kv_head) * groups * 50;
        const int64_t width = int64_t(kv_heads) * dim;
        const unsigned char* key_row = keys + key * (width + width / 16);
        const int8_t* codes = reinterpret_cast<const int8_t*>(key_row) + int64_t(kv_head) * dim;
        const __half* scales = reinterpret_cast<const __half*>(key_row + width) + int64_t(kv_head) * (dim / 32);
        float dot = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const int j = g * 128 + lane;
            dot += q[j] * static_cast<float>(codes[j]) * __half2float(scales[j / 32]);
        }
        scratch[lane] = dot;
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            if (lane < stride) scratch[lane] += scratch[lane + stride];
            __syncthreads();
        }
        const float score = scratch[0] * scale;
        const float next_max = fmaxf(running_max, score);
        const float old_weight = expf(running_max - next_max);
        const float new_weight = expf(score - next_max);
        denominator = denominator * old_weight + new_weight;
        running_max = next_max;
        for (int g = 0; g < groups; ++g) {
            const int j = g * 128 + lane;
            float value;
            if (q8_values) {
                const unsigned char* value_row = values + key * (width + width / 16);
                const int8_t* value_codes = reinterpret_cast<const int8_t*>(value_row) + int64_t(kv_head) * dim;
                const __half* value_scales = reinterpret_cast<const __half*>(value_row + width) + int64_t(kv_head) * (dim / 32);
                value = float(value_codes[j]) * __half2float(value_scales[j / 32]);
            } else {
                value = unpack(values + block_base + g * 50, lane);
            }
            acc[j] = acc[j] * old_weight + value * new_weight;
        }
        __syncthreads();
    }
    if (lane == 0) {
        ml[state * 2] = running_max;
        ml[state * 2 + 1] = denominator;
    }
    for (int g = 0; g < groups; ++g) {
        const int j = g * 128 + lane;
        if (last && q8_values) {
            output[base + j] = denominator > 0.0f ? acc[j] / denominator : 0.0f;
        } else if (last) {
            acc[j] = signed_value(acc[j], sign2, lane);
            __syncthreads();
            hadamard(acc + g * 128, lane);
            output[base + j] = denominator > 0.0f
                ? signed_value(acc[j] * (0.08838834764831845f / denominator), sign1, lane)
                : 0.0f;
            __syncthreads();
        } else {
            output[base + j] = acc[j];
        }
    }
}

}  // namespace

void attend(const float* query, const void* keys, const void* values,
            float* output, int dim, int heads, int kv_heads, int64_t pos,
            int tokens, bool whole, const long long* at, int max_keys,
            float scale, void* stream, bool q8_values, float* score, int chunk, int score_stride) {
#if !defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
    if (q8_values) { std::fprintf(stderr, "Q8 values require a diagnostic build\n"); std::abort(); }
#endif
    if (!query || !keys || !values || !output || !score || tokens <= 0 || chunk <= 0 || score_stride <= 0 ||
        heads <= 0 || kv_heads <= 0 || dim != 256 || heads % kv_heads != 0 ||
        (at && (max_keys <= 0 || max_keys > score_stride)) ||
        (!at && (pos < 0 || pos > int64_t(score_stride) - tokens))) {
        std::fprintf(stderr, "herd::turbo3::attend: unsupported shape or invalid arguments (requires dim=256)\n");
        std::abort();
    }
    const int key_launch = at ? max_keys : int(pos + tokens);
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    for (int first = 0; first < tokens;) {
        const int count = std::min(chunk, tokens - first);
        // Records are private to each query/head and must fit its score row.
        // Very short caches, or rows without space for two records, retain the
        // existing three-kernel path (also used for Q8 diagnostic values).
        const int splits = std::min(score_stride / split_record,
                                    int((int64_t(key_launch) + split_target - 1) / split_target));
        const int heads_per_kv = heads / kv_heads;
        // Decode enters this gate once per token.  The merged kernel's grid is
        // (splits, kv_heads, count) and count is one there, so it offers 4-6
        // blocks where the per-head path offers 32-48: interleaved runs
        // measured single-stream decode at 0.797-0.831 of none (0.9335 before
        // the merge) and dual-stream at 0.731 (0.781 before).  Prefill and
        // guess blocks pass several tokens, count feeds the grid, and the
        // merge measured 2.514-2.521 of none on a 7,221-token prompt (2.79
        // before).  Splitting on tokens and not on count keeps one layout per
        // call: the merge's 258-float records and the three-kernel path's
        // per-key rows share the same score buffer.
        if (!q8_values && tokens >= 2 && key_launch >= 512 && splits >= 2 &&
            heads_per_kv >= 2 && heads_per_kv <= kHeadsPerKvMax) {
            const int split_width = int((int64_t(key_launch) + splits - 1) / splits);
            hipLaunchKernelGGL(resident_fused_split, dim3(splits, kv_heads, count), dim3(256), 0, s,
                               query, static_cast<const unsigned char*>(keys),
                               static_cast<const unsigned char*>(values), score, heads, kv_heads,
                               pos, whole, at, score_stride, first, tokens, key_launch,
                               split_width, scale);
            hipLaunchKernelGGL(resident_fused_merge, dim3(heads, count), dim3(256), 0, s,
                               score, output, heads, score_stride, first, splits);
        } else {
            hipLaunchKernelGGL(resident_scores, dim3((int64_t(key_launch) + 7) / 8, heads, count), dim3(256), 0, s,
                               query, static_cast<const unsigned char*>(keys), score, heads, kv_heads,
                               pos, whole, at, max_keys, score_stride, first, tokens, key_launch, scale);
            hipLaunchKernelGGL(resident_softmax, dim3(heads, count), dim3(256), 0, s,
                               score, heads, pos, whole, at, max_keys, score_stride, first, tokens);
            hipLaunchKernelGGL(resident_values, dim3(heads, count, 2), dim3(1024), 0, s,
                               static_cast<const unsigned char*>(values), score, output, heads, kv_heads,
                               pos, whole, at, max_keys, score_stride, first, tokens, q8_values);
        }
        const hipError_t error = hipGetLastError();
        if (error != hipSuccess) {
            std::fprintf(stderr, "herd::turbo3::attend: HIP launch failed: %s\n", hipGetErrorString(error));
            std::abort();
        }
        first += count;
    }
}

void attend_chunk(const float* q, const void* k, const void* v, float* out,
                  float* ml, int dim, int heads, int kv_heads, int64_t pos,
                  int tokens, bool whole, int64_t key_first, int key_count,
                  bool first, bool last, float scale, void* stream, bool q8_values) {
#if !defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
    if (q8_values) { std::fprintf(stderr, "Q8 values require a diagnostic build\n"); std::abort(); }
#endif
    if (!q || !out || !ml || (key_count > 0 && (!k || !v)) ||
        tokens <= 0 || heads <= 0 || kv_heads <= 0 || dim <= 0 ||
        dim % 128 != 0 || heads % kv_heads != 0 || key_count < 0 ||
        key_first < 0 || pos < 0 ||
        pos > std::numeric_limits<int64_t>::max() - (tokens - 1) ||
        key_first > std::numeric_limits<int64_t>::max() - key_count) {
        std::fprintf(stderr, "herd::turbo3::attend_chunk: invalid arguments\n");
        std::abort();
    }
    const size_t shared_bytes = (static_cast<size_t>(dim) * 2 + 128) * sizeof(float);
    hipLaunchKernelGGL(attention_chunk_kernel, dim3(heads, tokens), dim3(128),
                       shared_bytes, reinterpret_cast<hipStream_t>(stream), q,
                       static_cast<const unsigned char*>(k),
                       static_cast<const unsigned char*>(v), out, ml, dim, heads,
                       kv_heads, pos, tokens, whole, key_first, key_count,
                       first, last, scale, q8_values);
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        std::fprintf(stderr, "herd::turbo3::attend_chunk: HIP launch failed: %s\n",
                     hipGetErrorString(error));
        std::abort();
    }
}

}  // namespace herd::turbo3
