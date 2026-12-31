// The overhaul's attention entry points. attention.hip keeps the resident kernels
// the existing tests exercise; this translation unit adds the three shapes the
// redesign needs and touches nothing there, so it cannot regress it.
//
//   attend_prefill_turbo3   upstream attend_batch's own block loop, with the value
//                           product's A operand read as Turbo3 blocks in the
//                           rotated basis and one inverse rotation per output row.
//   attend_split_k_decode   split-K records per kv head: the value stage adds no
//                           block-wide reduction of the key loop, and each V row
//                           decodes once for every query head of its kv head.
//   attend_seqs_turbo3      the same path for every sequence of a batched step.

#include "attention_gpu.hpp"
#include "bfla_prefill.hpp"
#include "turbo3_gpu.hpp"

#include <herd_gpu/runtime.hpp>
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"
#endif

// After the HIP headers: the header-only GEMM spells __half and the launch macros.
#if defined(__CUDACC__) && !defined(__HIPCC__)
// nvcc defers #pragma unroll's argument until after preprocessing; declare
// constexpr KUNROLL before the .cuh headers so it is visible at template
// definition time and suppress hip_prefill_gemm.cuh's macro fallback.
constexpr int KUNROLL = 2;
#define KUNROLL KUNROLL
#endif
#include "gemm_saw4.cuh"
#if defined(STRATA_HIP_ARCHS) && HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR == 17
#include "saw4_prefill_gemm.cuh"
#endif
#include "gemm_turbo3.cuh"
#include "gemm_turbo4.cuh"
#include "saw4_gpu.hpp"
#include "turbo4_gpu.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#undef KUNROLL
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <herd/env.hpp>

#if defined(__MUSA_BUILD__) && defined(__CUDACC__) && !defined(__HIPCC__)
#ifndef hipStreamIsCapturing
using hipStreamCaptureStatus = cudaStreamCaptureStatus;
constexpr auto hipStreamCaptureStatusNone = cudaStreamCaptureStatusNone;
#define hipStreamIsCapturing cudaStreamIsCapturing
#endif
#ifndef hipSetDevice
#define hipSetDevice cudaSetDevice
#endif
#endif

namespace herd::turbo3 {
namespace {

__device__ __forceinline__ float ov_saw_expf(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::expf_fast(x);
#else
    return expf(x);
#endif
}

__device__ __constant__ unsigned ov_sign1[4] = {
    0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u
};
__device__ __constant__ unsigned ov_sign2[4] = {
    0x16ACEE90u, 0x3F628FDCu, 0xB7A5357Au, 0xBEA56562u
};
// Turbo4 K: 16-level Lloyd-Max for a unit-variance Gaussian, scaled by 1/sqrt(128)
// to match the post-WHT component variance (4001-point grid, 60 iterations, SQNR
// 20.18 dB).  Copied verbatim from the repository's 4-bit experiment so both
// compare value for value; the table is not antisymmetric at the small end and
// must not be recomputed.  Each 66-byte block is {FP16 least-squares scale, 64
// bytes of two four-bit indices, low nibble first}, so the scale is inside the
// block and no per-32 scale read survives on this path.
__device__ __constant__ float ov_centroids4[16] = {
    -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
    -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
     0.010470113f,  0.031551077f,  0.053827894f,  0.078026885f,
     0.105005797f,  0.136559678f,  0.176638749f,  0.236085253f
};
// q is the lane's first value offset inside the row (kv head's 256-value half
// included).  128 values a block, so a caller that keeps its eight or sixty-four
// values inside one 128-value group reads a single block.
__device__ __forceinline__ float ov_unpack4(const unsigned char* row, int j) {
    const unsigned char* b = row + (j >> 7) * 66;
    const int i = j & 127;
    const unsigned q = (b[2 + (i >> 1)] >> (4 * (i & 1))) & 15u;
    return __half2float(*reinterpret_cast<const __half*>(b)) * ov_centroids4[q];
}

__host__ __device__ __forceinline__ KvCodec ov_effective_codec(KvCodec codec, bool k_turbo4) {
    return (codec == KvCodec::kTurbo3V && k_turbo4) ? KvCodec::kTurbo4K3V : codec;
}

__device__ __forceinline__ int ov_s4_unpack_nib(unsigned nib) {
    return static_cast<int>(nib << 28) >> 28;
}

__device__ __forceinline__ float ov_unpack_saw4_at(const unsigned char* codes,
                                                   const uint16_t* scales,
                                                   int64_t row, int kv_heads, int kh, int d) {
    const unsigned char byte = codes[(row * kv_heads + kh) * 128 + (d >> 1)];
    const unsigned nib = (byte >> ((d & 1) << 2)) & 15u;
    const float s = __half2float(*reinterpret_cast<const __half*>(
        scales + (row * kv_heads + kh) * 2 + (d >> 7)));
    return float(ov_s4_unpack_nib(nib)) * s;
}
constexpr int kRecord = 258;       // maximum, exponential sum, 256 rotated value sums
// Keys a split covers when the scratch allows it.  Shortening it to 8 was measured
// and is a loss: 512 keys then run 64 splits a kv head, and ov_merge walks those
// records serially on 16 blocks, so its 8.0 us at 16 splits against ov_split's
// 34.5 us turned into roughly 32 us against 12 -- dual stream 0.9237 to 0.8478.
// The split count is not the lever; ov_merge's one-block-a-head serial log-sum-exp
// is, and it has to be fixed before the splits can move.
constexpr int kSplitTarget = 32;
constexpr int kHeadsPerKvMax = 8;  // the group width the merged value kernel serves
// A ceiling on splits: 64 splits of a kv head already run 128 blocks over a 60-CU
// card, and 64 * kRecord floats a head is 16,512, so a full-context decode of two
// sequences needs 2 MiB of a 64 MiB scratch. Without the ceiling the record demand
// grew as 8 * keys and a 262144-key decode asked for more scratch than exists.
constexpr int kMaxSplits = 64;
constexpr int kSkinnySplits = 256;
// Keys a fused block scores into shared memory before its value pass.  A window costs
// 8 KiB of scores beside the 8 KiB of queries, so two blocks still fit a workgroup's
// 64 KiB, and every exponential of the window spreads over a warp a head instead of
// eight lanes doing all of them.
constexpr int kFuseKeys = 256;
constexpr float kUnit = 0.08838834764831845f;  // 1 / sqrt(128)

// A launch check is a driver round trip, and one per layer was measured as host
// stalls between graph replays; production keeps it to the argument checks.
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
inline void ov_check(const char* what) {
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        std::fprintf(stderr, "herd::turbo3::%s: HIP launch failed: %s\n", what, hipGetErrorString(error));
        std::abort();
    }
}
#else
inline void ov_check(const char*) {}
#endif

// A row's split records: one kRecord block a split, as many splits as its key
// count wants at kSplitTarget keys each, and never fewer bytes than the keys.
// Host and device: the launches decide a split count with them, and the batched
// kernels pick the same numbers for the same shape.
__host__ __device__ inline int ov_splits_for(int keys) {
    const int by_keys = (keys + kSplitTarget - 1) / kSplitTarget;
    const int capped = by_keys < kMaxSplits ? by_keys : kMaxSplits;
    return capped < 1 ? 1 : capped;
}

__host__ __device__ inline int ov_row_stride(int keys) {
    // A row's record block is exactly its splits' records.  The old max(keys, ...)
    // form asked for one float a key, i.e. 16 Mi floats a token at 262144 keys, which
    // is the whole scratch for a single token.
    return ov_splits_for(keys) * kRecord;
}

__device__ __forceinline__ float ov_signed(float x, const unsigned* signs, int i) {
    return ((signs[i >> 5] >> (i & 31)) & 1u) ? -x : x;
}

// Bit-exact ALU lookup for antisymmetric ov_centroids[8] (zero memory/LDS/shfl).
__device__ __forceinline__ float ov_c3_alu(unsigned idx) {
    const unsigned a = (idx ^ ((idx & 4u) ? 0u : 3u)) & 3u;
    const float m01 = (a & 1u) ? 0.066822f : 0.021663f;
    const float m23 = (a & 1u) ? 0.190207f : 0.118786f;
    const float mag = (a & 2u) ? m23 : m01;
    return (idx & 4u) ? mag : -mag;
}

// Wave32 register-LUT lookup for exact 16-entry ov_centroids4 (1 load outside loop, 0 gathers inside).
__device__ __forceinline__ float ov_c4_lut_init(int lane) {
    return (lane & 31) < 16 ? ov_centroids4[lane & 15] : 0.0f;
}
__device__ __forceinline__ float ov_c4_lookup(float c4_lut, unsigned idx) {
    return __shfl(c4_lut, int(idx & 15u), 32);
}

// One 50-byte block: centroid[index] * norm, which is the value in the rotated
// basis. Nothing here rotates; the caller does that once per output row.
__device__ __forceinline__ float ov_unpack(const unsigned char* block, int i) {
    const float norm = __half2float(*reinterpret_cast<const __half*>(block));
    const unsigned index = ((block[2 + i / 4] >> (2 * (i % 4))) & 3u) |
                           (((block[34 + i / 8] >> (i % 8)) & 1u) << 2);
    return norm * ov_c3_alu(index);
}

__device__ __forceinline__ int64_t ov_visible(int64_t pos, int64_t delta, int capacity) {
    return pos >= int64_t(capacity) - delta ? capacity :
           pos <= -delta ? 0 : pos + delta;
}

__device__ __forceinline__ void ov_visible_window(
    int64_t pos, int64_t delta, int capacity, int window, int ring,
    int64_t* out_lo, int* out_n) {
    if (window <= 0 && ring <= 0) {
        *out_lo = 0;
        *out_n = int(ov_visible(pos, delta, capacity));
        return;
    }
    int64_t hi = pos + delta;
    if (hi < 0) hi = 0;
    if (ring <= 0 && capacity > 0 && hi > int64_t(capacity)) hi = int64_t(capacity);
    int eff_win = window > 0 ? window : ring;
    if (ring > 0 && eff_win > ring) eff_win = ring;
    const int64_t lo = (eff_win > 0 && hi > int64_t(eff_win)) ? (hi - int64_t(eff_win)) : 0;
    *out_lo = lo;
    *out_n = int(hi - lo);
}

__device__ __forceinline__ size_t ov_ring_phys(int64_t logical_pos, int ring) {
    if (ring <= 0) return size_t(logical_pos);
    return ((ring & (ring - 1)) == 0)
        ? size_t(logical_pos & int64_t(ring - 1))
        : size_t(logical_pos % int64_t(ring));
}

// A token's first visible key and how many it sees, with the window and the
// whole-block rule of attend(). last < 0 means "as far as the token goes".
__device__ __forceinline__ void ov_rows(int64_t pos, int64_t tok, int window, int64_t last,
                                        int64_t* lo, int64_t* end) {
    const int64_t p = pos + tok;
    *lo = (window > 0 && p >= int64_t(window)) ? p - int64_t(window) + 1 : 0;
    *end = last >= 0 ? last : p;
}

// ---- prefill -----------------------------------------------------------------

// q and out are [tokens][heads][dim]; the grouped copy is [group][token * per + h][dim],
// which is the layout gemm_q8's columns and the softmax's rows use.
__device__ __forceinline__ int ov_group_index(int idx, int n_head, int kv_heads, int tokens) {
    const int per = n_head / kv_heads;
    const int t = idx / n_head, head = idx - t * n_head;
    const int g = head / per, h = head - g * per;
    return (g * tokens + t) * per + h;
}

__global__ void ov_group_f32(const float* src, float* dst, int dim, int n_head, int kv_heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    dst[size_t(ov_group_index(blockIdx.y, n_head, kv_heads, tokens)) * dim + i] =
        src[size_t(blockIdx.y) * dim + i];
}

// Small, by-value launch descriptor: only row indices are materialized, not KV.
constexpr int kMapRows = 32768;
struct SparseRows {
    KeySpan runs[128];  // physical start and exclusive packed end
    int count;
};

__global__ void ov_map_rows(int* rows, int n, SparseRows map) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int lo = 0, hi = map.count - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (j < map.runs[mid].m) hi = mid;
        else lo = mid + 1;
    }
    rows[j] = map.runs[lo].k0 + (j - (lo ? map.runs[lo - 1].m : 0));
}

__device__ int ov_key_bound(const int* rows, int n, int64_t bound) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (rows[mid] < bound) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Score the packed device plan (or direct contiguous span when rows == nullptr) for Q8 K.
__global__ void ov_score_mapped_q8(const int8_t* codes, const uint16_t* scales,
                                    const float* q, float* scores, const int* rows,
                                    const int* count, int packed_base, int m, int ld,
                                    int cols, int kv_heads, float scale, int64_t row0 = 0) {
    const int g = blockIdx.z, c = blockIdx.y, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + threadIdx.x / 32;
    if (j >= m || (count && j >= *count - packed_base)) return;
    const int64_t row_idx = rows ? int64_t(rows[j]) : (row0 + j);
    const size_t head = size_t(row_idx) * kv_heads + g;
    const float* query = q + (size_t(g) * cols + c) * 256;
    float dot = 0.f;
    for (int d = lane; d < 256; d += 32) {
        const float k = float(codes[head * 256 + d]) * __half2float(__ushort_as_half(scales[head * 8 + d / 32]));
        dot = fmaf(k, query[d], dot);
    }
    for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
    if (lane == 0) scores[(size_t(g) * cols + c) * ld + j] = dot * scale;
}

// Each score row becomes unnormalized weights in the online softmax recurrence.
__global__ void ov_softmax_block_f32(float* weight, int n_keys, int ld,
                                     int64_t row0, int64_t pos, int first, int window, int tokens,
                                     int per, int64_t last, float* top, float* sum, float* shrink,
                                     bool fresh, const int* rows, const int* count = nullptr,
                                     int packed_base = 0, bool pad = false, __half* half_weight = nullptr,
                                     const int* group_blocks = nullptr) {
    const int capacity = n_keys;
    if (count) {
        n_keys = max(0, min(n_keys, *count - packed_base));
        if (pad) {
            float* dst = weight + size_t(blockIdx.x) * ld;
            for (int i = n_keys + threadIdx.x; i < capacity; i += blockDim.x) dst[i] = 0.f;
        }
        if (n_keys <= 0) {
            if (threadIdx.x == 0) shrink[blockIdx.x] = 1.f;
            return;
        }
    }
    __shared__ float part[8];
    const int tid = threadIdx.x;
    const int tok = first + (blockIdx.x % (tokens * per)) / per;
    int64_t lo, end;
    ov_rows(pos, tok, window, last, &lo, &end);
    const int j0 = rows ? ov_key_bound(rows, n_keys, lo) : (lo > row0 ? int(lo - row0) : 0);
    int j1 = rows ? ov_key_bound(rows, n_keys, end + 1) : int(end - row0 + 1 < n_keys ? end - row0 + 1 : n_keys);
    if (group_blocks) {
        // A shared sorted support has a single causal cutoff. Earlier key
        // chunks can skip the search entirely if their last row is visible.
        constexpr int B = bfla::kBlockSize;
        const int last = packed_base + n_keys - 1;
        if (group_blocks[last / B] * B + last % B <= end) j1 = n_keys;
        else {
            int l = packed_base / B, r = last / B + 1;
            const int key_block = int(end / B);
            while (l < r) {
                const int mid = l + (r - l) / 2;
                if (group_blocks[mid] < key_block) l = mid + 1;
                else r = mid;
            }
            const int tail = l <= last / B && group_blocks[l] == key_block ? int(end % B) + 1 : 0;
            j1 = max(0, l * B + tail - packed_base);
        }
    }
    float* w = weight + size_t(blockIdx.x) * ld;
    float mx = -INFINITY;
    for (int j = j0 + tid; j < j1; j += blockDim.x) mx = fmaxf(mx, w[j]);
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if ((tid & 31) == 0) part[tid / 32] = mx;
    __syncthreads();
    // blockDim.x / 32 warps write part, not eight: reading part[4..7] of a 128-thread
    // block summed uninitialised shared memory and zeroed every weight.
    const int warps = int(blockDim.x) / 32;
    mx = part[0];
    for (int k = 1; k < warps; ++k) mx = fmaxf(mx, part[k]);
    // All waves finish reading both the maximum scratch and the score row
    // before either is reused for the weight/sum stage.
    __syncthreads();
    const float before = fresh ? -INFINITY : top[blockIdx.x];
    const float now = fmaxf(before, mx);
    float s = 0.0f;
    for (int j = tid; j < n_keys; j += blockDim.x) {
        const float e = (j >= j0 && j < j1) ? (w[j] == -INFINITY ? 0.0f : expf(w[j] - now)) : 0.0f;
        if (half_weight) half_weight[size_t(blockIdx.x) * ld + j] = __float2half_rn(e);
        else w[j] = e;
        s += e;
    }
    for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
    if ((tid & 31) == 0) part[tid / 32] = s;
    __syncthreads();
    s = 0.0f;
    for (int k = 0; k < warps; ++k) s += part[k];
    if (tid != 0) return;
    const float f = mx == -INFINITY ? 1.0f : expf(before - now);
    top[blockIdx.x] = now;
    sum[blockIdx.x] = (fresh ? 0.0f : sum[blockIdx.x] * f) + s;
    shrink[blockIdx.x] = f;
}

__global__ void ov_scale(float* out, const float* factor, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float f = factor[blockIdx.y];
    if (f == 1.0f) return;
    out[size_t(blockIdx.y) * dim + i] *= f;
}

__global__ void ov_to_half(const float* src, __half* dst, int elements) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) dst[i] = __float2half_rn(src[i]);
}

// Four registers per lane cover the last two stages of each 128-point WHT.
__device__ __forceinline__ void ov_wht128_wave(float (&x)[4], int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float b = __shfl_xor(x[j], off, 32);
            x[j] = (lane & off) ? b - x[j] : x[j] + b;
        }
    }
    const float a = x[0] + x[1], b = x[0] - x[1];
    const float c = x[2] + x[3], d = x[2] - x[3];
    x[0] = a + c; x[1] = b + d; x[2] = a - c; x[3] = b - d;
}

template<bool Output, bool RotateQ = true>
__global__ void ov_saw_half_columns(const float* input, __half* grouped, float* output,
                                    const float* sums, int heads, int per, int cols, int first) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = tid >> 6, lane = tid & 31, group = (tid >> 5) & 1;
    const int g = col / cols;
    if (g * per >= heads) return;
    const int h = col % cols;
    const size_t token_offset = (size_t(first + h / per) * heads + g * per + h % per) * 256;
    const size_t col_offset = size_t(col) * 256;
    const int base = group * 128 + lane;
    const size_t src = (Output ? col_offset : token_offset) + base;
    if constexpr (!Output && !RotateQ) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            grouped[col_offset + base + j * 32] = __float2half_rn(input[src + j * 32]);
        return;
    }
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        x[j] = ov_signed(input[src + j * 32], Output ? ov_sign2 : ov_sign1, lane + j * 32);
    ov_wht128_wave(x, lane);
    if constexpr (Output) {
        const float total = sums[col];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            output[token_offset + base + j * 32] = total > 0.f ?
                ov_signed(x[j] * kUnit, ov_sign1, lane + j * 32) / total : 0.f;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            grouped[col_offset + base + j * 32] = __float2half_rn(
                ov_signed(x[j] * kUnit, ov_sign2, lane + j * 32));
    }
}

// One block per (grouped column): that column's head has dim values, and the
// block's threads cover them two 128-value groups at a time. The unnormalized
// weighted sum inverse-rotates here, once per output row instead of once per
// key, divides by the accumulated softmax sum, and lands in the caller's
// [token][head][dim] layout.
__global__ void ov_finish(const float* og, const float* sum, float* out, int dim, int heads,
                          int per, int cols, int first) {
    __shared__ float lane_buf[2][128];
    const int tid = threadIdx.x;
    const int grp = tid >> 7, lane = tid & 127;
    if (grp * 128 + lane >= dim) return;
    const int idx = blockIdx.x;
    const int g = idx / cols, rem = idx - g * cols;
    const int t = rem / per, h = rem - t * per;
    const int head = g * per + h;
    const float denom = sum[idx];
    const size_t src = size_t(idx) * dim + size_t(grp) * 128 + lane;
    lane_buf[grp][lane] = denom > 0.0f ? ov_signed(og[src], ov_sign2, lane) : 0.0f;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = lane_buf[grp][lane], b = lane_buf[grp][lane ^ step];
        __syncthreads();
        lane_buf[grp][lane] = (lane & step) ? b - a : a + b;
        __syncthreads();
    }
    const float v = denom > 0.0f ? ov_signed(lane_buf[grp][lane] * kUnit, ov_sign1, lane) / denom : 0.0f;
    out[(size_t(first + t) * heads + head) * dim + size_t(grp) * 128 + lane] = v;
}


// ---- short-context decode: the three launches of the fp16 path -----------------

// Scores.  A warp scores one key for every query head of its kv head, the queries
// in registers, so the key's K row is read once for the group and nothing is staged.
// grid.x walks the keys eight at a time (a grid stride, so the launch never depends
// on a position the host cannot read), grid.y the kv heads, grid.z the tokens.
// The eight heads of the group sit on the lanes instead of on a register array: lane
// 4*h + t holds head h's 64 query values t*64..t*64+63, so all eight dots of a key
// reduce at once with two shuffle steps and the thread needs 64 registers, not 64 per
// head.  Without __launch_bounds__ the compiler capped this at 48 VGPRs and spilled
// 272 B a thread, which measured 23.35 us a layer against the fp16 path's 11.13;
// (256, 2) grants 128 a thread and the spill goes away.
__global__ void __launch_bounds__(256, 2)
    ov_score_fast(const float* __restrict__ query, const int8_t* __restrict__ k_codes,
                  const uint16_t* __restrict__ k_scales, float* __restrict__ score,
                  int heads, int kv_heads, int64_t pos, const long long* __restrict__ at,
                  int room, int tokens, int first, bool whole, float scale, int ld,
                  int codec_id) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kh = blockIdx.y, tok = blockIdx.z;
    const int hpb = heads / kv_heads, head0 = kh * hpb;
    const int width = kv_heads * 256;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t span = ov_visible(p, delta, room);
    const int64_t lo = p + delta > int64_t(room) ? p + delta - int64_t(room) : 0;
    // This lane's head and the 64 dimensions it owns.  The fast path is gated on
    // heads == kv_heads * 8, so hpb is 8 and four lanes serve each head.
    const int h = lane >> 2, t = lane & 3;
    const int d0 = t * 64;
    // The query slice in registers: sixteen float4 loads, once for the whole key loop.
    float4 q[16];
    {
        const float4* q4 = reinterpret_cast<const float4*>(
            query + (int64_t(first + tok) * heads + head0 + h) * 256 + d0);
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = q4[i];
    }
    const float c4_lut = ov_c4_lut_init(lane);
    for (int64_t k0 = int64_t(blockIdx.x) * 8; k0 < span; k0 += int64_t(gridDim.x) * 8) {
        const int64_t key = k0 + warp;
        if (key >= span) break;
        const int64_t row = lo + key;
        // This lane's 64 codes are sixteen contiguous bytes; with SAW v2's G128 half-head
        // scales, dims [0,128) use scale 0 of the physical head and dims [128,256) use scale 1,
        // so the two lanes of a half-head pair share one scale index (t >> 1).
        float dot = 0.0f;
        if (codec_id == int(KvCodec::kSaw4K4V)) {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const unsigned char*>(k_codes) +
                (row * kv_heads + kh) * 128 + t * 32);
            const float ks = __half2float(*reinterpret_cast<const __half*>(
                k_scales + (row * kv_heads + kh) * 2 + (t >> 1)));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t w = wp[j];
                const float4 qa = q[j * 2];
                const float4 qb = q[j * 2 + 1];
                dot += qa.x * float(ov_s4_unpack_nib(w & 15u))
                     + qa.y * float(ov_s4_unpack_nib((w >> 4) & 15u))
                     + qa.z * float(ov_s4_unpack_nib((w >> 8) & 15u))
                     + qa.w * float(ov_s4_unpack_nib((w >> 12) & 15u))
                     + qb.x * float(ov_s4_unpack_nib((w >> 16) & 15u))
                     + qb.y * float(ov_s4_unpack_nib((w >> 20) & 15u))
                     + qb.z * float(ov_s4_unpack_nib((w >> 24) & 15u))
                     + qb.w * float(ov_s4_unpack_nib((w >> 28) & 15u));
            }
            dot *= ks;
        } else if (codec_id == int(KvCodec::kTurbo4K3V)) {
            // d0 is 0/64/128/192 and kh * 256 is a multiple of 256, so the lane's
            // sixty-four values sit whole inside one 128-value block at nibble
            // offset 0 or 64: one 32-byte read, one block scale, sixteen float4s.
            const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                        row * (long long) ((width / 128) * 66);
            const int gd = int64_t(kh) * 256 + d0;
            const unsigned char* blk = krow + (gd >> 7) * 66;
            const float alpha = __half2float(*reinterpret_cast<const __half*>(blk));
            const unsigned char* q4 = blk + 2 + ((gd & 127) >> 1);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 qq = q[i];
                const unsigned b0 = q4[i * 2], b1 = q4[i * 2 + 1];
                dot += qq.x * ov_c4_lookup(c4_lut, b0 & 15u) + qq.y * ov_c4_lookup(c4_lut, b0 >> 4) +
                       qq.z * ov_c4_lookup(c4_lut, b1 & 15u) + qq.w * ov_c4_lookup(c4_lut, b1 >> 4);
            }
            // The block scale multiplies the finished sixty-four-value sum, where Q8
            // applies its per-32 scale inside the sum.  Inherent to the format: a
            // Turbo4 score is not bit-comparable with Q8 and needs KL/top-1.
            dot *= alpha;
        } else {
        const int8_t* codes = k_codes + row * (long long) width + int64_t(kh) * 256 + d0;
        const uint16_t* scales = k_scales + row * (long long) (width / 32) + int64_t(kh) * 8 + t * 2;
        // Sixty-four codes are four int4 loads, one 32-bit word per float4 of query.
        int4 cw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) cw[i] = *reinterpret_cast<const int4*>(codes + i * 16);
        const int32_t packed[16] = {cw[0].x, cw[0].y, cw[0].z, cw[0].w, cw[1].x, cw[1].y,
                                    cw[1].z, cw[1].w, cw[2].x, cw[2].y, cw[2].z, cw[2].w,
                                    cw[3].x, cw[3].y, cw[3].z, cw[3].w};
        const float s0 = __half2float(*reinterpret_cast<const __half*>(scales));
        const float s1 = __half2float(*reinterpret_cast<const __half*>(scales + 1));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float s = i < 8 ? s0 : s1;
            const int32_t c = packed[i];
            const float4 qq = q[i];
            dot += (qq.x * float(int8_t(c & 0xff)) + qq.y * float(int8_t((c >> 8) & 0xff)) +
                    qq.z * float(int8_t((c >> 16) & 0xff)) + qq.w * float(int8_t((c >> 24) & 0xff))) * s;
        }
        }
        // The four lanes of a head are adjacent, so two shuffles finish the dot.
        dot += __shfl_xor(dot, 1, 32);
        dot += __shfl_xor(dot, 2, 32);
        if (t == 0)
            score[int64_t(tok) * heads * ld + int64_t(head0 + h) * ld + key] = dot * scale;
    }
}

// Softmax in place, and the weights transposed to [group][token][key][8] so the value
// kernel reads one key's eight of them as two float4 loads.
__global__ void ov_softmax_fast(float* __restrict__ score, float* __restrict__ wt, int heads,
                                int kv_heads, int64_t pos, const long long* __restrict__ at,
                                int room, int tokens, int first, bool whole, int ld) {
    __shared__ float part[8];
    const int tid = threadIdx.x;
    const int head = blockIdx.x, tok = blockIdx.y;
    const int hpb = heads / kv_heads, kh = head / hpb, h = head - kh * hpb;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t span = ov_visible(p, delta, room);
    float* row = score + int64_t(tok) * heads * ld + int64_t(head) * ld;
    float mx = -INFINITY;
    for (int j = tid; j < span; j += blockDim.x) mx = fmaxf(mx, row[j]);
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if ((tid & 31) == 0) part[tid / 32] = mx;
    __syncthreads();
    const int warps = int(blockDim.x) / 32;
    mx = part[0];
    for (int k = 1; k < warps; ++k) mx = fmaxf(mx, part[k]);
    __syncthreads();
    float s = 0.0f;
    for (int j = tid; j < span; j += blockDim.x) {
        const float e = mx == -INFINITY ? 0.0f : expf(row[j] - mx);
        row[j] = e;
        s += e;
    }
    for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
    if ((tid & 31) == 0) part[tid / 32] = s;
    __syncthreads();
    s = 0.0f;
    for (int k = 0; k < warps; ++k) s += part[k];
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    float* o = wt + (int64_t(kh) * tokens + int64_t(tok)) * ld * 8 + int64_t(h);
    for (int j = tid; j < span; j += blockDim.x) o[int64_t(j) * 8] = row[j] * inv;
}

// Values.  One block owns one complete 128-value Turbo3 block of a kv head for a token,
// so the fifty bytes are read exactly once; the previous shape (a block per thirty-two
// dims) read the same block from four blocks, 4x the sectors.  The result is the rotated
// basis; ov_value_merge sums the splits and inverse-rotates once.
__global__ void __launch_bounds__(512, 2)
    ov_value_split(const float* __restrict__ wt, const unsigned char* __restrict__ v_blocks,
                             float* __restrict__ rec, int heads, int kv_heads, int64_t pos,
                             const long long* __restrict__ at, int room, int tokens, int first,
                             bool whole, int ld, int splits, int stride,
                             const uint16_t* __restrict__ v_scales, bool v_saw4) {
    // Four shares of 128 lanes, a lane owns one dimension of this 128-value block, so
    // the fifty bytes are read once instead of once per thirty-two-dimension tile.
    __shared__ float share[8][4][128];
    const int lane = threadIdx.x & 127, s = threadIdx.x >> 7;
    const int kh = blockIdx.x >> 1, g = blockIdx.x & 1;   // dim group of 128 values
    const int tok = blockIdx.y, split = blockIdx.z;
    const int d = g * 128 + lane;
    const int qs_idx = 2 + (lane >> 2), qs_sh = 2 * (lane & 3);
    const int qh_idx = 34 + (lane >> 3), qh_bit = lane & 7;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t span = ov_visible(p, delta, room);
    const int64_t lo = p + delta > int64_t(room) ? p + delta - int64_t(room) : 0;
    // The split's key range, as a fixed share of the visible span so every split owns
    // keys it can accumulate without a cross-block reduction of its softmax state.
    const int64_t per_split = (span + splits - 1) / splits;
    const int64_t k_begin = int64_t(split) * per_split;
    const int64_t k_end = k_begin + per_split < span ? k_begin + per_split : span;
    const float* w = wt + (int64_t(kh) * tokens + int64_t(tok)) * ld * 8;
    float acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int64_t k = k_begin + s; k < k_end; k += 4) {
        float x;
        if (v_saw4) {
            x = ov_unpack_saw4_at(v_blocks, v_scales, lo + k, kv_heads, kh, d);
        } else {
            const unsigned char* blk = v_blocks + ((lo + k) * kv_heads + kh) * 2 * 50 + g * 50;
            const float norm = __half2float(*reinterpret_cast<const __half*>(blk));
            const int index = ((blk[qs_idx] >> qs_sh) & 3) | (((blk[qh_idx] >> qh_bit) & 1) << 2);
            x = norm * ov_c3_alu(index);
        }
        const float4 a = *reinterpret_cast<const float4*>(w + k * 8);
        const float4 b = *reinterpret_cast<const float4*>(w + k * 8 + 4);
        acc[0] += a.x * x; acc[1] += a.y * x; acc[2] += a.z * x; acc[3] += a.w * x;
        acc[4] += b.x * x; acc[5] += b.y * x; acc[6] += b.z * x; acc[7] += b.w * x;
    }
    for (int i = 0; i < 8; ++i) share[i][s][lane] = acc[i];
    __syncthreads();
    if (s == 0) {
        for (int i = 0; i < 8; ++i) {
            const float sum = (share[i][0][lane] + share[i][1][lane]) +
                              (share[i][2][lane] + share[i][3][lane]);
            rec[(int64_t(tok) * heads + int64_t(kh) * 8 + i) * stride + int64_t(split) * kRecord +
                2 + d] = sum;
        }
        if (d == 0) {
            float* hdr = rec + (int64_t(tok) * heads + int64_t(kh) * 8) * stride + int64_t(split) * kRecord;
            for (int i = 0; i < 8; ++i) {
                float* r = hdr + int64_t(i) * stride;
                r[0] = 0.0f;                        // no max: the weights are normalized
                r[1] = k_end > k_begin ? 1.0f : 0.0f; // this split contributed values
            }
        }
    }
}

// Sums a token's split records — plain addition, because ov_softmax_fast already
// normalized the weights and a split's record needs no maximum or exponential — then
// inverse-rotates each 128-value group once and writes the [token][head][dim] layout.
__global__ void ov_value_merge(const float* __restrict__ rec, float* __restrict__ out, int heads,
                               int stride, int first, int splits) {
    __shared__ float buf[2][128];
    const int tid = threadIdx.x;
    const int head = blockIdx.x, row = blockIdx.y;
    const int grp = tid >> 7, lane = tid & 127;
    const int d = grp * 128 + lane;
    const float* base = rec + (int64_t(row) * heads + head) * stride;
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) acc += base[int64_t(s) * kRecord + 2 + d];
    buf[grp][lane] = ov_signed(acc, ov_sign2, lane);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = buf[grp][lane], b = buf[grp][lane ^ step];
        __syncthreads();
        buf[grp][lane] = (lane & step) ? b - a : a + b;
        __syncthreads();
    }
    out[(int64_t(first + row) * heads + head) * 256 + d] = ov_signed(buf[grp][lane] * kUnit, ov_sign1, lane);
}

// The fused decode: one block scores a window of keys, exponentiates it once in
// parallel, accumulates the value sums of the same window, and emits the same
// 258-float log-sum-exp record ov_merge_core already consumes.
template <bool IS_TURBO4 = false>
__global__ void __launch_bounds__(256, 2)
    ov_fused_turbo3(const float* __restrict__ query, const int8_t* __restrict__ k_codes,
                    const uint16_t* __restrict__ k_scales, const unsigned char* __restrict__ v_blocks,
                    float* __restrict__ rec, int heads, int kv_heads, int64_t pos,
                    const long long* __restrict__ at, int room, int tokens, int first,
                    bool whole, float scale, int splits, int stride,
                    const uint16_t* __restrict__ v_scales, bool is_saw4) {
    // [window][head] scores: eight floats a key, so the value pass reads a key's eight
    // weights as two aligned float4 loads and a lane's write is a bank-clean row.
    __shared__ float sc[kFuseKeys][kHeadsPerKvMax];
    __shared__ float q_sh[kHeadsPerKvMax][256];
    __shared__ float wmax[kHeadsPerKvMax], wsum[kHeadsPerKvMax];
    __shared__ float omax[kHeadsPerKvMax], osum[kHeadsPerKvMax], factor[kHeadsPerKvMax];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hpb = heads / kv_heads;
    const int kh = blockIdx.x, tok = blockIdx.y, split = blockIdx.z;
    const int head0 = kh * hpb;
    const int width = kv_heads * 256;
    const int per_head = width / 128;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(first) + int64_t(tok) + 1;
    const int64_t n = ov_visible(p, delta, room);
    const int64_t lo = p + delta > int64_t(room) ? p + delta - int64_t(room) : 0;
    const int64_t per = (n + splits - 1) / splits;
    const int64_t begin = int64_t(split) * per;
    const int64_t end = begin + per < n ? begin + per : n;

    for (int i = tid; i < hpb * 256; i += 256)
        q_sh[i >> 8][i & 255] =
            query[(int64_t(first + tok) * heads + head0 + (i >> 8)) * 256 + (i & 255)];
    if (tid < hpb) {
        wmax[tid] = -INFINITY;
        wsum[tid] = 0.0f;
    }
    float acc[kHeadsPerKvMax];
    for (int h = 0; h < hpb; ++h) acc[h] = 0.0f;
    __syncthreads();
    const float c4_lut = IS_TURBO4 ? ov_c4_lut_init(lane) : 0.0f;

    for (int64_t win = begin; win < end; win += kFuseKeys) {
        const int wn = int(end - win < kFuseKeys ? end - win : kFuseKeys);
        // Score: warp w owns keys win + w, win + w + 8, ...; lane 4*h + t owns head h's
        // sixty-four values t*64..t*64+63, so one key's eight dots land on thirty-two
        // lanes and reduce with two shuffles.
        for (int i = warp; i < wn; i += 8) {
            const int64_t key = win + i;
            const int h = lane >> 2, t = lane & 3;
            float dot = 0.0f;
            if constexpr (IS_TURBO4) {
                const int64_t row_idx = lo + key;
                const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                            row_idx * (long long) ((width / 128) * 66);
                const int gd = kh * 256 + t * 64;
                const unsigned char* blk = krow + (gd >> 7) * 66;
                const float alpha = __half2float(*reinterpret_cast<const __half*>(blk));
                const unsigned char* q4 = blk + 2 + ((gd & 127) >> 1);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float4 qq = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 4]);
                    const unsigned b0 = q4[j * 2], b1 = q4[j * 2 + 1];
                    dot += qq.x * ov_c4_lookup(c4_lut, b0 & 15u) + qq.y * ov_c4_lookup(c4_lut, b0 >> 4) +
                           qq.z * ov_c4_lookup(c4_lut, b1 & 15u) + qq.w * ov_c4_lookup(c4_lut, b1 >> 4);
                }
                dot *= alpha;
            } else if (is_saw4) {
                const int64_t row_idx = lo + key;
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const unsigned char*>(k_codes) +
                    (row_idx * kv_heads + kh) * 128 + t * 32);
                const float ks = __half2float(*reinterpret_cast<const __half*>(
                    k_scales + (row_idx * kv_heads + kh) * 2 + (t >> 1)));
                for (int j = 0; j < 8; ++j) {
                    const uint32_t w = wp[j];
                    const float4 qa = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 8 + 4]);
                    dot += qa.x * float(ov_s4_unpack_nib(w & 15u))
                         + qa.y * float(ov_s4_unpack_nib((w >> 4) & 15u))
                         + qa.z * float(ov_s4_unpack_nib((w >> 8) & 15u))
                         + qa.w * float(ov_s4_unpack_nib((w >> 12) & 15u))
                         + qb.x * float(ov_s4_unpack_nib((w >> 16) & 15u))
                         + qb.y * float(ov_s4_unpack_nib((w >> 20) & 15u))
                         + qb.z * float(ov_s4_unpack_nib((w >> 24) & 15u))
                         + qb.w * float(ov_s4_unpack_nib((w >> 28) & 15u));
                }
                dot *= ks;
            } else {
                const int64_t row_idx = lo + key;
                const int8_t* codes = k_codes + row_idx * (long long)width + int64_t(kh) * 256 + t * 64;
                const uint16_t* scales = k_scales + row_idx * (long long)(width / 32) + int64_t(kh) * 8 + t * 2;
                int4 cw[4];
                for (int j = 0; j < 4; ++j) cw[j] = *reinterpret_cast<const int4*>(codes + j * 16);
                const int32_t pk[16] = {cw[0].x, cw[0].y, cw[0].z, cw[0].w, cw[1].x, cw[1].y,
                                        cw[1].z, cw[1].w, cw[2].x, cw[2].y, cw[2].z, cw[2].w,
                                        cw[3].x, cw[3].y, cw[3].z, cw[3].w};
                const float s0 = __half2float(*reinterpret_cast<const __half*>(scales));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(scales + 1));
                for (int j = 0; j < 16; ++j) {
                    const int32_t c = pk[j];
                    const float4 qq = *reinterpret_cast<const float4*>(&q_sh[h][t * 64 + j * 4]);
                    const float s = j < 8 ? s0 : s1;
                    dot += (qq.x * float(int8_t(c & 0xff)) + qq.y * float(int8_t((c >> 8) & 0xff)) +
                            qq.z * float(int8_t((c >> 16) & 0xff)) + qq.w * float(int8_t((c >> 24) & 0xff))) * s;
                }
            }
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            if (t == 0) sc[i][h] = dot * scale;
        }
        __syncthreads();
        // The window's maximum: a warp owns a head and its thirty-two lanes scan the
        // window, so this is eight shared reads a lane, not two hundred and fifty-six.
        if (warp < hpb) {
            float mx = -INFINITY;
            for (int i = lane; i < wn; i += 32) mx = fmaxf(mx, sc[i][warp]);
            for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            if (lane == 0) omax[warp] = mx;
        }
        __syncthreads();
        if (warp < hpb) {
            float s = 0.0f;
            for (int i = lane; i < wn; i += 32) {
                const float e = expf(sc[i][warp] - omax[warp]);
                sc[i][warp] = e;
                s += e;
            }
            for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
            if (lane == 0) osum[warp] = s;
        }
        __syncthreads();
        // Rescale the running state onto the merged maximum before this window's
        // values enter it, and only when the maximum actually moved.
        if (tid < hpb) {
            const float mo = omax[tid], mn = fmaxf(wmax[tid], mo);
            const float f = wmax[tid] == -INFINITY ? 0.0f : expf(wmax[tid] - mn);
            factor[tid] = f;
            wmax[tid] = mn;
            wsum[tid] = wsum[tid] * f + (osum[tid] > 0.0f ? osum[tid] * expf(mo - mn) : 0.0f);
        }
        __syncthreads();
        for (int h = 0; h < hpb; ++h) acc[h] *= factor[h];
        // Values: a thread owns one dimension of the group, so the value block is read
        // once and its value multiplies the window's eight weights.
        for (int i = 0; i < wn; ++i) {
            const float x = is_saw4
                ? ov_unpack_saw4_at(v_blocks, v_scales, lo + win + i, kv_heads, kh, tid)
                : ov_unpack(v_blocks + ((lo + win + i) * kv_heads + kh) *
                                           (per_head / kv_heads) * 50 +
                            int64_t(tid / 128) * 50, tid & 127);
            const float4 a = *reinterpret_cast<const float4*>(&sc[i][0]);
            const float4 b = *reinterpret_cast<const float4*>(&sc[i][4]);
            acc[0] += a.x * x; acc[1] += a.y * x; acc[2] += a.z * x; acc[3] += a.w * x;
            acc[4] += b.x * x; acc[5] += b.y * x; acc[6] += b.z * x; acc[7] += b.w * x;
        }
        __syncthreads();
    }
    if (tid < hpb) {
        float* record = rec + (int64_t(tok) * heads + head0 + tid) * stride + int64_t(split) * kRecord;
        record[0] = wmax[tid];
        record[1] = wsum[tid];
    }
    for (int h = 0; h < hpb; ++h) {
        float* record = rec + (int64_t(tok) * heads + head0 + h) * stride + int64_t(split) * kRecord;
        record[2 + tid] = acc[h];
    }
}

#include "attention_overhaul_non_musa.cuh"

__device__ __forceinline__ int ov_saw_dot8(unsigned a, unsigned b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    int result;
    asm("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(result) : "v"(a), "v"(b), "v"(c));
    return result;
#else
#pragma unroll
    for (int d = 0; d < 8; ++d)
        c += ov_s4_unpack_nib(a >> (4 * d)) * ov_s4_unpack_nib(b >> (4 * d));
    return c;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint4 ov_saw_pack_query(const float4* src, int /*lane*/, float scale, float& step) {
    const float4 q0 = src[0], q1 = src[1];
    float amax = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                       fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
#pragma unroll
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    // Four balanced radix-16 digits span [-34952, 30583]. Leave
    // headroom on the positive side so recentering cannot wrap the MSB.
    const float unit = amax * (1.f / 30464.f);
    const float inv = unit > 0.f ? 1.f / unit : 0.f;
    step = unit * scale;
    const float x[8]{q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    uint4 packed{};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        int z = isfinite(x[d]) ? int(rintf(x[d] * inv)) : 0;
        packed.x |= (unsigned(z) & 15u) << (4 * d);
        z = (z + 8) >> 4;
        packed.y |= (unsigned(z) & 15u) << (4 * d);
        z = (z + 8) >> 4;
        packed.z |= (unsigned(z) & 15u) << (4 * d);
        z = (z + 8) >> 4;
        packed.w |= (unsigned(z) & 15u) << (4 * d);
    }
    return packed;
}

template<class Float>
__device__ __forceinline__ auto* saw_packed_query(Float* output) {
    using Vector = std::conditional_t<std::is_const_v<Float>, const uint4, uint4>;
    // The aligned tile and eight FP32 scales fit inside the 2048-float
    // output group even if its first float is not vector-aligned.
    return reinterpret_cast<Vector*>((reinterpret_cast<uintptr_t>(output) + 15) & ~uintptr_t(15));
}

// Four waves own one GQA group and a disjoint key range. For long splits,
// four lanes per head hold the signed radix-16 query planes in registers.
// Dot8 consumes the original signed K nibbles directly; the score loop uses
// independent even/odd dot chains, then each wave normalizes two heads.
template<bool Exact, bool Resident = true, bool Packed = false, bool Selected = false>
__device__ __forceinline__ void ov_saw_skinny_scan(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs, float* __restrict__ rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    float* tail = nullptr, int main_heads = INT_MAX, const int32_t* __restrict__ sel_ids = nullptr,
    int heads_per_kv = 8, int window = 0, int ring = 0) {
    constexpr int Tile = 32;
    __shared__ float weights[Tile][9], shrink[8];
    __shared__ float4 prob[Exact ? 1 : Tile][2];
    using Operand = std::conditional_t<Exact, float4, uint4>;
    __shared__ Operand q[8][Exact ? 8 : 4][8];
    __shared__ float q_step[8];
    alignas(16) __shared__ uint4 values[Tile][8];
    __shared__ float value_scale[Tile][2];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    int64_t lo = 0;
    int n = 0;
    if constexpr (Selected) {
        n = room > 0 ? room : 0;
    } else {
        ov_visible_window(pos, delta, room, window, ring, &lo, &n);
    }
    const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
    int first, last;
    if constexpr (Packed) {
        // Split the quotient and remainder to avoid a 64-bit divide, even
        // when this is not a power-of-two room or the per-row capacity caps it.
        const unsigned whole = unsigned(tiles) / unsigned(splits);
        const unsigned rem = unsigned(tiles) % unsigned(splits);
        first = whole * split + rem * split / unsigned(splits);
        last = whole * (split + 1) + rem * (split + 1) / unsigned(splits);
    } else {
        first = int(int64_t(tiles) * split / splits);
        last = int(int64_t(tiles) * (split + 1) / splits);
    }
    const int begin = first * Tile;
    const int end = min(n, last * Tile);
    if constexpr (Exact) {
        for (int i = tid; i < 8 * 64; i += 128)
            q[i >> 6][i & 7][(i >> 3) & 7] = reinterpret_cast<const float4*>(query)[kh * 512 + i];
    } else if constexpr (!Packed) for (int h = wave; h < 8; h += 4) {
        if (h >= heads_per_kv) {
            if (!lane) q_step[h] = 0.f;
            q[h][lane & 3][lane >> 2] = uint4{};
            continue;
        }
        const auto* src = reinterpret_cast<const float4*>(query) + (kh * heads_per_kv + h) * 64 + lane * 2;
        const float4 q0 = src[0], q1 = src[1];
        float amax = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                           fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
#pragma unroll
        for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        // Four balanced radix-16 digits span [-34952, 30583]. Leave
        // headroom on the positive side so recentering cannot wrap the MSB.
        const float step = amax * (1.f / 30464.f);
        const float inv = step > 0.f ? 1.f / step : 0.f;
        if (!lane) q_step[h] = step * scale;
        const float x[8]{q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        uint4 packed{};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#if defined(__MUSA_BUILD__)
            int z = isfinite(x[d]) ? __float2int_rn(x[d] * inv) : 0;
#else
            int z = isfinite(x[d]) ? int(rintf(x[d] * inv)) : 0;
#endif
            packed.x |= (unsigned(z) & 15u) << (4 * d);
            z = (z + 8) >> 4;
            packed.y |= (unsigned(z) & 15u) << (4 * d);
            z = (z + 8) >> 4;
            packed.z |= (unsigned(z) & 15u) << (4 * d);
            z = (z + 8) >> 4;
            packed.w |= (unsigned(z) & 15u) << (4 * d);
        }
        q[h][lane & 3][lane >> 2] = packed;
    }
    if constexpr (!Packed) __syncthreads();
    uint4 resident[Exact ? 1 : 8];
    float q_factor;
    if constexpr (Packed) {
        const auto* group = saw_packed_query(query + kh * 2048);
        q_factor = reinterpret_cast<const float*>(group + 256)[lane >> 2];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            resident[j] = group[j * 32 + lane];
    } else if constexpr (!Exact && Resident) {
        const int h = lane >> 2, d = lane & 3;
        q_factor = q_step[h];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            resident[j] = q[h][j & 3][2 * d + (j >> 2)];
    }
    float acc[8][2]{};
    float top[2]{-INFINITY, -INFINITY}, sum[2]{};
    for (int base = begin; base < end; base += Tile) {
        const int count = min(Tile, end - base);
        const int sub = tid & 7;
        const int i0 = tid >> 3;
        if constexpr (!Exact) {
            const auto* key = reinterpret_cast<const uint4*>(kc);
            const auto* value = reinterpret_cast<const uint4*>(vc);
            if (i0 < count) {
                const int64_t p0 = Selected ? int64_t(sel_ids[base + i0]) : int64_t(ov_ring_phys(lo + base + i0, ring));
                const bool pair = i0 + 16 < count;
                const int64_t p1 = pair ? (Selected ? int64_t(sel_ids[base + i0 + 16]) : int64_t(ov_ring_phys(lo + base + i0 + 16, ring))) : 0;
                const bool v0_ok = !Selected || p0 >= 0;
                const bool v1_ok = pair && (!Selected || p1 >= 0);
                const size_t row0 = v0_ok ? size_t(p0) * kv_heads + kh : 0;
                const size_t row1 = v1_ok ? size_t(p1) * kv_heads + kh : 0;
                const uint4 v0 = v0_ok ? value[row0 * 8 + sub] : uint4{};
                const uint4 v1 = v1_ok ? value[row1 * 8 + sub] : uint4{};
                values[i0][sub] = v0;
                if (pair) values[i0 + 16][sub] = v1;
            }
            const int d = lane & 3, h = lane >> 2;
            for (int i = wave; i < count; i += 4) {
                const int64_t kp = Selected ? int64_t(sel_ids[base + i]) : int64_t(ov_ring_phys(lo + base + i, ring));
                if (Selected && kp < 0) {
                    if (d == 0) weights[i][h] = -INFINITY;
                    continue;
                }
                const size_t row = size_t(kp) * kv_heads + kh;
                const uint4 k0 = key[row * 8 + 2 * d], k1 = key[row * 8 + 2 * d + 1];
                const float norm = __half2float(__ushort_as_half(ks[row * 2 + (d >> 1)]));
                const unsigned k[8]{k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
                int a[4]{}, b[4]{};
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    const uint4 x = Resident ? resident[j] : q[h][j & 3][2 * d + (j >> 2)];
                    const uint4 y = Resident ? resident[j + 1] : q[h][(j + 1) & 3][2 * d + (j >> 2)];
                    const unsigned q0[4]{x.x, x.y, x.z, x.w}, q1[4]{y.x, y.y, y.z, y.w};
#pragma unroll
                    for (int dig = 0; dig < 4; ++dig) {
                        a[dig] = ov_saw_dot8(k[j], q0[dig], a[dig]);
                        if constexpr (Resident) b[dig] = ov_saw_dot8(k[j + 1], q1[dig], b[dig]);
                        else a[dig] = ov_saw_dot8(k[j + 1], q1[dig], a[dig]);
                    }
                }
                const int z = a[0] + b[0] + 16 * (a[1] + b[1]) +
                    256 * (a[2] + b[2]) + 4096 * (a[3] + b[3]);
                float dot = float(z) * norm;
                dot += __shfl_xor(dot, 2, 4);
                dot += __shfl_xor(dot, 1, 4);
                if (d == 0) weights[i][h] = dot * (Resident ? q_factor : q_step[h]);
            }
        } else for (int i = i0; i < count; i += 16) {
            const size_t row = ov_ring_phys(lo + base + i, ring) * kv_heads + kh;
            const uint4 x = reinterpret_cast<const uint4*>(kc)[row * 8 + sub];
            const float norm = __half2float(__ushort_as_half(ks[row * 2 + (sub >> 2)]));
#pragma unroll 1
            for (int h = 0; h < 8; ++h) {
                float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    unsigned word = j < 2 ? (j == 0 ? x.x : x.y) : (j == 2 ? x.z : x.w);
#pragma unroll
                    for (int p = 0; p < 2; ++p, word >>= 16) {
                        const float4 v = q[h][2 * j + p][sub];
                        a = fmaf(float(ov_s4_unpack_nib(word)), v.x, a);
                        b = fmaf(float(ov_s4_unpack_nib(word >> 4)), v.y, b);
                        c = fmaf(float(ov_s4_unpack_nib(word >> 8)), v.z, c);
                        d = fmaf(float(ov_s4_unpack_nib(word >> 12)), v.w, d);
                    }
                }
                float dot = ((a + b) + (c + d)) * norm;
#pragma unroll
                for (int off = 4; off; off >>= 1) dot += __shfl_xor(dot, off, 8);
                if (sub == h) weights[i][h] = dot * scale;
            }
        }
        if constexpr (Exact) for (int i = i0; i < count; i += 16) {
            const size_t row = ov_ring_phys(lo + base + i, ring) * kv_heads + kh;
            values[i][sub] = reinterpret_cast<const uint4*>(vc)[row * 8 + sub];
        }
        if (tid < count) {
            const int64_t vp = Selected ? int64_t(sel_ids[base + tid]) : int64_t(ov_ring_phys(lo + base + tid, ring));
            if (!Selected || vp >= 0) {
                const auto* v = vs + (size_t(vp) * kv_heads + kh) * 2;
                value_scale[tid][0] = __half2float(__ushort_as_half(v[0]));
                value_scale[tid][1] = __half2float(__ushort_as_half(v[1]));
            } else {
                value_scale[tid][0] = 0.f;
                value_scale[tid][1] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = 2 * wave + j;
            const float dot = lane < count ? weights[lane][h] : -INFINITY;
            float peak = fmaxf(top[j], dot);
#pragma unroll
            for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
            const float factor = peak == -INFINITY ? 1.f : expf(top[j] - peak);
            float z = peak == -INFINITY ? 0.f : expf(dot - peak);
            if constexpr (Exact) weights[lane][h] = z;
            else reinterpret_cast<float*>(&prob[lane][0])[h] = z;
#pragma unroll
            for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
            sum[j] = fmaf(sum[j], factor, z);
            top[j] = peak;
            if (lane == 0) shrink[h] = factor;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc[h][0] *= shrink[h];
            acc[h][1] *= shrink[h];
        }
        for (int j = 0; j < count; ++j) {
            const unsigned word = reinterpret_cast<const uint32_t*>(values[j])[tid >> 2];
            const unsigned byte = word >> ((tid & 3) * 8);
            const float norm = value_scale[j][tid >> 6];
            const float lo = float(ov_s4_unpack_nib(byte)) * norm;
            const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
            if constexpr (Exact) {
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float w = weights[j][h];
                    acc[h][0] = fmaf(w, lo, acc[h][0]);
                    acc[h][1] = fmaf(w, hi, acc[h][1]);
                }
            } else {
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const float4 v = prob[j][g];
                    const float w[4]{v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        acc[4 * g + h][0] = fmaf(w[h], lo, acc[4 * g + h][0]);
                        acc[4 * g + h][1] = fmaf(w[h], hi, acc[4 * g + h][1]);
                    }
                }
            }
        }
        __syncthreads();
    }
    const auto record = [&](int h) {
        const int head = kh * heads_per_kv + h;
        return (head < main_heads ? rec + size_t(head) * stride :
                tail + size_t(head - main_heads) * stride) + split * kRecord;
    };
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = wave * 2 + j;
            if (h < heads_per_kv) {
                float* hdr = record(h);
                hdr[0] = top[j];
                hdr[1] = sum[j];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h)
        if (h < heads_per_kv)
            reinterpret_cast<float2*>(record(h) + 2)[tid] = make_float2(acc[h][0], acc[h][1]);
}

#include "attention_overhaul_musa_part1.cuh"

#include "attention_overhaul_musa_part2.cuh"

#if defined(__MUSA_BUILD__)
// Wave J3 + Wave N2: Single-launch multi-row SAW4 skinny scan & merge for speculative windows (rows in 2..8).
// Cuts 4x ov_saw_skinny + 4x ov_saw_skinny_merge (40 launches/card) -> 10 launches/card with 4x MP saturation.
template<bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_window(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride,
    int window = 0, int ring = 0) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t r_off = size_t(t) * size_t(heads) * size_t(stride);
    const int delta = whole ? (first + tokens) : (first + t + 1);
    ov_saw_regq_scan<false, ColdDp4a>(query + q_off, kc, ks, vc, vs, rec + r_off, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, nullptr, window, ring);
}
#endif

template<bool Exact, bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_skinny(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, float* rec, int kv_heads, int64_t pos, const long long* at,
    int room, int delta, float scale, int splits, int stride,
    int window = 0, int ring = 0) {
#if defined(__MUSA_BUILD__)
    ov_saw_regq_scan<false, ColdDp4a>(query, kc, ks, vc, vs, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, nullptr, window, ring);
#else
    ov_saw_skinny_scan<Exact>(query, kc, ks, vc, vs, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, nullptr, 8, window, ring);
#endif
}

template<bool ColdDp4a = false>
__global__ void __launch_bounds__(128, 8) ov_saw_selected(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ counts, int capacity, float* __restrict__ rec,
    int heads, int kv_heads, int first_tok, int splits, int stride, float scale) {
    const int row = blockIdx.z, token = first_tok + row;
    const int32_t cnt = counts[token];
    const int visible = cnt < 0 ? 0 : (cnt > capacity ? capacity : cnt);
    const int32_t* tok_ids = ids + size_t(token) * capacity;
#if defined(__MUSA_BUILD__)
    ov_saw_regq_scan<true, ColdDp4a>(
        query + size_t(token) * heads * 256, kc, ks, vc, vs,
        rec + size_t(row) * heads * stride, kv_heads,
        0, visible, visible, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, tok_ids);
#else
    ov_saw_skinny_scan<false, true, false, true>(
        query + size_t(token) * heads * 256, kc, ks, vc, vs,
        rec + size_t(row) * heads * stride, kv_heads,
        0, visible, visible, scale, splits, stride, blockIdx.x, blockIdx.y,
        nullptr, INT_MAX, tok_ids, heads / kv_heads);
#endif
}

// A workgroup shares each packed KV load across the eight heads and up to four
// adjacent query tokens. Keep the 4-bit data packed in LDS; a wave evaluates
// four queries over 32 keys, and each value lane accumulates four channels.
template<int Tokens>
__global__ void __launch_bounds__(256, 2) ov_saw_split(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, float* rec, int heads, int kv_heads, int64_t pos,
    const long long* at, int room, int tokens, int first, int total, bool whole,
    float scale, int splits, int stride) {
    constexpr int Q = Tokens * 8, Groups = Q / 4, Tile = 256 / Groups;
    constexpr int Shares = 4 / Tokens;
    union SharedQueryReduce {
        float query[256][Q];
        float reduce[(Shares - 1) * Q * 256 + 1];
    };
    alignas(16) __shared__ SharedQueryReduce shared;
    auto& q = shared.query;
    auto& reduce = shared.reduce;
    __shared__ uint32_t codes[Tile][33];
    __shared__ float scales[Tile][2], scores[Q][Tile + 1], weights[Tile][Q], shrink[Q];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int kh = blockIdx.x, split = blockIdx.y, head0 = kh * 8;
    const int64_t p = at ? *at : pos;
    const int delta = whole ? total : first + tokens;
    const int64_t n = ov_visible(p, delta, room);
    const int64_t span = (n + splits - 1) / splits;
    const int64_t begin = split * span, end = min(n, begin + span);
    for (int i = tid; i < Q * 256; i += 256) {
        const int t = i / 2048, h = (i >> 8) & 7, d = i & 255;
        q[d][t * 8 + h] = t < tokens ? query[(size_t(first + t) * heads + head0 + h) * 256 + d] : 0.f;
    }
    __syncthreads();
    const int dg = tid & 63, tg = (tid >> 6) % Tokens, share = (tid >> 6) / Tokens;
    float acc[8][4]{};
    float mx[Tokens], sum[Tokens]{};
#pragma unroll
    for (int t = 0; t < Tokens; ++t) mx[t] = -INFINITY;
    auto stage = [&](const uint8_t* c, const uint16_t* s, int64_t start, int count) {
        for (int i = tid; i < count * 8; i += 256) {
            const int r = i >> 3, j = i & 7;
            const uint4 x = reinterpret_cast<const uint4*>(c)[(size_t(start + r) * kv_heads + kh) * 8 + j];
            auto* dst = codes[r] + 4 * j;
            dst[0] = x.x; dst[1] = x.y; dst[2] = x.z; dst[3] = x.w;
        }
        for (int i = tid; i < count; i += 256) {
            const auto* src = s + (size_t(start + i) * kv_heads + kh) * 2;
            scales[i][0] = __half2float(__ushort_as_half(src[0]));
            scales[i][1] = __half2float(__ushort_as_half(src[1]));
        }
    };
    const int token = w % Groups >> 1;
    const int64_t visible = ov_visible(p, whole ? total : first + token + 1, room);
    for (int64_t base = begin; base < end; base += Tile) {
        const int count = int(min(int64_t(Tile), end - base));
        stage(kc, ks, base, count);
        __syncthreads();
        const int r = (w / Groups) * 32 + lane, group = w % Groups;
        float dot[4]{};
        if (r < count) {
            for (int half = 0; half < 2; ++half) {
                float partial[4]{};
                for (int j = 0; j < 16; ++j) {
                    const uint32_t x = codes[r][half * 16 + j];
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float k = float(ov_s4_unpack_nib(x >> (4 * d)));
                        const float4 v = *reinterpret_cast<const float4*>(&q[half * 128 + j * 8 + d][group * 4]);
                        partial[0] = fmaf(k, v.x, partial[0]); partial[1] = fmaf(k, v.y, partial[1]);
                        partial[2] = fmaf(k, v.z, partial[2]); partial[3] = fmaf(k, v.w, partial[3]);
                    }
                }
#pragma unroll
                for (int h = 0; h < 4; ++h) dot[h] = fmaf(partial[h], scales[r][half], dot[h]);
            }
        }
        const bool valid = token < tokens && r < count && base + r < visible;
#pragma unroll
        for (int h = 0; h < 4; ++h) scores[group * 4 + h][r] = valid ? dot[h] * scale : -INFINITY;
        __syncthreads();
        stage(vc, vs, base, count);
#if defined(__MUSA_BUILD__)
        __shared__ float s_sm[256];
        const int rbase = int(threadIdx.x) - lane;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int h = t * 8 + w;
            float peak = mx[t];
            for (int j = lane; j < count; j += 32) peak = fmaxf(peak, scores[h][j]);
            s_sm[threadIdx.x] = peak;
            __syncthreads();
            if (lane < 8) {
                s_sm[rbase + lane] = fmaxf(fmaxf(s_sm[rbase + lane], s_sm[rbase + lane + 8]),
                                           fmaxf(s_sm[rbase + lane + 16], s_sm[rbase + lane + 24]));
            }
            __syncthreads();
            if (lane == 0) {
                const float* p = s_sm + rbase;
                s_sm[rbase] = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])),
                                    fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7])));
            }
            __syncthreads();
            peak = s_sm[rbase];
            __syncthreads();
            const float f = peak == -INFINITY ? 1.f : expf(mx[t] - peak);
            float z = 0.f;
            for (int j = lane; j < count; j += 32) {
                const float v = peak == -INFINITY ? 0.f : expf(scores[h][j] - peak);
                weights[j][h] = v;
                z += v;
            }
            s_sm[threadIdx.x] = z;
            __syncthreads();
            if (lane < 8) {
                s_sm[rbase + lane] = (s_sm[rbase + lane] + s_sm[rbase + lane + 8]) +
                                     (s_sm[rbase + lane + 16] + s_sm[rbase + lane + 24]);
            }
            __syncthreads();
            if (lane == 0) {
                const float* p = s_sm + rbase;
                s_sm[rbase] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            }
            __syncthreads();
            z = s_sm[rbase];
            __syncthreads();
            sum[t] = fmaf(sum[t], f, z);
            mx[t] = peak;
            if (lane == 0) shrink[h] = f;
        }
#else
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int h = t * 8 + w;
            float peak = mx[t];
            for (int j = lane; j < count; j += 32) peak = fmaxf(peak, scores[h][j]);
            for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
            const float f = peak == -INFINITY ? 1.f : expf(mx[t] - peak);
            float z = 0.f;
            for (int j = lane; j < count; j += 32) {
                const float v = peak == -INFINITY ? 0.f : expf(scores[h][j] - peak);
                weights[j][h] = v;
                z += v;
            }
            for (int d = 16; d; d >>= 1) z += __shfl_xor(z, d, 32);
            sum[t] = fmaf(sum[t], f, z);
            mx[t] = peak;
            if (lane == 0) shrink[h] = f;
        }
#endif
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[h][d] *= shrink[tg * 8 + h];
        for (int j = share; j < count; j += Shares) {
            const uint32_t packed = codes[j][dg >> 1] >> ((dg & 1) * 16);
            const float s = scales[j][dg >> 5];
            float v[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) v[d] = float(ov_s4_unpack_nib(packed >> (4 * d))) * s;
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[h][d] = fmaf(weights[j][tg * 8 + h], v[d], acc[h][d]);
        }
        __syncthreads();
    }
    if constexpr (Shares > 1) {
        if (share) {
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int d = 0; d < 4; ++d)
                    reduce[((share - 1) * Q + tg * 8 + h) * 256 + 4 * dg + d] = acc[h][d];
        }
        __syncthreads();
    }
    if (share == 0 && tg < tokens) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float* dst = rec + (size_t(tg) * heads + head0 + h) * stride + split * kRecord + 2 + 4 * dg;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                float x = acc[h][d];
#pragma unroll
                for (int s = 1; s < Shares; ++s) x += reduce[((s - 1) * Q + tg * 8 + h) * 256 + 4 * dg + d];
                dst[d] = x;
            }
        }
    }
    if (lane == 0) {
        for (int t = 0; t < tokens; ++t) {
            float* dst = rec + (size_t(t) * heads + head0 + w) * stride + split * kRecord;
            dst[0] = mx[t]; dst[1] = sum[t];
        }
    }
}

// ---- decode ------------------------------------------------------------------

// A split's record is its maximum, its exponential sum and 256 rotated value sums.
// One block owns every query head that reads the same kv head, so a key's K row
// and its Turbo3 V blocks are read once for all of them; the softmax recurrence
// stays per head in its original order.
template<bool Selected = false>
__device__ void ov_split_core(const float* query, const int8_t* k_codes,
                              const uint16_t* k_scales, const unsigned char* v_blocks,
                              float* workspace, int heads, int kv_heads, int64_t p,
                              int64_t delta, int room, int stride, int first, int total,
                              int split_width, float scale, bool q8_values, int split,
                              int kh, int row, const uint16_t* v_scales, int codec_id,
                              const int32_t* ids = nullptr) {
    (void) total;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int hpb = heads / kv_heads, head0 = kh * hpb;
    const int width = kv_heads * 256;
    const int per_head = width / 128;   // 50-byte groups a row: kv_heads * 2
    const int64_t n = ov_visible(p, delta, room);
    const int64_t begin = int64_t(split) * split_width;
    const int64_t end = begin + split_width < n ? begin + split_width : n;
    __shared__ float scores[8][kHeadsPerKvMax], weights[8][kHeadsPerKvMax];
    __shared__ float old_weight[kHeadsPerKvMax], running_max[kHeadsPerKvMax];
    __shared__ float denominator[kHeadsPerKvMax];
    // The queries stay in shared memory for the whole key loop.  Reading them from
    // global once a key cost eight floats a head a key of L1 traffic that competed
    // with the K row, on the one path where every block is short of work already.
    __shared__ float q_sh[kHeadsPerKvMax][256];
    float acc[kHeadsPerKvMax];
    if (tid < hpb) { running_max[tid] = -INFINITY; denominator[tid] = 0.0f; }
    for (int h = 0; h < hpb; ++h) acc[h] = 0.0f;
    for (int h = 0; h < hpb; ++h)
        q_sh[h][tid] = query[(int64_t(first + row) * heads + head0 + h) * 256 + tid];
    __syncthreads();
    for (int64_t base = begin; base < end; base += 8) {
        const int64_t cell = base + warp;
        const bool live = cell < end;
        const int64_t key = Selected && live ? ids[cell] : cell;
        float kreg[8], sreg[8];
        if (live) {
            // A warp is one key of the batch, and a lane's eight values are the eight
            // 32-element groups, so the scale of group t is exactly scales[t]: the row
            // is read straight from the cache with no staging copy and no barrier.
            if (codec_id == int(KvCodec::kSaw4K4V)) {
                const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                            (key * kv_heads + kh) * 128;
                const uint16_t* ks_pair = k_scales + (key * kv_heads + kh) * 2;
                const float ks0 = __half2float(*reinterpret_cast<const __half*>(ks_pair));
                const float ks1 = __half2float(*reinterpret_cast<const __half*>(ks_pair + 1));
                for (int t = 0; t < 8; ++t) {
                    const int d = lane + t * 32;
                    const unsigned nib = (krow[d >> 1] >> ((d & 1) << 2)) & 15u;
                    kreg[t] = float(ov_s4_unpack_nib(nib));
                    sreg[t] = (t < 4) ? ks0 : ks1;
                }
            } else if (codec_id == int(KvCodec::kTurbo4K3V)) {
                // A lane's eight values are lane + t*32, so they span both of the kv
                // head's 128-value blocks.  The block scale is folded into kreg and
                // sreg stays 1.0f, which keeps the three-way multiply below in the
                // same shape as the Q8 path.
                const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                            key * (long long) ((width / 128) * 66);
                for (int t = 0; t < 8; ++t) {
                    kreg[t] = ov_unpack4(krow, int64_t(kh) * 256 + lane + t * 32);
                    sreg[t] = 1.0f;
                }
            } else {
                const int8_t* codes = k_codes + key * (long long) width + int64_t(kh) * 256;
                const uint16_t* scales = k_scales + key * (long long)(width / 32) + int64_t(kh) * 8;
                for (int t = 0; t < 8; ++t) kreg[t] = float(codes[lane + t * 32]);
                for (int t = 0; t < 8; ++t) sreg[t] = __half2float(*reinterpret_cast<const __half*>(scales + t));
            }
        }
        float dots[kHeadsPerKvMax];
        for (int h = 0; h < hpb; ++h) {
            float dot = 0.0f;
            if (live) {
                for (int t = 0; t < 8; ++t) dot += (q_sh[h][lane + t * 32] * kreg[t]) * sreg[t];
                for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
            }
            dots[h] = dot;
        }
        // Lanes 0..hpb-1 each write one head's score, so the block stops serialising
        // eight stores through lane 0.  The lane-per-head layout that made the fast
        // path's score kernel cheap was measured here too and is a loss: D9 reverted it.
        if (lane < hpb) scores[warp][lane] = live ? dots[lane] * scale : -INFINITY;
        __syncthreads();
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
        // The eight warps above read stage[warp][...] as K codes; every other thread
        // has already run past its own reads and would start writing V values into
        // the same shared rows. Without this barrier a warp could pick up another
        // key's decoded V float where it expects an int8 code, which poisons the
        // score and, through the softmax recurrence, every later batch.
        __syncthreads();
        float value[8];
        for (int i = 0; i < 8 && base + i < end; ++i) {
            const int64_t key_id = Selected ? ids[base + i] : base + i;
            if (q8_values) {
                // The diagnostic Q8 value row: width codes then width/32 scales.
                const unsigned char* vrow = v_blocks + key_id * (long long)(width + width / 16);
                const int8_t* vc = reinterpret_cast<const int8_t*>(vrow) + int64_t(kh) * 256;
                const __half* vs = reinterpret_cast<const __half*>(vrow + width) + int64_t(kh) * 8;
                value[i] = float(vc[tid]) * __half2float(vs[tid >> 5]);
            } else if (codec_id == int(KvCodec::kSaw4K4V)) {
                value[i] = ov_unpack_saw4_at(v_blocks, v_scales, key_id, kv_heads, kh, tid);
            } else {
                value[i] = ov_unpack(v_blocks + (key_id * kv_heads + kh) * (per_head / kv_heads) * 50 +
                                     int64_t(tid / 128) * 50, tid & 127);
            }
        }
        for (int h = 0; h < hpb; ++h) acc[h] *= old_weight[h];
        for (int i = 0; i < 8 && base + i < end; ++i)
            for (int h = 0; h < hpb; ++h) acc[h] += weights[i][h] * value[i];
        __syncthreads();
    }
    if (tid < hpb) {
        float* record = workspace + (int64_t(row) * heads + head0 + tid) * stride + int64_t(split) * kRecord;
        record[0] = running_max[tid];
        record[1] = denominator[tid];
    }
    for (int h = 0; h < hpb; ++h) {
        float* record = workspace + (int64_t(row) * heads + head0 + h) * stride + int64_t(split) * kRecord;
        record[2 + tid] = acc[h];
    }
}

// Merge split states with the log-sum-exp identity, then one inverse rotation per
// 128-value group of the output row rather than one per key or per split.
__device__ void ov_merge_core(const float* records, float* out, int splits, bool skip_wht) {
    const int tid = threadIdx.x;
    __shared__ float mx, denom, rotated[256];
    // One warp scans the splits and shfl-reduces, so a long-context merge walks its
    // sixty-four records two-deep instead of serially on a single thread.  This is
    // the cost that made a shorter kSplitTarget a net loss when it was measured.
    float m = -INFINITY, total = 0.0f;
    if (tid < 32) {
        for (int s = tid; s < splits; s += 32) m = fmaxf(m, records[int64_t(s) * kRecord]);
        for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        for (int s = tid; s < splits; s += 32) {
            const float* r = records + int64_t(s) * kRecord;
            if (r[1] > 0.0f) total += r[1] * expf(r[0] - m);
        }
        for (int off = 16; off; off >>= 1) total += __shfl_xor(total, off, 32);
    }
    if (tid == 0) {
        mx = m;
        denom = total;
    }
    __syncthreads();
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* r = records + int64_t(s) * kRecord;
        if (r[1] > 0.0f) acc += r[2 + tid] * expf(r[0] - mx);
    }
    if (skip_wht) {
        out[tid] = denom > 0.0f ? acc / denom : 0.0f;
        return;
    }
    rotated[tid] = ov_signed(acc, ov_sign2, tid & 127);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = rotated[tid], b = rotated[tid ^ step];
        __syncthreads();
        rotated[tid] = (tid & step) ? b - a : a + b;
        __syncthreads();
    }
    // One reciprocal for the block, and a finite one: a denormal denominator would make
    // kUnit / denom infinite and a zero accumulator row would then be 0 * inf.
    const float inv = denom > 1e-30f ? kUnit / denom : 0.0f;
    out[tid] = ov_signed(rotated[tid] * inv, ov_sign1, tid & 127);
}

// Normalize split weights once. Two waves form a worker, with one wave per
// H128 group. Fewer workers carry more independent split stripes per lane;
// the stripe-local FMAs and the final sum are still in the original order.
template<int Parts, int Workers = Parts>
__device__ __forceinline__ void ov_saw_skinny_merge_row(
    const float* rec, float* out, int stride, int splits, int head,
    const float* qg_gate = nullptr, void* ph128_out = nullptr,
    int heads = 0, int ph128_total_rows = 0, int ph128_row_idx = 0) {
    constexpr int Local = Parts / Workers;
    // Wave M8-B1: factors[] is strictly dead once the split-accumulation loop finishes;
    // aliasing factors[] and partial[] in a shared union + convergent WAR barrier keeps
    // Parts=4, Workers=2 static SMEM at 2,056 B (mp_21 ELF ~2,592 B <= 3,072 B cliff, 0-ULP!).
    __shared__ union {
#if 0 // Wave X3.5 (CF-06b): 32-CTA merge is contention-free; warp-shuffle WHT128 beats 7-barrier SMEM by -31.7 us/GPU & -512 B SMEM
        struct {
            float factors[kSkinnySplits];
            float red[32];
            float mx;
        } init;
        float wht[2][256];
#endif
        float factors[kSkinnySplits];
        float partial[(Workers - 1) * Local * 256 + 1];
    } smem_m;
    __shared__ float denom;
    const int tid = threadIdx.x, lane = tid & 31, group = (tid >> 5) & 1, part = tid >> 6;
    const float* base = rec + size_t(head) * stride;
#if 0 // Wave X3.5 (CF-06b): 32-CTA merge is contention-free (1 CTA/Cluster); warp-shuffle WHT128 + native SFU ov_saw_expf wins by -31.7 us/GPU & -512 B SMEM.
    if (tid < 32) {
        float m_loc = -INFINITY;
        for (int s = lane; s < splits; s += 32) m_loc = fmaxf(m_loc, base[s * kRecord]);
        smem_m.init.red[lane] = m_loc;
    }
    __syncthreads();
    if (tid == 0) {
        smem_m.init.mx = herd::musa_reduce::reduce32_max_tree(smem_m.init.red);
    }
    __syncthreads();
    if (tid < 32) {
        const float m = smem_m.init.mx;
        float total_loc = 0.f;
        for (int s = lane; s < splits; s += 32) {
            const float* r = base + s * kRecord;
            const float f = r[1] > 0.f ? ov_saw_expf(r[0] - m) : 0.f;
            smem_m.init.factors[s] = f;
            total_loc = fmaf(f, r[1], total_loc);
        }
        smem_m.init.red[lane] = total_loc;
    }
    __syncthreads();
    if (tid == 0) {
        const float total = herd::musa_reduce::reduce32_sum_tree(smem_m.init.red);
        denom = total > 0.f ? kUnit / total : 0.f;
    }
    __syncthreads();
    const bool active_worker = (Parts == 1) ? (tid < 64) : true;
    float sums[Local][4]{};
    if (active_worker) {
        if constexpr (Local == 1) {
#pragma unroll 4
            for (int s = part; s < splits; s += Parts) {
                const float f = smem_m.init.factors[s];
                if (f == 0.f) continue;
                const float* src = base + s * kRecord + 2 + group * 128 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) sums[0][j] = fmaf(f, src[j * 32], sums[0][j]);
            }
        } else {
#pragma unroll 2
            for (int s = part * Local; s < splits; s += Parts) {
#pragma unroll
                for (int k = 0; k < Local; ++k) if (s + k < splits) {
                    const float f = smem_m.init.factors[s + k];
                    if (f == 0.f) continue;
                    const float* src = base + (s + k) * kRecord + 2 + group * 128 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) sums[k][j] = fmaf(f, src[j * 32], sums[k][j]);
                }
            }
        }
    }
    auto& acc = sums[0];
    if constexpr (Parts > 1) {
        if constexpr (Workers > 1) __syncthreads();
        if (part) {
#pragma unroll
            for (int k = 0; k < Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    smem_m.partial[((part - 1) * Local + k) * 256 + group * 128 + j * 32 + lane] = sums[k][j];
        }
        if constexpr (Workers > 1) __syncthreads();
        if (part == 0) {
#pragma unroll
            for (int k = 1; k < Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] += sums[k][j];
#pragma unroll
            for (int k = 0; k < Parts - Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[j] += smem_m.partial[k * 256 + group * 128 + j * 32 + lane];
        }
        // Convergent WAR guard: part==0 finishes reading smem_m.partial before writing smem_m.wht[0].
        __syncthreads();
    } else {
        // Convergent WAR guard: finishes reading smem_m.init.factors before writing smem_m.wht[0].
        __syncthreads();
    }
    if ((Parts == 1 && tid < 64) || (Parts > 1 && part == 0)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            smem_m.wht[0][group * 128 + j * 32 + lane] = ov_signed(acc[j], ov_sign2, j * 32 + lane);
        }
    }
    __syncthreads();
    if constexpr (Workers == 2) {
        ov_saw_wht128_store_smem_128t(smem_m.wht, denom, out, head, tid);
    } else {
        ov_saw_wht128_store_smem_64t(smem_m.wht, denom, out, head, tid);
    }
#else
    if (tid < 32) {
        float m = -INFINITY;
        for (int s = lane; s < splits; s += 32) m = fmaxf(m, base[s * kRecord]);
        for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        float total = 0.f;
        for (int s = lane; s < splits; s += 32) {
            const float* r = base + s * kRecord;
            const float f = r[1] > 0.f ? ov_saw_expf(r[0] - m) : 0.f;
            smem_m.factors[s] = f;
            total = fmaf(f, r[1], total);
        }
        for (int off = 16; off; off >>= 1) total += __shfl_xor(total, off, 32);
        if (lane == 0) denom = total > 0.f ? kUnit / total : 0.f;
    }
    __syncthreads();
    if constexpr (Parts == 1) if (tid >= 64) return;
    float sums[Local][4]{};
    if constexpr (Local == 1) {
#pragma unroll 4
        for (int s = part; s < splits; s += Parts) {
            const float f = smem_m.factors[s];
            if (f == 0.f) continue;
            const float* src = base + s * kRecord + 2 + group * 128 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) sums[0][j] = fmaf(f, src[j * 32], sums[0][j]);
        }
    } else {
#pragma unroll 2
        for (int s = part * Local; s < splits; s += Parts) {
#pragma unroll
            for (int k = 0; k < Local; ++k) if (s + k < splits) {
                const float f = smem_m.factors[s + k];
                if (f == 0.f) continue;
                const float* src = base + (s + k) * kRecord + 2 + group * 128 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) sums[k][j] = fmaf(f, src[j * 32], sums[k][j]);
            }
        }
    }
    auto& acc = sums[0];
    if constexpr (Parts > 1) {
        // Convergent WAR guard: ensure all workers finish reading smem_m.factors before
        // any worker writes smem_m.partial (strictly outside `if (part)` -> zero divergence!).
        if constexpr (Workers > 1) __syncthreads();
        if (part)
#pragma unroll
            for (int k = 0; k < Local; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    smem_m.partial[((part - 1) * Local + k) * 256 + group * 128 + j * 32 + lane] = sums[k][j];
        if constexpr (Workers > 1) __syncthreads();
        if (part) return;
#pragma unroll
        for (int k = 1; k < Local; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += sums[k][j];
#pragma unroll
        for (int k = 0; k < Parts - Local; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[j] += smem_m.partial[k * 256 + group * 128 + j * 32 + lane];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = ov_signed(acc[j], ov_sign2, j * 32 + lane);
    ov_wht128_wave(acc, lane);
    if (ph128_out != nullptr && qg_gate != nullptr) {
        // Wave X4-A: Fuse QSA sigmoid(qg_gate) + 2x128 independent per-head compact U8 quantization
        // directly into e->q8_ and skip FP32 `att_`/`out` write (+0 B SMEM, 0 divergent barriers).
        const int grp = group; // 0 -> dims [0..127], 1 -> dims [128..255]
        const float* g_ptr = qg_gate + size_t(head) * 512u + 256u + size_t(grp * 128 + lane);
        float v0 = ov_signed(acc[0] * denom, ov_sign1, 0 * 32 + lane);
        float v1 = ov_signed(acc[1] * denom, ov_sign1, 1 * 32 + lane);
        float v2 = ov_signed(acc[2] * denom, ov_sign1, 2 * 32 + lane);
        float v3 = ov_signed(acc[3] * denom, ov_sign1, 3 * 32 + lane);
#if defined(__MUSA_ARCH__)
        v0 *= herd::musa_math::sigmoidf_fast(g_ptr[0 * 32]);
        v1 *= herd::musa_math::sigmoidf_fast(g_ptr[1 * 32]);
        v2 *= herd::musa_math::sigmoidf_fast(g_ptr[2 * 32]);
        v3 *= herd::musa_math::sigmoidf_fast(g_ptr[3 * 32]);
#else
        auto sig_f = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };
        v0 *= sig_f(g_ptr[0 * 32]);
        v1 *= sig_f(g_ptr[1 * 32]);
        v2 *= sig_f(g_ptr[2 * 32]);
        v3 *= sig_f(g_ptr[3 * 32]);
#endif
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        const float inv = (am > 0.f) ? (127.f / am) : 0.f;
        const float hsc = (am > 0.f) ? (am * (1.f / 127.f)) : 0.f;
        auto q_u8 = [&](float x) -> uint32_t {
            if (!(am > 0.f)) return 128u;
#if defined(__MUSA_ARCH__)
            int q = __float2int_rn(x * inv);
#else
            int q = int(rintf(x * inv));
#endif
            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
            return uint32_t(q + 128);
        };
        const uint32_t b0 = q_u8(v0), b1 = q_u8(v1), b2 = q_u8(v2), b3 = q_u8(v3);
        const size_t n_in_ph = size_t(heads) * 256u;
        auto* base_u8 = static_cast<uint8_t*>(ph128_out);
        uint8_t* dst_u8 = base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head) * 256u + size_t(grp * 128 + lane);
        dst_u8[0 * 32] = static_cast<uint8_t>(b0);
        dst_u8[1 * 32] = static_cast<uint8_t>(b1);
        dst_u8[2 * 32] = static_cast<uint8_t>(b2);
        dst_u8[3 * 32] = static_cast<uint8_t>(b3);
        uint32_t lsum = b0 + b1 + b2 + b3;
        lsum += __shfl_xor(lsum, 16, 32);
        lsum += __shfl_xor(lsum, 8, 32);
        lsum += __shfl_xor(lsum, 4, 32);
        lsum += __shfl_xor(lsum, 2, 32);
        lsum += __shfl_xor(lsum, 1, 32);
        if (lane == 0) {
            const size_t n_heads_ph = size_t(heads) * 2u;
            auto* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
            auto* h_bias = reinterpret_cast<int32_t*>(
                base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            const size_t head_base = size_t(ph128_row_idx) * n_heads_ph + size_t(head * 2);
            h_scale[head_base + grp] = hsc;
            h_bias[head_base + grp] = int32_t(131072u - (lsum << 3));
        }
        return;
    } else {
        float* dst = out + size_t(head) * 256 + group * 128 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j * 32] = ov_signed(acc[j] * denom, ov_sign1, j * 32 + lane);
    }
#endif
}

template<int Parts, int Workers = Parts>
__global__ void ov_saw_skinny_merge(const float* rec, float* out, int stride, int splits,
                                    const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                    int heads = 0, int ph128_total_rows = 0, int ph128_row_idx = 0) {
    ov_saw_skinny_merge_row<Parts, Workers>(
        rec, out, stride, splits, blockIdx.x,
        qg_gate, ph128_out, heads, ph128_total_rows, ph128_row_idx);
}

#if defined(__MUSA_BUILD__)
template<int Parts, int Workers = Parts>
__global__ void ov_saw_skinny_merge_window(const float* rec, float* out, int heads, int first,
                                           int stride, int splits,
                                           const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                           int ph128_total_rows = 0) {
    const int t = int(blockIdx.y);
    const int row_idx = first + t;
    ov_saw_skinny_merge_row<Parts, Workers>(
        rec + size_t(t) * size_t(heads) * size_t(stride),
        out + size_t(row_idx) * size_t(heads) * 256u,
        stride, splits, blockIdx.x,
        qg_gate ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr,
        ph128_out, heads, ph128_total_rows, row_idx);
}
#endif

#if defined(__MUSA_BUILD__)
// Two-stage fuse merge: the scan kernels above run with
// FuseMode == kFusedMulti but only write rec (exact kSplit header+values layout); this
// stream-ordered kernel then merges each (token, kv-head) group of 2..16 split records.
// Math is line-for-line the former in-scan last-arriver epilogue: tid0 serially computes
// m = max(top_s over sum_s>0), fac[s] = sum_s>0 ? exp(top_s-m) : 0, total = sum(fac*sum),
// shrink = total>0 ? kUnit/total : 0; every thread accumulates v0/v1 over splits in
// ascending s order and the 128T ping-pong WHT128 store applies ov_signed(..., ov_sign2).
// No warp shuffle/ballot/global atomic: stream order makes rec visible, no arrival needed.
// Static SMEM: union{ float smem_v[2][256] (2048 B); fuse{fac[16]} (64 B) }
//   => sizeof(smem_u) == 2048 B <= 3072 B (4-Cluster cliff). done_shrink is an
//   independent __shared__ float (4 B) outside the union: aliasing it at
//   smem_v[0][16] let the smem_v[0][tid] store clobber it before the WHT use.
__device__ __forceinline__ void ov_saw_skinny_fuse_merge_kh(
    const float* __restrict__ rec, float* __restrict__ out, int stride, int splits, int kh) {
    alignas(16) __shared__ union {
        float smem_v[2][256];  // 2048 B
        struct {
            float fac[kMusaQsaFuseMaxSplits];  // 64 B
        } fuse;
    } smem_u;
    __shared__ float s_shrink;
    static_assert(sizeof(smem_u) + sizeof(s_shrink) <= 3072u,
                  "ov_saw_skinny_fuse_merge_kh SMEM must stay <= 3072 B (4-Cluster cliff)");
    static_assert(sizeof(smem_u) == sizeof(smem_u.smem_v),
                  "fuse scratch must alias inside smem_v without growing SMEM");
    if (splits < 1 || splits > kMusaQsaFuseMaxSplits) return;  // Launch gate guarantees 2..16.
    const int tid = int(threadIdx.x);
    float (*smem_v)[256] = smem_u.smem_v;
#pragma unroll 1
    for (int hh = 0; hh < 8; ++hh) {
        const int head = kh * 8 + hh;
        const float* vrec = rec + size_t(head) * size_t(stride);
        if (tid == 0) {
            float m = -INFINITY;
            for (int s = 0; s < splits; ++s) {
                const float sum_s = vrec[size_t(s) * size_t(kRecord) + 1u];
                if (sum_s > 0.f) m = fmaxf(m, vrec[size_t(s) * size_t(kRecord)]);
            }
            float total = 0.f;
            for (int s = 0; s < splits; ++s) {
                const float top_s = vrec[size_t(s) * size_t(kRecord)];
                const float sum_s = vrec[size_t(s) * size_t(kRecord) + 1u];
                const float f = sum_s > 0.f ? ov_saw_expf(top_s - m) : 0.f;
                smem_u.fuse.fac[s] = f;
                total += f * sum_s;
            }
            s_shrink = total > 0.f ? kUnit / total : 0.f;
        }
        __syncthreads();

        float v0 = 0.f, v1 = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float f = smem_u.fuse.fac[s];
            if (f == 0.f) continue;
            const float* src = vrec + size_t(s) * size_t(kRecord) + 2u;
            v0 = fmaf(f, src[tid], v0);
            v1 = fmaf(f, src[128 + tid], v1);
        }
        __syncthreads();
        smem_v[0][tid]       = ov_signed(v0, ov_sign2, tid);
        smem_v[0][128 + tid] = ov_signed(v1, ov_sign2, tid);
        __syncthreads();
        ov_saw_wht128_store_smem_128t(smem_v, s_shrink, out, head, tid);
        if (hh < 7) __syncthreads();
    }
}

// grid: (kv_heads, tokens); rec token t lives at rec + t*heads*stride, out row first+t.
__global__ void __launch_bounds__(128, 8) ov_saw_skinny_fuse_merge_window(
    const float* rec, float* out, int heads, int first, int stride, int splits, int tokens) {
    const int t = int(blockIdx.y);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x);
    ov_saw_skinny_fuse_merge_kh(rec + size_t(t) * size_t(heads) * size_t(stride),
                                out + size_t(first + t) * size_t(heads) * 256u,
                                stride, splits, kh);
}
#endif

template<int Parts, int Workers = Parts>
__global__ void ov_saw_selected_merge(const float* rec, float* out, int heads, int stride,
                                      int first_tok, int splits,
                                      const float* qg_gate = nullptr, void* ph128_out = nullptr,
                                      int ph128_total_rows = 0) {
    const int row = blockIdx.y;
    const int row_idx = first_tok + row;
    ov_saw_skinny_merge_row<Parts, Workers>(
        rec + size_t(row) * heads * stride,
        out + size_t(row_idx) * heads * 256,
        stride, splits, blockIdx.x,
        qg_gate ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr,
        ph128_out, heads, ph128_total_rows, row_idx);
}

#if defined(__MUSA_BUILD__)
template<bool ColdDp4a = false, bool Cold16Fast = false>
__global__ void __launch_bounds__(128, 8) ov_saw_selected_seqs(
    Saw4SelectedSeqs seqs, int heads, int kv_heads, int width, int splits, float scale) {
    (void)Cold16Fast;
    const int q_idx = int(blockIdx.z);
    const int slot = q_idx / width;
    const int token = q_idx % width;
    if (slot >= seqs.n) return;
    const auto& row = seqs.row[slot];
    if (token >= row.tokens || row.capacity <= 0) return;
    const int32_t cnt = row.counts[token];
    const int visible = cnt < 0 ? 0 : (cnt > row.capacity ? row.capacity : cnt);
    const int32_t* tok_ids = row.ids + size_t(token) * size_t(row.capacity);
    ov_saw_regq_scan<true, ColdDp4a>(
        row.q + size_t(token) * size_t(heads) * 256u,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales,
        row.score + size_t(token) * size_t(heads) * size_t(row.score_stride),
        kv_heads, 0, visible, visible, scale, splits, row.score_stride,
        blockIdx.x, blockIdx.y, nullptr, INT_MAX, tok_ids);
}

template<int Parts, int Workers = Parts>
__global__ void __launch_bounds__(128, 4) ov_saw_selected_merge_seqs(
    Saw4SelectedSeqs seqs, int heads, int width, int splits,
    void* ph128_out = nullptr, int ph128_total_rows = 0) {
    const int q_idx = int(blockIdx.y);
    const int slot = q_idx / width;
    const int token = q_idx % width;
    if (slot >= seqs.n) return;
    const auto& row = seqs.row[slot];
    if (token >= row.tokens || row.capacity <= 0) return;
    const int row_idx = row.row_base + token;
    ov_saw_skinny_merge_row<Parts, Workers>(
        row.score + size_t(token) * size_t(heads) * size_t(row.score_stride),
        row.out + size_t(token) * size_t(heads) * 256u,
        row.score_stride, splits, blockIdx.x,
        row.qg_gate ? (row.qg_gate + size_t(token) * size_t(heads) * 512u) : nullptr,
        ph128_out, heads, ph128_total_rows, row_idx);
}
#endif

__host__ __device__ int saw_splits(int room, int capacity) {
    const int requested = (room - 1) / 64 + 1;
    const int capped = requested < kSkinnySplits ? requested : kSkinnySplits;
    return capped < capacity ? capped : capacity;
}

__device__ const Turbo3SeqsRow& saw_row(const Turbo3Seqs& seqs, int slot) { return seqs.row[slot]; }
__device__ const Turbo3SeqsRow& saw_row(const Turbo3SeqsRow* rows, int slot) { return rows[slot]; }

// Pack each query once, rather than once per key split. The vector layout
// is [packed word][scoring lane], matching the four-lane dot product.
template<class Rows>
__global__ __launch_bounds__(128) void ov_saw_pack_seqs(Rows seqs, int heads, float scale) {
    const auto& row = saw_row(seqs, blockIdx.z);
    const int r = blockIdx.y, kh = blockIdx.x;
    if (r >= row.tokens || row.keys <= 0) return;
    const float* query = row.q + size_t(r * heads + kh * 8) * 256;
    // Merge is the next user of this output slice. Use it for the packed query
    // between submission and merge, without claiming another scratch arena.
    float* scratch = row.out + size_t(r * heads + kh * 8) * 256;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float first_step, next_step;
    const uint4 first = ov_saw_pack_query(reinterpret_cast<const float4*>(query) + wave * 64 + lane * 2,
                                        lane, scale, first_step);
    const uint4 next = ov_saw_pack_query(reinterpret_cast<const float4*>(query) + (wave + 4) * 64 + lane * 2,
                                       lane, scale, next_step);
    __syncthreads(); // All inputs read even when the caller uses an in-place output.
    const int j = (lane & 3) + ((lane >> 2) & 1) * 4;
    const int d = (lane >> 3) + wave * 4;
    auto* packed = saw_packed_query(scratch);
    packed[j * 32 + d] = first;
    packed[j * 32 + d + 16] = next;
    if (!lane) {
        auto* steps = reinterpret_cast<float*>(packed + 256);
        steps[wave] = first_step;
        steps[wave + 4] = next_step;
    }
}

// One grid over stripes (x), head groups (y) and causal queries (z). Each
// query retains its own split bounds and merge tree, without cross-row barriers.
template<class Rows, bool Packed = false, bool ColdDp4a = false>
__global__ __launch_bounds__(128, 8) void ov_saw_skinny_seqs(Rows seqs, int kv_heads, float scale, int width) {
    const int q = blockIdx.z, r = q % width;
    const auto& row = saw_row(seqs, q / width);
    if (r >= row.tokens || row.keys <= 0) return;
    const int capacity = row.score_stride / (row.tokens * kRecord);
    const int room = row.room(r);
    const int splits = saw_splits(room, capacity);
    const int split = blockIdx.x, kh = blockIdx.y;
    if (split >= splits) return;
    const int stride = saw_splits(row.max_room(), capacity) * kRecord;
    const int heads = kv_heads * 8, main = heads - row.tail_heads;
    float* records = row.score + size_t(r * main) * stride;
    float* tail = row.score_tail ? row.score_tail + size_t(r * row.tail_heads) * stride : nullptr;
#if defined(__MUSA_BUILD__)
    ov_saw_regq_scan<false, ColdDp4a>(row.q + size_t(r * heads) * 256,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales, records, kv_heads, *row.at, room, r + 1, scale,
        splits, stride, kh, split, tail, main, nullptr, row.window, row.ring);
#else
    ov_saw_skinny_scan<false, true, Packed>((Packed ? row.out : row.q) + size_t(r * heads) * 256,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales, records, kv_heads, *row.at, room, r + 1, scale,
        splits, stride, kh, split, tail, main, nullptr, 8, row.window, row.ring);
#endif
}

#if defined(__MUSA_BUILD__)
template<class Rows>
__global__ __launch_bounds__(256, 4) void ov_saw_skinny_seqs_256t_dual(Rows seqs, int kv_heads, float scale, int width) {
    const int q = blockIdx.z, r = q % width;
    const auto& row = saw_row(seqs, q / width);
    if (r >= row.tokens || row.keys <= 0) return;
    const int capacity = row.score_stride / (row.tokens * kRecord);
    const int room = row.room(r);
    const int splits = saw_splits(room, capacity);
    const int split = blockIdx.x, kh = blockIdx.y;
    if (split >= splits) return;
    const int stride = saw_splits(row.max_room(), capacity) * kRecord;
    const int heads = kv_heads * 8, main = heads - row.tail_heads;
    float* records = row.score + size_t(r * main) * stride;
    float* tail = row.score_tail ? row.score_tail + size_t(r * row.tail_heads) * stride : nullptr;
    ov_saw_regq_scan_256t_dual<false>(row.q + size_t(r * heads) * 256,
        reinterpret_cast<const uint8_t*>(row.k_codes), row.k_scales,
        row.v_blocks, row.v_scales, records, kv_heads, *row.at, room, r + 1, scale,
        splits, stride, kh, split, tail, main, nullptr, row.window, row.ring);
}
#endif



template<class Rows, int Workers = 4>
__global__ void ov_saw_skinny_merge_seqs(Rows seqs, int heads) {
    const auto& row = saw_row(seqs, blockIdx.z);
    const int r = blockIdx.y;
    if (r >= row.tokens || row.keys <= 0) return;
    const int capacity = row.score_stride / (row.tokens * kRecord);
    const int split_count = saw_splits(row.room(r), capacity);
    const int stride = saw_splits(row.max_room(), capacity) * kRecord;
    const int h = blockIdx.x, main_heads = heads - row.tail_heads;
    const float* records = h < main_heads
        ? row.score + size_t(r * main_heads + h) * stride
        : row.score_tail + size_t(r * row.tail_heads + h - main_heads) * stride;
    float* out = row.out + size_t(r * heads + h) * 256;
#if defined(__MUSA_BUILD__)
    // Wave M8-B1: Instantiate ONLY ov_saw_skinny_merge_row<4, Workers> (handles any split_count >= 1
    // bit-identically with 0-ULP!) so mcc does not sum function-scope __shared__ SMEM of two
    // distinct template instantiations (<4,2> + <1> = 3,084 B -> 3,612 B > 3 KiB cliff -> now ~2,592 B!).
    ov_saw_skinny_merge_row<4, Workers>(records, out, stride, split_count, 0);
#else
    if (split_count >= 32) ov_saw_skinny_merge_row<4, Workers>(records, out, stride, split_count, 0);
    else ov_saw_skinny_merge_row<1>(records, out, stride, split_count, 0);
#endif
}

template<class Rows>
void ov_launch_saw_seqs(const Rows& rows, int slots, int width, int splits, int kv_heads, float scale, hipStream_t stream) {
    const int heads = 8 * kv_heads;
    const dim3 scan(splits, kv_heads, width * slots), merge(heads, width, slots);
#if defined(__HIP_PLATFORM_AMD__)
    // A single draft does not amortize a third launch. Keep the two-node
    // path for narrow launch bounds (which are fixed for a captured graph).
    if (width <= 2) {
        ov_saw_skinny_seqs<<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
        ov_saw_skinny_merge_seqs<<<merge, 256, 0, stream>>>(rows, heads);
    } else {
        ov_saw_pack_seqs<<<dim3(kv_heads, width, slots), 128, 0, stream>>>(rows, heads, scale);
        ov_saw_skinny_seqs<Rows, true><<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
        ov_saw_skinny_merge_seqs<Rows, 2><<<merge, 128, 0, stream>>>(rows, heads);
    }
#elif defined(__MUSA_BUILD__)
    if (ov_musa_qsa_cold_dp4a_enabled())
        ov_saw_skinny_seqs<Rows, false, true><<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
    else if (ov_musa_qsa_256t_dual_enabled())
        ov_saw_skinny_seqs_256t_dual<Rows><<<scan, 256, 0, stream>>>(rows, kv_heads, scale, width);
    else
        ov_saw_skinny_seqs<Rows, false, false><<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
    ov_saw_skinny_merge_seqs<Rows, 2><<<merge, 128, 0, stream>>>(rows, heads);
#else
    ov_saw_skinny_seqs<<<scan, 128, 0, stream>>>(rows, kv_heads, scale, width);
    ov_saw_skinny_merge_seqs<<<merge, 256, 0, stream>>>(rows, heads);
#endif
}

// A split's records for one sequence, at the blocks the merge below reads: the
// grid carries the split and the kv head, blockIdx.z the token of the call.
// Two blocks a CU (128 VGPR a thread) so the score stage's per-head queries and the
// value stage's per-key weights both stay in registers; the same cap the fast path needs.
__global__ void __launch_bounds__(256, 2)
    ov_split(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                         const unsigned char* v_blocks, float* workspace,
                         int heads, int kv_heads, int64_t pos, bool whole,
                         const long long* at, int room, int stride,
                         int first, int total, int split_width, float scale,
                         bool q8_values, const uint16_t* v_scales, int codec_id) {
    const int row = blockIdx.z;
    const int64_t p = at ? *at : pos;
    const int64_t delta = whole ? int64_t(total) : int64_t(first) + int64_t(row) + 1;
    ov_split_core(query, k_codes, k_scales, v_blocks, workspace, heads, kv_heads, p, delta,
                  room, stride, first, total, split_width, scale, q8_values, blockIdx.x,
                  blockIdx.y, row, v_scales, codec_id);
}

__global__ void __launch_bounds__(256, 2) ov_split_selected(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales, int codec,
    const int32_t* ids, const int32_t* counts, int capacity, float* score,
    int heads, int kv_heads, int stride, int first, int split_width, float scale) {
    const int row = blockIdx.z, token = first + row;
    ov_split_core<true>(query, k_codes, k_scales, v_blocks, score, heads, kv_heads,
        0, counts[token], capacity, stride, first, 0, split_width, scale, false,
        blockIdx.x, blockIdx.y, row, v_scales, codec, ids + size_t(token) * capacity);
}

__global__ void ov_merge(const float* workspace, float* output, int heads, int stride,
                         int first, int splits, bool skip_wht) {
    const int head = blockIdx.x, row = blockIdx.y;
    ov_merge_core(workspace + (int64_t(row) * heads + head) * stride,
                  output + (int64_t(first + row) * heads + head) * 256, splits, skip_wht);
}

// Every sequence of a batched step in one launch pair: blockIdx.z is the sequence,
// so two sequences cost the launches one does. The token rides in blockIdx.y beside
// the kv head, and a sequence narrower than the widest one just returns early.
__global__ void __launch_bounds__(256, 2)
    ov_split_seqs(Turbo3Seqs seqs, int heads, int kv_heads, float scale) {
    const int r = blockIdx.z;
    const Turbo3SeqsRow row = seqs.row[r];
    const int kh = blockIdx.y % kv_heads, tok = blockIdx.y / kv_heads;
    // An empty sequence is not launched for, but a caller may hand one over; without
    // this guard it would write a -INFINITY maximum and a zero denominator, and the
    // merge would then compute exp(-inf - (-inf)) = NaN.
    if (tok >= row.tokens || row.keys <= 0) return;
    const int splits = ov_splits_for(row.keys);
    if (int(blockIdx.x) >= splits) return;
    const int split_width = int((int64_t(row.keys) + splits - 1) / splits);
    // delta below carries tok + 1, so p is the sequence's first position and nothing
    // else: adding tok here would count the token twice.
    const int64_t p = row.at ? *row.at : int64_t(row.keys) - int64_t(row.tokens);
    const int cid = int(ov_effective_codec(row.codec, row.k_turbo4));
    ov_split_core(row.q, row.k_codes, row.k_scales, row.v_blocks, row.score, heads, kv_heads,
                  p, int64_t(tok) + 1, row.keys, ov_row_stride(row.keys), 0, row.tokens,
                  split_width, scale, false, blockIdx.x, kh, tok, row.v_scales, cid);
}

__global__ void ov_merge_seqs(Turbo3Seqs seqs, int heads) {
    const int r = blockIdx.z;
    const Turbo3SeqsRow row = seqs.row[r];
    const int head = blockIdx.x, tok = blockIdx.y;
    if (tok >= row.tokens || row.keys <= 0) return;
    const int stride = ov_row_stride(row.keys);
    // All non-diagnostic codecs (Turbo3V, Turbo4K3V, SAW4K4V v2) keep V in the same
    // 128-pt Rademacher WHT rotated domain, so every sequence runs the inverse WHT.
    ov_merge_core(row.score + (int64_t(tok) * heads + head) * stride,
                  row.out + (int64_t(tok) * heads + head) * 256, ov_splits_for(row.keys),
                  /*skip_wht=*/false);
}

// The gate and the record budget of the merged path, shared by the single and the
// batched entry point so both pick the same splits for the same shape.
struct OvPlan {
    int room;
    int splits;
    int split_width;
};

OvPlan ov_plan(const long long* at, int64_t pos, int tokens, int max_keys, int score_stride,
               int chunk) {
    OvPlan plan{};
    plan.room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
    const int capacity = std::max(1, score_stride / kRecord);
    const int want = chunk > 0 && chunk < capacity ? chunk : capacity;
    const int by_keys = int((int64_t(plan.room) + kSplitTarget - 1) / kSplitTarget);
    plan.splits = std::max(1, std::min(std::min(want, by_keys), kMaxSplits));
    plan.split_width = int((int64_t(plan.room) + plan.splits - 1) / plan.splits);
    return plan;
}

void ov_launch_split(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                     const unsigned char* v_blocks, float* output, int heads, int kv_heads,
                     int64_t pos, int tokens, bool whole, float scale, void* stream,
                     bool q8_values, float* score, int score_stride,
                     const long long* at, int max_keys, int chunk, int first,
                     const uint16_t* v_scales, KvCodec eff, bool exact_saw = false,
                     int window = 0, int ring = 0) {
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int cid = int(eff);
    const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
    const bool skip_wht = q8_values;
    if (is_saw4 && heads == kv_heads * 8 && (tokens <= 8 || window > 0 || ring > 0)) {
        const int eff_win = (window > 0 && ring > 0) ? std::min(window, ring) : (window > 0 ? window : ring);
        const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
        int bound = at ? room : int(pos + tokens);
        if (eff_win > 0 && bound > eff_win) bound = eff_win;
        if (bound < 1) bound = 1;
#if defined(__MUSA_BUILD__)
        // Wave J3 + Wave N2: Single batched launch pair for multi-row speculative windows (tokens in 2..8).
        const bool cold_dp4a = ov_musa_qsa_cold_dp4a_enabled();
        if (tokens >= 2 && tokens <= 8) {
            const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / 64 + 1,
                                                score_stride / (tokens * kRecord)});
            if (skinny_splits >= 1) {
                const int rec_stride = skinny_splits * kRecord;
                if (cold_dp4a)
                    ov_saw_skinny_window<true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                        v_blocks, v_scales, score, heads, kv_heads, pos, at, room,
                        first, tokens, whole, scale, skinny_splits, rec_stride, window, ring);
                else
                    ov_saw_skinny_window<false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                        v_blocks, v_scales, score, heads, kv_heads, pos, at, room,
                        first, tokens, whole, scale, skinny_splits, rec_stride, window, ring);
                if (skinny_splits >= 8)
                    ov_saw_skinny_merge_window<4, 2><<<dim3(heads, tokens), 128, 0, s>>>(
                        score, output, heads, first, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge_window<1><<<dim3(heads, tokens), 64, 0, s>>>(
                        score, output, heads, first, rec_stride, skinny_splits);
                return;
            }
        }
        // ov_saw_split<2/4> require 34-46 KiB SMEM (> 28672 B mp_21 cap); run skinny per token.
        const int max_batch = 1;
#else
        const int max_batch = (window > 0 || ring > 0) ? 1 : std::min({4, tokens, score_stride / kRecord});
#endif
        const int splits = std::min({kMaxSplits, (bound - 1) / 128 + 1,
                                     score_stride / (max_batch * kRecord)});
        const int stride = splits * kRecord;
        for (int t = 0; t < tokens; t += max_batch) {
            const int c = std::min(max_batch, tokens - t);
#if !defined(__MUSA_BUILD__)
            auto launch = [&](auto width) {
                ov_saw_split<decltype(width)::value><<<dim3(kv_heads, splits), 256, 0, s>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks,
                    v_scales, score, heads, kv_heads, pos, at, room, c, first + t, first + tokens,
                    whole, scale, splits, stride);
            };
#endif
            if (c == 1) {
                const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / 64 + 1, score_stride / kRecord});
                const int rec_stride = skinny_splits * kRecord;
                const size_t offset = size_t(first + t) * heads * 256;
                const auto skinny = [&](auto exact) {
#if defined(__MUSA_BUILD__)
                    if (cold_dp4a)
                        ov_saw_skinny<decltype(exact)::value, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                            query + offset, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                            v_blocks, v_scales, score, kv_heads, pos, at, room,
                            whole ? first + tokens : first + t + 1, scale, skinny_splits, rec_stride, window, ring);
                    else
#endif
                        ov_saw_skinny<decltype(exact)::value, false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                            query + offset, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                            v_blocks, v_scales, score, kv_heads, pos, at, room,
                            whole ? first + tokens : first + t + 1, scale, skinny_splits, rec_stride, window, ring);
                };
                // Restored sink-only caches run exact scores; the long-context
                // path amortizes the packed query transform across keys.
                if (exact_saw || bound <= 128) skinny(std::true_type{});
                else skinny(std::false_type{});
#if defined(__MUSA_BUILD__)
                if (skinny_splits >= 8)
                    ov_saw_skinny_merge<4, 2><<<heads, 128, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
#else
                if (skinny_splits >= 32)
                    ov_saw_skinny_merge<4><<<heads, 256, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
#endif
                continue;
            }
#if !defined(__MUSA_BUILD__)
            if (c == 2) launch(std::integral_constant<int, 2>{});
            else launch(std::integral_constant<int, 4>{});
            ov_merge<<<dim3(heads, c), 256, 0, s>>>(score, output, heads, stride, first + t, splits, false);
#endif
        }
        return;
    }
    // A short context takes the launches the fp16 path takes, plus one inverse
    // rotation per output row (Turbo3V, Turbo4K3V, and SAW4K4V v2 all keep V in
    // the 128-pt Rademacher WHT rotated domain).
    if (!q8_values && heads == kv_heads * 8) {
        // The gate keeps its 4096-key ceiling: lifting it measured worse than the split
        // kernel it replaces (D11), so the scratch test below is a second filter, not
        // the only one.
        const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
        const int bound = at ? room : std::min(room, int(pos) + tokens);
        const int ld = bound > 0 ? bound : 1;
        const int per_token = heads * ld;
        if (bound > 0 && ld <= 4096 &&
            2 * int64_t(tokens) * per_token <= int64_t(heads) * int64_t(score_stride)) {
            float* wt = score + int64_t(tokens) * per_token;
            const int gx = std::min((ld + 7) / 8, 128);
            ov_score_fast<<<dim3(gx, kv_heads, tokens), dim3(256), 0, s>>>(
                query, k_codes, k_scales, score, heads, kv_heads, pos, at, room, tokens,
                first, whole, scale, ld, cid);
            ov_softmax_fast<<<dim3(heads, tokens), dim3(256), 0, s>>>(
                score, wt, heads, kv_heads, pos, at, room, tokens, first, whole, ld);
            // Splits buy the value stage its blocks back (four a token otherwise) while
            // the records stay a plain sum: one 258-float record a split a head.
            const int splits = std::min(std::max((ld + 127) / 128, 1), 8);
            const int stride = splits * kRecord;
            float* rec = wt + int64_t(tokens) * per_token;
            if (int64_t(tokens) * per_token * 2 + int64_t(tokens) * heads * stride <=
                int64_t(heads) * int64_t(score_stride)) {
                ov_value_split<<<dim3(kv_heads * 2, tokens, splits), dim3(512), 0, s>>>(
                    wt, v_blocks, rec, heads, kv_heads, pos, at, room, tokens, first, whole, ld,
                    splits, stride, v_scales, is_saw4);
                ov_value_merge<<<dim3(heads, tokens), dim3(256), 0, s>>>(rec, output, heads, stride,
                                                                        first, splits);
                ov_check("attend_split_k_decode");
                return;
            }
        }
        // Long contexts take one fused launch pair for Turbo3V, Turbo4K3V, and SAW-K4V4.
        if ((eff == KvCodec::kTurbo3V || eff == KvCodec::kTurbo4K3V || is_saw4) && bound > 4096) {
#if !defined(__MUSA_BUILD__)
            if ((eff == KvCodec::kTurbo3V || eff == KvCodec::kTurbo4K3V) &&
                heads == kv_heads * 8 && tokens >= 1) {
                const int skinny_splits =
                    std::min({kSkinnySplits, (bound - 1) / 64 + 1, score_stride / kRecord});
                if (skinny_splits >= 1) {
                    const int rec_stride = skinny_splits * kRecord;
                    for (int t = 0; t < tokens; ++t) {
                        const int ti = first + t;
                        const size_t offset = size_t(ti) * heads * 256;
                        const int delta = whole ? tokens : (ti + 1);
                        if (eff == KvCodec::kTurbo4K3V)
                            ov_turbo_skinny<true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                                query + offset, k_codes, k_scales, v_blocks, score, kv_heads, pos,
                                at, room, delta, scale, skinny_splits, rec_stride);
                        else
                            ov_turbo_skinny<false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                                query + offset, k_codes, k_scales, v_blocks, score, kv_heads, pos,
                                at, room, delta, scale, skinny_splits, rec_stride);
                        if (skinny_splits >= 32)
                            ov_saw_skinny_merge<4><<<heads, 256, 0, s>>>(
                                score, output + offset, rec_stride, skinny_splits);
                        else
                            ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(
                                score, output + offset, rec_stride, skinny_splits);
                    }
                    ov_check("attend_split_k_decode");
                    return;
                }
            }
#endif
            const int splits =
                std::min(std::max((bound + kFuseKeys - 1) / kFuseKeys, 1), kMaxSplits);
            const int stride = splits * kRecord;
            if (int64_t(tokens) * heads * stride <= int64_t(heads) * int64_t(score_stride)) {
                if (eff == KvCodec::kTurbo4K3V)
                    ov_fused_turbo3<true><<<dim3(kv_heads, tokens, splits), dim3(256), 0, s>>>(
                        query, k_codes, k_scales, v_blocks, score, heads, kv_heads, pos, at, room,
                        tokens, first, whole, scale, splits, stride, v_scales, false);
                else
                    ov_fused_turbo3<false><<<dim3(kv_heads, tokens, splits), dim3(256), 0, s>>>(
                        query, k_codes, k_scales, v_blocks, score, heads, kv_heads, pos, at, room,
                        tokens, first, whole, scale, splits, stride, v_scales, is_saw4);
                ov_merge<<<dim3(heads, tokens), dim3(256), 0, s>>>(score, output, heads, stride,
                                                                  first, splits, /*skip_wht=*/false);
                ov_check("attend_split_k_decode");
                return;
            }
        }
    }
    const OvPlan plan = ov_plan(at, pos, tokens, max_keys, score_stride, chunk);
    const int rec_stride = plan.splits * kRecord;
    const int cap = std::max(1, score_stride / rec_stride);
    for (int t0 = 0; t0 < tokens; t0 += cap) {
        const int c = std::min(cap, tokens - t0);
        const int t_first = first + t0;
        ov_split<<<dim3(plan.splits, kv_heads, c), dim3(256), 0, s>>>(
            query, k_codes, k_scales, v_blocks, score, heads, kv_heads, pos, whole, at,
            plan.room, rec_stride, t_first, tokens, plan.split_width, scale, q8_values,
            v_scales, cid);
        ov_merge<<<dim3(heads, c), dim3(256), 0, s>>>(
            score, output, heads, rec_stride, t_first, plan.splits, skip_wht);
    }
}

}  // namespace

// Head-major FP16 gathers for grouped BFLA prefill of kTurbo3V and kTurbo4K3V.
// Keeping them here avoids perturbing gemm_saw4.cuh contract-test line offsets.
namespace {
__global__ void ov_gather_q8_k_half(const int8_t* codes, const uint16_t* scales,
                                    const int* __restrict__ blocks, __half* out,
                                    int kv_heads, int n, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i >> 5, lane = i & 31;
    const int row = head / kv_heads;
    if (row >= n) return;
    const int kh = head % kv_heads;
    const int irow = first + row;
    const int key = blocks ? blocks[irow / bfla::kBlockSize] * bfla::kBlockSize + irow % bfla::kBlockSize : irow;
    const size_t src = size_t(key) * kv_heads + kh;
    const float scale = __half2float(__ushort_as_half(scales[src * 8 + (lane >> 2)]));
    const int8_t* kp = codes + src * 256 + lane * 8;
    const int dst = (kh * n + row) * 32 + lane;
#if defined(__CUDACC__) && !defined(__HIPCC__)
#pragma unroll
    for (int j = 0; j < 8; ++j)
        out[dst * 8 + j] = __float2half(float(kp[j]) * scale);
#else
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        result[j] = (_Float16)(float(kp[j]) * scale);
    reinterpret_cast<Half8*>(out)[dst] = result;
#endif
}

__global__ void ov_gather_turbo4_k_half(const uint8_t* codes, const int* __restrict__ blocks,
                                        __half* out, int kv_heads, int n, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i >> 5, lane = i & 31;
    const int row = head / kv_heads;
    if (row >= n) return;
    const int kh = head % kv_heads;
    const int irow = first + row;
    const int key = blocks ? blocks[irow / bfla::kBlockSize] * bfla::kBlockSize + irow % bfla::kBlockSize : irow;
    const size_t src = size_t(key) * kv_heads + kh;
    const uint8_t* blk = codes + (src * 2 + (lane >> 4)) * 66;
    uint16_t raw_scale;
    std::memcpy(&raw_scale, blk, sizeof(raw_scale));
    const float scale = __half2float(__ushort_as_half(raw_scale));
    const int sub = lane & 15;
    const int dst = (kh * n + row) * 32 + lane;
#if defined(__CUDACC__) && !defined(__HIPCC__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t byte = blk[2 + sub * 4 + j];
        out[dst * 8 + 2 * j] = __float2half(ov_centroids4[byte & 15u] * scale);
        out[dst * 8 + 2 * j + 1] = __float2half(ov_centroids4[byte >> 4] * scale);
    }
#else
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t byte = blk[2 + sub * 4 + j];
        result[2 * j] = (_Float16)(ov_centroids4[byte & 15u] * scale);
        result[2 * j + 1] = (_Float16)(ov_centroids4[byte >> 4] * scale);
    }
    reinterpret_cast<Half8*>(out)[dst] = result;
#endif
}

__global__ void ov_gather_turbo3_v_half(const uint8_t* v_blocks, const int* __restrict__ blocks,
                                        __half* out, int kv_heads, int n, int first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i >> 5, lane = i & 31;
    const int row = head / kv_heads;
    if (row >= n) return;
    const int kh = head % kv_heads;
    const int irow = first + row;
    const int key = blocks ? blocks[irow / bfla::kBlockSize] * bfla::kBlockSize + irow % bfla::kBlockSize : irow;
    const size_t src = size_t(key) * kv_heads + kh;
    const uint8_t* blk = v_blocks + (src * 2 + (lane >> 4)) * 50;
    uint16_t raw_norm;
    std::memcpy(&raw_norm, blk, sizeof(raw_norm));
    const float norm = __half2float(__ushort_as_half(raw_norm));
    const int sub = lane & 15;
    const uint8_t q0 = blk[2 + sub * 2];
    const uint8_t q1 = blk[2 + sub * 2 + 1];
    const uint8_t qh = blk[34 + sub];
    const int dst = (kh * n + row) * 32 + lane;
#if defined(__CUDACC__) && !defined(__HIPCC__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned idx0 = ((q0 >> (2 * j)) & 3u) | (((qh >> j) & 1u) << 2);
        const unsigned idx1 = ((q1 >> (2 * j)) & 3u) | (((qh >> (j + 4)) & 1u) << 2);
        out[dst * 8 + j] = __float2half(norm * ov_c3_alu(idx0));
        out[dst * 8 + j + 4] = __float2half(norm * ov_c3_alu(idx1));
    }
#else
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    Half8 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned idx0 = ((q0 >> (2 * j)) & 3u) | (((qh >> j) & 1u) << 2);
        const unsigned idx1 = ((q1 >> (2 * j)) & 3u) | (((qh >> (j + 4)) & 1u) << 2);
        result[j] = (_Float16)(norm * ov_c3_alu(idx0));
        result[j + 4] = (_Float16)(norm * ov_c3_alu(idx1));
    }
    reinterpret_cast<Half8*>(out)[dst] = result;
#endif
}
}  // namespace

int split_record_floats(int keys) { return ov_row_stride(keys); }
int saw_record_floats(int room) { return saw_splits(room, kSkinnySplits) * kRecord; }

void attend_prefill_turbo3(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int rows, bool whole, float scale,
                           int window, int ring, bool use_blas, void* blas,
                           float* score, size_t score_floats, void* work,
                           size_t work_halves, void* stream, bool k_turbo4,
                           const uint16_t* v_scales, KvCodec codec,
                           const KeySpan* spans, int num_spans, const bfla::DevicePlan* device_plan,
                           PrefillHalfGemm half_gemm, const bfla::GroupPlan* group_plan) {
    (void) use_blas;
    const KvCodec eff = ov_effective_codec(codec, k_turbo4);
    const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
    const bool is_turbo4 = (eff == KvCodec::kTurbo4K3V);
    const bool need_k_scales = !is_turbo4;
    const bool need_v_scales = is_saw4;
    if (!query || !k_codes || (need_k_scales && !k_scales) || !v_blocks ||
        (need_v_scales && !v_scales) || !output || !score ||
        rows <= 0 || heads <= 0 || heads > 65535 || kv_heads <= 0 ||
        heads % kv_heads != 0 || dim != 256 ||
        window < 0 || ring < 0 || pos < 0 || pos > INT_MAX - rows ||
        num_spans < 0 || (num_spans > 0 && (!spans || ring > 0)) ||
        (device_plan && (ring || window || whole || num_spans || rows > bfla::kQueryAlign ||
                         !device_plan->count || !device_plan->rows || device_plan->row_capacity != pos + rows)) ||
        (group_plan && (!half_gemm || device_plan || ring || window || whole || num_spans ||
                        rows > bfla::kQueryGroup || !group_plan->blocks || group_plan->keys <= 0))) {
        std::fprintf(stderr, "herd::turbo3::attend_prefill_turbo3: unsupported shape or invalid arguments\n");
        std::abort();
    }
    for (int i = 0; i < num_spans; ++i) {
        if (spans[i].k0 < 0 || spans[i].m <= 0 ||
            (i && int64_t(spans[i - 1].k0) + spans[i - 1].m > spans[i].k0)) {
            std::fprintf(stderr, "herd::turbo3: sparse key spans must be sorted and disjoint\n");
            std::abort();
        }
    }
    const int per = heads / kv_heads, width = kv_heads * dim;
    const int groups_per_row = width / 128;
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if ((is_saw4 || group_plan) && half_gemm && !device_plan && !num_spans && (!ring || is_saw4)) {
        // Unlike the legacy qres alias, all three operands share the whole
        // arena. Only the query/output tiles are fixed cost; K, scores and
        // weights divide the remaining storage without unused partitions.
        const int row_limit = std::min({bfla::kQueryGroup, 65535 / heads,
            int(score_floats / (size_t(heads) * (3 * dim + 16) + width))});
        if (!row_limit || (group_plan && row_limit < rows))
            throw std::invalid_argument("SAW4 half prefill scratch too small");
        for (int first = 0; first < rows;) {
            const int c = std::min(row_limit, rows - first);
            const int cols_rows = c * heads, cols = c * per;
            const size_t query_elements = size_t(cols_rows) * dim;
            float* og = score;
            float* top = og + query_elements;
            float* sum = top + cols_rows;
            float* shrink = sum + cols_rows;
            const size_t fixed = (query_elements + 3 * cols_rows + 3) & ~size_t(3);
            auto* q16 = reinterpret_cast<__half*>(score + fixed);
            float* scores = score + fixed + query_elements / 2;
            // K is dead after QK. Reuse its arena for FP16 weights and the
            // FP32 score arena for V once softmax has read the logits.
            const bool reuse = width <= 2 * cols_rows;
            const size_t halves_per_key = 2 * size_t(cols_rows) +
                (reuse ? std::max(width, cols_rows) : width + cols_rows);
            const int block = int((2 * (score_floats - fixed - 3) - query_elements) / halves_per_key);
            const int aligned_block = block >= bfla::kBlockSize ? block & ~(bfla::kBlockSize - 1) :
                block >= 8 ? block & ~7 : block;
            const int64_t last = whole ? pos + rows - 1 : -1;
            const int64_t p0 = pos + first;
            int eff_win = window;
            if (ring > 0) {
                const int max_causal_win = (rows < ring) ? (ring - rows + 1) : 1;
                eff_win = (eff_win > 0) ? std::min(eff_win, max_causal_win) : max_causal_win;
            }
            const int64_t lo = (eff_win > 0 && p0 >= eff_win) ? (p0 - eff_win + 1) : 0;
            const int n = group_plan ? group_plan->keys : int((whole ? last + 1 : p0 + c) - lo);
            const int* blocks = group_plan ? group_plan->blocks : nullptr;
            const int wave_blocks = (cols_rows + 3) / 4;
            if (is_saw4 || is_turbo4)
                ov_saw_half_columns<false, true><<<wave_blocks, 256, 0, s>>>(
                    query, q16, nullptr, nullptr, heads, per, cols, first);
            else
                ov_saw_half_columns<false, false><<<wave_blocks, 256, 0, s>>>(
                    query, q16, nullptr, nullptr, heads, per, cols, first);
            for (int k0 = 0; k0 < n;) {
                // Align the leading dimension for FP16 weight and KV vectors.
                // When ring > 0, split chunks at physical wrap boundaries so each gather stays contiguous in [0, ring).
                const int64_t key0 = lo + k0;
                const int phys_key0 = ring > 0 ? int(key0 % ring) : int(key0);
                const int ring_contig = ring > 0 ? (ring - phys_key0) : (n - k0);
                const int m = std::min({aligned_block, n - k0, ring_contig});
                const size_t score_cells = (size_t(m) * cols_rows + 3) & ~size_t(3);
                auto* kv16 = reinterpret_cast<__half*>(scores + score_cells);
                auto* weights16 = reuse ? kv16 : kv16 + size_t(m) * width;
                auto* v16 = reuse ? reinterpret_cast<__half*>(scores) : kv16;
                // Fuse when V can survive both QK and the softmax writes
                // without splitting the otherwise identical BLAS tile.
                const auto v_offset = 2 * (fixed + score_cells) + query_elements +
                    size_t(m) * (reuse ? std::max(width, cols_rows) : width + cols_rows);
                const bool fused = v_offset + size_t(m) * width <= 2 * score_floats;
                const auto* kc = reinterpret_cast<const uint8_t*>(k_codes);
                const int gather_grid = (m * kv_heads + 7) / 8;
                if (fused) {
                    auto* staged_v = reinterpret_cast<__half*>(score) + v_offset;
                    if (is_saw4) {
                        saw4_prefill_detail::launch_half_gather_kv(kc, k_scales, v_blocks, v_scales,
                            blocks, kv16, staged_v, kv_heads, m, phys_key0, s);
                    } else {
                        if (is_turbo4)
                            ov_gather_turbo4_k_half<<<gather_grid, 256, 0, s>>>(kc, blocks, kv16, kv_heads, m, phys_key0);
                        else
                            ov_gather_q8_k_half<<<gather_grid, 256, 0, s>>>(k_codes, k_scales, blocks, kv16, kv_heads, m, phys_key0);
                        ov_gather_turbo3_v_half<<<gather_grid, 256, 0, s>>>(v_blocks, blocks, staged_v, kv_heads, m, phys_key0);
                    }
                    v16 = staged_v;
                } else {
                    if (is_saw4)
                        saw4_prefill_detail::launch_half_gather<true>(kc, k_scales, blocks, kv16,
                            kv_heads, m, s, phys_key0, blocks != nullptr);
                    else if (is_turbo4)
                        ov_gather_turbo4_k_half<<<gather_grid, 256, 0, s>>>(kc, blocks, kv16, kv_heads, m, phys_key0);
                    else
                        ov_gather_q8_k_half<<<gather_grid, 256, 0, s>>>(k_codes, k_scales, blocks, kv16, kv_heads, m, phys_key0);
                }
                bool tiled = false;
#if defined(STRATA_HIP_ARCHS) && HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR == 17
                if constexpr (std::string_view(STRATA_HIP_ARCHS) == "gfx1030") {
                    // Full SAGE query groups dominate the HSS dispatch time.
                    // Keep the stock path for narrow groups and unaligned K/V tails.
                    tiled = heads == 16 && kv_heads == 2 && c == bfla::kQueryGroup && m >= 1024 && m % 32 == 0;
                    if (tiled)
                        saw4_prefill_detail::saw_half_gemm<true, 64><<<dim3((m + 63) / 64, cols / 64, kv_heads), 128, 0, s>>>(
                            m, cols, scale, false, kv16, q16, scores);
                }
#endif
                if (!tiled) half_gemm(blas, true, m, cols, dim, scale, kv16, dim, int64_t(m) * dim,
                    q16, dim, int64_t(cols) * dim, 0.f, scores, m, int64_t(cols) * m, kv_heads);
                ov_softmax_block_f32<<<cols_rows, 128, 0, s>>>(scores, m, m, key0, pos,
                    first, eff_win, c, per, last, top, sum, shrink, k0 == 0, nullptr, nullptr,
                    k0, false, weights16, blocks);
                if (k0) ov_scale<<<dim3(1, cols_rows), 256, 0, s>>>(og, shrink, dim);
                if (!fused) {
                    if (is_saw4)
                        saw4_prefill_detail::launch_half_gather<true>(v_blocks, v_scales, blocks, v16,
                            kv_heads, m, s, phys_key0, blocks != nullptr);
                    else
                        ov_gather_turbo3_v_half<<<gather_grid, 256, 0, s>>>(v_blocks, blocks, v16, kv_heads, m, phys_key0);
                }
#if defined(STRATA_HIP_ARCHS) && HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR == 17
                if (tiled)
                    saw4_prefill_detail::saw_half_gemm<false, 32><<<dim3(dim / 64, cols / 32, kv_heads), 128, 0, s>>>(
                        m, cols, 1.f, k0 != 0, v16, weights16, og);
                else
#endif
                    half_gemm(blas, false, dim, cols, m, 1.f, v16, dim, int64_t(m) * dim,
                    weights16, m, int64_t(cols) * m, k0 ? 1.f : 0.f, og, dim, int64_t(cols) * dim, kv_heads);
                k0 += m;
            }
            ov_saw_half_columns<true><<<wave_blocks, 256, 0, s>>>(
                og, nullptr, output, sum, heads, per, cols, first);
            first += c;
        }
        ov_check("attend_prefill_turbo3");
        return;
    }
    const size_t qres = prefill_reserve_floats(heads, dim);
    const size_t cells = (score_floats > qres ? score_floats - qres : 0) & ~size_t(3);
    if (cells < size_t(heads) * 4) {
        std::fprintf(stderr, "herd::turbo3::attend_prefill_turbo3: score_floats %zu is too small\n", score_floats);
        std::abort();
    }
    float* qg32 = score + cells;
    const long long last = whole ? pos + rows - 1 : -1;
    (void) work;
    (void) work_halves;
    const bool map_spans = num_spans > 1 && (is_saw4 || is_turbo4);
    const size_t rows_cap =
        (qres - (map_spans ? kMapRows + 3 : 3)) / (size_t(2) * heads * dim + size_t(3) * heads);
    for (int first = 0, c = 0; first < rows; first += c) {
        c = int(std::min({size_t(rows - first), size_t(65535 / heads), cells / (size_t(heads) * 4),
                          std::max<size_t>(16, (size_t(8) << 20) / (size_t(heads) * dim * sizeof(float))),
                          rows_cap}));
        const long long p0 = pos + first;
        int eff_win_fb = window;
        if (ring > 0) {
            const int max_causal_win = (rows < ring) ? (ring - rows + 1) : 1;
            eff_win_fb = (eff_win_fb > 0) ? std::min(eff_win_fb, max_causal_win) : max_causal_win;
        }
        const long long lo0 = eff_win_fb > 0 && p0 >= eff_win_fb ? p0 - eff_win_fb + 1 : 0;
        const int n_keys = int((whole ? last : p0 + c - 1) - lo0) + 1;
        const size_t cols_rows = size_t(c) * heads;
        float* og = qg32 + cols_rows * dim;
        float* top = og + cols_rows * dim;
        float* sum = top + cols_rows;
        float* shrink = sum + cols_rows;
        auto* mapped_rows = reinterpret_cast<int*>(shrink + cols_rows);
        const long long cols = (long long) c * per;
        ov_group_f32<<<dim3((dim + 255) / 256, unsigned(cols_rows)), dim3(256), 0, s>>>(
            query + size_t(first) * heads * dim, qg32, dim, heads, kv_heads, c);
        // Each rotated codec applies its own exported analysis operator, so the frame
        // the query lands in is the same one its store wrote, by construction rather
        // than by assuming the two implementations stay bit-identical.
        if (is_saw4) {
            herd::saw4::rotate_query_h128(qg32, dim, int(cols_rows), stream);
        } else if (is_turbo4) {
            herd::turbo4::rotate_query(qg32, dim, int(cols_rows), stream);
        }
        const int fit = int(std::min(cells / cols_rows, size_t(INT_MAX)));
        const int block = fit >= 16 ? fit & ~15 : fit & ~3;
        // The planner knows the exact finite support size before launching. In
        // the non-finite case the same prefix of the identity map goes through
        // HSS, followed by the device-gated packed remainder. Neither route
        // requires a device count on the host or multiplies padded keys.
        const int half_rows = is_saw4 && device_plan && half_gemm ?
            std::min(n_keys, device_plan->sparse_rows) : 0;
        const size_t query_elements = cols_rows * dim;
        const size_t group_end = (cols_rows * (2 * dim + 3) + 3) & ~size_t(3);
        const size_t free_halves = 2 * (qres - group_end);
        const int half_block = half_rows > 0 && free_halves > query_elements ?
            int(std::min<size_t>(block, (free_halves - query_elements) / (width + cols_rows))) : 0;
        auto* q16 = reinterpret_cast<__half*>(qg32 + group_end);
        auto* kv16 = half_block ? q16 + query_elements : nullptr;
        if (half_block)
            ov_to_half<<<(query_elements + 255) / 256, 256, 0, s>>>(qg32, q16, int(query_elements));

        auto run_half_subblock = [&](int k0, int m) {
            auto* weights16 = kv16 + size_t(m) * width;
            const int* mapping = device_plan->rows + k0;
            const auto* kc = reinterpret_cast<const uint8_t*>(k_codes);
            saw4_prefill_detail::launch_half_gather(kc, k_scales, mapping, kv16, kv_heads, m, s);
            half_gemm(blas, true, m, int(cols), dim, scale, kv16, width, dim,
                q16, dim, cols * dim, 0.f, score, m, cols * m, kv_heads);
            ov_softmax_block_f32<<<unsigned(cols_rows), 128, 0, s>>>(score, m, m, 0, pos,
                first, window, c, per, last, top, sum, shrink, k0 == 0, mapping, nullptr, 0, false, weights16);
            if (k0)
                ov_scale<<<dim3((dim + 255) / 256, unsigned(cols_rows)), 256, 0, s>>>(og, shrink, dim);
            saw4_prefill_detail::launch_half_gather(v_blocks, v_scales, mapping, kv16, kv_heads, m, s);
            half_gemm(blas, false, dim, int(cols), m, 1.f, kv16, width, dim,
                weights16, m, cols * m, k0 == 0 ? 0.f : 1.f, og, dim, cols * dim, kv_heads);
        };

        auto run_key_subblock = [&](int k0, int m, bool first_iter, const int* mapping = nullptr) {
            const int* retained = device_plan ? device_plan->count : nullptr;
            const long long row = ring > 0 ? (lo0 + k0) % ring : lo0 + k0;
            const int mp = (m + 3) & ~3;
            if (is_saw4) {
                launch_gemm_saw4_keys(reinterpret_cast<const uint8_t*>(k_codes), k_scales, qg32,
                                      score, m, int(cols), dim, kv_heads, int(row), dim, mp,
                                      scale, s, mapping, retained, k0, half_block != 0);
            } else if (is_turbo4) {
                herd::turbo4::prefill_gemm::ArgsKeys4 ah{};
                ah.blocks = reinterpret_cast<const unsigned char*>(k_codes);
                ah.row0 = row;
                ah.width = width;
                ah.dim = dim;
                ah.rb = groups_per_row * 66;
                ah.B = qg32;
                ah.b_stride = cols * dim;
                ah.ldb = dim;
                ah.C = score;
                ah.c_stride = cols * mp;
                ah.ldc = mp;
                ah.M = m;
                ah.N = int(cols);
                ah.K = dim;
                ah.alpha = scale;
                ah.accumulate = 0;
                ah.rows = mapping;
                herd::turbo4::prefill_gemm::launch_gemm_turbo4_keys(ah, kv_heads, stream);
            } else if (retained) {
                ov_score_mapped_q8<<<dim3((m + 7) / 8, int(cols), kv_heads), 256, 0, s>>>(
                    k_codes, k_scales, qg32, score, mapping, retained, k0, m, mp, int(cols), kv_heads, scale);
            } else {
#if defined(__MUSA_BUILD__)
                // Upstream hip_prefill_gemm::gemm_q8 uses 33792 B static SMEM (> 28672 B mp_21 cap).
                ov_score_mapped_q8<<<dim3((m + 7) / 8, int(cols), kv_heads), 256, 0, s>>>(
                    k_codes, k_scales, qg32, score, nullptr, nullptr, 0, m, mp, int(cols), kv_heads, scale, row);
#else
                hip_prefill_gemm::Args as{};
                as.codes = k_codes;
                as.scales = k_scales;
                as.row0 = row;
                as.width = width;
                as.dim = dim;
                as.B = qg32;
                as.b_stride = cols * dim;
                as.ldb = dim;
                as.C = score;
                as.c_stride = cols * mp;
                as.ldc = mp;
                as.M = m;
                as.N = int(cols);
                as.K = dim;
                as.alpha = scale;
                as.accumulate = 0;
                hip_prefill_gemm::gemm_q8<true><<<dim3((int(cols) + 127) / 128, (m + 127) / 128, kv_heads),
                                                 dim3(256), 0, s>>>(as);
#endif
            }
            ov_softmax_block_f32<<<dim3(unsigned(c * heads)), dim3(128), 0, s>>>(
                score, m, mp, lo0 + k0, pos, first, eff_win_fb, c, per, last,
                top, sum, shrink, first_iter, mapping, retained, k0, !is_saw4);
            if (!first_iter)
                ov_scale<<<dim3((dim + 255) / 256, unsigned(c * heads)), dim3(256), 0, s>>>(og, shrink, dim);
            if (is_saw4) {
                launch_gemm_saw4_values(v_blocks, v_scales, score, og, dim, int(cols), m,
                                        kv_heads, int(row), mp, dim, first_iter ? 0 : 1, s, mapping, retained, k0);
            } else {
                prefill_gemm::ArgsValues av{};
                av.blocks = v_blocks;
                av.row0 = row;
                av.width = width;
                av.dim = dim;
                av.rb = groups_per_row * 50;
                av.B = score;
                av.b_stride = cols * mp;
                av.ldb = mp;
                av.C = og;
                av.c_stride = cols * dim;
                av.ldc = dim;
                av.M = dim;
                av.N = int(cols);
                av.K = m;
                av.alpha = 1.0f;
                av.accumulate = first_iter ? 0 : 1;
                av.rows = mapping;
                prefill_gemm::gemm_turbo3_values<<<dim3((int(cols) + 127) / 128, (dim + 127) / 128, kv_heads),
                                                        dim3(256), 0, s>>>(av);
            }
            ov_check("attend_prefill_turbo3");
        };

        bool ran_sparse = false;
        if (device_plan) {
            int k0 = 0;
            if (half_block) {
                for (; k0 < half_rows;) {
                    const int m = std::min(half_block, half_rows - k0);
                    run_half_subblock(k0, m);
                    k0 += m;
                }
            }
            for (; k0 < n_keys;) {
                const int m = std::min(block, n_keys - k0);
                run_key_subblock(k0, m, k0 == 0, device_plan->rows + k0);
                k0 += m;
            }
            ran_sparse = true;
        } else if (num_spans > 0) {
            bool first_iter = true;
            SparseRows map{};
            int mapped = 0;
            const int limit = std::min(block, kMapRows);
            auto flush_map = [&] {
                if (!mapped) return;
                if (map.count == 1) {
                    run_key_subblock(int(map.runs[0].k0 - lo0), mapped, first_iter);
                } else {
                    ov_map_rows<<<dim3((mapped + 255) / 256), dim3(256), 0, s>>>(mapped_rows, mapped, map);
                    run_key_subblock(0, mapped, first_iter, mapped_rows);
                }
                first_iter = false;
                map.count = 0;
                mapped = 0;
            };
            for (int si = 0; si < num_spans; ++si) {
                const int sk0 = spans[si].k0;
                if (sk0 >= n_keys) break;
                const int sm_total = std::min(spans[si].m, n_keys - sk0);
                if (map_spans) {
                    for (int off = 0; off < sm_total;) {
                        const int m = std::min(limit - mapped, sm_total - off);
                        mapped += m;
                        map.runs[map.count++] = {int(lo0 + sk0 + off), mapped};
                        off += m;
                        if (mapped == limit || map.count == int(std::size(map.runs))) flush_map();
                    }
                    continue;
                }
                for (int off = 0, m = 0; off < sm_total; off += m) {
                    const int k0 = sk0 + off;
                    const long long row = ring > 0 ? (lo0 + k0) % ring : lo0 + k0;
                    m = int(std::min<long long>(std::min<long long>(block, sm_total - off),
                                                ring > 0 ? ring - row : sm_total - off));
                    if (m < 1) m = 1;
                    run_key_subblock(k0, m, first_iter);
                    first_iter = false;
                }
            }
            flush_map();
            ran_sparse = !first_iter;
        }
        if (!ran_sparse) {
            for (int k0 = 0, m = 0; k0 < n_keys; k0 += m) {
                const long long row = ring > 0 ? (lo0 + k0) % ring : lo0 + k0;
                m = int(std::min<long long>(std::min<long long>(block, n_keys - k0),
                                            ring > 0 ? ring - row : n_keys));
                if (m < 1) m = 1;
                run_key_subblock(k0, m, k0 == 0);
            }
        }
        ov_finish<<<dim3(unsigned(cols) * unsigned(kv_heads)), dim3(256), 0, s>>>(
            og, sum, output, dim, heads, per, int(cols), first);
        ov_check("attend_prefill_turbo3");
    }
}

#if defined(__MUSA_BUILD__)
static void ov_launch_saw4_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* output, int heads, int kv_heads,
    int64_t pos, int tokens, bool whole, float scale, void* stream,
    float* score, int score_stride,
    const long long* at, int max_keys, bool exact_saw,
    const float* qg_gate = nullptr, void* ph128_out = nullptr,
    bool* out_ph128_done = nullptr);
#endif

void attend_split_k_decode(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int tokens, bool whole, float scale,
                           void* stream, bool q8_values, float* score,
                           int chunk, int score_stride,
                           const long long* at, int max_keys, bool k_turbo4,
                           const uint16_t* v_scales, KvCodec codec, bool exact_saw,
                           const uint16_t* hot_k, const uint16_t* hot_v,
                           int window, int ring) {
#if !defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
    if (q8_values) { std::fprintf(stderr, "Q8 values require a diagnostic build\n"); std::abort(); }
#endif
    const KvCodec eff = ov_effective_codec(codec, k_turbo4);
    const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
    const bool is_turbo4 = (eff == KvCodec::kTurbo4K3V);
    if (!query || !k_codes || (!is_turbo4 && !k_scales) || !v_blocks ||
        (is_saw4 && (!v_scales || q8_values)) || !output || !score || tokens <= 0 ||
        heads <= 0 || kv_heads <= 0 || dim != 256 || heads % kv_heads != 0 ||
        heads / kv_heads < 1 || heads / kv_heads > kHeadsPerKvMax || score_stride < kRecord ||
        (!at && pos < 0) || (at && max_keys <= 0) ||
        (!at && max_keys > 0 && ring <= 0 && int64_t(pos) + tokens > int64_t(max_keys))) {
        std::fprintf(stderr,
                     "herd::turbo3::attend_split_k_decode: unsupported shape or invalid arguments"
                     " (q=%d k=%d ks=%d v=%d vs=%d o=%d s=%d tok=%d heads=%d kv=%d dim=%d per=%d ss=%d"
                     " at=%d max_keys=%d codec=%d q8=%d)\n",
                     query != nullptr, k_codes != nullptr, k_scales != nullptr, v_blocks != nullptr,
                     v_scales != nullptr, output != nullptr, score != nullptr, tokens, heads, kv_heads, dim,
                     kv_heads > 0 ? heads / kv_heads : -1, score_stride, at != nullptr, max_keys,
                     int(eff), int(q8_values));
        std::abort();
    }
#if defined(__MUSA_BUILD__)
    if (hot_k && hot_v && is_saw4 && heads == kv_heads * 8 && !q8_values && window <= 0 && ring <= 0) {
        ov_launch_saw4_hot_tail_musa(query, k_codes, k_scales, v_blocks, v_scales,
                                     hot_k, hot_v, output, heads, kv_heads, pos, tokens,
                                     whole, scale, stream, score, score_stride, at, max_keys,
                                     exact_saw);
        return;
    }
#else
    (void) hot_k;
    (void) hot_v;
#endif
    ov_launch_split(query, k_codes, k_scales, v_blocks, output, heads, kv_heads, pos, tokens,
                    whole, scale, stream, q8_values, score, score_stride, at, max_keys, chunk, 0,
                    v_scales, eff, exact_saw, window, ring);
    ov_check("attend_split_k_decode");
}

void attend_selected_turbo3(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                            const uint8_t* v_blocks, const uint16_t* v_scales, KvCodec codec,
                            const int32_t* ids, const int32_t* counts, int capacity,
                            float* output, int heads, int kv_heads, int tokens, float scale,
                            float* score, size_t score_floats, void* stream,
                            int split_room_hint) {
    if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || heads / kv_heads > kHeadsPerKvMax ||
        capacity <= 0 || tokens <= 0 || score_floats < size_t(heads) * kRecord)
        throw std::invalid_argument("TurboQuant selected attention: invalid shape or insufficient scratch");
    const auto st = reinterpret_cast<hipStream_t>(stream);
#if defined(__MUSA_BUILD__)
    if (codec == KvCodec::kSaw4K4V && v_scales && heads == kv_heads * 8) {
#else
    if (codec == KvCodec::kSaw4K4V && v_scales && heads % kv_heads == 0 && heads / kv_heads <= 8) {
#endif
        (void)split_room_hint;
        const int eff_room = capacity;
        const int splits = int(std::min<size_t>(saw_splits(eff_room, kSkinnySplits), score_floats / heads / kRecord));
        const int stride = splits * kRecord;
        const int chunk = int(std::min<size_t>(tokens, score_floats / heads / stride));
        for (int first = 0; first < tokens; first += chunk) {
            const int n = std::min(chunk, tokens - first);
#if defined(__MUSA_BUILD__)
            if (ov_musa_qsa_cold_dp4a_enabled()) {
                ov_saw_selected<true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    ids, counts, capacity, score, heads, kv_heads, first, splits, stride, scale);
            } else
#endif
            {
                ov_saw_selected<false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                    ids, counts, capacity, score, heads, kv_heads, first, splits, stride, scale);
            }
            if (splits >= 32)
#if defined(__MUSA_BUILD__)
                ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
#else
                ov_saw_selected_merge<4><<<dim3(heads, n), 256, 0, st>>>(score, output, heads, stride, first, splits);
#endif
            else
#if defined(__MUSA_BUILD__)
                ov_saw_selected_merge<1><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
#else
                ov_saw_selected_merge<1><<<dim3(heads, n), 64, 0, st>>>(score, output, heads, stride, first, splits);
#endif
        }
        ov_check("attend_selected_turbo3");
        return;
    }
    const int splits = int(std::min<size_t>(ov_splits_for(capacity), score_floats / heads / kRecord));
    const int stride = splits * kRecord;
    const int split_width = (capacity + splits - 1) / splits;
    const int chunk = int(std::min<size_t>(tokens, score_floats / heads / stride));
    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        ov_split_selected<<<dim3(splits, kv_heads, n), 256, 0, st>>>(query, k_codes, k_scales,
            v_blocks, v_scales, int(codec), ids, counts, capacity, score,
            heads, kv_heads, stride, first, split_width, scale);
        ov_merge<<<dim3(heads, n), 256, 0, st>>>(score, output, heads, stride, first, splits, false);
    }
    ov_check("attend_selected_turbo3");
}

int saw_split_count(int room) { return saw_splits(room, kSkinnySplits); }

void attend_saw4_device(const Turbo3SeqsRow* rows, int slots, int width, int splits,
                        int kv_heads, float scale, void* stream) {
    ov_launch_saw_seqs(rows, slots, width, splits, kv_heads, scale, reinterpret_cast<hipStream_t>(stream));
    ov_check("attend_saw4_device");
}

void attend_seqs_turbo3(const Turbo3Seqs& seqs, int dim, int heads,
                        int kv_heads, float scale, void* stream) {
    if (seqs.n < 1 || seqs.n > Turbo3Seqs::kMax || heads <= 0 || kv_heads <= 0 ||
        dim != 256 || heads % kv_heads != 0 || heads / kv_heads < 1 ||
        heads / kv_heads > kHeadsPerKvMax) {
        std::fprintf(stderr, "herd::turbo3::attend_seqs_turbo3: unsupported shape or invalid arguments\n");
        std::abort();
    }
    int max_saw_splits = 0, saw_rows = 1;
    bool saw = heads == kv_heads * 8;
    for (int r = 0; r < seqs.n && saw; ++r) {
        const auto& row = seqs.row[r];
        if (row.tokens <= 0 || row.keys <= 0) continue;
        saw = row.codec == KvCodec::kSaw4K4V && row.keys > 128 && row.at && row.tokens <= 4 &&
              row.score_stride >= row.tokens * kRecord;
        if (!saw) break;
        saw_rows = std::max(saw_rows, row.tokens);
        max_saw_splits = std::max(max_saw_splits, saw_splits(row.max_room(),
                                                           row.score_stride / (row.tokens * kRecord)));
    }
    if (saw && max_saw_splits) {
        ov_launch_saw_seqs(seqs, seqs.n, saw_rows, max_saw_splits, kv_heads, scale,
                           reinterpret_cast<hipStream_t>(stream));
        ov_check("attend_seqs_turbo3 SAW4");
        return;
    }
    bool fast = seqs.n > 0;
    for (int r = 0; r < seqs.n && fast; ++r) {
        const Turbo3SeqsRow& row = seqs.row[r];
        if (row.tokens <= 0 || row.keys <= 0) continue;
        const KvCodec eff = ov_effective_codec(row.codec, row.k_turbo4);
        if ((row.keys > 4096 && eff != KvCodec::kSaw4K4V &&
             eff != KvCodec::kTurbo3V && eff != KvCodec::kTurbo4K3V) ||
            row.score_stride <= 0 || row.at == nullptr) fast = false;
    }
    if (fast) {
        for (int r = 0; r < seqs.n; ++r) {
            const Turbo3SeqsRow& row = seqs.row[r];
            if (row.tokens <= 0 || row.keys <= 0) continue;
            const KvCodec eff = ov_effective_codec(row.codec, row.k_turbo4);
            // BGEN verification adds a causal row without changing the target's
            // attention arithmetic. SAW4's skinny kernel packs the query and
            // partitions the keys differently from its multi-row kernel.
            if (eff == KvCodec::kSaw4K4V && row.tokens > 1) {
                // The public adapter accepts a single device position for the
                // whole sequence. Apply the causal offset on that same base.
                for (int t = 0; t < row.tokens; ++t) {
                    // Shift the query and output through `first`, not the
                    // device position pointer or its recorded graph argument.
                    const int room = t < 4 ? row.room(t) : row.keys;
                    ov_launch_split(row.q, row.k_codes, row.k_scales, row.v_blocks,
                                    row.out, heads, kv_heads, int64_t(room) - row.tokens,
                                    1, false, scale, stream, false, row.score,
                                    std::max(kRecord, row.score_stride / row.tokens),
                                    row.at, room, 0, t, row.v_scales, eff, false, row.window, row.ring);
                }
                continue;
            }
            ov_launch_split(row.q, row.k_codes, row.k_scales, row.v_blocks, row.out, heads,
                            kv_heads, int64_t(row.keys) - int64_t(row.tokens), row.tokens, false,
                            scale, stream, false, row.score, row.score_stride, row.at, row.keys,
                            0, 0, row.v_scales, eff, false, row.window, row.ring);
        }
        return;
    }
    int max_splits = 1, max_tokens = 1;
    for (int r = 0; r < seqs.n; ++r) {
        const Turbo3SeqsRow& row = seqs.row[r];
        const KvCodec eff = ov_effective_codec(row.codec, row.k_turbo4);
        const bool is_saw4 = (eff == KvCodec::kSaw4K4V);
        const bool is_turbo4 = (eff == KvCodec::kTurbo4K3V);
        if (!row.q || !row.out || !row.k_codes || (!is_turbo4 && !row.k_scales) || !row.v_blocks ||
            (is_saw4 && !row.v_scales) || row.tokens <= 0 || row.keys <= 0) {
            continue;   // an empty row of the batch is not an error
        }
        if (!row.score) {
            std::fprintf(stderr, "herd::turbo3::attend_seqs_turbo3: row %d needs its score records\n", r);
            std::abort();
        }
        const int splits = ov_splits_for(row.keys);
        if (splits > max_splits) max_splits = splits;
        if (row.tokens > max_tokens) max_tokens = row.tokens;
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    ov_split_seqs<<<dim3(unsigned(max_splits), unsigned(kv_heads) * unsigned(max_tokens),
                         unsigned(seqs.n)), dim3(256), 0, s>>>(seqs, heads, kv_heads, scale);
    ov_check("attend_seqs_turbo3");
    ov_merge_seqs<<<dim3(unsigned(heads), unsigned(max_tokens), unsigned(seqs.n)),
                    dim3(256), 0, s>>>(seqs, heads);
    ov_check("attend_seqs_turbo3");
}

#include "attention_overhaul_musa_tail.cuh"

}  // namespace herd::turbo3

#if defined(__MUSA_BUILD__)
namespace herd::saw4 {

void attend_saw4_hot_tail_musa(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                               const uint8_t* v_blocks, const uint16_t* v_scales,
                               const uint16_t* hot_k, const uint16_t* hot_v,
                               float* output, int heads, int kv_heads,
                               int64_t pos, int tokens, bool whole, float scale, void* stream,
                               float* score, int score_stride,
                               const long long* at, int max_keys, bool exact_saw,
                               const float* qg_gate, void* ph128_out,
                               bool* out_ph128_done) {
    herd::turbo3::ov_launch_saw4_hot_tail_musa(
        query, k_codes, k_scales, v_blocks, v_scales, hot_k, hot_v,
        output, heads, kv_heads, pos, tokens, whole, scale, stream,
        score, score_stride, at, max_keys, exact_saw,
        qg_gate, ph128_out, out_ph128_done);
}

void attend_saw4_selected_hot_tail_musa(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                                        const uint8_t* v_blocks, const uint16_t* v_scales,
                                        const uint16_t* hot_k, const uint16_t* hot_v,
                                        const int32_t* ids, const int32_t* counts, int capacity,
                                        int64_t total_pos, int total_rows, const long long* at,
                                        float* output, int heads, int kv_heads, int tokens, float scale,
                                        float* score, size_t score_floats, void* stream,
                                        const float* qg_gate, void* ph128_out,
                                        bool* out_ph128_done, int split_room_hint) {
    herd::turbo3::ov_launch_saw4_selected_hot_tail_musa(
        query, k_codes, k_scales, v_blocks, v_scales, hot_k, hot_v,
        ids, counts, capacity, total_pos, total_rows, at,
        output, heads, kv_heads, tokens, scale, score, score_floats, stream,
        qg_gate, ph128_out, out_ph128_done, split_room_hint);
}

}  // namespace herd::saw4
#endif
