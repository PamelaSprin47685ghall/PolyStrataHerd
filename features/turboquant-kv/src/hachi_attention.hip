#include "hachi_gpu.hpp"
#include "vmm_kv_plane.hpp"

#include <herd_gpu/runtime.hpp>
#if defined(__CUDACC__) && !defined(__HIPCC__)
#ifndef hipSetDevice
#define hipSetDevice cudaSetDevice
#endif
#define hipStreamPerThread cudaStreamPerThread
#define hipHostFree cudaFreeHost
#define hipHostMalloc(ptr, bytes, ...) cudaMallocHost(ptr, bytes)
using hipEvent_t = cudaEvent_t;
constexpr auto hipEventDisableTiming = cudaEventDisableTiming;
#define hipEventCreateWithFlags cudaEventCreateWithFlags
#define hipEventDestroy cudaEventDestroy
#define hipEventRecord cudaEventRecord
#define hipStreamWaitEvent cudaStreamWaitEvent
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace herd::hachi {

struct DecodeWorkspace {
    hipStream_t stream;
    void* data = nullptr;
    size_t capacity = 0;
};

namespace {

constexpr int kHeadDim = 256;
constexpr int kMaxRank = 256;
constexpr int kGramTile = 32;
constexpr int kChunkRows = 32;
constexpr int kSealSlabRows = 1536;
constexpr int kMaxObsQueries = 16;                 // observation-window cap (seal cost guard)
constexpr uint16_t kHalfNanBits = 0x7e00u;         // canonical quiet NaN sentinel
constexpr float kTurboUnit = 0.08838834764831845f; // 1 / sqrt(128)

struct DecodePartial {
    float weighted_v[kHeadDim];
    float max_score;
    float sum;
};

// Dedicated slices let independent capture/replay streams overlap without
// events or shared writes. The total budget holds across streams and devices.
constexpr size_t kDecodeWorkspaceSlots = 2;
// One fixed 4 MiB slice per stream keeps batched split records independent.
constexpr size_t kDecodePartialCapacity = (size_t(8) << 20) /
    (kDecodeWorkspaceSlots * sizeof(DecodePartial));
constexpr size_t kDecodeWorkspaceBytes = kDecodePartialCapacity * sizeof(DecodePartial);
constexpr int kMaxDecodeSplits = 256;
constexpr int kDecodeRowsPerSplit = 80;
#if (defined(__CUDACC__) && !defined(__HIPCC__)) || defined(__MUSA_BUILD__)
constexpr int kSharedQueryCells = 0;
#else
constexpr int kSharedQueryCells = 32 * kHeadDim;
#endif

__host__ __device__ constexpr int decode_record_cells(int dim) {
    return (dim + 5) & ~3;  // Numerator, peak, mass, padded to a 16-byte stride.
}

// Single-EB-head compact row strides per supported KV codec.
// All three codecs lay out physical heads contiguously within each row, so row `r`,
// head `kh` starts at `(r * kv_heads + kh) * stride` in every plane.
inline void eb_strides_for_codec(herd::turbo3::KvCodec codec,
                                 int& k_code_bytes, int& k_scale_u16,
                                 int& v_block_bytes, int& v_scale_u16) {
    if (codec == herd::turbo3::KvCodec::kSaw4K4V) {
        k_code_bytes = 128;
        k_scale_u16 = 2;
        v_block_bytes = 128;
        v_scale_u16 = 2;
    } else if (codec == herd::turbo3::KvCodec::kTurbo4K3V) {
        k_code_bytes = 132;  // 2 * 66 B Turbo4 blocks
        k_scale_u16 = 0;
        v_block_bytes = 100; // 2 * 50 B Turbo3 blocks
        v_scale_u16 = 0;
    } else {
        // kTurbo3V: Q8_0 K (256 B codes + 8 FP16 scales) + Turbo3 V (100 B).
        k_code_bytes = 256;
        k_scale_u16 = 8;
        v_block_bytes = 100;
        v_scale_u16 = 0;
    }
}

// Exact Turbo3/Turbo4 sign tables and Lloyd-Max codebooks (verbatim from attention_overhaul.hip).
__device__ __constant__ unsigned hc_sign1[4] = {
    0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u
};
__device__ __constant__ unsigned hc_sign2[4] = {
    0x16ACEE90u, 0x3F628FDCu, 0xB7A5357Au, 0xBEA56562u
};
__device__ __constant__ float hc_centroids3[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f,
     0.021663f,  0.066822f,  0.118786f,  0.190207f
};
__device__ __constant__ float hc_centroids4[16] = {
    -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
    -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
     0.010470113f,  0.031551077f,  0.053827894f,  0.078026885f,
     0.105005797f,  0.136559678f,  0.176638749f,  0.236085253f
};

inline void hip_require(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "herd::hachi::%s: HIP error: %s\n", what, hipGetErrorString(err));
        throw std::runtime_error(std::string("herd::hachi::") + what + ": " + hipGetErrorString(err));
    }
}

__device__ __forceinline__ float hc_signed(float x, const unsigned* signs, int i) {
    return ((signs[i >> 5] >> (i & 31)) & 1u) ? -x : x;
}

__device__ __forceinline__ int hc_s4_unpack_nib(unsigned nib) {
    return static_cast<int>(nib << 28) >> 28;
}

// Exact 128-pt Rademacher WHT sign tables, verbatim from saw4.hip
// (T_fwd = (1/sqrt(128)) * D_s2 * H_128 * D_s1 applies kSign1 first and
// kSign2 last; T_inv = T_fwd^T = (1/sqrt(128)) * D_s1 * H_128 * D_s2
// applies kSign2 first and kSign1 last).
__device__ __constant__ int8_t hc_kSign1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
__device__ __constant__ int8_t hc_kSign2[128] = {
  1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
  1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};

// Two independent 128-point Hadamards. The first five butterflies stay
// within logical waves, and the last two read the same immutable LDS stage.
__device__ __forceinline__ float hc_wht_butterflies(float x, float* scratch, int d) {
    for (int step = 1; step < 32; step <<= 1) {
        const float y = __shfl_xor(x, step, 32);
        x = (d & step) ? y - x : x + y;
    }
    scratch[d] = x;
    __syncthreads();
    const float lo = scratch[d & ~32], hi = scratch[d | 32];
    x = (d & 32) ? lo - hi : lo + hi;
    const int peer = d ^ 64;
    const float a = scratch[peer & ~32], b = scratch[peer | 32];
    const float y = (d & 32) ? a - b : a + b;
    return (d & 64) ? y - x : x + y;
}

__device__ __forceinline__ void hc_wht_double128(float* v, int tid, bool inverse) {
    const int lane = tid & 127;
    const float sign_in = inverse ? hc_kSign2[lane] : hc_kSign1[lane];
    const float sign_out = inverse ? hc_kSign1[lane] : hc_kSign2[lane];
    const float x = hc_wht_butterflies(v[tid] * sign_in, v, tid);
    __syncthreads();
    v[tid] = x * (kTurboUnit * sign_out);
    __syncthreads();
}

__global__ void hachi_wht_256_kernel(float* __restrict__ x, bool inverse) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float* p = x + int64_t(row) * kHeadDim;
    hc_wht_double128(p, tid, inverse);
}

__host__ __device__ constexpr int hc_rope_groups(int n_rot) { return (n_rot + 127) / 128; }

__device__ __forceinline__ float hc_unpack_rope(const uint8_t* codes, const uint16_t* scales,
                                               int row, int n_rot, int d) {
    const auto* x = codes + size_t(row) * rope_code_bytes(n_rot);
    const int code = d < (n_rot & ~127)
        ? hc_s4_unpack_nib((x[d / 2] >> ((d & 1) * 4)) & 15u)
        : int(int8_t(n_rot == 64 ? codes[factor_code_offset(row, n_rot, d)] : x[d - (n_rot & ~127) / 2]));
    return float(code) * __half2float(__ushort_as_half(scales[size_t(row) * hc_rope_groups(n_rot) + d / 128]));
}

__host__ __device__ constexpr bool hc_wht_k(int codec) {
    return codec != int(herd::turbo3::KvCodec::kTurbo3V);
}

// Per-physical-head FP16 scale of SAW-S4/v2 (G128 half-head groups, 2 scales per head
// per plane). v1 archives carried a single scale per head; the v2 layout is distinct
// (528 B/row) so a v1 archive can never be misread under v2.
__device__ __forceinline__ float hc_saw4_scale(const uint16_t* scales, int64_t row,
                                               int kv_heads, int kh, int d) {
    const int64_t base = (row * kv_heads + kh) * 2 + (d >> 7);
    return __half2float(*reinterpret_cast<const __half*>(scales + base));
}

__device__ __forceinline__ float hc_unpack_k(const int8_t* k_codes, const uint16_t* k_scales,
                                             int64_t row, int kv_heads, int kh, int d,
                                             int codec_id) {
    if (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V)) {
        const unsigned char* u = reinterpret_cast<const unsigned char*>(k_codes);
        const unsigned char byte = u[(row * kv_heads + kh) * 128 + (d >> 1)];
        const unsigned nib = (byte >> ((d & 1) << 2)) & 15u;
        return float(hc_s4_unpack_nib(nib)) * hc_saw4_scale(k_scales, row, kv_heads, kh, d);
    }
    if (codec_id == int(herd::turbo3::KvCodec::kTurbo4K3V)) {
        const int blocks_per_row = kv_heads * 2;
        const unsigned char* krow = reinterpret_cast<const unsigned char*>(k_codes) +
                                    row * int64_t(blocks_per_row) * 66;
        const int j = kh * 256 + d;
        const unsigned char* b = krow + (j >> 7) * 66;
        const int i = j & 127;
        const unsigned q = (b[2 + (i >> 1)] >> (4 * (i & 1))) & 15u;
        return __half2float(*reinterpret_cast<const __half*>(b)) * hc_centroids4[q];
    }
    // kTurbo3V: K is upstream Q8_0 (width int8 codes, width/32 FP16 scales).
    const int width = kv_heads * 256;
    const int8_t code = k_codes[row * int64_t(width) + int64_t(kh) * 256 + d];
    const float s = __half2float(*reinterpret_cast<const __half*>(
        k_scales + row * int64_t(kv_heads * 8) + int64_t(kh) * 8 + (d >> 5)));
    return float(code) * s;
}

__device__ __forceinline__ float hc_unpack_v(const unsigned char* v_blocks,
                                             const uint16_t* v_scales,
                                             int64_t row, int kv_heads, int kh, int d,
                                             int codec_id) {
    if (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V)) {
        const unsigned char byte = v_blocks[(row * kv_heads + kh) * 128 + (d >> 1)];
        const unsigned nib = (byte >> ((d & 1) << 2)) & 15u;
        return float(hc_s4_unpack_nib(nib)) * hc_saw4_scale(v_scales, row, kv_heads, kh, d);
    }
    // kTurbo3V and kTurbo4K3V: V is 50-byte Turbo3 blocks in the 128-pt rotated basis.
    const unsigned char* b = v_blocks + ((row * kv_heads + kh) * 2 + (d >> 7)) * 50;
    const int i = d & 127;
    const float norm = __half2float(*reinterpret_cast<const __half*>(b));
    const unsigned idx = ((b[2 + (i >> 2)] >> (2 * (i & 3))) & 3u) |
                         (((b[34 + (i >> 3)] >> (i & 7)) & 1u) << 2);
    return norm * hc_centroids3[idx];
}

__device__ __forceinline__ int64_t hc_visible(int64_t pos, int64_t delta, int capacity) {
    return pos >= int64_t(capacity) - delta ? int64_t(capacity) :
           pos <= -delta ? 0 : pos + delta;
}

// Block-wide sum over 256 threads. warp_buf needs >= 9 slots.
// The broadcast goes to slot 8, which no later call ever writes before its own first
// barrier: a thread that has entered the next call cannot overwrite the value a slow
// thread is still reading in slot 8 (the next call only writes slots 0..7 up front), so
// consecutive calls are race free without an extra closing barrier.
__device__ __forceinline__ float hc_block_sum256(float v, int d, float* warp_buf) {
#if defined(__MUSA_BUILD__)
    __shared__ float s_red[256];
    s_red[d] = v;
    __syncthreads();
    if (d < 16) {
        float s0 = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s0 += s_red[d + (k << 4)];
        s_red[d] = s0;
    }
    __syncthreads();
    if (d == 0) {
        float s0 = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s0 += s_red[k];
        warp_buf[8] = s0;
    }
    __syncthreads();
    return warp_buf[8];
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if ((d & 31) == 0) warp_buf[d >> 5] = v;
    __syncthreads();
    if (d == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += warp_buf[w];
        warp_buf[8] = s;
    }
    __syncthreads();
    return warp_buf[8];
#endif
}

__device__ __forceinline__ float hc_block_max256(float v, int d, float* warp_buf) {
#if defined(__MUSA_BUILD__)
    __shared__ float s_red[256];
    s_red[d] = v;
    __syncthreads();
    if (d < 16) {
        float m0 = s_red[d];
#pragma unroll
        for (int k = 1; k < 16; ++k) m0 = fmaxf(m0, s_red[d + (k << 4)]);
        s_red[d] = m0;
    }
    __syncthreads();
    if (d == 0) {
        float m0 = s_red[0];
#pragma unroll
        for (int k = 1; k < 16; ++k) m0 = fmaxf(m0, s_red[k]);
        warp_buf[8] = m0;
    }
    __syncthreads();
    return warp_buf[8];
#else
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    if ((d & 31) == 0) warp_buf[d >> 5] = v;
    __syncthreads();
    if (d == 0) {
        float s = warp_buf[0];
        for (int w = 1; w < 8; ++w) s = fmaxf(s, warp_buf[w]);
        warp_buf[8] = s;
    }
    __syncthreads();
    return warp_buf[8];
#endif
}

// ============================================================================
// Seal kernels: centered streaming Gram (G_K, G_V), EB scoring, projection
// ============================================================================

// Decode each slab just once per plane. A constant reference row shifts the
// moments before accumulation to avoid subtracting two large raw moments.
constexpr unsigned kSealBatch = 10;
constexpr unsigned kSealJobs = 2 * kSealBatch;
struct SealSource { const int8_t* k; const uint16_t* ks; const unsigned char* v; const uint16_t* vs; };
struct GramBatch {
    SealSource source[kSealBatch];
    float* mean[kSealJobs];
    float* energy[kSealJobs];
    size_t stride;
};

__global__ void hachi_stage_gram(float* out, const float* anchor, int kv_heads, int first_head,
                                 int sink, int n_rot, int codec, bool value, GramBatch batch) {
    const int job = blockIdx.y, head = first_head + blockIdx.z;
    const auto [k_codes, k_scales, v_codes, v_scales] = batch.source[job];
    const int at = blockIdx.z * gridDim.y + job;
    const size_t offset = at * batch.stride;
    out += offset;
    if (anchor) anchor += offset;
    float* const eb_energy = batch.energy[at];
    const int i = blockIdx.x, d = threadIdx.x;
    float x = value ? hc_unpack_v(v_codes, v_scales, sink + int64_t(i), kv_heads, head, d, codec) :
                      hc_unpack_k(k_codes, k_scales, sink + int64_t(i), kv_heads, head, d, codec);
    if (eb_energy) {
        const float k = hc_unpack_k(k_codes, k_scales, sink + int64_t(i), kv_heads, head, d, codec);
        __shared__ float sums[9];
        const float energy = hc_block_sum256(k * k + 0.25f * x * x, d, sums);
        if (d == 0) eb_energy[i] = energy;
    }
    if (!value && n_rot && hc_wht_k(codec)) {
        __shared__ float stage[kHeadDim];
        x = hc_wht_butterflies(x * hc_kSign2[d % 128], stage, d) * (kTurboUnit * hc_kSign1[d % 128]);
    }
    const int c = (d + kHeadDim - n_rot) % kHeadDim;
    out[size_t(i) * kHeadDim + c] = anchor ? x - anchor[c] : x;
}

// Tiled A^T A and first moments share the decoded slab and the same fixed
// partition order. One auxiliary tile sums all columns, even K's omitted
// prefix, so nonfinite inputs cannot slip past the Gram validation.
__global__ void hachi_gram_moments(const float* __restrict__ slab,
                                   float* __restrict__ gram, float* __restrict__ sums,
                                   int rows, int dim, bool add, int parts, size_t stride = 0) {
    const int part = blockIdx.z % parts;
    const size_t offset = (blockIdx.z / parts) * stride;
    slab += offset; gram += offset; sums += offset;
    const int first = rows * part / parts, end = rows * (part + 1) / parts;
    const int tx = blockIdx.x, ty = blockIdx.y, t = threadIdx.x;
    if (tx == (dim + kGramTile - 1) / kGramTile) {
        if (ty != 0) return;
        float x = 0.0f;
        for (int i = first; i < end; ++i) x += slab[i * kHeadDim + t];
        const int offset = part * kHeadDim + t;
        sums[offset] = x + (add ? sums[offset] : 0.0f);
        return;
    }
    if (ty > tx) return;
    constexpr int cols = kGramTile, depth = 16, lanes = 16, outputs = cols / lanes;
    const int lr = t / lanes, lc = t % lanes;
    const int row0 = ty * cols + lr, col0 = tx * cols + lc;
    gram += size_t(part) * dim * dim;
    __shared__ float ar[depth][cols + 1], ac[depth][cols + 1];
    float acc[outputs][outputs]{};
    for (int base = first; base < end; base += depth) {
        const int n = min(end - base, depth);
        for (int i = t; i < depth * cols; i += 256) {
            const int r = i / cols, c = i % cols;
            const float* row = slab + size_t(base + r) * kHeadDim;
            ar[r][c] = r < n && ty * cols + c < dim ? row[ty * cols + c] : 0.0f;
            ac[r][c] = tx == ty ? ar[r][c] : r < n && tx * cols + c < dim ? row[tx * cols + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < depth; ++r) {
            #pragma unroll
            for (int i = 0; i < outputs; ++i) {
                const float a = ar[r][lr + lanes*i];
                #pragma unroll
                for (int j = 0; j < outputs; ++j)
                    acc[i][j] = fmaf(a, ac[r][lc + lanes*j], acc[i][j]);
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < outputs; ++i) for (int j = 0; j < outputs; ++j) {
        const int r = row0 + lanes*i, c = col0 + lanes*j;
        if (r < dim && c < dim) {
            const float a = acc[i][j] + (add ? gram[r * dim + c] : 0.0f);
            gram[r * dim + c] = a;
            if (tx != ty) gram[c * dim + r] = a;
        }
    }
}

__global__ void hachi_center_gram(float* gram, const float* sums, const float* anchor,
                                   int dim, int parts, int rows, GramBatch batch) {
    const size_t offset = blockIdx.z * batch.stride;
    gram += offset; sums += offset; anchor += offset;
    float* const mean = batch.mean[blockIdx.z];
    const int d = threadIdx.x;
    __shared__ float avg[kHeadDim];
    float x = 0.0f;
    for (int p = 0; p < parts; ++p) x += sums[p * kHeadDim + d];
    avg[d] = x / float(rows);
    if (blockIdx.x == 0) mean[d] = avg[d] + anchor[d];
    __syncthreads();
    if (d < dim) for (int c = blockIdx.x; c < dim; c += gridDim.x) {
        const int i = c * dim + d, cells = dim * dim;
        float v = gram[i];
        for (int p = 1; p < parts; ++p) v += gram[p * cells + i];
        gram[i] = fmaf(-x, avg[c], v);
    }
}

// Computes per-row energy score ||k_i||_2^2 + 0.25 * ||v_i||_2^2 for EB head
// over [sink, sink + mid_len). Fallback path when no observation queries are given.
__global__ void hachi_eb_energy_kernel(const int8_t* __restrict__ k_codes,
                                       const uint16_t* __restrict__ k_scales,
                                       const unsigned char* __restrict__ v_blocks,
                                       const uint16_t* __restrict__ v_scales,
                                       float* __restrict__ scores,
                                       int kv_heads, int eb_head, int sink, int mid_len,
                                       int codec_id) {
    const int i = blockIdx.x;
    if (i >= mid_len) return;
    const int d = threadIdx.x;
    const int64_t phys = int64_t(sink) + i;

    const float kv = hc_unpack_k(k_codes, k_scales, phys, kv_heads, eb_head, d, codec_id);
    const float vv = hc_unpack_v(v_blocks, v_scales, phys, kv_heads, eb_head, d, codec_id);
    __shared__ float warp_buf[9];
    const float e = hc_block_sum256(kv * kv + 0.25f * vv * vv, d, warp_buf);
    if (d == 0) scores[i] = e;
}

struct EbBatch {
    SealSource source[kSealBatch];
    const float* query[kSealBatch];
    float* score[kSealJobs];
    int start[kSealBatch];
    size_t stride;
    int layers;
    int sink, mid;
    float* logits;
};

constexpr int kEbTiles = 64;
constexpr int kEbRowsPerBlock = 8;

struct EbStats {
    float max;
    float sum;
};

__device__ EbStats eb_merge(EbStats a, EbStats b) {
    if (a.sum == 0.0f) return b;
    if (b.sum == 0.0f) return a;
    const float max = fmaxf(a.max, b.max);
    return {max, a.sum * expf(a.max - max) + b.sum * expf(b.max - max)};
}

__device__ int eb_causal_limit(int start, int w, int end) {
    const int64_t visible = int64_t(start) + w + 1;
    return int(visible < end ? visible : end);
}

__device__ __forceinline__ float hc_sum32(float v) {
#if defined(__MUSA_BUILD__)
    __shared__ volatile float s[256];
    const int tid = threadIdx.x;
    const int base = tid & ~31;
    s[tid] = v;
    __syncwarp();
    float sum = s[base];
    #pragma unroll
    for (int i = 1; i < 32; ++i) sum += s[base + i];
    __syncwarp();
    return sum;
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
#endif
}

// Pass 1: one wave owns a key and reuses the decoded K across its GQA
// group. Tiles and waves merge in a fixed order on every reseal.
// SAW's eight wave-strided components draw from just two FP16 scales.
// Fetch both once without changing the decoded FP32 values or dot order.
template <bool Saw>
__device__ __forceinline__ void load_eb_key(const int8_t* codes, const uint16_t* scales,
                                            int row, int heads, int head, int lane, int codec,
                                            float (&k)[8]) {
    if constexpr (Saw) {
        const auto location = int64_t(row) * heads + head;
        const auto* src = reinterpret_cast<const uint8_t*>(codes) + location * 128 + (lane >> 1);
        const auto* s = reinterpret_cast<const __half*>(scales) + location * 2;
        const float lo = __half2float(s[0]), hi = __half2float(s[1]);
        const int shift = (lane & 1) * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            k[j] = float(hc_s4_unpack_nib((src[j * 16] >> shift) & 15u)) * (j < 4 ? lo : hi);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            k[j] = hc_unpack_k(codes, scales, row, heads, head, j * 32 + lane, codec);
    }
}

template <int HeadsPerTile, bool Saw = false>
__global__ __launch_bounds__(256, 2) void hachi_eb_tile_stats(const float* obs_q, int obs_start,
                                    const int8_t* k_codes, const uint16_t* k_scales,
                                    EbStats* partials, int heads, int kv_heads, int eb_head,
                                    int seal_end, float scale, int codec_id, EbBatch batch, int head_tiles) {
    const int at = blockIdx.z / head_tiles, job = at % batch.layers;
    eb_head += at / batch.layers;
    obs_q = batch.query[job]; obs_start = batch.start[job];
    k_codes = batch.source[job].k; k_scales = batch.source[job].ks;
    partials += at * batch.stride;
    const int w = blockIdx.x, tile = blockIdx.y;
    const int d = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int hpb = heads / kv_heads;
    const int h0 = (blockIdx.z % head_tiles) * HeadsPerTile;
    const int r_limit = eb_causal_limit(obs_start, w, seal_end);
    const int first = int(int64_t(r_limit) * tile / kEbTiles);
    const int end = int(int64_t(r_limit) * (tile + 1) / kEbTiles);
    const float* query = obs_q + (int64_t(w) * heads + eb_head * hpb + h0) * kHeadDim;
    float q[HeadsPerTile][8];
    EbStats stats[HeadsPerTile];
    #pragma unroll
    for (int h = 0; h < HeadsPerTile; ++h) {
        stats[h] = {-INFINITY, 0.0f};
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[h][j] = query[h * kHeadDim + j * 32 + d];
    }
    for (int r = first + wave; r < end; r += kEbRowsPerBlock) {
        float dot[HeadsPerTile]{}, k[8];
        load_eb_key<Saw>(k_codes, k_scales, r, kv_heads, eb_head, d, codec_id, k);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int h = 0; h < HeadsPerTile; ++h) dot[h] = fmaf(q[h][j], k[j], dot[h]);
        }
        #pragma unroll
        for (int h = 0; h < HeadsPerTile; ++h) {
            const float score = hc_sum32(dot[h]) * scale;
            if (d == 0) {
                stats[h] = isfinite(score) && isfinite(stats[h].sum)
                    ? eb_merge(stats[h], {score, 1.0f}) : EbStats{NAN, NAN};
                const int i = r - batch.sink;
                if (batch.logits && unsigned(i) < unsigned(batch.mid))
                    batch.logits[((size_t(at) * gridDim.x + w) * hpb + h0 + h) * batch.mid + i] = score;
            }
        }
    }
    __shared__ EbStats waves[kEbRowsPerBlock][HeadsPerTile];
    if (d == 0) for (int h = 0; h < HeadsPerTile; ++h) waves[wave][h] = stats[h];
    __syncthreads();
    if (threadIdx.x < HeadsPerTile) {
        const int h = threadIdx.x;
        EbStats total{-INFINITY, 0.0f};
        for (int i = 0; i < kEbRowsPerBlock; ++i) total = eb_merge(total, waves[i][h]);
        partials[(size_t(w) * kEbTiles + tile) * hpb + h0 + h] = total;
    }
}

// Pass 1b: merge tile-local denominators in a common softmax frame.
__global__ void hachi_eb_merge_stats(const EbStats* partials, EbStats* stats, int hpb, size_t stride) {
    const size_t offset = (blockIdx.z * gridDim.y + blockIdx.y) * stride;
    partials += offset; stats += offset;
    const int w = blockIdx.x;
    for (int h = threadIdx.x; h < hpb; h += blockDim.x) {
        EbStats total{-INFINITY, 0.0f};
        for (int tile = 0; tile < kEbTiles; ++tile)
            total = eb_merge(total, partials[(size_t(w) * kEbTiles + tile) * hpb + h]);
        // A non-finite tile must remain invalid even if fmax ignores NaN.
        if (!isfinite(total.sum)) total = {NAN, NAN};
        stats[size_t(w) * hpb + h] = total;
    }
}

// One wave owns a middle row. Decode its key once, then accumulate
// observations in their original order (after maximizing over GQA heads).
template <bool Saw>
#if defined(__MUSA_BUILD__)
__global__ __launch_bounds__(256, 4)
#else
__global__ __launch_bounds__(256, 2)
#endif
void hachi_eb_scores(const float* obs_q, int obs_start,
                                         const int8_t* k_codes, const uint16_t* k_scales,
                                         const EbStats* stats, float* scores,
                                         int heads, int kv_heads, int eb_head, int obs_n,
                                         int sink, int mid_len, int seal_end,
                                         float scale, int codec_id, EbBatch batch) {
    const int job = blockIdx.y, at = blockIdx.z * gridDim.y + job;
    eb_head += blockIdx.z;
    obs_q = batch.query[job]; obs_start = batch.start[job];
    k_codes = batch.source[job].k; k_scales = batch.source[job].ks;
    stats += at * batch.stride; scores = batch.score[at];
    const int d = threadIdx.x & 31;
    const int i = blockIdx.x * kEbRowsPerBlock + (threadIdx.x >> 5);
    if (i >= mid_len) return;
    const int hpb = heads / kv_heads;
    float k[8], sum = 0.0f;
    if (sink + i < eb_causal_limit(obs_start, obs_n - 1, seal_end))
        load_eb_key<Saw>(k_codes, k_scales, sink + i, kv_heads, eb_head, d, codec_id, k);
    for (int w = 0; w < obs_n; ++w) {
        if (sink + i >= eb_causal_limit(obs_start, w, seal_end)) continue;
        const float* query = obs_q + (int64_t(w) * heads + eb_head * hpb) * kHeadDim;
        float best = 0.0f;
#if defined(__MUSA_BUILD__)
        #pragma unroll 1
#else
        #pragma unroll 2
#endif
        for (int h = 0; h < hpb; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                dot = fmaf(query[h * kHeadDim + j * 32 + d], k[j], dot);
            const float score = hc_sum32(dot) * scale;
            if (d == 0) {
                const EbStats total = stats[size_t(w) * hpb + h];
                if (!isfinite(total.sum) || !isfinite(score)) best = NAN;
                else if (total.sum > 0.0f && isfinite(best))
                    best = fmaxf(best, expf(score - total.max) / total.sum);
            }
        }
        if (d == 0) sum += best;
    }
    if (d == 0) scores[i] = sum;
}

// Read scores already evaluated by the tile walk. Each lane scores one
// row and consumes observations and GQA maxima in the original order.
#if defined(__MUSA_BUILD__)
__global__ __launch_bounds__(256, 4)
#else
__global__ __launch_bounds__(256, 2)
#endif
void hachi_eb_reuse_scores(const EbStats* stats, int heads_per_kv, int obs_n,
                                       int seal_end, EbBatch batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch.mid) return;
    const int job = blockIdx.y, at = blockIdx.z * gridDim.y + job;
    stats += at * batch.stride;
    const float* logits = batch.logits + size_t(at) * obs_n * heads_per_kv * batch.mid + i;
    float sum = 0.0f;
    for (int w = 0; w < obs_n && batch.sink + i < seal_end; ++w) {
        if (batch.sink + i >= eb_causal_limit(batch.start[job], w, seal_end)) continue;
        float best = 0.0f;
        for (int h = 0; h < heads_per_kv; ++h) {
            const int j = w * heads_per_kv + h;
            const float score = logits[size_t(j) * batch.mid];
            const EbStats total = stats[j];
            if (!isfinite(total.sum) || !isfinite(score)) best = NAN;
            else if (total.sum > 0.0f && isfinite(best))
                best = fmaxf(best, expf(score - total.max) / total.sum);
        }
        sum += best;
    }
    batch.score[at][i] = sum;
}

// Whitened factors A = (X - mu) * V / col_scale, with B = V * col_scale.
// Each row uses one symmetric INT8 scale; the positional K prefix is separate.
__device__ void hc_store_factors(float x, int d, int rank, int row, int8_t* codes,
                                  uint16_t* scales, float* scratch) {
    const bool bad = hc_block_sum256(isfinite(x) ? 0.0f : 1.0f, d, scratch) > 0.0f;
    const float peak = hc_block_max256(isfinite(x) ? fabsf(x) : 0.0f, d, scratch);
    const __half scale = __float2half_rn(peak == 0.0f ? 1.0f :
        fminf(65504.0f, fmaxf(0x1p-24f, peak / 127.0f)));
    if (d == 0) scales[row] = bad ? kHalfNanBits : __half_as_ushort(scale);
    if (d < rank) codes[factor_code_offset(row, rank, d)] = bad ? 0 :
        int8_t(fminf(127.0f, fmaxf(-127.0f, rintf(x / __half2float(scale)))));
}

__global__ void hachi_project_kernel(const int8_t* __restrict__ k_codes,
                                     const uint16_t* __restrict__ k_scales,
                                     const unsigned char* __restrict__ v_blocks,
                                     const uint16_t* __restrict__ v_scales,
                                     const float* __restrict__ vk, const float* __restrict__ vv,
                                     const float* __restrict__ mu_k, const float* __restrict__ mu_v,
                                     const float* __restrict__ cs_k, const float* __restrict__ cs_v,
                                     int8_t* __restrict__ ak_q, uint16_t* __restrict__ ak_scale,
                                     int8_t* __restrict__ av_q, uint16_t* __restrict__ av_scale,
                                     uint8_t* __restrict__ rope_codes, uint16_t* __restrict__ rope_scales,
                                     int kv_heads, int head, int sink,
                                     int rank_k, int rank_v, int codec, int n_rot) {
    const int i = blockIdx.x, d = threadIdx.x;
    const int64_t phys = int64_t(sink) + i;
    const bool saw = codec == int(herd::turbo3::KvCodec::kSaw4K4V);
    const bool inverse = n_rot && !(n_rot == kHeadDim && saw) && hc_wht_k(codec);
    __shared__ float k[kHeadDim], v[kHeadDim], scratch[9];
    if (rank_k || (n_rot && (!saw || n_rot % 128)))
        k[d] = hc_unpack_k(k_codes, k_scales, phys, kv_heads, head, d, codec);
    v[d] = hc_unpack_v(v_blocks, v_scales, phys, kv_heads, head, d, codec) - mu_v[d];
    __syncthreads();
    if (inverse) hc_wht_double128(k, d, true);

    if (n_rot) {
        const int groups = hc_rope_groups(n_rot), slot_group = d / 128, lane = d % 128;
        const int64_t slot = phys * kv_heads + head;
        const int n = min(max(n_rot - slot_group * 128, 0), 128);
        __shared__ float peaks[8];
        if (!(saw && n == 128) && n > 0) {
            float peak = lane < n ? fabsf(k[d]) : 0.0f;
            for (int x = 16; x; x >>= 1) peak = fmaxf(peak, __shfl_xor(peak, x, 32));
            if ((lane & 31) == 0) peaks[d / 32] = peak;
        }
        __syncthreads();
        if (d < n_rot) {
            uint8_t* dst = rope_codes + size_t(i) * rope_code_bytes(n_rot);
            uint16_t* dst_scale = rope_scales + size_t(i) * groups + slot_group;
            if (saw && n == 128) {
                if (!(d & 1)) dst[d / 2] = uint8_t(k_codes[slot * 128 + d / 2]);
                if (lane == 0) *dst_scale = k_scales[slot * 2 + slot_group];
            } else {
                float peak = 0.0f;
                for (int w = 0; w < 4; ++w) peak = fmaxf(peak, peaks[slot_group * 4 + w]);
                const float limit = n == 128 ? 7.0f : 127.0f;
                const __half sc = __float2half_rn(peak == 0.0f ? 1.0f :
                    fminf(65504.0f, fmaxf(0x1p-24f, peak / limit)));
                if (lane == 0) *dst_scale = __half_as_ushort(sc);
                const float inv = 1.0f / __half2float(sc);
                const auto quant = [&](float x) {
                    return int(fminf(limit, fmaxf(-limit, rintf(x * inv))));
                };
                if (n_rot == 64) rope_codes[factor_code_offset(i, n_rot, d)] = uint8_t(quant(k[d]));
                else if (n != 128) dst[slot_group * 64 + lane] = uint8_t(quant(k[d]));
                else if (!(d & 1))
                    dst[d / 2] = uint8_t((quant(k[d]) & 15) | ((quant(k[d + 1]) & 15) << 4));
            }
        }
    }
    if (rank_k) {
        if (d >= n_rot) k[d] -= mu_k[d - n_rot];
        __syncthreads();
        float dot = 0.0f;
        if (d < rank_k && cs_k[d] > 0.0f) {
            for (int c = n_rot; c < kHeadDim; ++c) dot = fmaf(k[c], vk[(c - n_rot) * rank_k + d], dot);
            dot /= cs_k[d] * cs_k[d];
        }
        hc_store_factors(dot, d, rank_k, i, ak_q, ak_scale, scratch);
    }
    float dot = 0.0f;
    if (d < rank_v && cs_v[d] > 0.0f) {
        for (int c = 0; c < kHeadDim; ++c) dot = fmaf(v[c], vv[c * rank_v + d], dot);
        dot /= cs_v[d] * cs_v[d];
    }
    hc_store_factors(dot, d, rank_v, i, av_q, av_scale, scratch);
}

// Four rows share both basis loads. Keep WHT and projection in the same CTA,
// and reduce the K/V quantizers together before storing the factor panels.
template <int RankK>
__global__ void hachi_project_saw64(const int8_t* kc, const uint16_t* ks,
                                    const unsigned char* vc, const uint16_t* vs,
                                    const float* bk, const float* bv,
                                    const float* mk, const float* mv,
                                    const float* csk, const float* csv,
                                    int8_t* ak, uint16_t* aks, int8_t* av, uint16_t* avs,
                                    uint8_t* rope, uint16_t* rs, int head, int sink, int rows) {
    constexpr int batch = 4, rot = 64, rv = 96;
    struct Peaks { float k, v, r; };
    __shared__ float keys[batch][kHeadDim], vals[batch][kHeadDim];
    __shared__ Peaks peaks[batch][8];
    const int d = threadIdx.x, first = blockIdx.x * batch;
    const int lane = d & 31, wave = d / 32;
    float k[batch];
    #pragma unroll
    for (int j = 0; j < batch; ++j) {
        const int64_t row = sink + int64_t(min(first + j, rows - 1));
        float x = hc_unpack_k(kc, ks, row, 2, head, d, int(herd::turbo3::KvCodec::kSaw4K4V)) * hc_kSign2[d % 128];
        #pragma unroll
        for (int s = 1; s < 32; s *= 2) {
            const float y = __shfl_xor(x, s, 32);
            x = (d & s) ? y - x : x + y;
        }
        keys[j][d] = x;
        vals[j][d] = hc_unpack_v(vc, vs, row, 2, head, d, int(herd::turbo3::KvCodec::kSaw4K4V)) - mv[d];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < batch; ++j) {
        const int p = d ^ 64;
        const float a = keys[j][d & ~32], b = keys[j][d | 32];
        const float c = keys[j][p & ~32], e = keys[j][p | 32];
        const float x = (d & 32) ? a - b : a + b;
        const float y = (d & 32) ? c - e : c + e;
        k[j] = ((d & 64) ? y - x : x + y) * (kTurboUnit * hc_kSign1[d % 128]);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < batch; ++j) if (d >= rot) keys[j][d] = k[j] - mk[d - rot];
    __syncthreads();
    float pk[batch]{}, pv[batch]{};
    if (d < RankK && csk[d] > 0) {
        for (int i = rot; i < kHeadDim; ++i) {
            const float b = bk[(i - rot) * RankK + d];
            #pragma unroll
            for (int j = 0; j < batch; ++j) pk[j] = fmaf(keys[j][i], b, pk[j]);
        }
        const float ss = csk[d] * csk[d];
        for (float& x : pk) x /= ss;
    }
    if (d < rv && csv[d] > 0) {
        for (int i = 0; i < kHeadDim; ++i) {
            const float b = bv[i * rv + d];
            #pragma unroll
            for (int j = 0; j < batch; ++j) pv[j] = fmaf(vals[j][i], b, pv[j]);
        }
        const float ss = csv[d] * csv[d];
        for (float& x : pv) x /= ss;
    }
    #pragma unroll
    for (int j = 0; j < batch; ++j) {
        Peaks p{isfinite(pk[j]) ? fabsf(pk[j]) : INFINITY,
                isfinite(pv[j]) ? fabsf(pv[j]) : INFINITY, d < rot ? fabsf(k[j]) : 0.0f};
        for (int s = 16; s; s >>= 1) {
            p.k = fmaxf(p.k, __shfl_xor(p.k, s, 32));
            p.v = fmaxf(p.v, __shfl_xor(p.v, s, 32));
            p.r = fmaxf(p.r, __shfl_xor(p.r, s, 32));
        }
        if (!lane) peaks[j][wave] = p;
    }
    __syncthreads();
    const auto quantize = [&](float x, float peak, int row, int rank, auto* codes, uint16_t* scales) {
        const bool bad = !isfinite(peak);
        const __half step = __float2half_rn(peak == 0.f ? 1.f : fminf(65504.f, fmaxf(0x1p-24f, peak / 127.f)));
        if (!d) scales[row] = bad ? kHalfNanBits : __half_as_ushort(step);
        if (d < rank) codes[factor_code_offset(row, rank, d)] = bad ? 0 :
            int8_t(fminf(127.f, fmaxf(-127.f, rintf(x / __half2float(step)))));
    };
    #pragma unroll
    for (int j = 0; j < batch; ++j) if (first + j < rows) {
        Peaks p = peaks[j][0];
        #pragma unroll
        for (int w = 1; w < 3; ++w) {
            p.k = fmaxf(p.k, peaks[j][w].k);
            p.v = fmaxf(p.v, peaks[j][w].v);
        }
        p.r = fmaxf(p.r, peaks[j][1].r);
        quantize(pk[j], p.k, first + j, RankK, ak, aks);
        quantize(pv[j], p.v, first + j, rv, av, avs);
        const __half step = __float2half_rn(p.r == 0.f ? 1.f : fminf(65504.f, fmaxf(0x1p-24f, p.r / 127.f)));
        if (!d) rs[first + j] = __half_as_ushort(step);
        if (d < rot) rope[factor_code_offset(first + j, rot, d)] = uint8_t(int8_t(fminf(127.f,
            fmaxf(-127.f, rintf(k[j] * (1.f / __half2float(step)))))));
    }
}

// Physically gathers ONLY the `eb_kept` selected rows of the single `eb_head` from the
// original KV planes into compact self-contained arrays inside LayerState, allowing the
// caller to VMM hole-punch [sink, seal_end - recent) on the original KV planes.
__global__ void hachi_gather_eb_kernel(const int8_t* __restrict__ k_codes,
                                       const uint16_t* __restrict__ k_scales,
                                       const unsigned char* __restrict__ v_blocks,
                                       const uint16_t* __restrict__ v_scales,
                                       const int32_t* __restrict__ eb_rows,
                                       uint8_t* __restrict__ dst_k_codes,
                                       uint16_t* __restrict__ dst_k_scales,
                                       uint8_t* __restrict__ dst_v_blocks,
                                       uint16_t* __restrict__ dst_v_scales,
                                       int kv_heads, int eb_head, int eb_kept,
                                       int k_code_stride, int k_scale_stride,
                                       int v_block_stride, int v_scale_stride) {
    const int j = blockIdx.x;
    if (j >= eb_kept) return;
    const int tid = threadIdx.x;
    const int row = eb_rows[j];
    const int64_t head_slot = row * int64_t(kv_heads) + int64_t(eb_head);

    const uint8_t* src_kc = reinterpret_cast<const uint8_t*>(k_codes) +
                            head_slot * int64_t(k_code_stride);
    if (tid < k_code_stride) {
        dst_k_codes[int64_t(j) * int64_t(k_code_stride) + tid] = src_kc[tid];
    }
    if (k_scale_stride > 0 && tid < k_scale_stride) {
        dst_k_scales[int64_t(j) * int64_t(k_scale_stride) + tid] =
            k_scales[head_slot * int64_t(k_scale_stride) + tid];
    }
    const uint8_t* src_vb = v_blocks + head_slot * int64_t(v_block_stride);
    if (tid < v_block_stride) {
        dst_v_blocks[int64_t(j) * int64_t(v_block_stride) + tid] = src_vb[tid];
    }
    if (v_scale_stride > 0 && tid < v_scale_stride) {
        dst_v_scales[int64_t(j) * int64_t(v_scale_stride) + tid] =
            v_scales[head_slot * int64_t(v_scale_stride) + tid];
    }
}

// ============================================================================
constexpr int kOversample = 16;
#if defined(__MUSA_BUILD__)
// MUSA mp_21 caps static + dynamic SMEM at 28,672 B per CTA (hachi_cholesky:
// 1,024 B static + n*n*4 dynamic <= 26,624 B at n=80; larger n uses global backing).
constexpr int kRitzLds = 80;
#elif defined(__CUDACC__) && !defined(__HIPCC__)
constexpr int kRitzLds = 110;
#else
constexpr int kRitzLds = 112;
#endif

__global__ void hachi_seed(float* q, int cells, size_t stride) {
    q += blockIdx.z * stride;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(cells)) return;
    unsigned x = i + 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    q[i] = float(int(x >> 8) - (1 << 23)) * 0x1p-23f;
}

// Column-major GEMM, one 32x32 output tile per CTA. The shift in a power
// step preserves the eigenspaces and keeps even exactly deficient panels
// well-conditioned enough for Cholesky-QR.
template <bool TransA, bool Shift = false>
__global__ void hachi_panel_gemm(const float* a, const float* b, float* out,
                                 int m, int n, int k, const float* shift, size_t stride = 0) {
    const size_t offset = blockIdx.z * stride;
    a += offset; b += offset; out += offset;
    if constexpr (Shift) shift += offset;
    constexpr int tile = 32, depth = 8;
    __shared__ float as[depth][tile + 1], bs[depth][tile + 1];
    const int t = threadIdx.x, x = t & 15, y = t >> 4;
    const int row = blockIdx.x * tile + x, col = blockIdx.y * tile + y;
    float acc[2][2]{};
    for (int base = 0; base < k; base += depth) {
        const int d = t >> 5, l = t & 31;
        const int ar = blockIdx.x * tile + l, bc = blockIdx.y * tile + l;
        const int inner = base + d;
        as[d][l] = ar < m && inner < k ? a[TransA ? ar * k + inner : inner * m + ar] : 0;
        bs[d][l] = bc < n && inner < k ? b[bc * k + inner] : 0;
        __syncthreads();
        #pragma unroll
        for (int z = 0; z < depth; ++z)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[j][i] = fmaf(as[z][x + i * 16], bs[z][y + j * 16], acc[j][i]);
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
        const int r = row + i * 16, c = col + j * 16;
        if (r < m && c < n) {
            float v = acc[j][i];
            if constexpr (Shift) v = fmaf(*shift, b[c * k + r], v);
            out[c * m + r] = v;
        }
    }
}

// In-place Cholesky factorization (rank-one trailing updates).
__global__ void hachi_cholesky(float* gram, int n, size_t stride = 0) {
    gram += blockIdx.z * stride;
    const int t = threadIdx.x;
    __shared__ float col[kHeadDim];
    extern __shared__ float local[];
    float* r = n <= kRitzLds ? local : gram;
    if (r != gram) for (int i = t; i < n * n; i += blockDim.x) r[i] = gram[i];
    __syncthreads();
    for (int k = 0; k < n; ++k) {
        const float pivot = rsqrtf(r[k * n + k]);
        if (t > k && t < n) col[t] = r[t * n + k] *= pivot;
        __syncthreads();
        if (t == 0) r[k * n + k] = pivot;
        for (int c = k + 1 + (t >> 4); c < n; c += 16)
            for (int d = k + 1 + (t & 15); d <= c; d += 16)
                r[c * n + d] = fmaf(-col[c], col[d], r[c * n + d]);
        __syncthreads();
    }
    if (r != gram) for (int i = t; i < n * n; i += blockDim.x) gram[i] = r[i];
}

__global__ void hachi_triangular_solve(const float* y, float* q, const float* r, int n, int dim, size_t stride = 0) {
    const size_t offset = blockIdx.z * stride;
    y += offset; q += offset; r += offset;
    constexpr int width = 32;
    const int t = threadIdx.x, row = blockIdx.x * width + t;
    if (row >= dim) return;
#if defined(__MUSA_BUILD__)
    // MUSA mp_21 caps static SMEM at 28672 B; panel[256][32] is 32768 B and has no cross-thread sharing.
    constexpr int strip = 4;
    int c = 0;
    for (; c + strip <= n; c += strip) {
        float acc[strip];
        #pragma unroll
        for (int j = 0; j < strip; ++j) acc[j] = y[(c + j) * dim + row];
        for (int k = 0; k < c; ++k) {
            const float x = q[k * dim + row];
            #pragma unroll
            for (int j = 0; j < strip; ++j) acc[j] = fmaf(-r[(c + j) * n + k], x, acc[j]);
        }
        #pragma unroll
        for (int j = 0; j < strip; ++j) {
            #pragma unroll
            for (int k = 0; k < j; ++k) acc[j] = fmaf(-r[(c + j) * n + c + k], acc[k], acc[j]);
            acc[j] *= r[(c + j) * n + c + j];
            q[(c + j) * dim + row] = acc[j];
        }
    }
    for (; c < n; ++c) {
        float a = y[c * dim + row];
        for (int k = 0; k < c; ++k) a = fmaf(-r[c * n + k], q[k * dim + row], a);
        q[c * dim + row] = a * r[c * n + c];
    }
#else
    __shared__ float panel[kHeadDim][width];
    constexpr int strip = 4;
    int c = 0;
    for (; c + strip <= n; c += strip) {
        float acc[strip];
        #pragma unroll
        for (int j = 0; j < strip; ++j) acc[j] = y[(c + j) * dim + row];
        for (int k = 0; k < c; ++k) {
            const float x = panel[k][t];
            #pragma unroll
            for (int j = 0; j < strip; ++j) acc[j] = fmaf(-r[(c + j) * n + k], x, acc[j]);
        }
        #pragma unroll
        for (int j = 0; j < strip; ++j) {
            #pragma unroll
            for (int k = 0; k < j; ++k) acc[j] = fmaf(-r[(c + j) * n + c + k], acc[k], acc[j]);
            acc[j] *= r[(c + j) * n + c + j];
            q[(c + j) * dim + row] = panel[c + j][t] = acc[j];
        }
    }
    for (; c < n; ++c) {
        float a = y[c * dim + row];
        for (int k = 0; k < c; ++k) a = fmaf(-r[c * n + k], panel[k][t], a);
        q[c * dim + row] = panel[c][t] = a * r[c * n + c];
    }
#endif
}

__device__ __forceinline__ int hc_triangle(int i, int j) {
    const int hi = max(i, j);
    return hi * (hi + 1) / 2 + min(i, j);
}

// One CTA, packed symmetric LDS (112 * 113 / 2 floats for rank 96 + 16).
// Round-robin pairings cover every off-diagonal entry once per sweep. Each
// 2x2 cross block has one writer, applying both disjoint rotations together.
// Legacy ranks above 112 use the same schedule with a global backing array.
__global__ void hachi_rayleigh_ritz(const float* gram, float* backing,
                                   float* vectors, float* eig, float* angles, int* sorted, int n, int rank, size_t stride = 0) {
    const size_t offset = blockIdx.z * stride;
    gram += offset; backing += offset; vectors += offset; eig += offset;
    if (angles) { angles += offset; sorted += offset; }
    const int t = threadIdx.x;
    extern __shared__ float local[];
    float* a = n <= kRitzLds ? local : backing;
    __shared__ float cosine[128], sine[128], diagonal[kHeadDim];
    __shared__ int p[128], q[128], order[kHeadDim];
    constexpr int max_pairs = kRitzLds / 2;
    __shared__ uint16_t blocks[max_pairs * (max_pairs + 1) / 2];
    const int even = (n + 1) & ~1, cycle = even - 1, pairs = even / 2;
    const int cross_blocks = pairs * (pairs + 1) / 2;
    if (angles) for (int j = t; j < cross_blocks; j += blockDim.x) {
        const int row = int((sqrtf(8.f * j + 1.f) - 1.f) * 0.5f);
        blocks[j] = uint16_t(row * 256 + j - row * (row + 1) / 2);
    }
    for (int j = t; j < n; ++j)
        a[hc_triangle(t, j)] = 0.5f * (gram[j*n+t] + gram[t*n+j]);
    if (!angles) for (int i = t; i < n * n; i += blockDim.x) vectors[i] = i / n == i % n ? 1.f : 0.f;
    __syncthreads();
    for (int sweep = 0; sweep < 4; ++sweep) {
        const float cutoff = sweep == 0 ? 1e-6f : 1e-9f;
        for (int round = 0; round < cycle; ++round) {
            if (t < pairs) {
                const int i = t == 0 ? cycle : round + t - (round + t >= cycle ? cycle : 0);
                const int j = round - t + (round < t ? cycle : 0);
                p[t] = i;
                q[t] = j;
                float c = 1.f, s = 0.f;
                if (i < n && j < n) {
                    const float x = a[hc_triangle(i, j)];
                    const float delta = a[hc_triangle(j, j)] - a[hc_triangle(i, i)];
                    if (fabsf(x) > cutoff) {
                        const float u = 2.f * x / (delta + copysignf(sqrtf(delta*delta + 4.f*x*x), delta));
                        c = rsqrtf(1.f + u*u);
                        s = u*c;
                    }
                }
                cosine[t] = c;
                sine[t] = s;
                if (angles) {
                    const int i = 2 * ((sweep * cycle + round) * pairs + t);
                    angles[i] = c;
                    angles[i + 1] = s;
                }
            }
            __syncthreads();
            const auto update = [&](int b, int d) {
                if (sine[b] == 0.f && sine[d] == 0.f) return;
                const int i = p[b], j = q[b], k = p[d], l = q[d];
                const float c = cosine[b], s = sine[b], e = cosine[d], f = sine[d];
                if (k >= n) {
                    // In an odd panel the dummy is always pair zero (d == 0).
                    // Apply b's rotation to its cross entries with the real
                    // partner l, even though pair zero itself does not rotate.
                    if (b != d) {
                        const float x = a[hc_triangle(i,l)], y = a[hc_triangle(j,l)];
                        a[hc_triangle(i,l)] = c*x - s*y;
                        a[hc_triangle(j,l)] = s*x + c*y;
                    }
                    return;
                }
                const int ik = hc_triangle(i,k), il = hc_triangle(i,l);
                const int jk = hc_triangle(j,k), jl = hc_triangle(j,l);
                const float x = a[ik], y = a[il];
                const float z0 = a[jk], w = a[jl];
                if (d == b) {
                    const float shift = (s/c)*y;
                    a[hc_triangle(i,i)] = x - shift;
                    a[hc_triangle(j,j)] = w + shift;
                    a[hc_triangle(i,j)] = 0.f;
                } else {
                    const float u0 = c*x - s*z0, u1 = c*y - s*w;
                    const float v0 = s*x + c*z0, v1 = s*y + c*w;
                    a[ik] = e*u0 - f*u1;
                    a[il] = f*u0 + e*u1;
                    a[jk] = e*v0 - f*v1;
                    a[jl] = f*v0 + e*v1;
                }
            };
            if (angles) {
                for (int z = t; z < cross_blocks; z += blockDim.x) {
                    const unsigned ij = blocks[z];
                    update(ij >> 8, ij & 255);
                }
            } else {
                for (int b = t >> 5; b < pairs; b += blockDim.x / 32)
                    for (int d = t & 31; d <= b; d += 32) update(b, d);
            }
            if (!angles) for (int b = t >> 5; b < pairs; b += blockDim.x / 32)
              for (int d = t & 31; d < n; d += 32) {
                const float s = sine[b];
                if (s == 0.f) continue;
                const float c = cosine[b];
                float& x = vectors[p[b]*n+d];
                float& y = vectors[q[b]*n+d];
                const float old = x;
                x = c*old - s*y;
                y = s*old + c*y;
            }
            __syncthreads();
        }
    }
    if (t < n) {
        const float v = a[hc_triangle(t,t)];
        diagonal[t] = isfinite(v) ? v : -INFINITY;
    }
    __syncthreads();
    if (t < n) {
        int place = 0;
        for (int j = 0; j < n; ++j)
            place += diagonal[j] > diagonal[t] || (diagonal[j] == diagonal[t] && j < t);
        order[place] = t;
    }
    __syncthreads();
    if (angles) {
        if (t < rank) sorted[t] = order[t];
    } else for (int i = t; i < n * rank; i += blockDim.x) backing[i] = vectors[order[i/n]*n+i%n];
    if (t < rank) eig[t] = diagonal[order[t]];
}

// Each CTA owns four coordinate rows of the identity. Applying disjoint
// rotations to those rows in LDS removes matrix-wide global RMW traffic from
// the sequential Ritz solve without changing its sweep or sort order.
__global__ void hachi_ritz_vectors(const float* rotations, const int* order,
                                   float* vectors, int n, int rank, size_t stride) {
    const size_t offset = blockIdx.z * stride;
    rotations += offset; order += offset; vectors += offset;
    constexpr int width = 4;
    __shared__ float row[width][kRitzLds + 1];
    const int d = threadIdx.x, r = blockIdx.x * width;
    for (int i = d; i < width * n; i += blockDim.x)
        row[i / n][i % n] = i % n == r + i / n ? 1.0f : 0.0f;
    __syncthreads();
    const int even = (n + 1) & ~1, cycle = even - 1, pairs = even / 2;
    const int p = d / width, strip = d % width;
    for (int sweep = 0; sweep < 4; ++sweep)
        for (int round = 0; round < cycle; ++round) {
            if (p < pairs) {
                const int angle = 2 * ((sweep * cycle + round) * pairs + p);
                const float s = rotations[angle + 1];
                if (s != 0.0f) {
                    const float c = rotations[angle];
                    const int i = p == 0 ? cycle : round + p - (round + p >= cycle ? cycle : 0);
                    const int j = round - p + (round < p ? cycle : 0);
                    const float x = row[strip][i], y = row[strip][j];
                    row[strip][i] = c*x - s*y;
                    row[strip][j] = s*x + c*y;
                }
            }
            __syncthreads();
        }
    for (int i = d; i < width * rank; i += blockDim.x)
        if (r + i % width < n) vectors[i / width * n + r + i % width] = row[i % width][order[i / width]];
}

constexpr size_t ritz_rotation_cells(int n) {
    const int even = (n + 1) & ~1;
    return n <= kRitzLds ? 4 * size_t(even) * (even - 1) + n : 0;
}

void enqueue_subspace(const float* g, float* eig, float* vectors, float* work,
                      const float* shift, int rank, int dim, hipStream_t stream,
                      unsigned batch = 1, size_t stride = 0) {
    const int n = std::min(rank + kOversample, dim);
    float* q = work;
    float* y = q + dim * n;
    float* small = y + dim * n;
    float* rotations = small + n*n;
    const auto tiles = [batch](int rows, int cols) { return dim3((rows+31)/32, (cols+31)/32, batch); };
    const float* rayleigh = g;
    if (n < dim) {
        const size_t qr_lds = n <= kRitzLds ? size_t(n)*n*sizeof(float) : 0;
        auto qr = [&](const float* in, float* out) {
            hachi_panel_gemm<true><<<tiles(n,n), 256, 0, stream>>>(in,in,small,n,n,dim,nullptr,stride);
            hachi_cholesky<<<dim3(1,1,batch), 256, qr_lds, stream>>>(small,n,stride);
            hachi_triangular_solve<<<dim3((dim+31)/32,1,batch), 32, 0, stream>>>(in,out,small,n,dim,stride);
        };
        hachi_seed<<<dim3((dim*n+255)/256,1,batch), 256, 0, stream>>>(q, dim*n, stride);
        for (int step = 0; step < 3; ++step) {
            hachi_panel_gemm<false, true><<<tiles(dim,n), 256, 0, stream>>>(g,q,y,dim,n,dim,shift,stride);
            qr(y, q);
        }
        qr(q, y); // Reorthogonalize the final FP32 Cholesky QR panel before Ritz.
        hachi_panel_gemm<false><<<tiles(dim,n), 256, 0, stream>>>(g,y,q,dim,n,dim,nullptr,stride);
        hachi_panel_gemm<true><<<tiles(n,n), 256, 0, stream>>>(y,q,small,n,n,dim,nullptr,stride);
        rayleigh = small;
    }
    const size_t ritz_lds = n <= kRitzLds ? size_t(n)*(n+1)/2*sizeof(float) : 0;
    auto* angles = n <= kRitzLds ? rotations + n*n : nullptr;
    auto* sorted = angles ? reinterpret_cast<int*>(rotations + n*n + ritz_rotation_cells(n) - n) : nullptr;
    float* const ritz = n < dim ? rotations : vectors;
    hachi_rayleigh_ritz<<<dim3(1,1,batch), 512, ritz_lds, stream>>>(rayleigh, ritz, q, eig, angles, sorted, n, rank, stride);
    if (angles) hachi_ritz_vectors<<<dim3((n + 3) / 4,1,batch), 256, 0, stream>>>(angles, sorted, ritz, n, rank, stride);
    if (n < dim)
        hachi_panel_gemm<false><<<tiles(dim,rank), 256, 0, stream>>>(y,rotations,vectors,dim,rank,n,nullptr,stride);
}

// Validate every Gram element before handing it to the solver. Invalid
// matrices become zero so no nonfinite input reaches its convergence loop.
__global__ void hachi_prepare_gram(float* gram, float* trace, float* shift,
                                  int rank, int dim, bool key, GramBatch batch) {
    const size_t offset = blockIdx.z * batch.stride;
    gram += offset; trace += offset; shift += offset;
    const float* const mean = batch.mean[blockIdx.z];
    const int d = threadIdx.x;
    bool valid = !key || isfinite(mean[d]);
    if (d < dim) for (int c = 0; c < dim; ++c) valid &= isfinite(gram[c * dim + d]);
    __shared__ float b[9];
    const float energy = hc_block_sum256(d < dim ? gram[d * dim + d] : 0.0f, d, b);
    const bool bad = hc_block_sum256(valid ? 0.0f : 1.0f, d, b) != 0.0f || !isfinite(energy);
    const bool reduced = rank != kHeadDim;
    if (d < dim) {
        if (bad || (reduced && energy <= 0.0f)) {
            for (int c = 0; c < dim; ++c) gram[c * dim + d] = 0.0f;
        } else if (reduced) {
            for (int c = 0; c < dim; ++c) gram[c * dim + d] /= energy;
        }
    }
    const float peak = hc_block_max256(d < dim ? gram[d * dim + d] : 0.0f, d, b);
    if (d == 0) {
        *trace = bad ? NAN : energy;
        *shift = fmaxf(0.001f, peak * 0.2f);
    }
}

// Preserve the exact full-rank Hadamard basis (the full subspace needs no
// eigensolve). Its variances are the WHT of the Gram's xor diagonals.
__global__ void hachi_full_basis_scales(const float* g, float* eig, size_t stride = 0) {
    g += blockIdx.z * stride; eig += blockIdx.z * stride;
    const int d = threadIdx.x;
#if defined(__HIP_PLATFORM_AMD__)
    static_assert(kHeadDim == 256, "hachi_full_basis_scales HIP butterfly assumes kHeadDim == 256");
    float x = 0.0f;
    for (int i = 0; i < kHeadDim; ++i) x += g[i * kHeadDim + (i ^ d)];
    __shared__ float s[kHeadDim];
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float y = __shfl_xor(x, step, 32);
        x = (d & step) ? (y - x) : (x + y);
    }
    s[d] = x;
    __syncthreads();
    const float lo = s[d & ~32], hi = s[d | 32];
    const float a = (d & 32) ? (lo - hi) : (lo + hi);
    const int peer = d ^ 64;
    const float plo = s[peer & ~32], phi = s[peer | 32];
    const float b = (d & 32) ? (plo - phi) : (plo + phi);
    const float out = (d & 64) ? (b - a) : (a + b);
    __syncthreads();
    s[d] = out;
    __syncthreads();
    const float lo128 = s[d & ~128], hi128 = s[d | 128];
    eig[d] = ((d & 128) ? (lo128 - hi128) : (lo128 + hi128)) * (1.0f / float(kHeadDim));
#else
    double x = 0.0;
    for (int i = 0; i < kHeadDim; ++i) x += double(g[i * kHeadDim + (i ^ d)]);
    __shared__ double s[kHeadDim];
    s[d] = x;
    __syncthreads();
    for (int j = 1; j < kHeadDim; j *= 2) {
        const double a = s[d & ~j], b = s[d | j];
        __syncthreads();
        s[d] = (d & j) ? a - b : a + b;
        __syncthreads();
    }
    eig[d] = float(s[d] / kHeadDim);
#endif
}

struct PackedBasisBatch {
    float* basis[kSealJobs];
    float* scales[kSealJobs];
    float* explained[kSealJobs];
    size_t stride;
};

__global__ __launch_bounds__(256, 2) void hachi_pack_basis(const float* vectors, const float* ev, const float* trace,
                                 int rank, int dim, int rows, PackedBasisBatch batch) {
    const size_t offset = blockIdx.z * batch.stride;
    vectors += offset; ev += offset; trace += offset;
    float* const dst = batch.basis[blockIdx.z];
    float* const scales = batch.scales[blockIdx.z];
    float* const explained = batch.explained[blockIdx.z];
    const int d = threadIdx.x;
    const bool full = rank == kHeadDim;
    const float tr = *trace;
    const bool valid = isfinite(tr);
    if (d == 0) {
        float kept = 0.0f;
        if (valid && !full) for (int c = 0; c < rank; ++c) {
            const float x = ev[c];
            kept += isfinite(x) ? fmaxf(x, 0.0f) : NAN;
        }
        *explained = !valid || !isfinite(kept) ? NAN :
            (full || tr <= 0.0f ? 1.0f : fminf(float(kept), 1.0f));
    }
    if (d >= dim) return;
    for (int c = 0; c < rank; ++c) {
        const float variance = fmaxf(ev[c], 0.0f);
        const bool active = variance > (full ? 0.0f : fmaxf(ev[0], 0.0f) * 1e-7f);
        const float cs = sqrtf(fmaxf(full ? variance : variance * tr, 1e-12f) / rows);
        const float v = full ? ((__popc((d & c) ^ (c & 1)) & 1) ? -0.0625f : 0.0625f)
                             : vectors[c * dim + d];
        dst[d * rank + c] = v * cs;
        if (d == 0) scales[c] = active ? cs : -cs;
    }
}

// ============================================================================
// Unseal kernels (R5)
// ============================================================================

// Scatters retained EB rows back into the remapped original planes.
// Each block handles one retained row j: reads d_eb_* compact buffers and writes into
// kh = eb_head slot of physical row d_eb_rows[j].
__global__ void hachi_unseal_scatter_kernel(uint8_t* __restrict__ kc, uint16_t* __restrict__ ks,
                                            uint8_t* __restrict__ vb, uint16_t* __restrict__ vs,
                                            const int32_t* __restrict__ eb_rows,
                                            const uint8_t* __restrict__ eb_kc,
                                            const uint16_t* __restrict__ eb_ks,
                                            const uint8_t* __restrict__ eb_vb,
                                            const uint16_t* __restrict__ eb_vs,
                                            int eb_kept, int eb_head, int kv_heads,
                                            int k_stride, int k_scale_stride,
                                            int v_stride, int v_scale_stride, int64_t map_begin, int64_t map_end) {
    const int j = blockIdx.x;
    if (j >= eb_kept) return;
    const int tid = threadIdx.x;
    const int64_t phys = int64_t(eb_rows[j]);
    if (phys < map_begin || phys >= map_end) return;
    const int64_t slot = phys * int64_t(kv_heads) + int64_t(eb_head);
    if (tid < k_stride) {
        kc[slot * int64_t(k_stride) + tid] = eb_kc[int64_t(j) * int64_t(k_stride) + tid];
    }
    if (k_scale_stride > 0 && tid < k_scale_stride) {
        ks[slot * int64_t(k_scale_stride) + tid] =
            eb_ks[int64_t(j) * int64_t(k_scale_stride) + tid];
    }
    if (tid < v_stride) {
        vb[slot * int64_t(v_stride) + tid] = eb_vb[int64_t(j) * int64_t(v_stride) + tid];
    }
    if (v_scale_stride > 0 && tid < v_scale_stride) {
        vs[slot * int64_t(v_scale_stride) + tid] =
            eb_vs[int64_t(j) * int64_t(v_scale_stride) + tid];
    }
}

// Reconstructs ONE mid row's SCB K and V into the target codec's planes:
//   K: rec[d] = mu_k[d] + sum_c B_K[d][c] * A_K[row][c]; V: rec[d] = mu_v[d] + sum_c
//      B_V[d][c] * A_V[row][c]. A are the whitened INT8 factors (dequantized with FP16
//      row scales); B = V * col_scale already stored in d_vk / d_vv.
//   Rejoin the post-RoPE prefix and NoPE suffix in the target codec frame.
//   Encodes rec into (kc, ks) for K and (vb, vs) for V with exact per-codec handlers:
//     SAW4: per 128-dim half, 4-candidate MSE clip (3x peak + 1x rms), nibble 0 in
//           [0,7], never 0x8, FP16 scale; V in the same rotated frame.
//     Turbo4 K: per 128-dim block, unit-normalize, nearest-centroid packing
//           (LOW nibble first), FP16 norm = least-squares alpha (matches turbo4.hip).
//     Turbo3 V + Q8_0 K: Turbo3: per 128-dim block 3-bit packing (qs[32] + qh[16]);
//           Q8_0: per 32-dim group, scale = amax/127, int8 code = rint(val/scale) clamp
//           [-127,127] (matches turbo3.hip encode_key), FP16 scale.
// Positional ABI: one block (256 threads) per physical row; kh is the SCB head only.
__global__ void hachi_unseal_mid_kernel(
    uint8_t* __restrict__ kc, uint16_t* __restrict__ ks,
    uint8_t* __restrict__ vb, uint16_t* __restrict__ vs,
    const float* __restrict__ d_vk, const float* __restrict__ d_vv,
    const int8_t* __restrict__ d_ak_q, const uint16_t* __restrict__ d_ak_scale,
    const int8_t* __restrict__ d_av_q, const uint16_t* __restrict__ d_av_scale,
    const float* __restrict__ d_mu_k, const float* __restrict__ d_mu_v,
    int rank_k, int rank_v, int scb_head, int sink, int mid_offset,
    int kv_heads, int codec_id, int rope_n_rot,
    const uint8_t* rope_codes, const uint16_t* rope_scales) {
    const int m = mid_offset + int(blockIdx.x);
    const int tid = threadIdx.x;  // 0..255 over one K head OR one V head (both live)
    const int64_t phys = int64_t(sink) + m;
    const int64_t slot = phys * int64_t(kv_heads) + int64_t(scb_head);

    __shared__ float rec_k[kHeadDim];
    __shared__ float rec_v[kHeadDim];
    // Reconstruct K and V in parallel: thread tid computes rec_k[tid], rec_v[tid].
    float ak = 0.0f, av = 0.0f;
    if (rank_k > 0 && d_ak_q != nullptr && tid < rank_k) {
        ak = float(d_ak_q[factor_code_offset(m, rank_k, tid)]) *
             __half2float(__ushort_as_half(d_ak_scale[m]));
    }
    if (rank_v > 0 && d_av_q != nullptr && tid < rank_v) {
        av = float(d_av_q[factor_code_offset(m, rank_v, tid)]) *
             __half2float(__ushort_as_half(d_av_scale[m]));
    }
    __shared__ float arow_k[kMaxRank];
    __shared__ float arow_v[kMaxRank];
    if (tid < rank_k) arow_k[tid] = ak;
    if (tid < rank_v) arow_v[tid] = av;
    __syncthreads();
    {
        float sk = 0.0f;
        if (tid >= rope_n_rot) {
            const int d = tid - rope_n_rot;
            sk = d_mu_k[d];
            for (int c = 0; c < rank_k; ++c) sk += arow_k[c] * d_vk[d * rank_k + c];
        }
        rec_k[tid] = tid < rope_n_rot ? hc_unpack_rope(rope_codes, rope_scales, m, rope_n_rot, tid) : sk;
        float sv = (d_mu_v != nullptr) ? d_mu_v[tid] : 0.0f;
        if (d_vv != nullptr) {
            for (int c = 0; c < rank_v; ++c) sv += arow_v[c] * d_vv[tid * rank_v + c];
        }
        rec_v[tid] = sv;
    }
    __syncthreads();
    const bool saw = codec_id == int(herd::turbo3::KvCodec::kSaw4K4V);
    const int cache_dims = saw ? rope_n_rot & ~127 : 0;
    __shared__ float kwork[kHeadDim];
    const float k = rec_k[tid];
    kwork[tid] = k;
    __syncthreads();
    if (rope_n_rot && cache_dims != kHeadDim && hc_wht_k(codec_id)) {
        hc_wht_double128(kwork, tid, false);
        if (tid < cache_dims) kwork[tid] = k;
    }
    __syncthreads();
    if (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V)) {
        // Two 128-dim halves; each thread handles ONE half (threads 0..127 half 0,
        // threads 128..255 half 1) in the same way saw4.hip encode_half does,
        // replicated here with the 4-candidate MSE clip selection.
        // Block-wide zero-block path: all rec zero -> encode zeros uniformly.
        const int half = tid >> 7;
        const int lane = tid & 127;
        __shared__ float half_y[2][128];
        __shared__ float half_peak[2];
        __shared__ float half_rms[2];
        __shared__ uint16_t half_best_bits[2];
        // Block norm and rms are per-half here: recompute via shared storage.
        // We compute peak and rms via shared-memory tree over the half's 128 lanes.
        half_y[half][lane] = kwork[half * 128 + lane];
        __syncthreads();
        if (lane == 0) {
            float p = 0.0f;
            for (int i = 0; i < 128; ++i) p = fmaxf(p, fabsf(half_y[half][i]));
            half_peak[half] = p;
            double s = 0.0;
            for (int i = 0; i < 128; ++i) s += double(half_y[half][i]) * double(half_y[half][i]);
            half_rms[half] = sqrt(double(s) / 128.0);
            // Candidate MSE scan (serial over 4 candidates x 128 lanes is fine here,
            // this is a cold unseal path not the hot attention loop).
            const double cand_step[4] = { double(half_peak[half]) / 7.0,
                                         double(half_peak[half]) * 0.85 / 7.0,
                                         double(half_peak[half]) * 0.72 / 7.0,
                                         0.3356 * double(half_rms[half]) };
            double best_err = 1e300;
            uint16_t best_bits = 0x3c00u;
            for (int c = 0; c < 4; ++c) {
                // FP16 round-to-nearest via __float2half_rn for the candidate step.
                // quantize inline for MSE: mag = min(|y|/step, 7), round.
                double err = 0.0;
                for (int i = 0; i < 128; ++i) {
                    const float sc = __half2float(__float2half_rn(float(cand_step[c])));
                    const double y = double(half_y[half][i]);
                    if (!(sc > 0.0f) || !isfinite(sc)) continue;
                    float mag = fabsf(float(y)) / float(sc);
                    if (mag > 7.0f) mag = 7.0f;
                    int q = int(rintf(mag));
                    if (q > 7) q = 7;
                    if (float(y) < 0.0f) q = -q;
                    const double d = y - double(q) * double(sc);
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_bits = __half_as_ushort(__float2half_rn(float(cand_step[c])));
                    if (!(cand_step[c] > 0.0)) best_bits = 0x0001u;
                }
            }
            half_best_bits[half] = best_bits;
        }
        __syncthreads();
        const uint16_t scale_bits = (half_best_bits[half] == 0) ? 0x3c00u : half_best_bits[half];
        const float sc = __half2float(__ushort_as_half(scale_bits));
        int q = 0;
        if (sc > 0.0f) {
            float mag = fabsf(half_y[half][lane]) / sc;
            if (mag > 7.0f) mag = 7.0f;
            q = int(rintf(mag));
            if (q > 7) q = 7;
            if (half_y[half][lane] < 0.0f) q = -q;
        }
        const uint8_t nib = uint8_t(unsigned(q) & 0xFu);
        const int64_t code_slot = slot * 128 + half * 64;
        // Pack nibbles via shared storage (nibble 0 = value 0; never 0x8).
        __shared__ uint8_t s_q[2][128];
        s_q[half][lane] = nib;
        __syncthreads();
        if (lane < 64) {
            kc[code_slot + lane] = half * 128 < cache_dims
                ? rope_codes[size_t(m) * rope_code_bytes(rope_n_rot) + half * 64 + lane]
                : uint8_t(s_q[half][2 * lane] | (s_q[half][2 * lane + 1] << 4));
        }
        if (lane == 0) {
            ks[slot * 2 + half] = half * 128 < cache_dims
                ? rope_scales[size_t(m) * hc_rope_groups(rope_n_rot) + half] : scale_bits;
        }
    } else if (codec_id == int(herd::turbo3::KvCodec::kTurbo4K3V)) {
        // rec_k lives pre-WHT here was already WHT'd into kwork. Turbo4 stores the
        // WHT-rotated unit-normalized vector with Lloyd-Max codebook. Per 128-dim block:
        //   norm = ||kwork||_2 (lane 0 serial), inv = 1/norm, y = kwork * inv,
        //   idx = nearest centroid index, alpha = <y,c>/||c||^2 * norm stored as FP16.
        // Do this per half in shared memory (serial inside one thread is OK: unseal
        // cold path). Threads 0..127 handle half 0, threads 128..255 handle half 1.
        const int half = tid >> 7;
        __shared__ float blk[2][128];
        __shared__ float blk_norm[2];
        __shared__ uint8_t blk_idx[2][128];
        for (int i = 0; i < 1; ++i) {
            blk[half][tid & 127] = kwork[half * 128 + (tid & 127)];
            __syncthreads();
            if ((tid & 127) == 0) {
                float sum = 0.0f;
                for (int i = 0; i < 128; ++i) sum += blk[half][i] * blk[half][i];
                blk_norm[half] = sqrtf(sum);
            }
            __syncthreads();
        }
        __syncthreads();
        {
            const float norm = blk_norm[half];
            const float inv = (norm > 1e-10f) ? (1.0f / norm) : 0.0f;
            const float y = blk[half][tid & 127] * inv;
            int lo = 0, hi = 15;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                const float mp[15] = {-0.206362001f, -0.156599214f, -0.120696007f,
                                      -0.091359366f, -0.065776109f, -0.042454542f,
                                      -0.020702715f, 0.000153972f, 0.021010595f,
                                      0.042689485f, 0.065927390f, 0.091516341f,
                                      0.120782738f, 0.156599214f, 0.206362001f};
                if (y < mp[mid]) hi = mid; else lo = mid + 1;
            }
            blk_idx[half][tid & 127] = uint8_t(lo);
            __syncthreads();
            if ((tid & 127) == 0) {
                float sum = 0.0f, dot = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    // centroids mirror turbo4.hip.
                    const float centroids[16] = {
                        -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
                        -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
                         0.010470113f, 0.031551077f, 0.053827894f, 0.078026885f,
                         0.105005797f, 0.136559678f, 0.176638749f, 0.236085253f};
                    const float c = centroids[blk_idx[half][i]];
                    sum += c * c;
                    // y needs recompute: blk holds pre-normalized, blk_idx already set.
                    // Re-derive y from blk[half][i] * inv.
                    const float inv2 = (blk_norm[half] > 1e-10f) ? (1.0f / blk_norm[half]) : 0.0f;
                    const float yy = blk[half][i] * inv2;
                    dot += yy * c;
                }
                float alpha = norm;
                if (dot > 0.0f && sum > 1e-20f) alpha = norm * dot / sum;
                else if (sum > 1e-10f) alpha = norm / sqrtf(sum);
                // __float2half fallback handled by caller thread via union.
                uint8_t* b = kc + (slot * 2 + half) * 66;
                const uint16_t norm_bits = __half_as_ushort(__float2half_rn(alpha));
                b[0] = uint8_t(norm_bits & 0xffu);
                b[1] = uint8_t(norm_bits >> 8);
            }
        }
        __syncthreads();
        if ((tid & 127) < 64) {
            const int lane = tid & 127;
            const int i = 2 * lane;
            uint8_t* b = kc + (slot * 2 + half) * 66;
            b[2 + lane] = uint8_t(blk_idx[half][i] | (blk_idx[half][i + 1] << 4));
        }
    } else {
        // Q8_0 K (Turbo3V): per 32-dim group, FP16 amax/127 scale, int8 codes.
        // One thread per 32-dim group via tid/32; but we have 256 threads - 8 groups.
        const int grp = tid >> 5;               // 0..7
        const int i32 = tid & 31;               // 0..31
        __shared__ float grp_blk[256];
        // handled below using shared gather.
        grp_blk[tid] = kwork[tid];
        __syncthreads();
        __shared__ float grp_scale;
        constexpr int kGroups = 8;
        for (int g = 0; g < kGroups; ++g) {
            if (grp == g && i32 == 0) {
                float a = 0.0f;
                for (int i = 0; i < 32; ++i) a = fmaxf(a, fabsf(grp_blk[g * 32 + i]));
                const float sc = a / 127.0f;
                grp_scale = sc;
            }
            __syncthreads();
            if (grp == g) {
                const float sc = grp_scale;
                int8_t code = 0;
                if (sc > 0.0f) {
                    float v = rintf(grp_blk[g * 32 + i32] / sc);
                    if (v > 127.0f) v = 127.0f;
                    if (v < -127.0f) v = -127.0f;
                    code = int8_t(v);
                }
                kc[slot * 256 + g * 32 + i32] = uint8_t(code);
                if (i32 == 0 && ks) {
                    if (sc > 0.0f) ks[slot * 8 + g] = __half_as_ushort(__float2half_rn(sc));
                    else ks[slot * 8 + g] = 0x0001u;
                }
            }
            __syncthreads();
        }
    }

    // V factors already reconstruct the codec's storage domain.
    __shared__ float vwork[kHeadDim];
    vwork[tid] = rec_v[tid];
    __syncthreads();
    if (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V)) {
        const int half = tid >> 7;
        const int lane = tid & 127;
        __shared__ float half_y[2][128];
        __shared__ float half_peak[2];
        __shared__ float half_rms[2];
        __shared__ uint16_t half_best_bits[2];
        half_y[half][lane] = vwork[half * 128 + lane];
        __syncthreads();
        if (lane == 0) {
            float p = 0.0f;
            for (int i = 0; i < 128; ++i) p = fmaxf(p, fabsf(half_y[half][i]));
            half_peak[half] = p;
            double s = 0.0;
            for (int i = 0; i < 128; ++i) s += double(half_y[half][i]) * double(half_y[half][i]);
            half_rms[half] = sqrt(double(s) / 128.0);
            const double cand_step[4] = { double(half_peak[half]) / 7.0,
                                         double(half_peak[half]) * 0.85 / 7.0,
                                         double(half_peak[half]) * 0.72 / 7.0,
                                         0.3356 * double(half_rms[half]) };
            double best_err = 1e300;
            uint16_t best_bits = 0x3c00u;
            for (int c = 0; c < 4; ++c) {
                double err = 0.0;
                for (int i = 0; i < 128; ++i) {
                    const float sc = __half2float(__float2half_rn(float(cand_step[c])));
                    const double y = double(half_y[half][i]);
                    if (!(sc > 0.0f) || !isfinite(sc)) continue;
                    float mag = fabsf(float(y)) / float(sc);
                    if (mag > 7.0f) mag = 7.0f;
                    int q = int(rintf(mag));
                    if (q > 7) q = 7;
                    if (float(y) < 0.0f) q = -q;
                    const double d = y - double(q) * double(sc);
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_bits = __half_as_ushort(__float2half_rn(float(cand_step[c])));
                    if (!(cand_step[c] > 0.0)) best_bits = 0x0001u;
                }
            }
            half_best_bits[half] = best_bits;
        }
        __syncthreads();
        const uint16_t scale_bits = (half_best_bits[half] == 0) ? 0x3c00u : half_best_bits[half];
        const float sc = __half2float(__ushort_as_half(scale_bits));
        int q = 0;
        if (sc > 0.0f) {
            float mag = fabsf(half_y[half][lane]) / sc;
            if (mag > 7.0f) mag = 7.0f;
            q = int(rintf(mag));
            if (q > 7) q = 7;
            if (half_y[half][lane] < 0.0f) q = -q;
        }
        __shared__ uint8_t s_q[2][128];
        s_q[half][lane] = uint8_t(unsigned(q) & 0xFu);
        __syncthreads();
        if (lane < 64 && vb) {
            vb[slot * 128 + half * 64 + lane] =
                uint8_t(s_q[half][2 * lane] | (s_q[half][2 * lane + 1] << 4));
        }
        if (lane == 0 && vs) {
            vs[slot * 2 + half] = scale_bits;
        }
    } else {
        // Turbo3 V: 3-bit Lloyd-Max per 128-dim block. Same pack as turbo3.hip
        // encode_block: qs[32], qh[16]; norm from least-squares alpha.
        const int half = tid >> 7;
        __shared__ float blk[2][128];
        __shared__ float blk_norm[2];
        __shared__ uint8_t blk_idx[2][128];
        blk[half][tid & 127] = vwork[half * 128 + (tid & 127)];
        __syncthreads();
        if ((tid & 127) == 0) {
            float sum = 0.0f;
            for (int i = 0; i < 128; ++i) sum += blk[half][i] * blk[half][i];
            blk_norm[half] = sqrtf(sum);
        }
        __syncthreads();
        {
            const float c3[8] = {-0.190207f, -0.118786f, -0.066822f, -0.021663f,
                                 0.021663f, 0.066822f, 0.118786f, 0.190207f};
            const float mp3[7] = {-0.154496f, -0.092804f, -0.044243f, 0.0f,
                                  0.044243f, 0.092804f, 0.154496f};
            const float norm = blk_norm[half];
            const float inv = (norm > 1e-10f) ? (1.0f / norm) : 0.0f;
            const float y = blk[half][tid & 127] * inv;
            int lo = 0, hi = 7;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (y < mp3[mid]) hi = mid; else lo = mid + 1;
            }
            blk_idx[half][tid & 127] = uint8_t(lo);
            __syncthreads();
            if ((tid & 127) == 0) {
                float sum = 0.0f, dot = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    const float c = c3[blk_idx[half][i]];
                    sum += c * c;
                    const float inv2 = (blk_norm[half] > 1e-10f) ? (1.0f / blk_norm[half]) : 0.0f;
                    dot += blk[half][i] * inv2 * c;
                }
                float alpha = norm;
                if (dot > 0.0f && sum > 1e-20f) alpha = norm * dot / sum;
                else if (sum > 1e-10f) alpha = norm / sqrtf(sum);
                uint8_t* b = vb + (slot * 2 + half) * 50;
                const uint16_t nb = __half_as_ushort(__float2half_rn(alpha));
                b[0] = uint8_t(nb & 0xffu);
                b[1] = uint8_t(nb >> 8);
            }
        }
        __syncthreads();
        if ((tid & 127) < 32 && vb) {
            const int lane = tid & 127;
            const int i = 4 * lane;
            uint8_t* b = vb + (slot * 2 + half) * 50;
            b[2 + lane] = uint8_t((blk_idx[half][i] & 3) | ((blk_idx[half][i + 1] & 3) << 2) |
                                  ((blk_idx[half][i + 2] & 3) << 4) | ((blk_idx[half][i + 3] & 3) << 6));
        }
        if ((tid & 127) < 16 && vb) {
            const int lane = tid & 127;
            const int i = 8 * lane;
            uint8_t high = 0;
            for (int j = 0; j < 8; ++j) high |= uint8_t((blk_idx[half][i + j] >> 2) << j);
            uint8_t* b = vb + (slot * 2 + half) * 50;
            b[2 + 32 + lane] = high;
        }
    }
}

// ============================================================================
// Decode kernel: SCB low-rank subspace + EB sparse retention + exact sink/tail
// ============================================================================


__device__ __forceinline__ void hc_finish_decode(float ud, float l, float* out, int d) {
    // The numerator stays in the codec's rotated V basis until all rows merge.
    __shared__ float sq[kHeadDim];
    const float x = hc_wht_butterflies(hc_signed(ud, hc_sign2, d & 127), sq, d);
    const float inv = !isfinite(l) ? NAN : (l > 1e-30f ? kTurboUnit / l : 0.0f);
    out[d] = hc_signed(x * inv, hc_sign1, d & 127);
}

// Half-open ranges tile each row source independently. In particular, sparse
// retained EB rows are split by index, not by their potentially clustered positions.
__device__ __forceinline__ int64_t hc_split_offset(int64_t rows, int part, int splits) {
    return rows * part / splits;
}

__device__ __forceinline__ int hc_eb_visible(const int32_t* rows, int kept, int64_t vis) {
    if (rows[kept - 1] < vis) return kept;
    int lo = 0, hi = kept;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (rows[mid] < vis) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <bool Split>
__global__ void hachi_decode_kernel(
    const float* __restrict__ query,
    const int8_t* __restrict__ k_codes,
    const uint16_t* __restrict__ k_scales,
    const unsigned char* __restrict__ v_blocks,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ output,
    int heads, int kv_heads, int64_t pos, int tokens, bool whole, float scale,
    const long long* __restrict__ at, int room, int codec_id,
    int sink, int mid_len, const int* seal_cutoff,
    int scb_rank_k, int scb_rank_v, int scb_head, int eb_head,
    int eb_kept,
    const float* __restrict__ d_vk, const float* __restrict__ d_vv,
    const int8_t* __restrict__ d_ak_q, const uint16_t* __restrict__ d_ak_scale,
    const int8_t* __restrict__ d_av_q, const uint16_t* __restrict__ d_av_scale,
    const float* __restrict__ d_mu_k, const float* __restrict__ d_mu_v,
    int n_rot, const uint8_t* rope_codes, const uint16_t* rope_scales,
    const int32_t* __restrict__ d_eb_rows,
    const uint8_t* __restrict__ d_eb_k_codes, const uint16_t* __restrict__ d_eb_k_scales,
    const uint8_t* __restrict__ d_eb_v_blocks, const uint16_t* __restrict__ d_eb_v_scales,
    const uint8_t* __restrict__ d_exact_k_codes, const uint16_t* __restrict__ d_exact_k_scales,
    const uint8_t* __restrict__ d_exact_v_blocks, const uint16_t* __restrict__ d_exact_v_scales,
    DecodePartial* __restrict__ partials) {
    const int head = blockIdx.x;
    const int tok = Split ? blockIdx.z : blockIdx.y;
    const int split = Split ? blockIdx.y : 0;
    const int splits = Split ? gridDim.y : 1;
    const int64_t query_row = int64_t(tok) * heads + head;
    const int d = threadIdx.x;  // 0..255
    const int hpb = heads / kv_heads;
    const int kh = head / hpb;

    const int64_t p = at ? int64_t(at[0]) : pos;
    const int64_t delta = whole ? int64_t(tokens) : int64_t(tok + 1);
    const int64_t vis = hc_visible(p, delta, room);

    float* out_row = output + query_row * kHeadDim;
    if (!Split && vis <= 0) {
        out_row[d] = 0.0f;
        return;
    }

    const float qd = query[query_row * kHeadDim + d];
    __shared__ float warp_buf[9];
    auto begin = [&](int64_t rows) { return hc_split_offset(rows, split, splits); };
    auto end = [&](int64_t rows) { return hc_split_offset(rows, split + 1, splits); };

    float m = -INFINITY;
    float l = 0.0f;
    float ud = 0.0f;

    auto step_exact_buf = [&](const int8_t* kc, const uint16_t* ks,
                              const unsigned char* vb, const uint16_t* vs, int64_t row) {
        const float kd = hc_unpack_k(kc, ks, row, kv_heads, kh, d, codec_id);
        const float dot = hc_block_sum256(qd * kd, d, warp_buf);
        const float s = dot * scale;
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float w = expf(s - m_new);
        const float vd = hc_unpack_v(vb, vs, row, kv_heads, kh, d, codec_id);
        l = isfinite(s) ? l * alpha + w : NAN;
        ud = ud * alpha + w * vd;
        m = m_new;
    };
    auto step_exact = [&](int64_t row) {
        step_exact_buf(k_codes, k_scales, v_blocks, v_scales, row);
    };

    const bool has_exact_buf = (d_exact_k_codes != nullptr && d_exact_v_blocks != nullptr);
    const int8_t* ex_kc = reinterpret_cast<const int8_t*>(d_exact_k_codes);

    const int64_t sink_end = vis < int64_t(sink) ? vis : int64_t(sink);
    const int64_t mid_beg = int64_t(sink);
    const int64_t mid_full_end = int64_t(sink) + int64_t(mid_len);
    const int64_t mid_end = vis < mid_full_end ? vis : mid_full_end;

    // 1. Exact sink [0, min(sink, vis)) — reads self-contained d_exact_* so chunk 0 can be VMM punched!
    for (int64_t row = begin(sink_end); row < end(sink_end); ++row) {
        if (has_exact_buf)
            step_exact_buf(ex_kc, d_exact_k_scales, d_exact_v_blocks, d_exact_v_scales, row);
        else
            step_exact(row);
    }

    // 2. Sealed middle history [sink, min(sink + mid_len, vis)).
    // Both SCB and EB read EXCLUSIVELY from LayerState's compact self-contained buffers,
    // NEVER touching the original KV planes in [sink, sink + mid_len).
    if (mid_end > mid_beg) {
        const int mid_vis = int(mid_end - mid_beg);
        const int first = begin(mid_vis), last = end(mid_vis);
        const bool scb = kh == scb_head && scb_rank_v > 0;
        if (scb && first < last) {
            __shared__ float q_pre[kHeadDim], u_low[kMaxRank];
            const bool saw = codec_id == int(herd::turbo3::KvCodec::kSaw4K4V);
            const int cache_dims = saw ? n_rot & ~127 : 0;
            q_pre[d] = qd;
            __syncthreads();
            if (n_rot && cache_dims != kHeadDim && hc_wht_k(codec_id))
                hc_wht_double128(q_pre, d, true);
            float proj = 0.0f;
            if (d < scb_rank_k) for (int k = n_rot; k < kHeadDim; ++k)
                proj = fmaf(q_pre[k], d_vk[(k - n_rot) * scb_rank_k + d], proj);
            const float qmu = hc_block_sum256(d >= n_rot ? q_pre[d] * d_mu_k[d - n_rot] : 0.0f,
                                              d, warp_buf);
            const float qr = d < cache_dims ? qd : q_pre[d];
            float u_low_d = 0.0f;
            bool bad_score = false;
            float m_scb = -INFINITY, l_scb = 0.0f;
            for (int i = first; i < last; ++i) {
                const float ak = d < scb_rank_k
                    ? float(d_ak_q[factor_code_offset(i, scb_rank_k, d)]) *
                          __half2float(__ushort_as_half(d_ak_scale[i])) : 0.0f;
                float prod = proj * ak;
                if (d < n_rot) prod = fmaf(qr, hc_unpack_rope(rope_codes, rope_scales, i, n_rot, d), prod);
                const float dot = hc_block_sum256(prod, d, warp_buf);
                const float s = (dot + qmu) * scale;
                bad_score |= !isfinite(s);
                const float m_new = fmaxf(m_scb, s);
                const float alpha = (m_scb == -INFINITY) ? 0.0f : expf(m_scb - m_new);
                const float w = expf(s - m_new);
                l_scb = l_scb * alpha + w;
                if (d < scb_rank_v) {
                    const float av = float(d_av_q[factor_code_offset(i, scb_rank_v, d)]) *
                                     __half2float(__ushort_as_half(d_av_scale[i]));
                    u_low_d = u_low_d * alpha + w * av;
                }
                m_scb = m_new;
            }
            if (d < scb_rank_v) u_low[d] = u_low_d;
            __syncthreads();
            if (bad_score) l = NAN;

            if (l_scb > 0.0f) {
                float u_scb_d = 0.0f;
                const float* vv_row = d_vv + size_t(d) * size_t(scb_rank_v);
                for (int c = 0; c < scb_rank_v; ++c) {
                    u_scb_d += u_low[c] * vv_row[c];
                }
                // `ud` is the global unnormalized softmax numerator. `u_low` is
                // already the SCB-local unnormalized numerator, so do NOT divide
                // it by l_scb here. The centering term contributes once per SCB
                // token and therefore carries the SCB denominator l_scb.
                if (d_mu_v) u_scb_d += l_scb * d_mu_v[d];
                const float m_new = fmaxf(m, m_scb);
                const float a_exact = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float a_scb = expf(m_scb - m_new);
                ud = ud * a_exact + u_scb_d * a_scb;
                l = l * a_exact + l_scb * a_scb;
                m = m_new;
            }
        } else if (!scb && kh == eb_head && eb_kept > 0 && d_eb_rows && d_eb_k_codes && d_eb_v_blocks) {
            const int8_t* eb_kc = reinterpret_cast<const int8_t*>(d_eb_k_codes);
            const int kept = hc_eb_visible(d_eb_rows, eb_kept, vis);
            for (int j = begin(kept), last = end(kept); j < last; ++j) {
                const float kd = hc_unpack_k(eb_kc, d_eb_k_scales, int64_t(j), 1, 0, d, codec_id);
                const float dot = hc_block_sum256(qd * kd, d, warp_buf);
                const float s = dot * scale;
                const float m_new = fmaxf(m, s);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float w = expf(s - m_new);
                const float vd = hc_unpack_v(d_eb_v_blocks, d_eb_v_scales, int64_t(j), 1, 0, d, codec_id);
                l = isfinite(s) ? l * alpha + w : NAN;
                ud = ud * alpha + w * vd;
                m = m_new;
            }
        } else if (!scb) {
            for (int64_t row = mid_beg + first; row < mid_beg + last; ++row) {
                step_exact(row);
            }
        }
    }

    // 3a. Exact sealed recent [sink + mid_len, min(seal_end, vis)) from self-contained d_exact_*.
    const int64_t sealed_end = *seal_cutoff;
    const int64_t recent_rows = vis <= mid_full_end ? 0 :
        (vis < sealed_end ? vis : sealed_end) - mid_full_end;
    for (int64_t row = mid_full_end + begin(recent_rows);
         row < mid_full_end + end(recent_rows); ++row) {
        if (has_exact_buf)
            step_exact_buf(ex_kc, d_exact_k_scales, d_exact_v_blocks, d_exact_v_scales,
                           int64_t(sink) + (row - mid_full_end));
        else
            step_exact(row);
    }
    // 3b. Newly decoded post-seal tail [seal_end, vis) from live KV planes.
    const int64_t tail_rows = vis <= sealed_end ? 0 : vis - sealed_end;
    for (int64_t row = sealed_end + begin(tail_rows); row < sealed_end + end(tail_rows); ++row) {
        step_exact(row);
    }

    if constexpr (Split) {
        auto& partial = partials[query_row * splits + split];
        partial.weighted_v[d] = ud;
        if (d == 0) {
            partial.max_score = m;
            partial.sum = l;
        }
    } else {
        hc_finish_decode(ud, l, out_row, d);
    }
}

__global__ void hachi_decode_merge_kernel(const DecodePartial* __restrict__ partials,
                                          float* __restrict__ output, int splits) {
    const int64_t row = int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const int d = threadIdx.x;
    const auto* part = partials + row * splits;
    float m = -INFINITY, l = 0.0f, ud = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float sum = part[s].sum;
        if (sum == 0.0f) continue;  // Empty: do not evaluate exp(-inf - -inf).
        if (!isfinite(sum)) {
            l = NAN;
            break;
        }
        const float m_new = fmaxf(m, part[s].max_score);
        const float a = m == -INFINITY ? 0.0f : expf(m - m_new);
        const float b = expf(part[s].max_score - m_new);
        ud = ud * a + part[s].weighted_v[d] * b;
        l = l * a + sum * b;
        m = m_new;
    }
    hc_finish_decode(ud, l, output + row * kHeadDim, d);
}

// Packed dot4 uses two signed-byte limbs for skinny queries and three
// base-128 limbs for batched projections. The batched prefix remains FP32.
constexpr int kFastVRank = 96, kFastRoPE = 64;
template<int RankK> constexpr int kPackedQueryCells = kFastRoPE + 3 * RankK / 4;

__device__ __forceinline__ int hc_dot4(int32_t a, int32_t b, int acc) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    for (int i = 0; i < 4; ++i) acc += int8_t(uint32_t(a) >> (8*i)) * int8_t(uint32_t(b) >> (8*i));
    return acc;
#endif
}

template <bool Skinny>
__device__ __forceinline__ void hc_pack_query_limbs(float x, float unit, bool valid, int d,
                                                     int stride, float* packed) {
    int a = valid ? int(rintf(x / unit)) : 0;
    const int lane = (d / stride) & 3;
    #pragma unroll
    for (int b = 0; b < (Skinny ? 2 : 3); ++b) {
        constexpr int base = Skinny ? 256 : 128;
        const int digit = ((a + base / 2) & (base - 1)) - base / 2;
        uint32_t word = uint32_t(uint8_t(digit)) << (lane * 8);
        word |= __shfl_xor(word, stride, 4 * stride);
        word |= __shfl_xor(word, 2 * stride, 4 * stride);
        if (lane == 0) packed[b] = __uint_as_float(word);
        a = (a - digit) / base;
    }
}

// One logical wave packs a complete exact SAW query, in the same lane
// order used by the eight-lane score teams.
__device__ __forceinline__ void hc_prepare_exact_query(const float* query, int2* q, float* unit, float scale) {
    const int lane = threadIdx.x & 31;
    const auto* src = reinterpret_cast<const float4*>(query) + lane;
    const float4 v[2]{src[0], src[32]};
    float peak = 0.f;
    int bad = 0;
    #pragma unroll
    for (const float4 x : v) {
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        bad |= !(isfinite(x.x) && isfinite(x.y) && isfinite(x.z) && isfinite(x.w));
    }
    for (int x = 16; x; x >>= 1) {
        peak = fmaxf(peak, __shfl_xor(peak, x, 32));
        bad |= __shfl_xor(bad, x, 32);
    }
    const float step = peak > 0.f ? fmaxf(peak * (1.f / 32512.f), 0x1p-126f) : 1.f;
    const float inv = 1.f / step;
    if (!lane) *unit = bad ? NAN : step * scale;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float x[4]{v[j].x, v[j].y, v[j].z, v[j].w};
        uint32_t lo = 0, hi = 0;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int z = bad ? 0 : int(rintf(x[d] * inv));
            lo |= uint32_t(uint8_t(z)) << (8 * d);
            hi |= uint32_t(uint8_t((z + 128) >> 8)) << (8 * d);
        }
        q[(lane % 8) * 8 + lane / 8 + j * 4] = make_int2(int(lo), int(hi));
    }
}

constexpr int kExactQueryCells = 2 * 8 * (128 + 1);

template <int RankK, bool Skinny>
__device__ __forceinline__ void hc_prepare_queries(const float* query, float* prepared, const float* vk,
                                      const float* mu, int heads, int scb_head,
                                      int rk, int n_rot, int codec, float* exact_query, float scale, int j,
                                      int kv_heads = 2) {
    const int d = threadIdx.x, hpb = heads / kv_heads;
    if constexpr (Skinny) {
        if (d < 64) {
            const int h = d / 32 * hpb + j;
            hc_prepare_exact_query(query + h * kHeadDim,
                reinterpret_cast<int2*>(exact_query) + h * 64, exact_query + 2 * hpb * 128 + h, scale);
        }
    }
    const int src = (j / hpb) * heads + scb_head * hpb + j % hpb;
    constexpr int limbs = Skinny ? 2 : 3;
    constexpr int packed_rope = Skinny ? limbs * kFastRoPE / 4 : kFastRoPE;
    const int cells = RankK ? packed_rope + limbs * RankK / 4 : n_rot + rk;
    float* out = prepared + size_t(j) * (cells + (RankK ? (Skinny ? 3 : 2) : 1));
    __shared__ float q[kHeadDim], warp_buf[9];
    const float qd = query[size_t(src) * kHeadDim + d];
    q[d] = qd;
    __syncthreads();
    const int cache_dims = codec == int(herd::turbo3::KvCodec::kSaw4K4V) ? n_rot & ~127 : 0;
    if (n_rot && cache_dims != kHeadDim && hc_wht_k(codec)) hc_wht_double128(q, d, true);
    if (!Skinny && d < n_rot) out[d] = d < cache_dims ? qd : q[d];
    float a = 0.0f;
    if constexpr (Skinny) {
        constexpr int cols = 128;
        __shared__ float upper[RankK];
        const int col = d % cols, half = d / cols;
        if (col < RankK) {
            float dot[4]{};
            const int begin = half * (kHeadDim - kFastRoPE) / 2;
            const int end = begin + (kHeadDim - kFastRoPE) / 2;
            #pragma unroll 1
            for (int c = begin; c < end; c += 4) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot[j] = fmaf(q[kFastRoPE + c + j], vk[(c + j) * RankK + col], dot[j]);
            }
            a = (dot[0] + dot[1]) + (dot[2] + dot[3]);
            if (half) upper[col] = a;
        }
        __syncthreads();
        a = d < RankK ? a + upper[d] : 0.0f;
    } else if (d < rk) for (int c = n_rot; c < kHeadDim; ++c)
        a = fmaf(q[c], vk[(c - n_rot) * rk + d], a);
    if constexpr (Skinny) {
        struct QueryStats { float bias, peak, rope_peak; };
        __shared__ QueryStats stats[8];
        const float qr = d < kFastRoPE ? q[d] : 0.f;
        QueryStats v{d >= n_rot ? q[d] * mu[d - n_rot] : 0.f,
                     isfinite(a) ? fabsf(a) : INFINITY,
                     isfinite(qr) ? fabsf(qr) : INFINITY};
        #pragma unroll
        for (int x = 16; x; x >>= 1) {
            v.bias += __shfl_xor(v.bias, x, 32);
            v.peak = fmaxf(v.peak, __shfl_xor(v.peak, x, 32));
            v.rope_peak = fmaxf(v.rope_peak, __shfl_xor(v.rope_peak, x, 32));
        }
        if ((d & 31) == 0) stats[d / 32] = v;
        __syncthreads();
        float bias = 0.f, peak = 0.f, rope_peak = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bias += stats[w].bias;
            peak = fmaxf(peak, stats[w].peak);
        }
        rope_peak = fmaxf(stats[0].rope_peak, stats[1].rope_peak);
        const bool good = isfinite(peak), rope_good = isfinite(rope_peak);
        const float unit = good && peak > 0.f ? fmaxf(peak * (1.f / 32512.f), 0x1p-126f) : 1.f;
        const float rope_unit = rope_good && rope_peak > 0.f ? fmaxf(rope_peak * (1.f / 32512.f), 0x1p-126f) : 1.f;
        if (d < RankK)
            hc_pack_query_limbs<true>(a, unit, good, d, 1, out + packed_rope + 2 * (d / 4));
        if (d < kFastRoPE)
            hc_pack_query_limbs<true>(qr, rope_unit, rope_good, d, 1, out + 2 * (d / 4));
        if (d == 0) {
            out[cells] = good ? bias : NAN;
            out[cells + 1] = unit;
            out[cells + 2] = rope_good ? rope_unit : NAN;
        }
        return;
    }
    float bias = hc_block_sum256(d >= n_rot ? q[d] * mu[d - n_rot] : 0.0f, d, warp_buf);
    if constexpr (RankK != 0 && !Skinny) {
        const bool invalid = hc_block_sum256(isfinite(a) ? 0.0f : 1.0f, d, warp_buf) != 0.0f;
        const float peak = hc_block_max256(fabsf(a), d, warp_buf);
        const float unit = peak > 0.0f ? fmaxf(peak * 0x1p-19f, 0x1p-126f) : 1.0f;
        if (d < RankK)
            hc_pack_query_limbs<false>(a, unit, !invalid, d, 1, out + packed_rope + limbs * (d / 4));
        if (d == 0) out[cells + 1] = unit;
        if (invalid) bias = NAN;
    } else if (d < rk) out[n_rot + d] = a;
    if (d == 0) out[cells] = bias;
}

template <int RankK, bool Skinny = false>
__global__ void hachi_prepare_queries(const float* query, float* prepared, const float* vk,
                                      const float* mu, int heads, int scb_head,
                                      int rk, int n_rot, int codec, float* exact_query, float scale,
                                      int kv_heads = 2) {
    hc_prepare_queries<RankK, Skinny>(query, prepared, vk, mu, heads, scb_head, rk, n_rot,
                                     codec, exact_query, scale, blockIdx.x, kv_heads);
}

// Separate exact and SCB numerators: the latter is rank-sized until the final
// merge. Each CTA sweeps one physical head for all its batched query rows.
constexpr int kDecodeTile = 8;
constexpr int kBatchTokens = 8;
constexpr int kGqaHeads = 8;

using DecodeSources = SkinnySources;

__device__ void hc_load_decode_row(DecodeSources src, int64_t slot, int codec,
                                    float* k, float* v, int lane, int lanes) {
    if (codec == int(herd::turbo3::KvCodec::kSaw4K4V) &&
        ((reinterpret_cast<uintptr_t>(src.k) | reinterpret_cast<uintptr_t>(src.v)) & 15u) == 0) {
        if (lane < 8) {
            const uint4 kw = reinterpret_cast<const uint4*>(src.k)[slot * 8 + lane];
            const uint4 vw = reinterpret_cast<const uint4*>(src.v)[slot * 8 + lane];
            const uint32_t kw32[] = {kw.x, kw.y, kw.z, kw.w};
            const uint32_t vw32[] = {vw.x, vw.y, vw.z, vw.w};
            const float ks = __half2float(__ushort_as_half(src.ks[slot * 2 + lane / 4]));
            const float vs = __half2float(__ushort_as_half(src.vs[slot * 2 + lane / 4]));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    k[lane * 32 + i * 8 + j] = ks * hc_s4_unpack_nib((kw32[i] >> (4 * j)) & 15u);
                    v[lane * 32 + i * 8 + j] = vs * hc_s4_unpack_nib((vw32[i] >> (4 * j)) & 15u);
                }
        }
    } else {
        for (int d = lane; d < kHeadDim; d += lanes) {
            k[d] = hc_unpack_k(src.k, src.ks, slot, 1, 0, d, codec);
            v[d] = hc_unpack_v(src.v, src.vs, slot, 1, 0, d, codec);
        }
    }
}

__device__ void hc_load_factors(const int8_t* codes, const uint16_t* scales,
                                 int row, int rank, float* dst, int lane) {
    const float scale = __half2float(__ushort_as_half(scales[row]));
    for (int i = lane; i < rank; i += 32)
        dst[i] = float(codes[factor_code_offset(row, rank, i)]) * scale;
}

// Exact records [KV head][token][GQA head][split], then SCB records
// [token][GQA head][split], then prepared queries.
// Records are assigned by the launch shape, not the mutable graph frontier.
template <int MaxTokens, bool Factor>
__device__ __forceinline__ void hachi_decode_group_body(
    const float* query, const float* prepared, float* partials, DecodeSources live, DecodeSources exact,
    DecodeSources eb, int heads, int kv_heads, int tokens, int64_t pos, const long long* at,
    int offset, int whole_rows, int room, float scale, int codec, int sink, int mid_len, const int* seal_cutoff,
    int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int rank_k, int rank_v, int rope_dims,
    int exact_splits, int compact_splits) {
    constexpr int tile = kDecodeTile;
    constexpr int key_stride = kHeadDim + 1, value_stride = kHeadDim + 1;
    const int rk = rank_k, rv = rank_v, n_rot = rope_dims;
    constexpr int max_q = MaxTokens * kGqaHeads;
    const int hpb = heads / kv_heads;
    const int kh = Factor ? scb_head : int(blockIdx.x);
    const int d = threadIdx.x;
    const int split = blockIdx.y;
    const int splits = Factor ? int(gridDim.y) : (kh == scb_head ? compact_splits : exact_splits);
    if (split >= splits) return;
    const int nq = tokens * hpb;
    const int64_t p = (at ? at[0] : pos) + offset;
    const int max_vis = int(hc_visible(p, whole_rows ? whole_rows : tokens, room));
    const int mid_end = sink + mid_len;
    const int score_dim = Factor ? n_rot + rk : kHeadDim;
    const int value_dim = Factor ? rv : kHeadDim;

    __shared__ float key[tile][key_stride], value[tile][value_stride];
    __shared__ float kfactor[Factor ? tile : 1][Factor ? kMaxRank + 1 : 1];
    __shared__ float weights[max_q][tile + 1];
    __shared__ float rescales[max_q], sums[max_q], maxima[max_q], bias[max_q];
    alignas(16) extern __shared__ float queries[];
    constexpr int query_tile = 4;
    const int query_cells = ((nq + query_tile - 1) & -query_tile) * score_dim;
    const bool cache_query = query_cells <= kSharedQueryCells;
    const auto query_row = [&](int j) {
        return Factor ? prepared + size_t(j) * (score_dim + 1) :
            query + (size_t(j / hpb) * heads + kh * hpb + j % hpb) * kHeadDim;
    };
    __shared__ int visibility[max_q];
    __shared__ int logical[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif

    if (d < nq) {
        sums[d] = 0.0f;
        maxima[d] = -INFINITY;
        bias[d] = Factor ? query_row(d)[score_dim] : 0.0f;
        visibility[d] = whole_rows ? max_vis : int(hc_visible(p, d / hpb + 1, room));
    }
    if (cache_query) for (int j = 0; j < query_cells / score_dim; ++j) {
        const float* q = query_row(min(j, nq - 1));
        for (int c = d; c < score_dim; c += blockDim.x)
            queries[((j / query_tile) * score_dim + c) * query_tile + j % query_tile] = q[c];
    }
    __syncthreads();

    // Split query and output dimensions on the value side so the rank-96
    // path keeps all waves busy, and each weight feeds multiple FMAs.
    constexpr int value_lanes = Factor ? 32 : 64;
    constexpr int value_groups = 256 / value_lanes;
    constexpr int values_per_lane = (value_stride - 1) / value_lanes;
    constexpr int queries_per_lane = max_q / value_groups;
    const int vd = d % value_lanes, qg = d / value_lanes;
    float acc[queries_per_lane][values_per_lane]{};
    constexpr int lanes = 256 / tile;
    const int lane = d % lanes, row = d / lanes;
    const int sub = d & 7;
    auto scan = [&](int count, int logical_start, DecodeSources src, int src_start,
                    bool compact, int row_stride) {
        const int first = int(hc_split_offset(count, split, splits));
        const int end = int(hc_split_offset(count, split + 1, splits));
        for (int base = first; base < end; base += tile) {
            const int nr = min(tile, end - base);
            if (row < nr) {
                const int i = base + row;
                if (lane == 0) logical[row] = compact ? eb_rows[i] : logical_start + i;
                if constexpr (Factor) {
                    if (rk) hc_load_factors(ak, ks, i, rk, kfactor[row], lane);
                    for (int c = lane; c < n_rot; c += lanes)
                        key[row][c] = hc_unpack_rope(rope, rs, i, n_rot, c);
                    hc_load_factors(av, vs, i, rv, value[row], lane);
                } else {
                    hc_load_decode_row(src, int64_t(src_start + i) * row_stride +
                                       (compact ? 0 : kh), codec, key[row], value[row], lane, lanes);
                }
            }
            __syncthreads();

            // A subgroup handles one key and four queries. Load each key
            // fragment once into registers and reuse it across four dot chains.
            for (int pair = d / 8; pair < ((nq + query_tile - 1) / query_tile) * tile;
                 pair += blockDim.x / 8) {
                const int j = (pair / tile) * query_tile, r = pair % tile;
                if (r >= nr) continue;
                float a[query_tile]{}, b[query_tile]{};
                const auto load = [&](int c) {
                    if (cache_query)
                        return reinterpret_cast<const float4*>(queries)[j / query_tile * score_dim + c];
                    return float4{query_row(j)[c], query_row(min(j+1, nq-1))[c],
                                  query_row(min(j+2, nq-1))[c], query_row(min(j+3, nq-1))[c]};
                };
                const auto dot4 = [](float k, float4 x, float* sum) {
                    sum[0] = fmaf(k, x.x, sum[0]);
                    sum[1] = fmaf(k, x.y, sum[1]);
                    sum[2] = fmaf(k, x.z, sum[2]);
                    sum[3] = fmaf(k, x.w, sum[3]);
                };
                if constexpr (Factor) {
                    for (int c = sub; c < n_rot; c += 8) {
                        const float k = key[r][c];
                        dot4(k, load(c), a);
                    }
                    for (int c = sub; c < rk; c += 8) {
                        const float k = kfactor[r][c];
                        dot4(k, load(n_rot + c), a);
                    }
                } else {
                    #pragma unroll 4
                    for (int c = sub; c < kHeadDim; c += 16) {
                        const float k0 = key[r][c], k1 = key[r][c + 8];
                        dot4(k0, load(c), a);
                        dot4(k1, load(c + 8), b);
                    }
                }
                #pragma unroll
                for (int t = 0; t < query_tile; ++t) {
                    float s = a[t] + b[t];
#if defined(__MUSA_BUILD__)
                    const int _mb = d & ~7;
                    musa_red[d] = s;
                    __syncwarp();
                    s = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 8; ++_mi) s += musa_red[_mb + _mi];
                    __syncwarp();
#else
                    for (int x = 4; x; x >>= 1) s += __shfl_xor(s, x, 8);
#endif
                    if (sub == 0 && j + t < nq) weights[j + t][r] = (s + bias[j + t]) * scale;
                }
            }
            __syncthreads();
            for (int j = d / 8; j < nq; j += blockDim.x / 8) {
                const int visible = visibility[j];
                const float old_max = maxima[j], old_sum = sums[j];
                float m = old_max;
                float scores[tile / 8];
                bool valid = true;
                #pragma unroll
                for (int i = 0; i < tile / 8; ++i) {
                    const int r = sub + i * 8;
                    const bool attend = r < nr && logical[r] < visible;
                    const float s = attend ? weights[j][r] : -INFINITY;
                    valid &= !attend || isfinite(s);
                    m = fmaxf(m, s);
                    scores[i] = s;
                }
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~7;
                    musa_red[d] = m;
                    __syncwarp();
                    m = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 8; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                    __syncwarp();
                }
#else
                for (int x = 4; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 8));
#endif
                const float a = old_sum == 0.0f ? 0.0f : __expf(old_max - m);
                float l = valid ? 0.0f : NAN;
                #pragma unroll
                for (int i = 0; i < tile / 8; ++i) {
                    const float w = scores[i] == -INFINITY ? 0.0f : __expf(scores[i] - m);
                    weights[j][sub + i * 8] = w;
                    l += w;
                }
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~7;
                    musa_red[d] = l;
                    __syncwarp();
                    l = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 8; ++_mi) l += musa_red[_mb + _mi];
                    __syncwarp();
                }
#else
                for (int x = 4; x; x >>= 1) l += __shfl_xor(l, x, 8);
#endif
                if (sub == 0) {
                    rescales[j] = a;
                    sums[j] = fmaf(old_sum, a, l);
                    maxima[j] = m;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < queries_per_lane; ++q) {
                const int j = q * value_groups + qg;
                if (j < nq) {
                    const float alpha = rescales[j];
                    #pragma unroll
                    for (int c = 0; c < values_per_lane; ++c) acc[q][c] *= alpha;
                }
            }
            for (int r = 0; r < nr; ++r) {
                float vals[values_per_lane];
                #pragma unroll
                for (int c = 0; c < values_per_lane; ++c) {
                    const int col = c * value_lanes + vd;
                    vals[c] = col < value_dim ? value[r][col] : 0.0f;
                }
                #pragma unroll
                for (int q = 0; q < queries_per_lane; ++q) {
                    const int j = q * value_groups + qg;
                    if (j >= nq) continue;
                    const float w = weights[j][r];
                    #pragma unroll
                    for (int c = 0; c < values_per_lane; ++c)
                        acc[q][c] = fmaf(w, w != 0.0f ? vals[c] : 0.0f, acc[q][c]);
                }
            }
            __syncthreads();
        }
    };
    const int middle = max(0, min(mid_end, max_vis) - sink);
    if constexpr (Factor) {
        scan(middle, sink, {}, 0, false, 0);
    } else {
        const bool packed = exact.k && exact.v;
        scan(min(sink, max_vis), 0, packed ? exact : live, 0, false, kv_heads);
        if (middle > 0) {
            if (kh == eb_head && eb_kept > 0)
                scan(hc_eb_visible(eb_rows, eb_kept, max_vis), 0, eb, 0, true, 1);
            else if (kh != scb_head)
                scan(middle, sink, live, sink, false, kv_heads);
        }
        const int seal_end = *seal_cutoff;
        scan(max(0, min(seal_end, max_vis) - mid_end), mid_end, packed ? exact : live,
             packed ? sink : mid_end, false, kv_heads);
        scan(max(0, max_vis - seal_end), seal_end, live, seal_end, false, kv_heads);
    }
    #pragma unroll
    for (int q = 0; q < queries_per_lane; ++q) {
        const int j = q * value_groups + qg;
        if (j >= nq) continue;
        const size_t record = Factor ? size_t(j) * splits + split :
            size_t(kh == 1 ? (scb_head == 0 ? compact_splits : exact_splits) : 0) * tokens * hpb +
            size_t(j) * splits + split;
        float* rec = partials + record * decode_record_cells(value_dim);
        #pragma unroll
        for (int c = 0; c < values_per_lane; ++c) {
            const int col = c * value_lanes + vd;
            if (col < value_dim) rec[col] = acc[q][c];
        }
        if (vd == 0) {
            rec[value_dim] = maxima[j];
            rec[value_dim + 1] = sums[j];
        }
    }
}

// Sage factor scan: lanes within a wave own adjacent keys and reuse each
// packed K word across four queries. Value waves share the keys and each
// lane accumulates three rank-96 channels for all eight heads of its token.
template <int MaxTokens, int RankK>
struct SageFactorLds {
    static constexpr int Threads = MaxTokens == 1 ? 128 : 256, Waves = Threads / 32;
    static constexpr int Q = MaxTokens * 8, Groups = Q / 4, Tile = Threads / Groups;
    static constexpr int Shares = Waves / MaxTokens, SoftmaxHeads = Q / Waves;
    static constexpr int Cells = kPackedQueryCells<RankK>;
    static constexpr int KWords = RankK / 4, VWords = kFastVRank / 4, RWords = kFastRoPE / 4;
    alignas(16) float q[Cells][Q];
    uint32_t codes[Tile][(KWords + RWords > VWords ? KWords + RWords : VWords) + 1];
    float ks_lds[Tile], rs_lds[Tile], vs_lds[Tile], unit[Q], bias[Q];
    float scores[Q][Tile + 1], weights[Tile][Q], shrink[Q];
    float reduce[Shares > 1 ? (Shares - 1) * Q * kFastVRank : 1];
};

template <int MaxTokens, int RankK>
__device__ __forceinline__ void hachi_decode_sage_factor(
    const float* prepared, float* partials, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int tokens, int64_t p, int whole_rows, int room, float scale,
    int sink, int mid_len, int split, int splits, SageFactorLds<MaxTokens, RankK>& lds) {
    using Layout = SageFactorLds<MaxTokens, RankK>;
    constexpr int Threads = Layout::Threads, Waves = Threads / 32;
    constexpr int Q = Layout::Q, Groups = Layout::Groups, Tile = Layout::Tile;
    constexpr int Shares = Layout::Shares, SoftmaxHeads = Layout::SoftmaxHeads;
    constexpr int Cells = Layout::Cells, KWords = Layout::KWords, VWords = Layout::VWords, RWords = Layout::RWords;
    auto& q = lds.q;
    auto& codes = lds.codes;
    auto& ks_lds = lds.ks_lds;
    auto& rs_lds = lds.rs_lds;
    auto& vs_lds = lds.vs_lds;
    auto& unit = lds.unit;
    auto& bias = lds.bias;
    auto& scores = lds.scores;
    auto& weights = lds.weights;
    auto& shrink = lds.shrink;
    auto& reduce = lds.reduce;
    const int d = threadIdx.x, w = d / 32, lane = d % 32;
    const int visible = int(hc_visible(p, whole_rows ? whole_rows : tokens, room));
    const int count = max(0, min(sink + mid_len, visible) - sink);
    const int first = int(hc_split_offset(count, split, splits));
    const int end = int(hc_split_offset(count, split + 1, splits));
    for (int i = d; i < Q * Cells; i += Threads) {
        const int j = i / Cells, c = i % Cells;
        q[c][j] = j < tokens * 8 ? prepared[size_t(j) * (Cells + 2) + c] : 0.f;
    }
    if (d < Q) {
        unit[d] = d < tokens * 8 ? prepared[size_t(d) * (Cells + 2) + Cells + 1] : 0.f;
        bias[d] = d < tokens * 8 ? prepared[size_t(d) * (Cells + 2) + Cells] : 0.f;
    }
    __syncthreads();
    const int group = w % Groups, r = (w / Groups) * 32 + lane;
    const int score_token = group / 2;
    const int frontier = whole_rows ? visible : int(hc_visible(p, score_token + 1, room));
    const int tg = w % MaxTokens, share = w / MaxTokens;
    float acc[8][3]{}, mx[SoftmaxHeads], sum[SoftmaxHeads]{};
    #pragma unroll
    for (int t = 0; t < SoftmaxHeads; ++t) mx[t] = -INFINITY;

    for (int base = first; base < end; base += Tile) {
        const int nr = min(Tile, end - base);
        const auto stage = [&](const void* packed, int words, int offset) {
            for (int i = d; i < Tile * words; i += Threads) {
                const int row = i % Tile, j = i / Tile;
                if (row < nr) codes[row][offset + j] = *reinterpret_cast<const uint32_t*>(
                    static_cast<const uint8_t*>(packed) + factor_code_offset(base + row, words * 4, j * 4));
            }
        };
        stage(rope, RWords, 0);
        stage(ak, KWords, RWords);
        if (d < nr) {
            ks_lds[d] = __half2float(__ushort_as_half(ks[base + d]));
            rs_lds[d] = __half2float(__ushort_as_half(rs[base + d]));
        }
        __syncthreads();
        const bool attend = score_token < tokens && r < nr && sink + base + r < frontier;
        float dot[4]{};
        if (attend) {
            for (int j = 0; j < RWords; ++j) {
                const uint32_t word = codes[r][j];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float k = float(int8_t(word >> (8 * c)));
                    const float4 x = *reinterpret_cast<const float4*>(&q[j * 4 + c][group * 4]);
                    dot[0] = fmaf(k, x.x, dot[0]); dot[1] = fmaf(k, x.y, dot[1]);
                    dot[2] = fmaf(k, x.z, dot[2]); dot[3] = fmaf(k, x.w, dot[3]);
                }
            }
            int a[3][4]{};
            for (int j = 0; j < KWords; ++j) {
                const int32_t k = int32_t(codes[r][RWords + j]);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float4 x = *reinterpret_cast<const float4*>(&q[kFastRoPE + 3*j + c][group * 4]);
                    a[c][0] = hc_dot4(k, __float_as_int(x.x), a[c][0]);
                    a[c][1] = hc_dot4(k, __float_as_int(x.y), a[c][1]);
                    a[c][2] = hc_dot4(k, __float_as_int(x.z), a[c][2]);
                    a[c][3] = hc_dot4(k, __float_as_int(x.w), a[c][3]);
                }
            }
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float x = float(a[0][h]) + 128.0f * a[1][h] + 16384.0f * a[2][h];
                const int j = group * 4 + h;
                dot[h] = (fmaf(x, unit[j] * ks_lds[r], fmaf(dot[h], rs_lds[r], bias[j]))) * scale;
            }
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            scores[group * 4 + h][r] = attend ? (isfinite(dot[h]) ? dot[h] : NAN) : -INFINITY;
        __syncthreads();
        stage(av, VWords, 0);
        if (d < nr) vs_lds[d] = __half2float(__ushort_as_half(vs[base + d]));
        #pragma unroll
        for (int t = 0; t < SoftmaxHeads; ++t) {
            const int h = t * Waves + w;
            float peak = mx[t];
            for (int j = lane; j < nr; j += 32) peak = fmaxf(peak, scores[h][j]);
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~31;
                volatile float* musa_red = reduce;
                musa_red[d] = peak;
                __syncwarp();
                peak = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 32; ++_mi) peak = fmaxf(peak, musa_red[_mb + _mi]);
                __syncwarp();
            }
#else
            for (int j = 16; j; j >>= 1) peak = fmaxf(peak, __shfl_xor(peak, j, 32));
#endif
            const float f = mx[t] == -INFINITY ? 0.0f : __expf(mx[t] - peak);
            float z = 0.f;
            for (int j = lane; j < nr; j += 32) {
                const float s = scores[h][j];
                const float v = s == -INFINITY ? 0.0f : __expf(s - peak);
                weights[j][h] = v;
                z += v;
            }
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~31;
                volatile float* musa_red = reduce;
                musa_red[d] = z;
                __syncwarp();
                float _ms = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 32; ++_mi) _ms += musa_red[_mb + _mi];
                __syncwarp();
                sum[t] = fmaf(sum[t], f, _ms);
            }
#else
            sum[t] = fmaf(sum[t], f, hc_sum32(z));
#endif
            mx[t] = peak;
            if (lane == 0) shrink[h] = f;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 8; ++h)
            #pragma unroll
            for (int c = 0; c < 3; ++c) acc[h][c] *= shrink[tg * 8 + h];
        for (int j = share; j < nr; j += Shares) {
            float v[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c)
                v[c] = float(int8_t(codes[j][lane / 4 + c * 8] >> ((lane & 3) * 8))) * vs_lds[j];
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float a = weights[j][tg * 8 + h];
                #pragma unroll
                for (int c = 0; c < 3; ++c) acc[h][c] = fmaf(a, a != 0.0f ? v[c] : 0.0f, acc[h][c]);
            }
        }
        __syncthreads();
    }
    if constexpr (Shares > 1) {
        if (share) for (int h = 0; h < 8; ++h)
            for (int c = 0; c < 3; ++c)
                reduce[((share - 1) * Q + tg * 8 + h) * kFastVRank + 32 * c + lane] = acc[h][c];
        __syncthreads();
    }
    auto record = [&](int t, int h) {
        return partials + (size_t(t * 8 + h) * splits + split) * decode_record_cells(kFastVRank);
    };
    if (share == 0 && tg < tokens) for (int h = 0; h < 8; ++h) {
        float* rec = record(tg, h);
        for (int c = 0; c < 3; ++c) {
            float x = acc[h][c];
            #pragma unroll
            for (int s = 1; s < Shares; ++s) x += reduce[((s - 1) * Q + tg * 8 + h) * kFastVRank + 32 * c + lane];
            rec[32 * c + lane] = x;
        }
    }
    if (lane == 0) for (int t = 0; t < tokens * 8 / Waves; ++t) {
        const int h = t * Waves + w;
        float* rec = record(h / 8, h % 8);
        rec[kFastVRank] = mx[t];
        rec[kFastVRank + 1] = sum[t];
    }
}

template <int MaxTokens>
struct SawExactLds {
    static constexpr int Threads = MaxTokens == 1 ? 128 : 256, Waves = Threads / 32;
    static constexpr int Q = MaxTokens * 8, Groups = Q / 4, Tile = Threads / Groups;
    static constexpr int Shares = Threads / 64 / MaxTokens, SoftmaxHeads = Q / Waves;
    union {
        alignas(16) float q[kHeadDim][Q];
        float reduce[(Shares - 1) * Q * kHeadDim + 1];
    };
    uint32_t codes[Tile][33];
    float scales[Tile][2], scores[Q][Tile + 1], weights[Tile][Q], shrink[Q];
#if defined(__MUSA_BUILD__)
    volatile float musa_red[Threads];
#endif
};

// SAW compact EB scans share the same packed tiles among all GQA heads.
// A wave scores four queries over 32 rows; V uses the same LDS after K's
// reads retire. For n=1/2, multiple shares split the value reduction.
template <int MaxTokens>
__device__ __forceinline__ void hachi_decode_saw_exact(
    const float* query, float* partials, DecodeSources live, DecodeSources exact, DecodeSources eb,
    int heads, int tokens, int64_t p, int whole_rows, int room, float scale,
    int sink, int mid_len, int seal_end, int scb_head, int eb_head, int eb_kept,
    const int32_t* eb_rows, int exact_splits, int compact_splits, int kh, int split, SawExactLds<MaxTokens>& lds) {
    constexpr int Threads = SawExactLds<MaxTokens>::Threads, Waves = Threads / 32;
    constexpr int Q = SawExactLds<MaxTokens>::Q, Groups = SawExactLds<MaxTokens>::Groups, Tile = SawExactLds<MaxTokens>::Tile;
    constexpr int Shares = SawExactLds<MaxTokens>::Shares, SoftmaxHeads = SawExactLds<MaxTokens>::SoftmaxHeads;
    auto& q = lds.q;
    auto& codes = lds.codes;
    auto& scales = lds.scales;
    auto& scores = lds.scores;
    auto& weights = lds.weights;
    auto& shrink = lds.shrink;
    auto& reduce = lds.reduce;
    const int d = threadIdx.x, w = d / 32, lane = d % 32;
    const int hpb = heads / 2;
    const int splits = kh == scb_head ? compact_splits : exact_splits;
    if (split >= splits) return;
    static_assert(MaxTokens <= 4);
    const int visible = int(hc_visible(p, whole_rows ? whole_rows : tokens, room));
    for (int i = d; i < Q * kHeadDim; i += Threads) {
        const int j = i / kHeadDim, c = i % kHeadDim;
        q[c][j] = j < tokens * 8 ? query[(size_t(j / 8) * heads + kh * hpb + j % 8) * kHeadDim + c] : 0.f;
    }
    __syncthreads();
    const int dg = d & 63, tg = (d / 64) % MaxTokens, share = (d / 64) / MaxTokens;
    const int group = w % Groups, r = (w / Groups) * 32 + lane;
    const int token = group / 2, frontier = whole_rows ? visible : int(hc_visible(p, token + 1, room));
    float acc[8][4]{}, mx[SoftmaxHeads], sum[SoftmaxHeads]{};
    #pragma unroll
    for (int t = 0; t < SoftmaxHeads; ++t) mx[t] = -INFINITY;

    auto scan = [&](int count, int logical_start, DecodeSources src, int src_start, bool compact, bool short_span) {
        // Do not pay a whole tile of setup for one exact row in every EB CTA.
        if (count == 0) return;
        const int span_splits = short_span ? min(splits, 1 + (count - 1) / Tile) : splits;
        if (split >= span_splits) return;
        const int first = int(hc_split_offset(count, split, span_splits));
        const int end = int(hc_split_offset(count, split + 1, span_splits));
        const int row_stride = compact ? 1 : 2, head_slot = compact ? 0 : kh;
        for (int base = first; base < end; base += Tile) {
            const int nr = min(Tile, end - base);
            auto stage = [&](const uint8_t* packed, const uint16_t* packed_scales) {
                for (int i = d; i < nr * 8; i += Threads) {
                    const size_t slot = size_t(src_start + base + i / 8) * row_stride + head_slot;
                    const uint4 x = reinterpret_cast<const uint4*>(packed)[slot * 8 + (i & 7)];
                    uint32_t* dst = codes[i / 8] + (i & 7) * 4;
                    dst[0] = x.x; dst[1] = x.y; dst[2] = x.z; dst[3] = x.w;
                }
                for (int i = d; i < nr * 2; i += Threads) {
                    const size_t slot = size_t(src_start + base + i / 2) * row_stride + head_slot;
                    scales[i / 2][i & 1] = __half2float(__ushort_as_half(packed_scales[slot * 2 + (i & 1)]));
                }
            };
            stage(reinterpret_cast<const uint8_t*>(src.k), src.ks);
            __syncthreads();
            float dot[4]{};
            const bool attend = token < tokens && r < nr &&
                (compact ? eb_rows[base + r] : logical_start + base + r) < frontier;
            if (attend) for (int half = 0; half < 2; ++half) {
                float part[4]{};
                for (int j = 0; j < 16; ++j) {
                    const uint32_t word = codes[r][half * 16 + j];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float k = hc_s4_unpack_nib((word >> (4 * c)) & 15u);
                        const float4 x = *reinterpret_cast<const float4*>(&q[half * 128 + j * 8 + c][group * 4]);
                        part[0] = fmaf(k, x.x, part[0]); part[1] = fmaf(k, x.y, part[1]);
                        part[2] = fmaf(k, x.z, part[2]); part[3] = fmaf(k, x.w, part[3]);
                    }
                }
                #pragma unroll
                for (int h = 0; h < 4; ++h) dot[h] = fmaf(part[h], scales[r][half], dot[h]);
            }
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float s = dot[h] * scale;
                scores[group * 4 + h][r] = attend ? (isfinite(s) ? s : NAN) : -INFINITY;
            }
            __syncthreads();
            stage(src.v, src.vs);
            #pragma unroll
            for (int t = 0; t < SoftmaxHeads; ++t) {
                const int h = t * Waves + w;
                float peak = mx[t];
                for (int j = lane; j < nr; j += 32) peak = fmaxf(peak, scores[h][j]);
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~31;
                    volatile float* musa_red = lds.musa_red;
                    musa_red[d] = peak;
                    __syncwarp();
                    peak = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 32; ++_mi) peak = fmaxf(peak, musa_red[_mb + _mi]);
                    __syncwarp();
                }
#else
                for (int j = 16; j; j >>= 1) peak = fmaxf(peak, __shfl_xor(peak, j, 32));
#endif
                const float f = mx[t] == -INFINITY ? 0.0f : __expf(mx[t] - peak);
                float z = 0.f;
                for (int j = lane; j < nr; j += 32) {
                    const float s = scores[h][j];
                    const float v = s == -INFINITY ? 0.0f : __expf(s - peak);
                    weights[j][h] = v;
                    z += v;
                }
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = d & ~31;
                    volatile float* musa_red = lds.musa_red;
                    musa_red[d] = z;
                    __syncwarp();
                    float _ms = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 32; ++_mi) _ms += musa_red[_mb + _mi];
                    __syncwarp();
                    sum[t] = fmaf(sum[t], f, _ms);
                }
#else
                sum[t] = fmaf(sum[t], f, hc_sum32(z));
#endif
                mx[t] = peak;
                if (lane == 0) shrink[h] = f;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 8; ++h)
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[h][c] *= shrink[tg * 8 + h];
            for (int j = share; j < nr; j += Shares) {
                const uint32_t word = codes[j][dg / 2] >> ((dg & 1) * 16);
                const float s = scales[j][dg / 32];
                float v[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) v[c] = float(hc_s4_unpack_nib((word >> (4 * c)) & 15u)) * s;
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float a = weights[j][tg * 8 + h];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[h][c] = fmaf(a, a != 0.0f ? v[c] : 0.0f, acc[h][c]);
                }
            }
            __syncthreads();
        }
    };
    const bool copied = exact.k && exact.v;
    const int mid_end = sink + mid_len;
    #pragma unroll 1
    for (int section = 0; section < 4; ++section) {
        int count = 0, logical_start = 0, src_start = 0;
        bool compact = false;
        DecodeSources src = live;
        if (section == 0) {
            count = min(sink, visible);
            if (copied) src = exact;
        } else if (section == 1) {
            const int middle = max(0, min(mid_end, visible) - sink);
            if (middle > 0) {
                if (kh == eb_head && eb_kept > 0) {
                    count = hc_eb_visible(eb_rows, eb_kept, visible);
                    src = eb;
                    compact = true;
                } else if (kh != scb_head) {
                    count = middle;
                    logical_start = sink;
                    src_start = sink;
                }
            }
        } else if (section == 2) {
            count = max(0, min(seal_end, visible) - mid_end);
            logical_start = mid_end;
            src_start = copied ? sink : mid_end;
            if (copied) src = exact;
        } else {
            count = max(0, visible - seal_end);
            logical_start = seal_end;
            src_start = seal_end;
        }
        scan(count, logical_start, src, src_start, compact, section != 1);
    }
    // Empty final spans do not execute the scan's closing barrier; all query
    // reads must retire before the overlapping reduction buffer is written.
    __syncthreads();
    if constexpr (Shares > 1) {
        if (share) for (int h = 0; h < 8; ++h)
            for (int c = 0; c < 4; ++c)
                reduce[((share - 1) * Q + tg * 8 + h) * kHeadDim + 4 * dg + c] = acc[h][c];
        __syncthreads();
    }
    const size_t base = kh == 1 ? size_t(scb_head == 0 ? compact_splits : exact_splits) * tokens * 8 : 0;
    auto record = [&](int t, int h) {
        return partials + (base + size_t(t * 8 + h) * splits + split) * decode_record_cells(kHeadDim);
    };
    if (share == 0 && tg < tokens) for (int h = 0; h < 8; ++h) {
        float* rec = record(tg, h) + 4 * dg;
        for (int c = 0; c < 4; ++c) {
            float x = acc[h][c];
            #pragma unroll
            for (int s = 1; s < Shares; ++s) x += reduce[((s - 1) * Q + tg * 8 + h) * kHeadDim + 4 * dg + c];
            rec[c] = x;
        }
    }
    if (lane == 0) for (int t = 0; t < tokens * 8 / Waves; ++t) {
        const int h = t * Waves + w;
        float* rec = record(h / 8, h % 8);
        rec[kHeadDim] = mx[t];
        rec[kHeadDim + 1] = sum[t];
    }
}

__device__ __forceinline__ uint32_t hc_extend_saw_nibbles(uint32_t x) {
    x &= 0x0f0f0f0fu;
    return x | ((x & 0x08080808u) * 30u);
}

// Sixteen lanes own one GQA head and two halves of a 32-row factor panel.
// This uses the same CTA width as the exact SAW scan, so their disjoint
// split ranges can share one grid and run concurrently.
template <int RankK, int Width = 1>
struct SkinnyFactorLds {
    uint32_t k[kFastRoPE / 4 + RankK / 4][32];
    uint32_t v[kFastVRank / 4][33];
    float weight[Width * 8][32], key_scale[32], rope_scale[32], value_scale[32];
};

template <int RankK, int Width = 1>
__device__ __forceinline__ void hachi_decode_skinny_factor(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int visible, float scale, int sink, int mid_len, int split, int splits,
    SkinnyFactorLds<RankK, Width>& lds, int max_visible, bool active = true) {
    constexpr int tile = 32, value_words = kFastVRank / 4;
    constexpr int key_words = RankK / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = 2 * (rope_words + key_words);
    const int d = threadIdx.x, h = (d & 127) / 16, lane = d % 16;
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[128 * Width];
#endif
    const auto middle = [&](int n) { return max(0, min(sink + mid_len, n) - sink); };
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int limit = int(hc_split_offset(panels, split + 1, splits)) * tile;
    const int end = min(limit, middle(visible));
    const int load_end = min(limit, middle(max_visible));
    const auto* q = prepared + h * (cells + 3);
    const float bias = q[cells], unit = q[cells + 1], rope_unit = q[cells + 2];
    const int weight_head = d / 16;
    float numerator[6]{}, peak = -INFINITY, mass = 0.0f;
    for (int base = first; base < load_end; base += tile) {
        const auto stage = [&](const int8_t* src, auto& dst, int offset, int words) {
            for (int i = d; i < words * tile / 4; i += 128 * Width) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = offset + i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), lds.k, 0, rope_words);
        stage(ak, lds.k, rope_words, key_words);
        stage(av, lds.v, 0, value_words);
        if (d < min(tile, load_end - base)) {
            lds.key_scale[d] = __half2float(__ushort_as_half(ks[base + d]));
            lds.rope_scale[d] = __half2float(__ushort_as_half(rs[base + d]));
            lds.value_scale[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        const int nr = min(tile, end - base);
        if (active && nr > 0) {
            float scores[2]{-INFINITY, -INFINITY};
            int a[2][2][2]{}, k[2][2][2]{};
            #pragma unroll 4
            for (int c = 0; c < rope_words; ++c) {
                const int lo = __float_as_int(q[2 * c]), hi = __float_as_int(q[2 * c + 1]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) if (lane + 16 * j < nr) {
                    const int32_t x = lds.k[c][lane + 16 * j];
                    a[j][c & 1][0] = hc_dot4(x, lo, a[j][c & 1][0]);
                    a[j][c & 1][1] = hc_dot4(x, hi, a[j][c & 1][1]);
                }
            }
            #pragma unroll 4
            for (int c = rope_words; c < rope_words + key_words; ++c) {
                const int lo = __float_as_int(q[2 * c]), hi = __float_as_int(q[2 * c + 1]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) if (lane + 16 * j < nr) {
                    const int32_t x = lds.k[c][lane + 16 * j];
                    k[j][c & 1][0] = hc_dot4(x, lo, k[j][c & 1][0]);
                    k[j][c & 1][1] = hc_dot4(x, hi, k[j][c & 1][1]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = lane + 16 * j;
                if (r < nr) {
                    const float dot = float(k[j][0][0] + k[j][1][0] + 256 * (k[j][0][1] + k[j][1][1]));
                    const float rope_dot = float(a[j][0][0] + a[j][1][0] + 256 * (a[j][0][1] + a[j][1][1]));
                    scores[j] = (fmaf(dot, unit * lds.key_scale[r], rope_dot * (rope_unit * lds.rope_scale[r])) + bias) * scale;
                }
            }
            float m = fmaxf(peak, fmaxf(scores[0], scores[1]));
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~15;
                musa_red[d] = m;
                __syncwarp();
                m = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 16; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                __syncwarp();
            }
#else
            for (int x = 8; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 16));
#endif
            const float f = mass == 0.0f ? 0.0f : __expf(peak - m);
            float total = 0.f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = lane + 16 * j;
                const float z = r < nr ? __expf(scores[j] - m) : 0.0f;
                lds.weight[weight_head][r] = z != 0.0f ? z * lds.value_scale[r] : 0.0f;
                total += z;
            }
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~15;
                musa_red[d] = total;
                __syncwarp();
                total = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 16; ++_mi) total += musa_red[_mb + _mi];
                __syncwarp();
            }
#else
            for (int x = 8; x; x >>= 1) total += __shfl_xor(total, x, 16);
#endif
            peak = m;
            mass = fmaf(mass, f, total);
            __syncwarp();
            for (float& x : numerator) x *= f;
            #pragma unroll 4
            for (int r = 0; r < nr; ++r) {
                const float w = lds.weight[weight_head][r];
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    const auto x = lds.v[4 * i + lane / 4][r];
                    numerator[i] = fmaf(w, float(int8_t(x >> (8 * (lane & 3)))), numerator[i]);
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    float* rec = out + (size_t(h) * splits + split) * decode_record_cells(kFastVRank);
    for (int i = 0; i < 6; ++i) rec[16 * i + lane] = numerator[i];
    if (!lane) { rec[kFastVRank] = peak; rec[kFastVRank + 1] = mass; }
}

template <int MaxTokens, bool Factor>
__global__ __launch_bounds__(256, 2) void hachi_decode_group_kernel(
    const float* query, const float* prepared, float* partials, DecodeSources live, DecodeSources exact,
    DecodeSources eb, int heads, int kv_heads, int tokens, int64_t pos, const long long* at,
    int offset, int whole_rows, int room, float scale, int codec, int sink, int mid_len, const int* seal_cutoff,
    int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int rank_k, int rank_v, int rope_dims,
    int exact_splits, int compact_splits) {
    hachi_decode_group_body<MaxTokens, Factor>(
        query, prepared, partials, live, exact, eb, heads, kv_heads, tokens, pos, at,
        offset, whole_rows, room, scale, codec, sink, mid_len, seal_cutoff,
        scb_head, eb_head, eb_kept, eb_rows, ak, ks, rope, rs, av, vs,
        rank_k, rank_v, rope_dims, exact_splits, compact_splits);
}

// Factor=true (<8, true>) fits in 128 VGPR with zero spill (139V -> 128V, priv=0) on gfx1030.
// Keep Factor=false untouched to avoid spills (<2/4/8, false> would spill 16/144/496 B).
template <int MaxTokens>
__global__ __launch_bounds__(256, 2)
#if defined(__HIP_PLATFORM_AMD__)
__attribute__((amdgpu_waves_per_eu(4)))
#endif
void hachi_decode_group_factor_kernel(
    const float* query, const float* prepared, float* partials, DecodeSources live, DecodeSources exact,
    DecodeSources eb, int heads, int kv_heads, int tokens, int64_t pos, const long long* at,
    int offset, int whole_rows, int room, float scale, int codec, int sink, int mid_len, const int* seal_cutoff,
    int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int rank_k, int rank_v, int rope_dims,
    int exact_splits, int compact_splits) {
    hachi_decode_group_body<MaxTokens, true>(
        query, prepared, partials, live, exact, eb, heads, kv_heads, tokens, pos, at,
        offset, whole_rows, room, scale, codec, sink, mid_len, seal_cutoff,
        scb_head, eb_head, eb_kept, eb_rows, ak, ks, rope, rs, av, vs,
        rank_k, rank_v, rope_dims, exact_splits, compact_splits);
}

// At long contexts, each factor CTA sweeps several panels. One full wave
// per head keeps each query operand uniform and scores one row per lane.
template <int RankK>
__global__ __launch_bounds__(256, 4) void hachi_decode_skinny_factor_wide(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len) {
    constexpr int tile = 32, value_words = kFastVRank / 4;
    constexpr int key_words = RankK / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = 2 * (rope_words + key_words);
    const int d = threadIdx.x, h = d / 32, lane = d % 32;
    const int split = blockIdx.x, splits = gridDim.x;
    const int count = max(0, min(sink + mid_len, int(hc_visible(at ? *at : pos, 1, room))) - sink);
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int end = min(count, int(hc_split_offset(panels, split + 1, splits)) * tile);
    // The projected query address is uniform across a logical wave. Promote
    // it explicitly so each dot operand is fetched once, not once per lane.
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_readfirstlane)
    const int query_head = warpSize == 32 ? __builtin_amdgcn_readfirstlane(h) : h;
#else
    const int query_head = h;
#endif
    const float* q = prepared + query_head * (cells + 3);
    const float bias = q[cells], unit = q[cells + 1], rope_unit = q[cells + 2];
    __shared__ uint32_t rk[rope_words][tile];
    __shared__ uint32_t kk[key_words][tile];
    __shared__ uint32_t vv[value_words][tile + 4];
    __shared__ float weight[8][tile], sk[tile], sr[tile], sv[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif
    float numerator[3]{}, peak = -INFINITY, mass = 0.0f;
    for (int base = first; base < end; base += tile) {
        const int nr = min(tile, end - base);
        // Panels are padded to 32 rows, including the final panel. Four
        // neighboring rows share one aligned load, even at a clipped frontier.
        const auto stage = [&](const int8_t* src, auto& dst, int words) {
            for (int i = d; i < words * tile / 4; i += 256) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), rk, rope_words);
        stage(ak, kk, key_words);
        stage(av, vv, value_words);
        if (d < nr) {
            sk[d] = __half2float(__ushort_as_half(ks[base + d]));
            sr[d] = __half2float(__ushort_as_half(rs[base + d]));
            sv[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        float score = -INFINITY;
        if (lane < nr) {
            int a[2]{}, k[2]{};
            #pragma unroll 4
            for (int i = 0; i < rope_words; ++i) {
                const int32_t x = rk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) a[b] = hc_dot4(x, __float_as_int(q[2 * i + b]), a[b]);
            }
            #pragma unroll 4
            for (int i = 0; i < key_words; ++i) {
                const int32_t x = kk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) k[b] = hc_dot4(x, __float_as_int(q[2 * (rope_words + i) + b]), k[b]);
            }
            const float dot = float(k[0] + 256 * k[1]);
            const float rope_dot = float(a[0] + 256 * a[1]);
            score = (fmaf(dot, unit * sk[lane], rope_dot * (rope_unit * sr[lane])) + bias) * scale;
        }
        float m = fmaxf(peak, score);
#if defined(__MUSA_BUILD__)
        {
            const int _mb = d & ~31;
            musa_red[d] = m;
            __syncwarp();
            m = musa_red[_mb];
            #pragma unroll
            for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
            __syncwarp();
        }
#else
        for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
        const float f = mass == 0.0f ? 0.0f : __expf(peak - m);
        const float z = lane < nr ? __expf(score - m) : 0.0f;
        peak = m;
        mass = fmaf(mass, f, hc_sum32(z));
        weight[h][lane] = z != 0.0f ? z * sv[lane] : 0.0f;
        __syncwarp();
        for (float& x : numerator) x *= f;
        #pragma unroll 4
        for (int r = 0; r < nr; ++r) {
            const float a = weight[h][r];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const auto x = vv[8 * i + lane / 4][r];
                numerator[i] = fmaf(a, float(int8_t(x >> (8 * (lane & 3)))), numerator[i]);
            }
        }
        __syncthreads();
    }
    float* rec = out + (size_t(h) * splits + split) * decode_record_cells(kFastVRank);
    for (int i = 0; i < 3; ++i) rec[32 * i + lane] = numerator[i];
    if (!lane) { rec[kFastVRank] = peak; rec[kFastVRank + 1] = mass; }
}

// Aggressive (RankK=32, RankV=32, RoPE=64) skinny factor scan: 1 register per V channel
// instead of 3, 6.7 KiB static SMEM (<< 28672 B mp_21 cap), 0 bare __shfl under __MUSA_BUILD__.
__global__ __launch_bounds__(256, 4) void hachi_decode_skinny_factor_r32(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len) {
    constexpr int kRank32 = 32;
    constexpr int tile = 32, value_words = kRank32 / 4;
    constexpr int key_words = kRank32 / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = 2 * (rope_words + key_words);
    const int d = threadIdx.x, h = d / 32, lane = d % 32;
    const int split = blockIdx.x, splits = gridDim.x;
    const int count = max(0, min(sink + mid_len, int(hc_visible(at ? *at : pos, 1, room))) - sink);
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int end = min(count, int(hc_split_offset(panels, split + 1, splits)) * tile);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_readfirstlane)
    const int query_head = warpSize == 32 ? __builtin_amdgcn_readfirstlane(h) : h;
#else
    const int query_head = h;
#endif
    const float* q = prepared + query_head * (cells + 3);
    const float bias = q[cells], unit = q[cells + 1], rope_unit = q[cells + 2];
    __shared__ uint32_t rk[rope_words][tile];
    __shared__ uint32_t kk[key_words][tile];
    __shared__ uint32_t vv[value_words][tile + 4];
    __shared__ float weight[8][tile], sk[tile], sr[tile], sv[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif
    float numerator = 0.0f, peak = -INFINITY, mass = 0.0f;
    for (int base = first; base < end; base += tile) {
        const int nr = min(tile, end - base);
        const auto stage = [&](const int8_t* src, auto& dst, int words) {
            for (int i = d; i < words * tile / 4; i += 256) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), rk, rope_words);
        stage(ak, kk, key_words);
        stage(av, vv, value_words);
        if (d < nr) {
            sk[d] = __half2float(__ushort_as_half(ks[base + d]));
            sr[d] = __half2float(__ushort_as_half(rs[base + d]));
            sv[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        float score = -INFINITY;
        if (lane < nr) {
            int a[2]{}, k[2]{};
            #pragma unroll 4
            for (int i = 0; i < rope_words; ++i) {
                const int32_t x = rk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) a[b] = hc_dot4(x, __float_as_int(q[2 * i + b]), a[b]);
            }
            #pragma unroll 4
            for (int i = 0; i < key_words; ++i) {
                const int32_t x = kk[i][lane];
                #pragma unroll
                for (int b = 0; b < 2; ++b) k[b] = hc_dot4(x, __float_as_int(q[2 * (rope_words + i) + b]), k[b]);
            }
            const float dot = float(k[0] + 256 * k[1]);
            const float rope_dot = float(a[0] + 256 * a[1]);
            score = (fmaf(dot, unit * sk[lane], rope_dot * (rope_unit * sr[lane])) + bias) * scale;
        }
        float m = fmaxf(peak, score);
#if defined(__MUSA_BUILD__)
        {
            const int _mb = d & ~31;
            musa_red[d] = m;
            __syncwarp();
            m = musa_red[_mb];
            #pragma unroll
            for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
            __syncwarp();
        }
#else
        for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
        const float f = mass == 0.0f ? 0.0f : __expf(peak - m);
        const float z = lane < nr ? __expf(score - m) : 0.0f;
        peak = m;
        mass = fmaf(mass, f, hc_sum32(z));
        weight[h][lane] = z != 0.0f ? z * sv[lane] : 0.0f;
        __syncwarp();
        numerator *= f;
        #pragma unroll 4
        for (int r = 0; r < nr; ++r) {
            const float a = weight[h][r];
            const auto x = vv[lane / 4][r];
            numerator = fmaf(a, float(int8_t(x >> (8 * (lane & 3)))), numerator);
        }
        __syncthreads();
    }
    float* rec = out + (size_t(h) * splits + split) * decode_record_cells(kRank32);
    rec[lane] = numerator;
    if (!lane) { rec[kRank32] = peak; rec[kRank32 + 1] = mass; }
}

// Batched (1..MaxTokens) aggressive (RankK=32, RankV=32, RoPE=64) factor scan.
template <int MaxTokens>
__global__ __launch_bounds__(256, 4) void hachi_decode_batched_factor_r32(
    const float* prepared, float* out, const int8_t* ak, const uint16_t* ks,
    const uint8_t* rope, const uint16_t* rs, const int8_t* av, const uint16_t* vs,
    int tokens, int64_t pos, const long long* at, int offset, int whole_rows, int room,
    float scale, int sink, int mid_len) {
    constexpr int kRank32 = 32;
    constexpr int tile = 32, value_words = kRank32 / 4;
    constexpr int key_words = kRank32 / 4, rope_words = kFastRoPE / 4;
    constexpr int cells = kFastRoPE + 3 * key_words;
    const int d = threadIdx.x, h = d / 32, lane = d % 32;
    const int split = blockIdx.x, splits = gridDim.x;
    const int64_t p0 = (at ? *at : pos) + offset;
    const int64_t max_vis = hc_visible(p0, whole_rows ? whole_rows : tokens, room);
    const int count = max(0, min(sink + mid_len, int(max_vis)) - sink);
    const int panels = (mid_len + tile - 1) / tile;
    const int first = int(hc_split_offset(panels, split, splits)) * tile;
    const int end = min(count, int(hc_split_offset(panels, split + 1, splits)) * tile);
    __shared__ uint32_t rk[rope_words][tile];
    __shared__ uint32_t kk[key_words][tile];
    __shared__ uint32_t vv[value_words][tile + 4];
    __shared__ float weight[8][tile], sk[tile], sr[tile], sv[tile];
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[256];
#endif
    float numerator[MaxTokens];
    float peak[MaxTokens];
    float mass[MaxTokens];
    #pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        numerator[t] = 0.0f;
        peak[t] = -INFINITY;
        mass[t] = 0.0f;
    }
    for (int base = first; base < end; base += tile) {
        const int nr = min(tile, end - base);
        const auto stage = [&](const int8_t* src, auto& dst, int words) {
            for (int i = d; i < words * tile / 4; i += 256) {
                const uint4 x = reinterpret_cast<const uint4*>(src)[size_t(base) * words / 4 + i];
                const int c = i / (tile / 4), r = (i % (tile / 4)) * 4;
                dst[c][r] = x.x;
                dst[c][r + 1] = x.y;
                dst[c][r + 2] = x.z;
                dst[c][r + 3] = x.w;
            }
        };
        stage(reinterpret_cast<const int8_t*>(rope), rk, rope_words);
        stage(ak, kk, key_words);
        stage(av, vv, value_words);
        if (d < nr) {
            sk[d] = __half2float(__ushort_as_half(ks[base + d]));
            sr[d] = __half2float(__ushort_as_half(rs[base + d]));
            sv[d] = __half2float(__ushort_as_half(vs[base + d]));
        }
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < tokens; ++t) {
            const int64_t vis_t = hc_visible(p0, whole_rows ? whole_rows : (t + 1), room);
            const int nr_t = max(0, min(nr, int(vis_t) - sink - base));
            const float* q = prepared + size_t(t * 8 + h) * (cells + 2);
            const float bias = q[cells], unit = q[cells + 1];
            float score = -INFINITY;
            if (lane < nr_t) {
                float rope_dot = 0.0f;
                #pragma unroll 4
                for (int i = 0; i < rope_words; ++i) {
                    const uint32_t x = rk[i][lane];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        rope_dot = fmaf(q[4 * i + j], float(int8_t(x >> (8 * j))), rope_dot);
                }
                int k[3]{};
                #pragma unroll 4
                for (int i = 0; i < key_words; ++i) {
                    const int32_t x = kk[i][lane];
                    #pragma unroll
                    for (int b = 0; b < 3; ++b)
                        k[b] = hc_dot4(x, __float_as_int(q[kFastRoPE + 3 * i + b]), k[b]);
                }
                const float dot = float(k[0] + 128 * k[1] + 16384 * k[2]);
                score = (fmaf(dot, unit * sk[lane], rope_dot * sr[lane]) + bias) * scale;
            }
            float m = fmaxf(peak[t], score);
#if defined(__MUSA_BUILD__)
            {
                const int _mb = d & ~31;
                musa_red[d] = m;
                __syncwarp();
                m = musa_red[_mb];
                #pragma unroll
                for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                __syncwarp();
            }
#else
            for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
            const float f = mass[t] == 0.0f ? 0.0f : __expf(peak[t] - m);
            const float z = lane < nr_t ? __expf(score - m) : 0.0f;
            peak[t] = m;
            mass[t] = fmaf(mass[t], f, hc_sum32(z));
            weight[h][lane] = z != 0.0f ? z * sv[lane] : 0.0f;
            __syncwarp();
            numerator[t] *= f;
            #pragma unroll 4
            for (int r = 0; r < nr_t; ++r) {
                const float a = weight[h][r];
                const auto x = vv[lane / 4][r];
                numerator[t] = fmaf(a, float(int8_t(x >> (8 * (lane & 3)))), numerator[t]);
            }
            __syncwarp();
        }
        __syncthreads();
    }
    for (int t = 0; t < tokens; ++t) {
        float* rec = out + (size_t(t * 8 + h) * splits + split) * decode_record_cells(kRank32);
        rec[lane] = numerator[t];
        if (!lane) { rec[kRank32] = peak[t]; rec[kRank32 + 1] = mass[t]; }
    }
}

// Eight score lanes cooperate on each SAW row. A 128-thread CTA shares the
// packed value tile across the GQA group and owns two output channels per lane.
template <int RankK>
__device__ __forceinline__ void hc_decode_skinny(
    const float* query, float* out, DecodeSources live, DecodeSources exact, DecodeSources eb,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len,
    const int* seal_cutoff, int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    int exact_splits, int compact_splits, const float* prepared, float* factor_out,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int factor_splits, const float* exact_query, int delta = 1) {
    constexpr int tile = 32;
    struct ExactLds {
        int2 q[8][8][8];
        float unit[8], weights[2][tile][9], shrink[8], value_scale[tile][2];
        uint4 values[tile][8];
    };
    union Storage {
        ExactLds exact;
        SkinnyFactorLds<RankK> factor;
    };
    __shared__ Storage storage;
    const int visible = int(hc_visible(at ? *at : pos, delta, room));
    int block = blockIdx.x;
    if constexpr (RankK > 0) {
        // Interleave both limbs so an entire dispatch wave does not have to
        // finish the longer scan before it can start the shorter one.
        const int pairs = min(factor_splits, exact_splits + compact_splits);
        const bool paired = block < 2 * pairs;
        const int f = paired ? block / 2 : block - pairs;
        if (paired ? block % 2 : f < factor_splits) {
            if (!threadIdx.x) ::new (&storage.factor) SkinnyFactorLds<RankK>;
            __syncthreads();
            hachi_decode_skinny_factor<RankK>(prepared, factor_out, ak, ks, rope, rs, av, vs,
                visible, scale, sink, mid_len, f, factor_splits, storage.factor, visible);
            return;
        }
        block = paired ? f : block - factor_splits;
    }
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, sub = tid % 8;
#if defined(__MUSA_BUILD__)
    __shared__ volatile float musa_red[128];
#endif
    const int n0 = scb_head == 0 ? compact_splits : exact_splits;
    const int kh = block >= n0, splits = kh == scb_head ? compact_splits : exact_splits;
    const int split = block - kh * n0;
    if (!tid) ::new (&storage.exact) ExactLds;
    __syncthreads();
    auto& q = storage.exact.q;
    auto& unit = storage.exact.unit;
    auto& weights = storage.exact.weights;
    auto& shrink = storage.exact.shrink;
    auto& value_scale = storage.exact.value_scale;
    auto& values = storage.exact.values;
    if (exact_query) {
        const auto* packed = reinterpret_cast<const int2*>(exact_query) + kh * 8 * 64;
        auto* dst = reinterpret_cast<int2*>(q);
        for (int i = tid; i < 8 * 64; i += 128) dst[i] = packed[i];
        if (tid < 8) unit[tid] = exact_query[16 * 128 + kh * 8 + tid];
    } else for (int h = wave; h < 8; h += 4) {
        hc_prepare_exact_query(query + (kh * 8 + h) * kHeadDim,
                               reinterpret_cast<int2*>(q[h]), unit + h, scale);
    }
    __syncthreads();
    float acc[8][2]{}, peak[2]{-INFINITY, -INFINITY}, mass[2]{};
    auto scan = [&](int count, DecodeSources src, int src_first, bool compact, bool short_span) {
        if (!count) return;
        const int span_splits = short_span ? min(splits, (count + tile - 1) / tile) : splits;
        if (split >= span_splits) return;
        const int first = int(hc_split_offset(count, split, span_splits));
        const int end = int(hc_split_offset(count, split + 1, span_splits));
        const int stride = compact ? 1 : 2, head = compact ? 0 : kh;
        for (int base = first; base < end; base += tile) {
            const int nr = min(tile, end - base);
            const size_t slot0 = size_t(src_first + base + tid / 8) * stride + head;
            const uint4* keys = reinterpret_cast<const uint4*>(src.k) + slot0 * 8 + sub;
            const uint4* vals = reinterpret_cast<const uint4*>(src.v) + slot0 * 8 + sub;
            // Start both row loads before the dot chains. Short or clipped
            // spans may touch unmapped live pages, so mask before fetching.
            const bool lo_row = tid / 8 < nr, hi_row = tid / 8 + 16 < nr;
#if !defined(__MUSA_BUILD__)
            const uint4 k0 = lo_row ? keys[0] : uint4{};
            const uint4 k1 = hi_row ? keys[16 * stride * 8] : uint4{};
#endif
            if (lo_row) values[tid / 8][sub] = vals[0];
            if (hi_row) values[tid / 8 + 16][sub] = vals[16 * stride * 8];
            #pragma unroll
            for (int jrow = 0; jrow < 2; ++jrow) {
                const int r = tid / 8 + jrow * 16;
                if (r >= nr) continue;
                const size_t slot = slot0 + jrow * 16 * stride;
#if defined(__MUSA_BUILD__)
                const uint4 x = jrow == 0 ? keys[0] : keys[16 * stride * 8];
#else
                const uint4 x = jrow == 0 ? k0 : k1;
#endif
                int k[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t w32 = (j < 2) ? x.x : (j < 4) ? x.y : (j < 6) ? x.z : x.w;
                    const uint32_t word = w32 >> ((j % 2) * 16);
                    k[j] = int(hc_extend_saw_nibbles((word & 15u) | ((word & 240u) << 4) |
                                                   ((word & 3840u) << 8) | ((word & 61440u) << 12)));
                }
                const float norm = __half2float(__ushort_as_half(src.ks[slot * 2 + sub / 4]));
                #pragma unroll 1
                for (int h = 0; h < 8; ++h) {
                    int lo[2]{}, hi[2]{};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int2 a = q[h][j][sub];
                        lo[j % 2] = hc_dot4(k[j], a.x, lo[j % 2]);
                        hi[j % 2] = hc_dot4(k[j], a.y, hi[j % 2]);
                    }
                    float z = float(lo[0] + lo[1] + 256 * (hi[0] + hi[1])) * norm;
#if defined(__MUSA_BUILD__)
                    {
                        const int _mb = tid & ~7;
                        musa_red[tid] = z;
                        __syncwarp();
                        z = musa_red[_mb];
                        #pragma unroll
                        for (int _mi = 1; _mi < 8; ++_mi) z += musa_red[_mb + _mi];
                        __syncwarp();
                    }
#else
                    for (int x = 4; x; x >>= 1) z += __shfl_xor(z, x, 8);
#endif
                    if (sub == h) weights[0][r][h] = z * unit[h];
                }
            }
            if (tid < nr) {
                const size_t slot = size_t(src_first + base + tid) * stride + head;
                const uint32_t v = reinterpret_cast<const uint32_t*>(src.vs)[slot];
                value_scale[tid][0] = __half2float(__ushort_as_half(uint16_t(v)));
                value_scale[tid][1] = __half2float(__ushort_as_half(uint16_t(v >> 16)));
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int h = 2 * wave + j;
                const float score = lane < nr ? weights[0][lane][h] : -INFINITY;
                float m = fmaxf(peak[j], score);
#if defined(__MUSA_BUILD__)
                {
                    const int _mb = tid & ~31;
                    musa_red[tid] = m;
                    __syncwarp();
                    m = musa_red[_mb];
                    #pragma unroll
                    for (int _mi = 1; _mi < 32; ++_mi) m = fmaxf(m, musa_red[_mb + _mi]);
                    __syncwarp();
                }
#else
                for (int x = 16; x; x >>= 1) m = fmaxf(m, __shfl_xor(m, x, 32));
#endif
                const float f = mass[j] == 0.f ? 0.f : __expf(peak[j] - m);
                const float z = lane < nr ? __expf(score - m) : 0.f;
                peak[j] = m;
                mass[j] = fmaf(mass[j], f, hc_sum32(z));
                weights[0][lane][h] = z != 0.f ? z * value_scale[lane][0] : 0.f;
                weights[1][lane][h] = z != 0.f ? z * value_scale[lane][1] : 0.f;
                if (!lane) shrink[h] = f;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 8; ++h) for (float& a : acc[h]) a *= shrink[h];
#if defined(__MUSA_BUILD__)
            #pragma unroll 1
#else
            #pragma unroll 2
#endif
            for (int r = 0; r < nr; ++r) {
                const unsigned word = reinterpret_cast<const uint32_t*>(values[r])[tid / 4];
                const unsigned byte = word >> (8 * (tid % 4));
                const float a = float(hc_s4_unpack_nib(byte));
                const float b = float(hc_s4_unpack_nib(byte >> 4));
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float w = weights[tid / 64][r][h];
                    acc[h][0] = fmaf(w, a, acc[h][0]);
                    acc[h][1] = fmaf(w, b, acc[h][1]);
                }
            }
            __syncthreads();
        }
    };
    const bool copied = exact.k && exact.v;
    const int seal_end = *seal_cutoff, mid_end = sink + mid_len;
    #pragma unroll 1
    for (int section = 0; section < 4; ++section) {
        int rows, first;
        const bool compact = section == 1 && kh == eb_head && eb_kept > 0;
        DecodeSources planes = live;
        if (section == 0) {
            rows = min(sink, visible);
            first = 0;
            if (copied) planes = exact;
        } else if (section == 1) {
            rows = compact ? hc_eb_visible(eb_rows, eb_kept, visible) :
                kh != scb_head ? max(0, min(mid_end, visible) - sink) : 0;
            first = compact ? 0 : sink;
            if (compact) planes = eb;
        } else if (section == 2) {
            rows = max(0, min(seal_end, visible) - mid_end);
            first = copied ? sink : mid_end;
            if (copied) planes = exact;
        } else {
            rows = max(0, visible - seal_end);
            first = seal_end;
        }
        scan(rows, planes, first, compact, section != 1);
    }
    constexpr int stride = decode_record_cells(kHeadDim);
    float* rec = out + size_t(kh * n0 * 8 + split) * stride;
    #pragma unroll
    for (int h = 0; h < 8; ++h)
        reinterpret_cast<float2*>(rec + h * splits * stride)[tid] = make_float2(acc[h][0], acc[h][1]);
    if (!lane) for (int j = 0; j < 2; ++j) {
        float* p = rec + (2 * wave + j) * splits * stride;
        p[kHeadDim] = peak[j];
        p[kHeadDim + 1] = mass[j];
    }
}

template <int RankK>
#if defined(__MUSA_BUILD__)
__global__ __launch_bounds__(128, 4)
#else
__global__ __launch_bounds__(128, 6)
#endif
void hachi_decode_skinny(
    const float* query, float* out, DecodeSources live, DecodeSources exact, DecodeSources eb,
    int64_t pos, const long long* at, int room, float scale, int sink, int mid_len,
    const int* seal_cutoff, int scb_head, int eb_head, int eb_kept, const int32_t* eb_rows,
    int exact_splits, int compact_splits, const float* prepared, float* factor_out,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs, int factor_splits, const float* exact_query) {
    hc_decode_skinny<RankK>(query, out, live, exact, eb, pos, at, room, scale,
        sink, mid_len, seal_cutoff, scb_head, eb_head, eb_kept, eb_rows, exact_splits,
        compact_splits, prepared, factor_out, ak, ks, rope, rs, av, vs, factor_splits, exact_query);
}

template <int MaxTokens, int RankK>
__global__ __launch_bounds__(MaxTokens == 1 ? 128 : 256, 2) void hachi_decode_saw_tiles(
    const float* query, const float* prepared, float* exact_out, float* factor_out,
    DecodeSources live, DecodeSources exact, DecodeSources eb,
    int heads, int tokens, int64_t pos, const long long* at, int offset, int whole_rows, int room, float scale,
    int sink, int mid_len, const int* seal_cutoff, int scb_head, int eb_head, int eb_kept,
    const int32_t* eb_rows, int exact_splits, int compact_splits, int factor_splits,
    const int8_t* ak, const uint16_t* ks, const uint8_t* rope, const uint16_t* rs,
    const int8_t* av, const uint16_t* vs) {
    union alignas(16) Storage {
        SawExactLds<MaxTokens> exact;
        SageFactorLds<MaxTokens, RankK == 0 ? 48 : RankK> factors;
    };
    __shared__ Storage scratch;
    const int count0 = scb_head == 0 ? compact_splits : exact_splits;
    const int count1 = scb_head == 1 ? compact_splits : exact_splits;
    const int split = blockIdx.x;
    const int64_t p = (at ? *at : pos) + offset;
    if constexpr (RankK != 0) {
        if (split >= count0 + count1) {
            if (threadIdx.x == 0) ::new (&scratch.factors) SageFactorLds<MaxTokens, RankK>;
            __syncthreads();
            hachi_decode_sage_factor<MaxTokens, RankK>(prepared, factor_out, ak, ks, rope, rs, av, vs,
                tokens, p, whole_rows, room, scale, sink, mid_len, split - count0 - count1, factor_splits,
                scratch.factors);
            return;
        }
    }
    const int kh = split >= count0;
    if (threadIdx.x == 0) ::new (&scratch.exact) SawExactLds<MaxTokens>;
    __syncthreads();
    hachi_decode_saw_exact<MaxTokens>(query, exact_out, live, exact, eb, heads, tokens, p,
        whole_rows, room, scale, sink, mid_len, *seal_cutoff, scb_head, eb_head, eb_kept, eb_rows,
        exact_splits, compact_splits, kh, kh ? split - count0 : split, scratch.exact);
}

template <bool Skinny>
__device__ __forceinline__ void hc_decode_group_merge(const float* exact, const float* scb,
                                         float* output, const float* vv, const float* mu_v,
                                         int rank, int scb_head, int exact_splits, int compact_splits,
                                         int factor_splits, int token, int tokens, int heads,
                                         int kv_heads = 2) {
    const int head = blockIdx.x;
    const int rv = Skinny ? kFastVRank : rank;
    const int d = threadIdx.x, hpb = heads / kv_heads, qr = token * heads + head;
    const bool factor = scb_head == head / hpb;
    const int fq = token * hpb + head % hpb;
    const int es = factor ? compact_splits : exact_splits;
    const size_t base = size_t(head >= hpb ? (scb_head == 0 ? compact_splits : exact_splits) : 0) *
                        tokens * hpb + size_t(fq) * es;
    constexpr int estride = decode_record_cells(kHeadDim);
    const int fstride = decode_record_cells(rv);
    const float* e = exact + base * estride;
    const int fs = factor ? factor_splits : 0;
    const float* f = scb + size_t(fq) * fs * fstride;
    __shared__ float em[kMaxDecodeSplits], fm[kMaxDecodeSplits];
    const float* er = d < es ? e + d * estride : nullptr;
    const float* fr = d < fs ? f + d * fstride : nullptr;
    const float le = er ? er[kHeadDim + 1] : 0.0f, lf = fr ? fr[rv + 1] : 0.0f;
    const float me = le != 0.0f ? er[kHeadDim] : -INFINITY;
    const float mf = lf != 0.0f ? fr[rv] : -INFINITY;
    __shared__ float scratch[9];
    const float m = hc_block_max256(fmaxf(me, mf), d, scratch);
    const float ew = me == -INFINITY ? 0.0f : __expf(me - m);
    const float fw = mf == -INFINITY ? 0.0f : __expf(mf - m);
    if (d < es) em[d] = ew;
    if (d < fs) fm[d] = fw;
    float exact_norm = 0.0f, factor_norm = 0.0f;
    if constexpr (Skinny) {
        // Reduce both denominators together; the same block barrier also
        // publishes the split weights to the numerator readers.
        __shared__ float2 norms[8];
        const float en = hc_sum32(ew * le), fnorm = hc_sum32(fw * lf);
        if ((d & 31) == 0) norms[d >> 5] = make_float2(en, fnorm);
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            exact_norm += norms[w].x;
            factor_norm += norms[w].y;
        }
    } else {
        exact_norm = hc_block_sum256(ew * le, d, scratch);
        factor_norm = hc_block_sum256(fw * lf, d, scratch);
    }
    constexpr int merge_lanes = 32, merge_groups = kHeadDim / merge_lanes;
    const int lane = d % merge_lanes, wave = d / merge_lanes;
    __shared__ float un[merge_groups][kHeadDim], fn[merge_groups][Skinny ? kFastVRank : kMaxRank];
    float ud[merge_groups]{}, ad[merge_groups]{};
    for (int s = wave; s < es; s += merge_groups) if (em[s] != 0.0f) {
        #pragma unroll
        for (int c = 0; c < merge_groups; ++c)
            ud[c] = fmaf(em[s], e[s * estride + c * merge_lanes + lane], ud[c]);
    }
    for (int s = wave; s < fs; s += merge_groups) if (fm[s] != 0.0f) {
        #pragma unroll
        for (int c = 0; c < merge_groups; ++c) if (c * merge_lanes + lane < rv)
            ad[c] = fmaf(fm[s], f[s * fstride + c * merge_lanes + lane], ad[c]);
    }
    #pragma unroll
    for (int c = 0; c < merge_groups; ++c) {
        un[wave][c * merge_lanes + lane] = ud[c];
        if (factor && c * merge_lanes + lane < rv) fn[wave][c * merge_lanes + lane] = ad[c];
    }
    __syncthreads();
    float u = 0.0f, a = 0.0f;
    #pragma unroll
    for (int w = 0; w < merge_groups; ++w) {
        u += un[w][d];
        if (factor && d < rv) a += fn[w][d];
    }
    if (factor) {
        __shared__ float acc[Skinny ? kFastVRank : kMaxRank], projected[kHeadDim];
#if defined(__MUSA_BUILD__)
        __shared__ volatile float musa_red[256];
#endif
        if (d < rv) acc[d] = a;
        __syncthreads();
        // Four lanes per output across contiguous basis columns, keeping
        // four independent dot chains per lane rather than one long chain.
        const int c0 = d & 3, r0 = d / 4;
        float dot[4]{};
        for (int c = c0; c < rv; c += 4) {
            const float x = acc[c];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                dot[i] = fmaf(x, vv[(r0 + i * 64) * rv + c], dot[i]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__MUSA_BUILD__)
            const int _mb = d & ~3;
            musa_red[d] = dot[i];
            __syncwarp();
            float x = musa_red[_mb] + musa_red[_mb + 1] + musa_red[_mb + 2] + musa_red[_mb + 3];
            __syncwarp();
#else
            float x = dot[i] + __shfl_xor(dot[i], 2, 4);
            x += __shfl_xor(x, 1, 4);
#endif
            if (c0 == 0) projected[r0 + i * 64] = x;
        }
        __syncthreads();
        u += projected[d] + factor_norm * mu_v[d];
    }
    hc_finish_decode(u, exact_norm + factor_norm, output + size_t(qr) * kHeadDim, d);
}

template <bool Skinny>
__global__ void hachi_decode_group_merge(const float* exact, const float* scb,
                                         float* output, const float* vv, const float* mu_v,
                                         int rank, int scb_head, int exact_splits, int compact_splits,
                                         int factor_splits, int kv_heads = 2) {
    hc_decode_group_merge<Skinny>(exact, scb, output, vv, mu_v, rank, scb_head, exact_splits,
                                 compact_splits, factor_splits, blockIdx.y, gridDim.y, gridDim.x, kv_heads);
}

std::shared_ptr<DecodeWorkspace> acquire_decode_workspace(hipStream_t stream) {
    // The per-thread stream handle does not identify a unique stream.
    if (stream == hipStreamPerThread) return {};
    struct Entry {
        int device = -1;
        hipStream_t stream = nullptr;
        std::weak_ptr<DecodeWorkspace> workspace;
    };
    struct Pool {
        std::mutex mutex;
        std::array<Entry, kDecodeWorkspaceSlots> slots;
    };
    static const auto pool = std::make_shared<Pool>();
    int device;
    hip_require(hipGetDevice(&device), "get decode workspace device");
    const std::lock_guard lock(pool->mutex);
    Entry* free_slot = nullptr;
    for (auto& slot : pool->slots) {
        if (slot.device == device && slot.stream == stream) {
            if (auto ws = slot.workspace.lock()) return ws;
        } else if (slot.device < 0 && !free_slot) {
            free_slot = &slot;
        }
    }
    if (!free_slot) return {};

    // Keep the slot occupied through hipFree, even if a concurrent seal sees
    // the weak pointer expire. A leased pointer never moves across reseals.
    auto ws = std::shared_ptr<DecodeWorkspace>(new DecodeWorkspace{stream},
        [owner = pool, free_slot, device](DecodeWorkspace* ptr) {
            if (!ptr->data) { delete ptr; return; }
            int prev_dev = -1;
            if (hipGetDevice(&prev_dev) != hipSuccess) prev_dev = -1;
            if (prev_dev != device) (void)hipSetDevice(device);
            (void)hipFree(ptr->data);
            if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
            delete ptr;
            const std::lock_guard guard(owner->mutex);
            *free_slot = {};
        });
    hip_require(hipMalloc(&ws->data, kDecodeWorkspaceBytes), "malloc shared Hachi decode workspace");
    ws->capacity = kDecodePartialCapacity;
    *free_slot = {device, stream, ws};
    return ws;
}

int decode_split_count(int64_t visible, int heads, int tokens, size_t partial_capacity) {
    if (visible <= kDecodeRowsPerSplit) return 1;
    const size_t rows = size_t(heads) * tokens;
    const int capacity = int(partial_capacity / rows);
    return std::clamp(int(1 + (visible - 1) / kDecodeRowsPerSplit), 1,
                      std::max(1, std::min(capacity, kMaxDecodeSplits)));
}

// Strict integer/float env parsers for fail-closed preflight.
int parse_int_env(const char* name, int def_val, int min_val, int max_val) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return def_val;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || *end != '\0' || v < min_val || v > max_val) {
        std::fprintf(stderr, "HachiWare: invalid %s='%s' (expected integer in [%d, %d])\n",
                     name, raw, min_val, max_val);
        std::abort();
    }
    return int(v);
}

float parse_float_env(const char* name, float def_val, float min_exclusive, float max_inclusive) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return def_val;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (!end || *end != '\0' || !std::isfinite(v) || !(v > min_exclusive) || v > max_inclusive) {
        std::fprintf(stderr, "HachiWare: invalid %s='%s' (expected float in (%.4g, %.4g])\n",
                     name, raw, min_exclusive, max_inclusive);
        std::abort();
    }
    return v;
}

int eb_retention_floor(int rows) { return std::max(16, int((3LL * rows + 9) / 10)); }

// Deterministic EB selection: descending pooled score, ascending row on ties.
// Raw scores sum the maximum normalized mass across GQA heads and then
// observations. Their omitted sum bounds the omitted probability for every
// observed query, not just for the average query. For conditioning on the
// retained support, reverse KL is -log1p(-omitted_probability).
void select_eb_rows(const float* scores, const float* raw, double total, int mid_len, int sink,
                    int keep, std::vector<int32_t>& rows_out) {
    rows_out.resize(size_t(mid_len));
    std::iota(rows_out.begin(), rows_out.end(), int32_t(sink));
    const auto cmp_score = [&](int32_t a, int32_t b) {
        const float sa = scores[size_t(a - sink)], sb = scores[size_t(b - sink)];
        return sa == sb ? a < b : sa > sb;
    };
    if (keep == mid_len) return;
    std::nth_element(rows_out.begin(), rows_out.begin() + keep - 1, rows_out.end(), cmp_score);
    int32_t cutoff = rows_out[keep - 1];
    const int min_keep = eb_retention_floor(mid_len);
    if (raw && min_keep < keep) {
        double omitted = 0.0;
        for (int i = keep; i < mid_len; ++i) omitted += raw[rows_out[i] - sink];
        // Sum-of-max bounds each query's omitted mass. The full prefix
        // includes exact sink/recent, so 1 - omitted bounds the fixed-half
        // denominator from below. Limit the *additional* reverse KL against
        // that baseline to 1e-4, leaving margin for FP32 softmax and sums.
        const double budget = std::min(total * 0.015, omitted + (1.0 - omitted) * 0.000099);
        if (total > 0.0 && omitted < budget) {
            // Try the floor with a linear-time partition first. The sort is
            // only needed when the mass threshold lies inside the interval.
            std::nth_element(rows_out.begin(), rows_out.begin() + min_keep - 1,
                             rows_out.begin() + keep, cmp_score);
            double floor_omitted = omitted;
            for (int i = min_keep; i < keep; ++i) floor_omitted += raw[rows_out[i] - sink];
            if (floor_omitted <= budget) {
                keep = min_keep;
            } else {
                std::sort(rows_out.begin() + min_keep, rows_out.begin() + keep, cmp_score);
                while (keep > min_keep) {
                    const double next = omitted + raw[rows_out[keep - 1] - sink];
                    if (next > budget) break;
                    omitted = next;
                    --keep;
                }
            }
            cutoff = rows_out[keep - 1];
        }
    }
    const float threshold = scores[cutoff - sink];
    rows_out.resize(size_t(keep));
    int count = 0;
    for (int i = 0; i < mid_len; ++i)
        if (scores[i] > threshold || (scores[i] == threshold && sink + i <= cutoff))
            rows_out[count++] = sink + i;
}

// 5-tap average pooling (SnapKV average pooling) along the middle rows (radius 2),
// so the local context window of a high-attention row survives alongside the row itself.
// Input scores are causal probabilities; output is the mean over [i-2, i+2] clipped.
void pool5_avg(float* scores, int mid_len) {
    // Keep the two overwritten original inputs in registers. Sum in the same
    // left-to-right order as out-of-place pooling (including clipped edges).
    float prev2 = 0.0f, prev = 0.0f;
    for (int i = 0; i < mid_len; ++i) {
        const int hi = std::min(mid_len - 1, i + 2);
        const float current = scores[size_t(i)];
        double sum = double(prev2) + prev;
        for (int k = i; k <= hi; ++k) sum += double(scores[size_t(k)]);
        scores[size_t(i)] = float(sum / (hi - std::max(0, i - 2) + 1));
        prev2 = prev;
        prev = current;
    }
}

}  // namespace

// Returns the SCB head; the other head belongs to EB.
int route_two_heads(const float* scb, const float* eb) {
    const int best_scb = scb[0] <= scb[1] ? 0 : 1;
    const int best_eb = eb[0] <= eb[1] ? 0 : 1;
    if (best_scb != best_eb) return best_scb;
    const int other = 1 - best_scb;
    const float regret_scb = (scb[other] - scb[best_scb]) / std::max(scb[best_scb], 1e-4f);
    const float regret_eb = (eb[other] - eb[best_eb]) / std::max(eb[best_eb], 1e-4f);
    return regret_eb > regret_scb ? other : best_scb;
}

Config parse_config_from_env() {
    Config cfg;
    const char* raw = std::getenv("HERD_HACHI");
    if (!raw || raw[0] == '\0' ||
        std::strcmp(raw, "0") == 0 ||
        std::strcmp(raw, "off") == 0 ||
        std::strcmp(raw, "none") == 0) {
        cfg.enabled = false;
    } else if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0) {
        cfg.enabled = true;
    } else {
        std::fprintf(stderr, "HachiWare: invalid HERD_HACHI='%s' (expected none|off|0|1|on)\n", raw);
        std::abort();
    }

    cfg.min_seal_keys = parse_int_env("HERD_HACHI_MIN_KEYS", cfg.min_seal_keys, 128, 1 << 24);
    // Backward-compatible single rank first (only when explicitly set), then independent K/V overrides.
    if (const char* legacy_rank = std::getenv("HERD_HACHI_RANK"); legacy_rank && legacy_rank[0] != '\0') {
        const int r = parse_int_env("HERD_HACHI_RANK", cfg.scb_rank_k, 1, kMaxRank);
        cfg.scb_rank_k = r;
        cfg.scb_rank_v = r;
    }
    cfg.scb_rank_k = parse_int_env("HERD_HACHI_RANK_K", cfg.scb_rank_k, 1, kMaxRank);
    cfg.scb_rank_v = parse_int_env("HERD_HACHI_RANK_V", cfg.scb_rank_v, 1, kMaxRank);
    cfg.sink = parse_int_env("HERD_HACHI_SINK", cfg.sink, 0, 1 << 20);
    cfg.recent = parse_int_env("HERD_HACHI_RECENT", cfg.recent, 16, 1 << 20);
    cfg.eb_keep_ratio = parse_float_env("HERD_HACHI_EB_KEEP", cfg.eb_keep_ratio, 0.0f, 1.0f);
    cfg.scb_head = parse_int_env("HERD_HACHI_SCB_HEAD", cfg.scb_head, -1, 1);
    cfg.eb_head = parse_int_env("HERD_HACHI_EB_HEAD", cfg.eb_head, -1, 1);
    // Runtime routing-control heuristic, not the paper's offline semantic calibration
    // (design §7.1–7.2). Explicit 0/1 wins; otherwise enable it only without head
    // overrides. Programmatic callers must opt in.
    {
        const char* raw = std::getenv("HERD_HACHI_AUTO_ROUTE");
        if (raw && raw[0] != '\0') {
            if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0 ||
                std::strcmp(raw, "none") == 0 || std::strcmp(raw, "") == 0) {
                cfg.auto_route = false;
            } else if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0) {
                cfg.auto_route = true;
            } else {
                std::fprintf(stderr,
                             "HachiWare: invalid HERD_HACHI_AUTO_ROUTE='%s' (expected 0/off/none or 1/on)\n",
                             raw);
                std::abort();
            }
        } else {
            const char* scb_env = std::getenv("HERD_HACHI_SCB_HEAD");
            const char* eb_env = std::getenv("HERD_HACHI_EB_HEAD");
            const bool scb_set = scb_env && scb_env[0] != '\0';
            const bool eb_set = eb_env && eb_env[0] != '\0';
            cfg.auto_route = !(scb_set || eb_set);
        }
    }
    return cfg;
}

LayerState::~LayerState() {
    release();
}

LayerState::LayerState(LayerState&& other) noexcept
    : slab(std::move(other.slab)), sealed(other.sealed),
      seal_end(other.seal_end),
      initial_seal_end(other.initial_seal_end),
      sink(other.sink),
      mid_len(other.mid_len),
      scb_rank_k(other.scb_rank_k),
      scb_rank_v(other.scb_rank_v),
      scb_head(other.scb_head),
      eb_head(other.eb_head),
      eb_kept(other.eb_kept),
      exact_recent(other.exact_recent),
      codec(other.codec),
      ev_k(other.ev_k),
      ev_v(other.ev_v),
      eb_mass(other.eb_mass),
      eb_mass_scb_head(other.eb_mass_scb_head),
      eb_mass_eb_head(other.eb_mass_eb_head),
      rope_n_rot(other.rope_n_rot),
      rope_theta_scale(other.rope_theta_scale),
      cap_mid(other.cap_mid),
      cap_rank_k(other.cap_rank_k),
      cap_rank_v(other.cap_rank_v),
      cap_eb(other.cap_eb),
      cap_exact(other.cap_exact),
      eb_k_code_stride(other.eb_k_code_stride),
      eb_k_scale_stride(other.eb_k_scale_stride),
      eb_v_block_stride(other.eb_v_block_stride),
      eb_v_scale_stride(other.eb_v_scale_stride),
      cap_eb_k_code_stride(other.cap_eb_k_code_stride),
      cap_eb_k_scale_stride(other.cap_eb_k_scale_stride),
      cap_eb_v_block_stride(other.cap_eb_v_block_stride),
      cap_eb_v_scale_stride(other.cap_eb_v_scale_stride),
      exact_k_code_stride(other.exact_k_code_stride),
      exact_k_scale_stride(other.exact_k_scale_stride),
      exact_v_block_stride(other.exact_v_block_stride),
      exact_v_scale_stride(other.exact_v_scale_stride),
      cap_exact_k_code_stride(other.cap_exact_k_code_stride),
      cap_exact_k_scale_stride(other.cap_exact_k_scale_stride),
      cap_exact_v_block_stride(other.cap_exact_v_block_stride),
      cap_exact_v_scale_stride(other.cap_exact_v_scale_stride),
      d_vk(other.d_vk),
      d_vv(other.d_vv),
      d_ak_q(other.d_ak_q),
      d_ak_scale(other.d_ak_scale),
      d_av_q(other.d_av_q),
      d_av_scale(other.d_av_scale),
      d_mu_k(other.d_mu_k),
      d_mu_v(other.d_mu_v),
      d_eb_rows(other.d_eb_rows),
      d_eb_k_codes(other.d_eb_k_codes),
      d_eb_k_scales(other.d_eb_k_scales),
      d_eb_v_blocks(other.d_eb_v_blocks),
      d_eb_v_scales(other.d_eb_v_scales),
      d_exact_k_codes(other.d_exact_k_codes),
      d_exact_k_scales(other.d_exact_k_scales),
      d_exact_v_blocks(other.d_exact_v_blocks),
      d_exact_v_scales(other.d_exact_v_scales),
      decode_workspace(std::move(other.decode_workspace)),
      d_seal_end(std::exchange(other.d_seal_end, nullptr)),
      d_rope_codes(std::exchange(other.d_rope_codes, nullptr)),
      d_rope_scales(std::exchange(other.d_rope_scales, nullptr)),
      cap_rope_dims(std::exchange(other.cap_rope_dims, 0)) {
    other.sealed = false;
    other.seal_end = 0;
    other.sink = 0;
    other.mid_len = 0;
    other.scb_rank_k = 0;
    other.scb_rank_v = 0;
    other.eb_kept = 0;
    other.exact_recent = 0;
    other.cap_mid = 0;
    other.cap_rank_k = 0;
    other.cap_rank_v = 0;
    other.cap_eb = 0;
    other.cap_exact = 0;
    other.eb_k_code_stride = 0;
    other.eb_k_scale_stride = 0;
    other.eb_v_block_stride = 0;
    other.eb_v_scale_stride = 0;
    other.cap_eb_k_code_stride = 0;
    other.cap_eb_k_scale_stride = 0;
    other.cap_eb_v_block_stride = 0;
    other.cap_eb_v_scale_stride = 0;
    other.exact_k_code_stride = 0;
    other.exact_k_scale_stride = 0;
    other.exact_v_block_stride = 0;
    other.exact_v_scale_stride = 0;
    other.cap_exact_k_code_stride = 0;
    other.cap_exact_k_scale_stride = 0;
    other.cap_exact_v_block_stride = 0;
    other.cap_exact_v_scale_stride = 0;
    other.d_vk = nullptr;
    other.d_vv = nullptr;
    other.d_ak_q = nullptr;
    other.d_ak_scale = nullptr;
    other.d_av_q = nullptr;
    other.d_av_scale = nullptr;
    other.d_mu_k = nullptr;
    other.d_mu_v = nullptr;
    other.d_eb_rows = nullptr;
    other.d_eb_k_codes = nullptr;
    other.d_eb_k_scales = nullptr;
    other.d_eb_v_blocks = nullptr;
    other.d_eb_v_scales = nullptr;
    other.d_exact_k_codes = nullptr;
    other.d_exact_k_scales = nullptr;
    other.d_exact_v_blocks = nullptr;
    other.d_exact_v_scales = nullptr;
}

LayerState& LayerState::operator=(LayerState&& other) noexcept {
    if (this == &other) return *this;
    release();
    sealed = other.sealed;
    seal_end = other.seal_end;
    initial_seal_end = other.initial_seal_end;
    sink = other.sink;
    mid_len = other.mid_len;
    scb_rank_k = other.scb_rank_k;
    scb_rank_v = other.scb_rank_v;
    scb_head = other.scb_head;
    eb_head = other.eb_head;
    eb_kept = other.eb_kept;
    exact_recent = other.exact_recent;
    codec = other.codec;
    rope_n_rot = other.rope_n_rot;
    rope_theta_scale = other.rope_theta_scale;
    ev_k = other.ev_k;
    ev_v = other.ev_v;
    eb_mass = other.eb_mass;
    eb_mass_scb_head = other.eb_mass_scb_head;
    eb_mass_eb_head = other.eb_mass_eb_head;
    cap_mid = other.cap_mid;
    cap_rank_k = other.cap_rank_k;
    cap_rank_v = other.cap_rank_v;
    cap_eb = other.cap_eb;
    cap_exact = other.cap_exact;
    eb_k_code_stride = other.eb_k_code_stride;
    eb_k_scale_stride = other.eb_k_scale_stride;
    eb_v_block_stride = other.eb_v_block_stride;
    eb_v_scale_stride = other.eb_v_scale_stride;
    cap_eb_k_code_stride = other.cap_eb_k_code_stride;
    cap_eb_k_scale_stride = other.cap_eb_k_scale_stride;
    cap_eb_v_block_stride = other.cap_eb_v_block_stride;
    cap_eb_v_scale_stride = other.cap_eb_v_scale_stride;
    exact_k_code_stride = other.exact_k_code_stride;
    exact_k_scale_stride = other.exact_k_scale_stride;
    exact_v_block_stride = other.exact_v_block_stride;
    exact_v_scale_stride = other.exact_v_scale_stride;
    cap_exact_k_code_stride = other.cap_exact_k_code_stride;
    cap_exact_k_scale_stride = other.cap_exact_k_scale_stride;
    cap_exact_v_block_stride = other.cap_exact_v_block_stride;
    cap_exact_v_scale_stride = other.cap_exact_v_scale_stride;
    d_vk = other.d_vk;
    d_vv = other.d_vv;
    d_ak_q = other.d_ak_q;
    d_ak_scale = other.d_ak_scale;
    d_av_q = other.d_av_q;
    d_av_scale = other.d_av_scale;
    d_mu_k = other.d_mu_k;
    d_mu_v = other.d_mu_v;
    d_eb_rows = other.d_eb_rows;
    d_eb_k_codes = other.d_eb_k_codes;
    d_eb_k_scales = other.d_eb_k_scales;
    d_eb_v_blocks = other.d_eb_v_blocks;
    d_eb_v_scales = other.d_eb_v_scales;
    d_exact_k_codes = other.d_exact_k_codes;
    d_exact_k_scales = other.d_exact_k_scales;
    d_exact_v_blocks = other.d_exact_v_blocks;
    d_exact_v_scales = other.d_exact_v_scales;
    slab = std::move(other.slab);
    decode_workspace = std::move(other.decode_workspace);
    d_seal_end = std::exchange(other.d_seal_end, nullptr);
    d_rope_codes = std::exchange(other.d_rope_codes, nullptr);
    d_rope_scales = std::exchange(other.d_rope_scales, nullptr);
    cap_rope_dims = std::exchange(other.cap_rope_dims, 0);

    other.sealed = false;
    other.seal_end = 0;
    other.sink = 0;
    other.mid_len = 0;
    other.scb_rank_k = 0;
    other.scb_rank_v = 0;
    other.eb_kept = 0;
    other.exact_recent = 0;
    other.cap_mid = 0;
    other.cap_rank_k = 0;
    other.cap_rank_v = 0;
    other.cap_eb = 0;
    other.cap_exact = 0;
    other.eb_k_code_stride = 0;
    other.eb_k_scale_stride = 0;
    other.eb_v_block_stride = 0;
    other.eb_v_scale_stride = 0;
    other.cap_eb_k_code_stride = 0;
    other.cap_eb_k_scale_stride = 0;
    other.cap_eb_v_block_stride = 0;
    other.cap_eb_v_scale_stride = 0;
    other.exact_k_code_stride = 0;
    other.exact_k_scale_stride = 0;
    other.exact_v_block_stride = 0;
    other.exact_v_scale_stride = 0;
    other.cap_exact_k_code_stride = 0;
    other.cap_exact_k_scale_stride = 0;
    other.cap_exact_v_block_stride = 0;
    other.cap_exact_v_scale_stride = 0;
    other.d_vk = nullptr;
    other.d_vv = nullptr;
    other.d_ak_q = nullptr;
    other.d_ak_scale = nullptr;
    other.d_av_q = nullptr;
    other.d_av_scale = nullptr;
    other.d_mu_k = nullptr;
    other.d_mu_v = nullptr;
    other.d_eb_rows = nullptr;
    other.d_eb_k_codes = nullptr;
    other.d_eb_k_scales = nullptr;
    other.d_eb_v_blocks = nullptr;
    other.d_eb_v_scales = nullptr;
    other.d_exact_k_codes = nullptr;
    other.d_exact_k_scales = nullptr;
    other.d_exact_v_blocks = nullptr;
    other.d_exact_v_scales = nullptr;
    return *this;
}

namespace {
using BankSizes = std::array<size_t, 4>;

// Keep independently resizable groups, but reserve each group in one HIP
// allocation. Member views retain their required vector-load alignment.
constexpr size_t bank_align(size_t bytes) { return (bytes + 15) & ~size_t(15); }

template <size_t N> size_t bank_bytes(const std::array<size_t, N>& sizes) {
    size_t bytes = 0;
    for (const size_t n : sizes) if (n) bytes = bank_align(bytes) + n;
    return bytes;
}

template <size_t N, typename... T>
void alloc_bank(uint8_t*& slab, const std::array<size_t, N>& sizes, const char* operation, T*&... views) {
    static_assert(N == sizeof...(T));
    uint8_t* base = slab;
    if (slab) slab += bank_align(bank_bytes(sizes));
    else hip_require(hipMalloc(&base, bank_bytes(sizes)), operation);
    size_t bytes = 0, i = 0;
    auto place = [&](auto*& ptr) {
        using Ptr = std::remove_reference_t<decltype(ptr)>;
        const size_t n = sizes[i++];
        if (n) {
            bytes = bank_align(bytes);
            ptr = reinterpret_cast<Ptr>(base + bytes);
            bytes += n;
        } else ptr = nullptr;
    };
    (place(views), ...);
}

auto scb_sizes(int rows, int rk, int rv, int rope) {
    const size_t scales = sizeof(uint16_t) * size_t(rows);
    return std::array<size_t, 10>{
        size_t(kHeadDim) * rv * sizeof(float), size_t(kHeadDim - rope) * rk * sizeof(float),
        sizeof(float) * kHeadDim, sizeof(float) * kHeadDim,
        factor_code_bytes(rows, rk), rk ? scales : 0, factor_code_bytes(rows, rv), scales,
        rope_payload_bytes(rows, rope), scales * hc_rope_groups(rope)};
}

BankSizes plane_sizes(int rows, int kc, int ks, int vc, int vs) {
    return {size_t(rows) * kc, size_t(rows) * ks * sizeof(uint16_t),
            size_t(rows) * vc, size_t(rows) * vs * sizeof(uint16_t)};
}

auto eb_sizes(int rows, int kc, int ks, int vc, int vs) {
    const auto p = plane_sizes(rows, kc, ks, vc, vs);
    return std::array<size_t, 5>{size_t(rows) * sizeof(int32_t), p[0], p[1], p[2], p[3]};
}

void free_scb(LayerState& st) {
    if (st.d_vv && !st.slab) (void)hipFree(st.d_vv);
    st.d_vk = st.d_vv = st.d_mu_k = st.d_mu_v = nullptr;
    st.d_ak_q = st.d_av_q = nullptr;
    st.d_ak_scale = st.d_av_scale = st.d_rope_scales = nullptr;
    st.d_rope_codes = nullptr;
    st.cap_mid = st.cap_rank_k = st.cap_rank_v = st.cap_rope_dims = 0;
}

void free_eb(LayerState& st) {
    if (st.d_eb_rows && !st.slab) (void)hipFree(st.d_eb_rows);
    st.d_eb_rows = nullptr;
    st.d_eb_k_codes = st.d_eb_v_blocks = nullptr;
    st.d_eb_k_scales = st.d_eb_v_scales = nullptr;
    st.cap_eb = st.cap_eb_k_code_stride = st.cap_eb_k_scale_stride =
        st.cap_eb_v_block_stride = st.cap_eb_v_scale_stride = 0;
}

void free_exact(LayerState& st) {
    if (st.d_exact_k_codes && !st.slab) (void)hipFree(st.d_exact_k_codes);
    st.d_exact_k_codes = st.d_exact_v_blocks = nullptr;
    st.d_exact_k_scales = st.d_exact_v_scales = nullptr;
    st.cap_exact = st.cap_exact_k_code_stride = st.cap_exact_k_scale_stride =
        st.cap_exact_v_block_stride = st.cap_exact_v_scale_stride = 0;
}
} // namespace

size_t LayerState::allocated_bytes() const {
    size_t total = d_seal_end ? sizeof(int) : 0;
    if (d_vv) total += bank_bytes(scb_sizes(cap_mid, cap_rank_k, cap_rank_v, cap_rope_dims));
    if (d_eb_rows) total += bank_bytes(eb_sizes(cap_eb, cap_eb_k_code_stride,
        cap_eb_k_scale_stride, cap_eb_v_block_stride, cap_eb_v_scale_stride));
    if (d_exact_k_codes) total += bank_bytes(plane_sizes(cap_exact, cap_exact_k_code_stride,
        cap_exact_k_scale_stride, cap_exact_v_block_stride, cap_exact_v_scale_stride));
    return total;
}

size_t LayerState::decode_workspace_bytes() const noexcept {
    return decode_workspace ? decode_workspace->capacity * sizeof(DecodePartial) : 0;
}

namespace {
__global__ void store_seal_cutoff(int* cutoff, int pos) { *cutoff = pos; }
}  // namespace

void LayerState::rewind_recent(int64_t pos, void* stream) {
    exact_recent = int(pos - sink - mid_len);
    seal_end = pos;
    store_seal_cutoff<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(d_seal_end, int(pos));
    hip_require(hipGetLastError(), "Hachi recent rewind cutoff");
}

void LayerState::reset() {
    // Metadata only: device buffers stay allocated so a HIP Graph that captured this
    // LayerState's pointers never replays against freed memory.
    rope_n_rot = 0;
    rope_theta_scale = 0.0f;
    sealed = false;
    seal_end = 0;
    initial_seal_end = 0;
    sink = 0;
    mid_len = 0;
    scb_rank_k = 0;
    scb_rank_v = 0;
    eb_kept = 0;
    exact_recent = 0;
    eb_k_code_stride = 0;
    eb_k_scale_stride = 0;
    eb_v_block_stride = 0;
    eb_v_scale_stride = 0;
    exact_k_code_stride = 0;
    exact_k_scale_stride = 0;
    exact_v_block_stride = 0;
    exact_v_scale_stride = 0;
}

void LayerState::release() {
    if (d_seal_end && !slab) (void)hipFree(d_seal_end);
    d_seal_end = nullptr;
    free_scb(*this);
    free_eb(*this);
    free_exact(*this);
    slab.reset();
    decode_workspace.reset();
    reset();
}

namespace {
enum class SealPhase { Register, Select, Project };
constexpr size_t kSealArenaCells = size_t(1) << 20;

struct SealPlan {
    SealSource source{};
    const float* query = nullptr;
    int obs_n = 0, obs_start = 0;
    size_t score_cells = 0;
    int rot = 0, rk = 0, rv = 0, mid = 0, parts = 0;
    bool auto_route = false, energy = false, gram_queued = false, eb_queued = false;
    float* readback = nullptr;
    float* device_scores = nullptr;
    float* factors = nullptr;
    unsigned lane = 0;
    int kept = 0;
    float mass[2]{};
    bool mass_valid[2]{};
    int scb_head = -1, eb_head = -1;
    size_t bytes = 0;
    vmm::SealBudget budget{};
};

// One transient arena for all analyses. Only the solved factors and pinned
// readbacks must survive a layer boundary; Gram/EB tiles are stream-ordered.
struct SealWork {
    static constexpr unsigned kLanes = SealProjectionStreams::lanes;
    SealProjectionStreams local_projection;
    SealProjectionStreams& projection;
    std::array<hipStream_t, kLanes> streams{};
    float* device = nullptr;
    float* scratch;
    size_t scratch_floats;
    float* host = nullptr;
    unsigned pending = 0;
    size_t layers, next = 0, host_stride = 0, device_stride = 0;
    unsigned lanes, batch, analysis_heads;
    std::vector<int32_t> selection[2];
    std::vector<float> pooled;

    SealWork(hipStream_t stream, size_t layers, float* buffer, size_t cells, unsigned analysis_heads,
             SealProjectionStreams* reusable)
        : projection(reusable ? *reusable : local_projection), scratch(buffer), scratch_floats(cells),
          layers(layers), lanes(std::min<size_t>(layers, kLanes)),
        // Fit all head jobs, retained factor panels and score readbacks in
        // the existing arena; keep the ten-layer dispatch when it fits.
        batch(std::min<size_t>(layers, kSealBatch)), analysis_heads(analysis_heads) {
        streams[0] = stream;
    }

    void start_lanes() {
        // Analysis and readback use the caller stream. Auxiliary lanes start
        // reading factors only after the diagnostics wait has completed.
        projection.reserve(lanes);
        for (unsigned i = 1; i < lanes; ++i) streams[i] = reinterpret_cast<hipStream_t>(projection.stream(i));
    }

    void assign(SealPlan& plan, size_t readback_cells, size_t factor_stride) {
        if (!host) {
            host_stride = readback_cells;
            device_stride = factor_stride;
            hip_require(hipHostMalloc(&host, layers * host_stride * sizeof(float), hipHostMallocDefault),
                        "malloc seal readback");
            const size_t stride = analysis_heads * kSealArenaCells + host_stride;
            const size_t factors = layers * device_stride;
            if (scratch && scratch_floats >= factors + stride)
                batch = std::min<size_t>(batch, (scratch_floats - factors) / stride);
            else if (analysis_heads == 2)
                batch = std::min(batch, 7u);
            const size_t cells = batch * stride + factors;
            if (scratch && cells <= scratch_floats) device = scratch;
            else hip_require(hipMalloc(&device, cells * sizeof(float)), "malloc seal workspace");
            start_lanes();
        }
        plan.lane = next % lanes;
        plan.readback = host + next * host_stride;
        plan.device_scores = device + batch * analysis_heads * kSealArenaCells + (next % batch) * host_stride;
        plan.factors = device + batch * (analysis_heads * kSealArenaCells + host_stride) + next * device_stride;
        ++next;
    }
    void wait(const char* operation) {
        if (!pending) return;
        projection.join(streams[0], pending);
        hip_require(hipStreamSynchronize(streams[0]), operation);
        pending = 0;
    }
    ~SealWork() {
        if (pending) for (unsigned i = 0; i < lanes; ++i)
            if (pending & (1u << i)) (void)hipStreamSynchronize(streams[i]);
        if (device && device != scratch) (void)hipFree(device);
        if (host) (void)hipHostFree(host);
    }
};

struct SealCopy {
    const uint8_t* src;
    uint8_t* dst;
    size_t bytes;
    size_t split;
    size_t skip;
};

// One plane per grid row; the exact planes copy only the sink and recent
// spans, never a discarded interior row. Basis/means are contiguous copies.
struct SealCopies { SealCopy planes[8]; };

__global__ void hachi_copy_seal(SealCopies copies, int* cutoff, int end) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto copy = copies.planes[blockIdx.y];
    if (!i && !blockIdx.y) *cutoff = end;
    if (i < copy.bytes) copy.dst[i] = copy.src[i + (i >= copy.split ? copy.skip : 0)];
}

static Config normalize_cfg_for_kv_heads(const Config& raw, int kv_heads) {
    if (kv_heads != 1) return raw;
    Config out = raw;
    out.auto_route = false;
    if (out.scb_head >= 0) {
        out.scb_head = 0;
        out.eb_head = -1;
    } else if (out.eb_head >= 0) {
        out.eb_head = 0;
        out.scb_head = -1;
    }
    return out;
}

bool run_seal(SealInput& input, SealWork& work, SealPlan& plan, SealPhase phase,
              uint8_t*& slab, bool batched, int dim, int kv_heads, int64_t seal_end,
              turbo3::KvCodec codec, const Config& raw_cfg, int heads, float scale,
              int64_t max_end) {
    const Config cfg = normalize_cfg_for_kv_heads(raw_cfg, kv_heads);
    auto& st = *input.state;
    const auto* k_codes = input.k;
    const auto* k_scales = input.ks;
    const auto* v_blocks = input.v;
    const auto* v_scales = input.vs;
    const auto& rope_params = input.rope;
    const float* obs_q_rot = input.obs;
    const int obs_q_count = input.obs_count, obs_pos_start = input.obs_start;
    const auto decline = [seal_end](const char* reason) {
        std::fprintf(stderr, "[herd-hachi] seal declined: %s (seal_end=%lld)\n",
                     reason, static_cast<long long>(seal_end));
        return false;
    };
    const int n_rot = rope_params.active() ? rope_params.n_rot : 0;
    const int nope = kHeadDim - n_rot;
    if (dim != kHeadDim || (kv_heads != 1 && kv_heads != 2)) return decline("unsupported KV geometry");
    if (!k_codes || !v_blocks) return decline("missing K or V codes");
    if ((codec == herd::turbo3::KvCodec::kSaw4K4V && (!k_scales || !v_scales)) ||
        (codec == herd::turbo3::KvCodec::kTurbo3V && !k_scales))
        return decline("missing KV scales");
    if (codec != herd::turbo3::KvCodec::kSaw4K4V &&
        codec != herd::turbo3::KvCodec::kTurbo4K3V &&
        codec != herd::turbo3::KvCodec::kTurbo3V) return decline("unsupported KV codec");
    if (cfg.eb_head >= 0 && (!(cfg.eb_keep_ratio >= 0.0f) || cfg.eb_keep_ratio > 1.0f))
        return decline("invalid EB retention ratio");
    if (cfg.scb_head < -1 || cfg.scb_head >= kv_heads ||
        cfg.eb_head < -1 || cfg.eb_head >= kv_heads ||
        (cfg.scb_head >= 0 && cfg.scb_head == cfg.eb_head))
        return decline("invalid SCB/EB head assignments");
    if (cfg.sink < 0 || cfg.recent < 0 || seal_end <= 0 ||
        seal_end > std::numeric_limits<int>::max()) return decline("invalid seal range");
    const int64_t mid64 = seal_end - int64_t(cfg.sink) - int64_t(cfg.recent);
    if (mid64 < 32 || mid64 > std::numeric_limits<int>::max() - kChunkRows)
        return decline("unsupported middle length");
    const int mid_len = int(mid64);

    const int rank_k = (cfg.scb_head >= 0)
        ? std::min(std::min(cfg.scb_rank_k, mid_len), nope) : 0;
    const int rank_v = (cfg.scb_head >= 0)
        ? std::min(std::min(cfg.scb_rank_v, mid_len), kMaxRank) : 0;
    const bool want_scb = rank_v > 0 && (rank_k > 0 || nope == 0);
    const bool want_eb = cfg.eb_head >= 0;
    if (!want_scb && !want_eb) return decline("no compressible head");

    const bool use_obs = want_eb && obs_q_rot != nullptr && obs_q_count > 0;
    if (use_obs && (heads <= 0 || (heads % kv_heads) != 0 ||
                    !std::isfinite(scale) || scale <= 0.0f)) return decline("invalid EB observation geometry");
    const int obs_n = use_obs ? std::min(obs_q_count, kMaxObsQueries) : 0;
    const int ops = (obs_pos_start >= 0) ? obs_pos_start : int(seal_end) - obs_n;

    const int codec_id = int(codec);
    const bool auto_route = want_scb && want_eb && cfg.auto_route;
    const size_t k_basis_cells = size_t(nope) * rank_k;
    const size_t v_basis_cells = size_t(kHeadDim) * rank_v;
    const bool adaptive_eb = use_obs && cfg.eb_keep_ratio == 0.0f;
    const double ratio = cfg.eb_keep_ratio == 0.0f ? 0.50 : cfg.eb_keep_ratio;
    const int max_eb_kept = want_eb ? std::max(16, int(std::ceil(mid_len * ratio))) : 0;
    int head_k_code_stride = 0;
    int head_k_scale_stride = 0;
    int head_v_block_stride = 0;
    int head_v_scale_stride = 0;
    eb_strides_for_codec(codec, head_k_code_stride, head_k_scale_stride,
                         head_v_block_stride, head_v_scale_stride);
    const int eb_k_code_stride = want_eb ? head_k_code_stride : 0;
    const int eb_k_scale_stride = want_eb ? head_k_scale_stride : 0;
    const int eb_v_block_stride = want_eb ? head_v_block_stride : 0;
    const int eb_v_scale_stride = want_eb ? head_v_scale_stride : 0;

    const int exact_recent = int(seal_end - int64_t(cfg.sink) - int64_t(mid_len));
    const int exact_rows = cfg.sink + exact_recent;
    const int exact_k_code_stride = exact_rows > 0 ? head_k_code_stride * kv_heads : 0;
    const int exact_k_scale_stride = exact_rows > 0 ? head_k_scale_stride * kv_heads : 0;
    const int exact_v_block_stride = exact_rows > 0 ? head_v_block_stride * kv_heads : 0;
    const int exact_v_scale_stride = exact_rows > 0 ? head_v_scale_stride * kv_heads : 0;

    // Size SCB, compact EB, and exact sink+recent before admission.
    // Re-sealing within existing capacities preserves all device pointers (HIP Graph safe).
    const bool need_scb_realloc = want_scb && (
        (rank_k && (!st.d_vk || !st.d_ak_q || !st.d_ak_scale)) ||
        (n_rot && (!st.d_rope_codes || !st.d_rope_scales)) || n_rot != st.cap_rope_dims ||
        !st.d_vv || !st.d_av_q || !st.d_av_scale || !st.d_mu_k || !st.d_mu_v ||
        mid_len > st.cap_mid || rank_k > st.cap_rank_k || rank_v > st.cap_rank_v);
    const auto needs_eb_bank = [&](int rows) {
        return want_eb && (!st.d_eb_rows || !st.d_eb_k_codes || !st.d_eb_v_blocks ||
            (eb_k_scale_stride > 0 && !st.d_eb_k_scales) ||
            (eb_v_scale_stride > 0 && !st.d_eb_v_scales) || rows > st.cap_eb ||
            eb_k_code_stride > st.cap_eb_k_code_stride || eb_k_scale_stride > st.cap_eb_k_scale_stride ||
            eb_v_block_stride > st.cap_eb_v_block_stride || eb_v_scale_stride > st.cap_eb_v_scale_stride);
    };
    const bool need_exact_realloc = (exact_rows > 0) && (
        !st.d_exact_k_codes || !st.d_exact_v_blocks ||
        (exact_k_scale_stride > 0 && !st.d_exact_k_scales) ||
        (exact_v_scale_stride > 0 && !st.d_exact_v_scales) ||
        exact_rows > st.cap_exact ||
        exact_k_code_stride > st.cap_exact_k_code_stride ||
        exact_k_scale_stride > st.cap_exact_k_scale_stride ||
        exact_v_block_stride > st.cap_exact_v_block_stride ||
        exact_v_scale_stride > st.cap_exact_v_scale_stride);

    const auto scb_alloc = scb_sizes(mid_len, want_scb ? rank_k : 0, want_scb ? rank_v : 0, n_rot);
    const auto eb_alloc = [&](int rows) {
        return eb_sizes(rows, eb_k_code_stride, eb_k_scale_stride, eb_v_block_stride, eb_v_scale_stride);
    };
    const auto exact_alloc = plane_sizes(exact_rows, exact_k_code_stride, exact_k_scale_stride,
                                         exact_v_block_stride, exact_v_scale_stride);
    // Charge the owner for the planned prefix retirement and any graph tail.
    // Fixed ratios can be checked before processing. For adaptive EB, the
    // minimum bank gives an early rejection and the selected bank is checked
    // again before any persistent allocation or change to published state.
    // A slot's mappings cannot change between Register and Select; retirement
    // is after projection. Use the same physical budget for both EB checks.
    if (phase == SealPhase::Register && want_scb && want_eb) {
        const void* const bases[]{k_codes, k_scales, v_blocks, v_scales};
        plan.budget = vmm::seal_budget(bases, std::size(bases), size_t(seal_end),
                                       batched ? 0 : input.graph_tail_rows);
    }
    const auto& budget = plan.budget;
    const auto admit = [&](int rows) {
        if (!budget.uses_vmm) return true;
        const size_t bank = sizeof(int) +
            (need_scb_realloc ? bank_bytes(scb_alloc) : bank_bytes(scb_sizes(
                st.cap_mid, st.cap_rank_k, st.cap_rank_v, st.cap_rope_dims))) +
            (needs_eb_bank(rows) ? bank_bytes(eb_alloc(rows)) : bank_bytes(eb_sizes(st.cap_eb,
                st.cap_eb_k_code_stride, st.cap_eb_k_scale_stride, st.cap_eb_v_block_stride,
                st.cap_eb_v_scale_stride))) +
            (need_exact_realloc ? bank_bytes(exact_alloc) : bank_bytes(plane_sizes(st.cap_exact,
                st.cap_exact_k_code_stride, st.cap_exact_k_scale_stride, st.cap_exact_v_block_stride,
                st.cap_exact_v_scale_stride)));
        if (budget.admits(bank)) return true;
        input.declined = SealDecline::VramBudget;
        const auto net = int64_t(budget.released) - int64_t(budget.tail) - int64_t(bank);
        std::fprintf(stderr, "[herd-hachi] seal declined: net_vram=%lldB (seal_end=%lld, released=%zuB, bank=%zuB, tail=%zuB)\n",
                     static_cast<long long>(net), static_cast<long long>(seal_end),
                     budget.released, bank, budget.tail);
        return false;
    };
    if (phase == SealPhase::Register &&
        !admit(adaptive_eb ? eb_retention_floor(mid_len) : max_eb_kept)) return false;

    const size_t factor_cells = k_basis_cells + v_basis_cells + 4 * kHeadDim;
    const size_t saved_cells = want_scb ? (auto_route ? 2 : 1) * (factor_cells + 2) : 0;
    constexpr size_t gram_cells = size_t(kHeadDim) * kHeadDim;
    constexpr size_t aux = kHeadDim + 2;
    const int gram_parts = saved_cells <= kSealArenaCells - 8 * gram_cells - (kSealSlabRows + 9) * kHeadDim - kSealSlabRows ? 8 : 4;
    const int slab_rows = std::min(mid_len, kSealSlabRows);
    const auto eigen_cells = [](int dim, int rank) -> size_t {
        if (!rank || rank == kHeadDim) return 0;
        const int panel = std::min(rank + kOversample, dim);
        return size_t(dim) * rank + 2 * size_t(panel) * (dim + panel) + ritz_rotation_cells(panel);
    };
    const size_t gram_phase = want_scb ? std::max({
        gram_cells * gram_parts + size_t(slab_rows + gram_parts + 1) * kHeadDim + slab_rows,
        gram_cells + aux + eigen_cells(kHeadDim, rank_v),
        size_t(nope) * nope + aux + eigen_cells(nope, rank_k)}) : 0;
    const int hpb = use_obs ? heads / kv_heads : 0;
    const size_t obs_cells = size_t(obs_n) * hpb;
    const size_t stats_cells = (kEbTiles + 1) * obs_cells;
    static_assert(sizeof(EbStats) == 2 * sizeof(float) && alignof(EbStats) == alignof(float));
    const size_t eb_phase = want_eb ? 2 * stats_cells : 0;
    const size_t scratch_bytes = (saved_cells + std::max(gram_phase, eb_phase)) * sizeof(float);
    if (scratch_bytes > (size_t(4) << 20)) return decline("device scratch exceeds 4 MiB");
    const bool two_heads = cfg.auto_route && cfg.scb_head >= 0 && want_eb;
    const size_t score_cells = want_eb ? size_t(mid_len) * (two_heads ? 2 : 1) : 0;
    if (phase == SealPhase::Register) {
        // Split-RoPE can shrink K's basis on individual layers. Use a common
        // stride sized for full K so mixed RoPE geometry can share this arena.
        const int max_mid = int(max_end - cfg.sink - cfg.recent);
        const int rk = std::clamp(cfg.scb_rank_k, 0, std::min(max_mid, kHeadDim));
        const int rv = std::clamp(cfg.scb_rank_v, 0, std::min(max_mid, kHeadDim));
        const size_t factors = cfg.scb_head >= 0 ? (two_heads ? 2 : 1) *
            (size_t(kHeadDim) * (rk + rv) + 4 * kHeadDim) : 0;
        work.assign(plan, 4 + (want_eb ? size_t(max_mid) * (two_heads ? 2 : 1) : 0), factors);
        plan.source = {k_codes, k_scales, v_blocks, v_scales};
        plan.query = obs_q_rot;
        plan.obs_n = obs_n;
        plan.obs_start = ops;
        plan.score_cells = score_cells;
        plan.rot = n_rot;
        plan.rk = want_scb ? rank_k : 0;
        plan.rv = want_scb ? rank_v : 0;
        plan.mid = mid_len;
        plan.parts = mid_len >= kSealSlabRows ? gram_parts : 1;
        plan.auto_route = auto_route;
        plan.energy = auto_route && !use_obs;
        return true;
    }
    auto* explained = reinterpret_cast<float (*)[2]>(plan.readback);
    float* per_head_eb_scores[2]{};
    if (auto_route) {
        per_head_eb_scores[0] = plan.readback + 4;
        per_head_eb_scores[1] = per_head_eb_scores[0] + mid_len;
    } else if (want_eb) per_head_eb_scores[cfg.eb_head] = plan.readback + 4;
    const auto s = work.streams[plan.lane];
    auto factor = [&](int head) { return plan.factors + (auto_route ? head : 0) * factor_cells; };
    auto factor_mean = [&](int head) { return factor(head) + k_basis_cells + v_basis_cells; };
    auto factor_scale = [&](int head) { return factor_mean(head) + 2 * kHeadDim; };






    if (phase == SealPhase::Select) {
        if (want_scb && (!std::isfinite(explained[auto_route ? 0 : cfg.scb_head][0]) ||
                         !std::isfinite(explained[auto_route ? 0 : cfg.scb_head][1]) ||
                         (auto_route && (!std::isfinite(explained[1][0]) ||
                                         !std::isfinite(explained[1][1])))))
            return decline("non-finite SCB Gram or eigensolve");
        auto& candidate_rows = work.selection;
        if (want_eb) {
            const int first = auto_route ? 0 : cfg.eb_head;
            const int end = auto_route ? kv_heads : first + 1;
            for (int head = first; head < end; ++head) {
                float* scores = per_head_eb_scores[head];
                auto& rows = candidate_rows[head];
                if (!std::all_of(scores, scores + mid_len, [](float v) { return std::isfinite(v); }))
                    return decline("non-finite EB scores");
                auto& pooled = work.pooled;
                if (adaptive_eb) {
                    pooled.assign(scores, scores + mid_len);
                    pool5_avg(pooled.data(), mid_len);
                } else if (use_obs) pool5_avg(scores, mid_len);
                const double total = std::accumulate(scores, scores + mid_len, 0.0);
                select_eb_rows(adaptive_eb ? pooled.data() : scores, adaptive_eb ? scores : nullptr,
                               total, mid_len, cfg.sink, max_eb_kept, rows);
                double kept = 0.0;
                for (int32_t row : rows) kept += double(scores[row - cfg.sink]);
                plan.mass_valid[head] = total > 0.0;
                plan.mass[head] = total > 0.0 ? float(kept / total) : 0.0f;
            }
        }

        int eff_scb_head = cfg.scb_head;
        int eff_eb_head = cfg.eb_head;
        if (auto_route) {
            float err_scb[2], err_eb[2];
            for (int head = 0; head < 2; ++head) {
                err_scb[head] = 0.5f * (1.0f - explained[head][0]) +
                                0.5f * (1.0f - explained[head][1]);
                err_eb[head] = 1.0f - plan.mass[head];
            }
            eff_scb_head = route_two_heads(err_scb, err_eb);
            eff_eb_head = 1 - eff_scb_head;
        }

        // Use the chosen candidate's already-pooled scores/top-k and solved basis.
        const auto& selected = candidate_rows[want_eb ? eff_eb_head : 0];
        const int eb_kept = plan.kept = want_eb ? int(selected.size()) : 0;
        if (adaptive_eb && !admit(eb_kept)) return false;
        plan.scb_head = eff_scb_head;
        plan.eb_head = eff_eb_head;
        if (batched) {
            plan.bytes = bank_align(sizeof(int)) +
                (want_scb ? bank_align(bank_bytes(scb_alloc)) : 0) +
                (eb_kept ? bank_align(bank_bytes(eb_alloc(eb_kept))) : 0) +
                (exact_rows ? bank_align(bank_bytes(exact_alloc)) : 0);
        }
        if (eb_kept) std::memcpy(plan.readback + 4, selected.data(), size_t(eb_kept) * sizeof(int32_t));
        return true;
    }

    const int eff_scb_head = plan.scb_head;
    const int eff_eb_head = plan.eb_head;
    const int eb_kept = plan.kept;
    const float eb_mass = want_eb ? plan.mass[eff_eb_head] : 0.0f;
    const float eb_mass_scb_head = auto_route && plan.mass_valid[eff_scb_head]
        ? plan.mass[eff_scb_head] : eb_mass;
    const float eb_mass_eb_head = eb_mass;
    const float ev_k = want_scb ? explained[eff_scb_head][0] : 0.0f;
    const float ev_v = want_scb ? explained[eff_scb_head][1] : 0.0f;

    if (need_scb_realloc) {
        free_scb(st);
        alloc_bank(slab, scb_alloc, "malloc Hachi SCB bank", st.d_vv, st.d_vk, st.d_mu_k, st.d_mu_v,
                   st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale, st.d_rope_codes, st.d_rope_scales);
        st.cap_mid = mid_len;
        st.cap_rope_dims = n_rot;
        st.cap_rank_k = rank_k;
        st.cap_rank_v = rank_v;
    }
    if (needs_eb_bank(eb_kept)) {
        free_eb(st);
        alloc_bank(slab, eb_alloc(eb_kept), "malloc Hachi EB bank", st.d_eb_rows, st.d_eb_k_codes,
                   st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales);
        st.cap_eb = eb_kept;
        st.cap_eb_k_code_stride = eb_k_code_stride;
        st.cap_eb_k_scale_stride = eb_k_scale_stride;
        st.cap_eb_v_block_stride = eb_v_block_stride;
        st.cap_eb_v_scale_stride = eb_v_scale_stride;
    }
    if (need_exact_realloc) {
        free_exact(st);
        alloc_bank(slab, exact_alloc, "malloc Hachi exact bank", st.d_exact_k_codes,
                   st.d_exact_k_scales, st.d_exact_v_blocks, st.d_exact_v_scales);
        st.cap_exact = exact_rows;
        st.cap_exact_k_code_stride = exact_k_code_stride;
        st.cap_exact_k_scale_stride = exact_k_scale_stride;
        st.cap_exact_v_block_stride = exact_v_block_stride;
        st.cap_exact_v_scale_stride = exact_v_scale_stride;
    }

    if (slab) {
        st.d_seal_end = reinterpret_cast<int*>(slab);
        slab += bank_align(sizeof(int));
    } else if (!st.d_seal_end) {
        hip_require(hipMalloc(&st.d_seal_end, sizeof(int)), "malloc seal cutoff");
    }
    SealCopies copies{};
    unsigned ncopy = 0;
    size_t largest = 0;
    const auto copy = [&](const void* src, void* dst, size_t bytes, size_t split = 0, size_t skip = 0) {
        if (!bytes) return;
        copies.planes[ncopy++] = {static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), bytes, split, skip};
        largest = std::max(largest, bytes);
    };
    const auto exact = [&](const void* src, void* dst, size_t row) {
        copy(src, dst, row * exact_rows, row * cfg.sink, row * mid_len);
    };
    exact(k_codes, st.d_exact_k_codes, exact_k_code_stride);
    exact(k_scales, st.d_exact_k_scales, exact_k_scale_stride * sizeof(uint16_t));
    exact(v_blocks, st.d_exact_v_blocks, exact_v_block_stride);
    exact(v_scales, st.d_exact_v_scales, exact_v_scale_stride * sizeof(uint16_t));
    const float* const chosen = want_scb ? factor(eff_scb_head) : nullptr;
    const float* const mean = want_scb ? factor_mean(eff_scb_head) : nullptr;
    if (want_scb) {
        copy(chosen, st.d_vk, k_basis_cells * sizeof(float));
        copy(chosen + k_basis_cells, st.d_vv, v_basis_cells * sizeof(float));
        copy(mean, st.d_mu_k, kHeadDim * sizeof(float));
        copy(mean + kHeadDim, st.d_mu_v, kHeadDim * sizeof(float));
    }
    work.pending |= 1u << plan.lane;
    hachi_copy_seal<<<dim3(std::max<size_t>(1, (largest + 255) / 256), std::max(1u, ncopy)), 256, 0, s>>>(
        copies, st.d_seal_end, int(seal_end));
    hip_require(hipGetLastError(), "Hachi seal cutoff and bank copies");
    if (want_scb) {
        const float* const d_csk = factor_scale(eff_scb_head);
        const float* const d_csv = d_csk + kHeadDim;
        if (kv_heads == 2 && codec == herd::turbo3::KvCodec::kSaw4K4V && n_rot == 64 && rank_v == 96 &&
            (rank_k == 48 || rank_k == 64 || rank_k == 80)) {
            const auto project = rank_k == 80 ? hachi_project_saw64<80> :
                rank_k == 64 ? hachi_project_saw64<64> : hachi_project_saw64<48>;
            project<<<(mid_len + 3) / 4, 256, 0, s>>>(
                k_codes, k_scales, v_blocks, v_scales, st.d_vk, st.d_vv, st.d_mu_k, st.d_mu_v, d_csk, d_csv,
                st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
                st.d_rope_codes, st.d_rope_scales, eff_scb_head, cfg.sink, mid_len);
        } else {
            hachi_project_kernel<<<mid_len, 256, 0, s>>>(
                k_codes, k_scales, v_blocks, v_scales, st.d_vk, st.d_vv, st.d_mu_k, st.d_mu_v, d_csk, d_csv,
                st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
                st.d_rope_codes, st.d_rope_scales, kv_heads, eff_scb_head, cfg.sink,
                rank_k, rank_v, codec_id, n_rot);
        }
        hip_require(hipGetLastError(), "hachi_project_kernel launch");
    }
    if (eb_kept > 0) {
        const auto* selected = reinterpret_cast<const int32_t*>(plan.readback + 4);
        hip_require(hipMemcpyAsync(st.d_eb_rows, selected, size_t(eb_kept) * sizeof(int32_t),
            hipMemcpyHostToDevice, s), "upload selected EB rows");
        hachi_gather_eb_kernel<<<dim3(eb_kept), dim3(256), 0, s>>>(
            k_codes, k_scales, v_blocks, v_scales, st.d_eb_rows,
            st.d_eb_k_codes, st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales,
            kv_heads, eff_eb_head, eb_kept,
            eb_k_code_stride, eb_k_scale_stride, eb_v_block_stride, eb_v_scale_stride);
        hip_require(hipGetLastError(), "hachi_gather_eb_kernel launch");
    }

    st.sealed = true;
    st.seal_end = seal_end;
    st.initial_seal_end = seal_end;
    st.sink = cfg.sink;
    st.mid_len = mid_len;
    st.scb_rank_k = want_scb ? rank_k : 0;
    st.scb_rank_v = want_scb ? rank_v : 0;
    st.scb_head = eff_scb_head;
    st.eb_head = eff_eb_head;
    st.eb_kept = eb_kept;
    st.exact_recent = exact_recent;
    st.codec = codec;
    st.rope_n_rot = n_rot;
    st.rope_theta_scale = n_rot ? rope_params.theta_scale : 0.0f;
    st.ev_k = ev_k;
    st.ev_v = ev_v;
    st.eb_mass = eb_mass;
    st.eb_mass_scb_head = eb_mass_scb_head;
    st.eb_mass_eb_head = eb_mass_eb_head;
    st.eb_k_code_stride = eb_k_code_stride;
    st.eb_k_scale_stride = eb_k_scale_stride;
    st.eb_v_block_stride = eb_v_block_stride;
    st.eb_v_scale_stride = eb_v_scale_stride;
    st.exact_k_code_stride = exact_k_code_stride;
    st.exact_k_scale_stride = exact_k_scale_stride;
    st.exact_v_block_stride = exact_v_block_stride;
    st.exact_v_scale_stride = exact_v_scale_stride;
    input.succeeded = true;
    return true;
}

void enqueue_seal_gram(SealWork& work, SealPlan* const* jobs, int count, int first_head, int nheads,
                       int sink, int kv_heads, int codec, bool value) {
    const auto& job = *jobs[0];
    const int dim = value ? kHeadDim : kHeadDim - job.rot;
    const int rank = value ? job.rv : job.rk;
    const int rot = value ? 0 : job.rot;
    const int parts = job.parts, mid = job.mid;
    const int tiles = (dim + kGramTile - 1) / kGramTile;
    const size_t kcells = size_t(kHeadDim - job.rot) * job.rk;
    const size_t vcells = size_t(kHeadDim) * job.rv;
    GramBatch batch{};
    PackedBasisBatch packed{};
    batch.stride = packed.stride = kSealArenaCells;
    for (int j = 0; j < count; ++j) {
        const auto& p = *jobs[j];
        batch.source[j] = p.source;
        for (int kh = 0; kh < nheads; ++kh) {
            const int at = kh * count + j;
            auto* factors = p.factors + kh * (kcells + vcells + 4 * kHeadDim);
            batch.mean[at] = factors + kcells + vcells + (value ? kHeadDim : 0);
            packed.basis[at] = factors + (value ? kcells : 0);
            packed.scales[at] = batch.mean[at] + 2 * kHeadDim;
            packed.explained[at] = p.device_scores + 2 * (first_head + kh) + value;
        }
    }
    float* const gram = work.device;
    float* const sums = gram + size_t(parts) * dim * dim;
    float* const anchor = sums + parts * kHeadDim;
    float* const slab = anchor + kHeadDim;
    const auto s = work.streams[0];
    work.pending |= 1u;
    hachi_stage_gram<<<dim3(1, count, nheads), kHeadDim, 0, s>>>(anchor, nullptr, kv_heads, first_head, sink, rot, codec, value, batch);
    for (int first = 0; first < mid;) {
        const int rows = std::min(kSealSlabRows, mid - first);
        if (value) for (int kh = 0; kh < nheads; ++kh)
            for (int j = 0; j < count; ++j) if (jobs[j]->energy)
                batch.energy[kh * count + j] = jobs[j]->device_scores + 4 + kh * size_t(mid) + first;
        hachi_stage_gram<<<dim3(rows, count, nheads), kHeadDim, 0, s>>>(slab, anchor, kv_heads, first_head, sink + first, rot, codec, value, batch);
        hachi_gram_moments<<<dim3(tiles + 1, std::max(1, tiles), parts * count * nheads), 256, 0, s>>>(
            slab, gram, sums, rows, dim, first != 0, parts, batch.stride);
        first += rows;
    }
    hachi_center_gram<<<dim3(std::max(1, tiles), 1, count * nheads), kHeadDim, 0, s>>>(gram, sums, anchor,
        dim, parts, mid, batch);
    float* const eig = gram + size_t(dim) * dim;
    float* const trace = eig + kHeadDim;
    float* const shift = trace + 1;
    float* const phase = shift + 1;
    const dim3 grid(1, 1, count * nheads);
    hachi_prepare_gram<<<grid, kHeadDim, 0, s>>>(gram, trace, shift, rank, dim, !value, batch);
    if (rank == kHeadDim) hachi_full_basis_scales<<<grid, kHeadDim, 0, s>>>(gram, eig, batch.stride);
    else if (rank) enqueue_subspace(gram, eig, phase, phase + size_t(dim) * rank,
                                    shift, rank, dim, s, count * nheads, batch.stride);
    hachi_pack_basis<<<grid, kHeadDim, 0, s>>>(phase, eig, trace,
        rank, dim, mid, packed);
    hip_require(hipGetLastError(), "batched Gram and Ritz solve");
}

void enqueue_seal_eb(SealWork& work, SealPlan* const* jobs, int count, int first_head, int nheads,
                     int sink, int heads, int kv_heads, int end, float scale, int codec) {
    const auto& job = *jobs[0];
    const int mid = job.mid, obs = job.obs_n, hpb = heads / kv_heads;
    const auto s = work.streams[0];
    work.pending |= 1u;
    if (!obs) {
        for (int j = 0; j < count; ++j) {
            const auto& p = *jobs[j];
            const auto src = p.source;
            hachi_eb_energy_kernel<<<mid, 256, 0, s>>>(src.k, src.ks, src.v, src.vs,
                p.device_scores + 4, kv_heads, first_head, sink, mid, codec);
        }
    } else {
        EbBatch batch{};
        batch.stride = kSealArenaCells / 2;
        batch.layers = count;
        batch.sink = sink;
        batch.mid = mid;
        for (int j = 0; j < count; ++j) {
            const auto& p = *jobs[j];
            batch.source[j] = p.source;
            batch.query[j] = p.query;
            batch.start[j] = p.obs_start;
            for (int kh = 0; kh < nheads; ++kh)
                batch.score[kh * count + j] = p.device_scores + 4 + kh * size_t(mid);
        }
        auto* const partials = reinterpret_cast<EbStats*>(work.device);
        auto* const stats = partials + size_t(kEbTiles) * obs * hpb;
        const bool saw = codec == int(turbo3::KvCodec::kSaw4K4V);
        const bool grouped_saw = saw && hpb % 4 == 0;
        const int head_tiles = grouped_saw ? hpb / 4 : hpb;
        const auto tile_stats = grouped_saw ? hachi_eb_tile_stats<4, true>
            : (saw ? hachi_eb_tile_stats<1, true> : hachi_eb_tile_stats<1>);
        const size_t arena_cells = size_t(work.batch) * work.analysis_heads * kSealArenaCells;
        const size_t cache_stride = size_t(obs) * hpb * mid;
        const size_t cache_jobs = arena_cells / (kSealArenaCells + cache_stride) / nheads;
        for (int base = 0; base < count;) {
            const int layers = cache_jobs ? std::min<size_t>(count - base, cache_jobs) : count;
            EbBatch sub{};
            sub.layers = layers;
            sub.sink = sink;
            sub.mid = mid;
            sub.stride = batch.stride;
            sub.logits = cache_jobs ? work.device + layers * nheads * kSealArenaCells : nullptr;
            for (int j = 0; j < layers; ++j) {
                sub.source[j] = batch.source[base + j];
                sub.query[j] = batch.query[base + j];
                sub.start[j] = batch.start[base + j];
                for (int kh = 0; kh < nheads; ++kh)
                    sub.score[kh * layers + j] = batch.score[kh * count + base + j];
            }
            tile_stats<<<dim3(obs, kEbTiles, head_tiles * layers * nheads), 256, 0, s>>>(nullptr, 0, nullptr, nullptr,
                partials, heads, kv_heads, first_head, end, scale, codec, sub, head_tiles);
            hachi_eb_merge_stats<<<dim3(obs, layers, nheads), 32, 0, s>>>(partials, stats, hpb, sub.stride);
            if (sub.logits) {
                hachi_eb_reuse_scores<<<dim3((mid + 255) / 256, layers, nheads), 256, 0, s>>>(stats, hpb, obs, end, sub);
            } else {
                const auto score = saw ? hachi_eb_scores<true> : hachi_eb_scores<false>;
                score<<<dim3(1 + (mid - 1) / kEbRowsPerBlock, layers, nheads), 256, 0, s>>>(nullptr, 0, nullptr, nullptr,
                    stats, nullptr, heads, kv_heads, first_head, obs, sink, mid, end, scale, codec, sub);
            }
            base += layers;
        }
    }
    hip_require(hipGetLastError(), "batched EB scores");
}

void seal_group(const SealSlot* slots, size_t count, bool batched, int dim, int kv_heads,
                turbo3::KvCodec codec, const Config& raw_cfg, void* stream, int heads, float scale,
                SealRetire retire, void* context, float* scratch, size_t scratch_floats,
                SealProjectionStreams* projection) {
    const Config cfg = normalize_cfg_for_kv_heads(raw_cfg, kv_heads);
    int64_t max_end = 0;
    size_t max_layers = 0;
    for (size_t j = 0; j < count; ++j) if (slots[j].count) {
        max_end = std::max(max_end, slots[j].end);
        max_layers = std::max(max_layers, slots[j].count);
    }
    if (!max_layers) return;
    std::shared_ptr<vmm::VmmBlock> block;
    const unsigned analysis_heads = cfg.auto_route && cfg.scb_head >= 0 && cfg.eb_head >= 0 ? 2 : 1;
    SealWork work{reinterpret_cast<hipStream_t>(stream), max_layers, scratch, scratch_floats,
                  analysis_heads, projection};
    std::vector<SealPlan> plans(max_layers);
    const auto analyze = [&](const SealSlot& slot) {
        work.next = 0;
        uint8_t* unused = nullptr;
        for (size_t i = 0; i < slot.count; ++i) {
            plans[i] = {};
            if (!run_seal(slot.inputs[i], work, plans[i], SealPhase::Register, unused, batched,
                          dim, kv_heads, slot.end, codec, cfg, heads, scale, max_end)) plans[i].readback = nullptr;
        }
        // Scores are lane-local and reused only after each wave's readback.
        for (size_t first = 0; first < slot.count;) {
            size_t end = first;
            unsigned active = 0;
            for (; end < slot.count && active < work.batch; ++end) active += plans[end].readback != nullptr;
            for (size_t i = first; i < end; ++i) {
                auto& plan = plans[i];
                if (!plan.readback || !plan.rv || plan.gram_queued) continue;
                SealPlan* jobs[kSealBatch];
                int batch = 0;
                for (size_t j = i; j < end; ++j) {
                    auto& p = plans[j];
                    if (p.readback && p.rot == plan.rot && p.rk == plan.rk && p.rv == plan.rv &&
                        p.auto_route == plan.auto_route && p.parts == plan.parts) {
                        jobs[batch++] = &p;
                        p.gram_queued = true;
                    }
                }
                const int head = plan.auto_route ? 0 : cfg.scb_head, nheads = plan.auto_route ? kv_heads : 1;
                enqueue_seal_gram(work, jobs, batch, head, nheads, cfg.sink, kv_heads, int(codec), false);
                enqueue_seal_gram(work, jobs, batch, head, nheads, cfg.sink, kv_heads, int(codec), true);
            }
            for (size_t i = first; i < end; ++i) {
                auto& plan = plans[i];
                if (!plan.readback || !plan.score_cells || plan.energy || plan.eb_queued) continue;
                SealPlan* jobs[kSealBatch];
                int batch = 0;
                for (size_t j = i; j < end; ++j) {
                    auto& p = plans[j];
                    if (p.readback && p.score_cells && !p.energy && p.obs_n == plan.obs_n &&
                        p.auto_route == plan.auto_route) {
                        jobs[batch++] = &p;
                        p.eb_queued = true;
                    }
                }
                const int head = plan.auto_route ? 0 : cfg.eb_head, nheads = plan.auto_route ? kv_heads : 1;
                enqueue_seal_eb(work, jobs, batch, head, nheads, cfg.sink, heads, kv_heads, int(slot.end), scale, int(codec));
            }
            for (size_t i = first; i < end; ++i) if (plans[i].readback) {
                const auto& p = plans[i];
                work.pending |= 1u;
                hip_require(hipMemcpyAsync(p.readback, p.device_scores, (4 + p.score_cells) * sizeof(float),
                    hipMemcpyDeviceToHost, work.streams[0]), "read seal diagnostics and EB scores");
            }
            first = end;
        }
    };
    analyze(slots[0]);
    for (size_t j = 0; j < count; ++j) {
        const auto& slot = slots[j];
        work.wait("seal diagnostics sync");
        uint8_t* slab = nullptr;
        size_t bytes = 0;
        bool any = false;
        for (size_t i = 0; i < slot.count; ++i) {
            auto& plan = plans[i];
            if (!plan.readback || !run_seal(slot.inputs[i], work, plan, SealPhase::Select, slab, batched,
                                           dim, kv_heads, slot.end, codec, cfg, heads, scale, max_end)) {
                plan.readback = nullptr;
                continue;
            }
            any = true;
            bytes += plan.bytes;
        }
        if (any) {
            if (batched) {
                int device = 0;
                hip_require(hipGetDevice(&device), "seal device");
                block = std::make_shared<vmm::VmmBlock>();
                if (!block->allocate(bytes, device)) throw std::runtime_error("Hachi slot slab allocation failed");
                vmm::settle_mappings(device);
                slab = static_cast<uint8_t*>(block->data());
            }
            for (size_t i = 0; i < slot.count; ++i) if (plans[i].readback) {
                slot.inputs[i].state->slab = block;
                run_seal(slot.inputs[i], work, plans[i], SealPhase::Project, slab, batched,
                         dim, kv_heads, slot.end, codec, cfg, heads, scale, max_end);
            }
            // Source VA and observation buffers are dead only after projection.
            work.wait("seal project sync");
            for (size_t i = 0; i < slot.count; ++i) if (plans[i].readback && !slot.inputs[i].state->decode_workspace)
                slot.inputs[i].state->decode_workspace = acquire_decode_workspace(work.streams[0]);
        }
        // Unmap can drain the analysis stream. Finish retirement before
        // queueing the next slot, still with at most one unreclaimed slab.
        if (retire) retire(context, j, block ? block->bytes() : 0);
        block.reset();
        if (j + 1 < count) analyze(slots[j + 1]);
    }
}
} // namespace

SealProjectionStreams::~SealProjectionStreams() {
    for (void* event : done_) if (event) (void)hipEventDestroy(reinterpret_cast<hipEvent_t>(event));
    for (void* lane : streams_) if (lane) (void)hipStreamDestroy(reinterpret_cast<hipStream_t>(lane));
}

void SealProjectionStreams::reserve(unsigned count) {
    for (unsigned i = 0; i + 1 < count; ++i) {
        if (!streams_[i]) {
            hipStream_t stream;
            hip_require(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "seal projection stream");
            streams_[i] = stream;
        }
        if (!done_[i]) {
            hipEvent_t event;
            hip_require(hipEventCreateWithFlags(&event, hipEventDisableTiming), "seal projection event");
            done_[i] = event;
        }
    }
}

void SealProjectionStreams::join(void* owner, unsigned pending) {
    for (unsigned i = 0; i < streams_.size(); ++i) {
        if (!(pending & (2u << i))) continue;
        const auto event = reinterpret_cast<hipEvent_t>(done_[i]);
        hip_require(hipEventRecord(event, reinterpret_cast<hipStream_t>(streams_[i])), "record seal projection");
        hip_require(hipStreamWaitEvent(reinterpret_cast<hipStream_t>(owner), event, 0), "join seal projection");
    }
}

bool seal_layer(LayerState& st, const int8_t* k_codes, const uint16_t* k_scales,
                const unsigned char* v_blocks, const uint16_t* v_scales,
                int dim, int kv_heads, int64_t seal_end,
                turbo3::KvCodec codec, const Config& cfg, void* stream,
                const float* obs_q_rot, int obs_q_count, int heads, float scale,
                const RoPEParams& rope_params, int obs_pos_start, SealDecline* declined, size_t graph_tail_rows) {
    SealInput input{&st, k_codes, k_scales, v_blocks, v_scales,
                    rope_params, obs_q_rot, obs_q_count, obs_pos_start};
    input.graph_tail_rows = graph_tail_rows;
    const SealSlot slot{&input, 1, seal_end};
    seal_group(&slot, 1, false, dim, kv_heads, codec, cfg, stream, heads, scale, nullptr, nullptr, nullptr, 0, nullptr);
    if (declined) *declined = input.declined;
    return input.succeeded;
}

void seal_cohort(const SealSlot* slots, size_t count, int dim, int kv_heads,
                 turbo3::KvCodec codec, const Config& cfg, void* stream, int heads,
                 float scale, SealRetire retire, void* context, float* scratch, size_t scratch_floats,
                 SealProjectionStreams* projection, bool use_vmm) {
    seal_group(slots, count, use_vmm, dim, kv_heads, codec, cfg, stream, heads, scale, retire, context,
               scratch, scratch_floats, projection);
}

size_t seal_slot(SealInput* inputs, size_t count, int dim, int kv_heads, int64_t end,
                 turbo3::KvCodec codec, const Config& cfg, void* stream, int heads, float scale) {
    const SealSlot slot{inputs, count, end};
    size_t bytes = 0;
    seal_cohort(&slot, 1, dim, kv_heads, codec, cfg, stream, heads, scale,
        [](void* out, size_t, size_t n) { *static_cast<size_t*>(out) = n; }, &bytes);
    return bytes;
}

namespace {

bool decode_layer_impl(const LayerState& st, const float* query,
                  const int8_t* k_codes, const uint16_t* k_scales,
                  const unsigned char* v_blocks, const uint16_t* v_scales,
                  float* output, int dim, int heads, int kv_heads,
                  int64_t pos, int tokens, bool whole, float scale,
                  const long long* at, int max_keys,
                  herd::turbo3::KvCodec codec, void* stream,
                  const RoPEParams& rope_params_in, int requested_splits) {
    const int rope_n = st.rope_n_rot;
    const float rope_theta = st.rope_theta_scale;
    // Sealed geometry lives in LayerState; an ACTIVE caller-supplied rope_params must
    // agree with the sealed geometry (otherwise seal/decode domains would diverge).
    if (rope_params_in.active() &&
        (rope_params_in.n_rot != rope_n ||
         std::fabs(rope_params_in.theta_scale - rope_theta) > 1e-12f)) {
        std::fprintf(stderr,
                     "herd::hachi::decode_layer: rope_params mismatch with sealed geometry\n");
        return false;
    }
    if (!st.sealed) return false;
    if (st.codec != codec) return false;
    if (dim != kHeadDim || (kv_heads != 1 && kv_heads != 2) || heads <= 0 || (heads % kv_heads) != 0 || tokens <= 0) {
        return false;
    }
    if (!query || !output || !k_codes || !v_blocks) return false;
    if (codec == herd::turbo3::KvCodec::kSaw4K4V && (!k_scales || !v_scales)) return false;
    if (codec == herd::turbo3::KvCodec::kTurbo3V && !k_scales) return false;
    if (st.scb_head < 0 && st.eb_head < 0) return false;

    if (!std::isfinite(scale) || scale <= 0.0f) return false;
    if (max_keys <= 0 && (at || pos > int64_t(std::numeric_limits<int>::max()) - tokens ||
                          pos <= -int64_t(tokens))) return false;
    const int room = max_keys > 0 ? max_keys : int(pos + tokens);
    if (room <= 0) return false;

    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const auto& ws = st.decode_workspace;
    auto* partials = ws && ws->stream == s ? static_cast<DecodePartial*>(ws->data) : nullptr;
    // Size records from the immutable seal, never from pos or room: room is
    // the replay cap during capture, not the current frontier. Kernels use
    // the live frontier to clip each scan without changing its launch shape.
    const int64_t sealed_rows = st.initial_seal_end;
    const bool grouped = partials && requested_splits != 1 && tokens <= kBatchTokens &&
                         heads / kv_heads <= kGqaHeads;
    if (grouped) {
        const int hpb = heads / kv_heads;
        const int scb_head = st.scb_rank_v > 0 ? st.scb_head : -1;
        const bool tiled = codec == herd::turbo3::KvCodec::kSaw4K4V && hpb == kGqaHeads &&
            ((reinterpret_cast<uintptr_t>(k_codes) | reinterpret_cast<uintptr_t>(v_blocks)) & 15u) == 0;
        const int packed_rank = tiled && st.scb_rank_v == kFastVRank && rope_n == kFastRoPE &&
            (st.scb_rank_k == 48 || st.scb_rank_k == 64 || st.scb_rank_k == 80) ? st.scb_rank_k : 0;
        const bool fast_r32 = tiled && kv_heads == 2 && st.scb_rank_k == 32 && st.scb_rank_v == 32 && rope_n == kFastRoPE;
#if defined(__MUSA_BUILD__)
        // MUSA mp_21 caps static SMEM at 28672 B; keep tiled width=1 and grouped width<=4.
        const int batch = tiled ? 1 : std::min(tokens, 4);
#else
        const int batch = tiled ? std::min(tokens, 4) : tokens;
#endif
        const int score_dim = packed_rank ? kFastRoPE + 3 * packed_rank / 4 :
            (fast_r32 ? kFastRoPE + 3 * 32 / 4 : rope_n + st.scb_rank_k);
        const size_t query_cells = scb_head >= 0 ? size_t(batch) * hpb * (score_dim + ((packed_rank || fast_r32) ? 2 : 1)) : 0;
        const size_t exact_cells = size_t(batch) * heads * decode_record_cells(kHeadDim);
        const size_t factor_cells = scb_head >= 0 ? size_t(batch) * hpb * decode_record_cells(st.scb_rank_v) : 0;
        const size_t usable = ws->capacity * sizeof(DecodePartial) / sizeof(float);
        const bool skinny = tiled && tokens == 1 && sealed_rows >= 4096 &&
                            (reinterpret_cast<uintptr_t>(query) & 15u) == 0;
        const size_t exact_query_offset = (query_cells + 3) & ~size_t(3);
        const size_t total_query_cells = skinny && (packed_rank || fast_r32) ? exact_query_offset + kExactQueryCells : query_cells;
        const size_t records = usable - (std::min)(usable, total_query_cells);
        // Fuse short per-CTA factor scans with SAW. Once the capped grid
        // must sweep several panels per CTA, give SCB its own full waves.
        const bool fused = skinny && st.mid_len <= kMaxDecodeSplits * 64;
        const int capacity = int(records / (exact_cells + factor_cells));
        int exact_splits = requested_splits > 0 ? requested_splits :
            decode_split_count(sealed_rows, 1, 1, capacity);
        int factor_splits = scb_head >= 0 ? exact_splits : 0;
        int compact_splits = exact_splits;
        const size_t one_head = exact_cells / size_t(kv_heads);
        if (requested_splits == 0 && factor_splits > 1) {
            // A sealed SCB head reads only its exact sink, recent and live
            // tail here. Reserve fewer full-width records for it.
            const int target = decode_split_count(sealed_rows, 1, 1, kMaxDecodeSplits);
            const int factor_target = fused ? std::clamp(st.mid_len / 64, 1, kMaxDecodeSplits) :
                tokens == 1 ? std::clamp(int(sealed_rows / 128), 1, kMaxDecodeSplits) : target;
            const int64_t compact_rows = sealed_rows - st.mid_len;
            compact_splits = std::min(exact_splits, decode_split_count(compact_rows, 1, 1, target));
            const size_t remaining = records - one_head * compact_splits;
            if (kv_heads == 1) {
                factor_splits = std::min(factor_target, int(remaining / factor_cells));
                exact_splits = compact_splits;
            } else {
                // Keep both scans parallel when they cannot reach the row-based target.
                const int exact_target = std::min(target, int(remaining / (one_head + factor_cells)));
                factor_splits = std::min(factor_target, int((remaining - one_head * exact_target) / factor_cells));
                const int scanned_middle = st.eb_kept > 0 ? st.eb_kept : st.mid_len;
                const int exact_limit = skinny ? std::clamp((scanned_middle + 63) / 64, 1, kMaxDecodeSplits) :
                    tokens == 1 ? std::clamp(int(sealed_rows / 96), 1, kMaxDecodeSplits) : target;
                exact_splits = std::min(exact_limit, int((remaining - factor_cells * factor_splits) / one_head));
            }
        }
        const size_t exact_records = kv_heads == 1
            ? one_head * size_t(scb_head == 0 ? compact_splits : exact_splits)
            : one_head * size_t(exact_splits + compact_splits);
        const bool grouped_splits_ok =
            (kv_heads == 1 ? std::max(exact_splits, factor_splits) > 1 && exact_splits >= 1 : exact_splits > 1) &&
            exact_splits <= kMaxDecodeSplits && factor_splits <= kMaxDecodeSplits;
        if (grouped_splits_ok &&
            exact_records + factor_cells * factor_splits <= records) {
            auto* exact_out = reinterpret_cast<float*>(partials);
            auto* factor_out = exact_out + exact_records;
            auto* prepared = factor_out + factor_cells * factor_splits;
            auto* exact_query = skinny && (packed_rank || fast_r32) ? prepared + exact_query_offset : nullptr;
            const DecodeSources live{k_codes, k_scales, v_blocks, v_scales};
            const DecodeSources exact{reinterpret_cast<const int8_t*>(st.d_exact_k_codes),
                                      st.d_exact_k_scales, st.d_exact_v_blocks, st.d_exact_v_scales};
            const DecodeSources eb{reinterpret_cast<const int8_t*>(st.d_eb_k_codes),
                                   st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales};
            for (int first = 0; first < tokens; first += batch) {
                const int count = std::min(batch, tokens - first);
                const float* q = query + size_t(first) * heads * kHeadDim;
                if (scb_head >= 0) {
                    const auto prepare = packed_rank == 80 ? (skinny ? hachi_prepare_queries<80, true> : hachi_prepare_queries<80>) :
                        packed_rank == 64 ? (skinny ? hachi_prepare_queries<64, true> : hachi_prepare_queries<64>) :
                        packed_rank == 48 ? (skinny ? hachi_prepare_queries<48, true> : hachi_prepare_queries<48>) :
                        fast_r32 ? (skinny ? hachi_prepare_queries<32, true> : hachi_prepare_queries<32>) :
                        hachi_prepare_queries<0>;
                    prepare<<<count * hpb, 256, 0, s>>>(q, prepared, st.d_vk, st.d_mu_k,
                        heads, scb_head, st.scb_rank_k, rope_n, int(codec), exact_query, scale, kv_heads);
                }
                const auto launch_width = [&](auto width) {
                    constexpr int Width = decltype(width)::value;
#if defined(__MUSA_BUILD__)
                    if constexpr (Width == 1) {
#else
                    if constexpr (Width <= 4) {
#endif
                        if (tiled) {
                            if (skinny) {
                                const int fused_rank = fused ? packed_rank : 0;
                                const auto scan = fused_rank == 80 ? hachi_decode_skinny<80> :
                                    fused_rank == 64 ? hachi_decode_skinny<64> :
                                    fused_rank == 48 ? hachi_decode_skinny<48> : hachi_decode_skinny<0>;
                                scan<<<exact_splits + compact_splits + (fused_rank ? factor_splits : 0), 128, 0, s>>>(
                                    q, exact_out, live, exact, eb, pos, at, room, scale,
                                    st.sink, st.mid_len, st.d_seal_end, scb_head, st.eb_head,
                                    st.eb_kept, st.d_eb_rows, exact_splits, compact_splits,
                                    prepared, factor_out, st.d_ak_q, st.d_ak_scale, st.d_rope_codes,
                                    st.d_rope_scales, st.d_av_q, st.d_av_scale, factor_splits, exact_query);
                                if (packed_rank && !fused) {
                                    const auto scan_factor = packed_rank == 80 ? hachi_decode_skinny_factor_wide<80> :
                                        packed_rank == 64 ? hachi_decode_skinny_factor_wide<64> : hachi_decode_skinny_factor_wide<48>;
                                    scan_factor<<<factor_splits, 256, 0, s>>>(prepared, factor_out,
                                        st.d_ak_q, st.d_ak_scale, st.d_rope_codes, st.d_rope_scales,
                                        st.d_av_q, st.d_av_scale, pos, at, room, scale, st.sink, st.mid_len);
                                } else if (fast_r32 && scb_head >= 0 && factor_splits > 0) {
                                    hachi_decode_skinny_factor_r32<<<factor_splits, 256, 0, s>>>(prepared, factor_out,
                                        st.d_ak_q, st.d_ak_scale, st.d_rope_codes, st.d_rope_scales,
                                        st.d_av_q, st.d_av_scale, pos, at, room, scale, st.sink, st.mid_len);
                                }
                                if (packed_rank || fast_r32 || scb_head < 0) return;
                            } else {
                                const auto scan = packed_rank == 80 ? hachi_decode_saw_tiles<Width, 80> :
                                    packed_rank == 64 ? hachi_decode_saw_tiles<Width, 64> :
                                    packed_rank == 48 ? hachi_decode_saw_tiles<Width, 48> : hachi_decode_saw_tiles<Width, 0>;
                                const int exact_ctas = exact_splits + compact_splits;
                                scan<<<exact_ctas + (packed_rank ? factor_splits : 0), Width == 1 ? 128 : 256, 0, s>>>(
                                    q, prepared, exact_out, factor_out, live, exact, eb, heads, count, pos,
                                    at, first, whole ? tokens - first : 0, room, scale, st.sink, st.mid_len,
                                    st.d_seal_end, scb_head, st.eb_head, st.eb_kept, st.d_eb_rows,
                                    exact_splits, compact_splits, factor_splits, st.d_ak_q, st.d_ak_scale,
                                    st.d_rope_codes, st.d_rope_scales, st.d_av_q, st.d_av_scale);
                                if (fast_r32 && scb_head >= 0 && factor_splits > 0) {
                                    hachi_decode_batched_factor_r32<Width><<<factor_splits, 256, 0, s>>>(
                                        prepared, factor_out, st.d_ak_q, st.d_ak_scale, st.d_rope_codes,
                                        st.d_rope_scales, st.d_av_q, st.d_av_scale, count, pos, at, first,
                                        whole ? tokens - first : 0, room, scale, st.sink, st.mid_len);
                                }
                                if (packed_rank || fast_r32 || scb_head < 0) return;
                            }
                        }
                    }
                    const auto launch_group = [&](auto factor) {
                        constexpr bool scb = decltype(factor)::value;
                        const int cells = ((count * hpb + 3) & ~3) * (scb ? score_dim : kHeadDim);
                        const size_t lds = cells <= kSharedQueryCells ? size_t(cells) * sizeof(float) : 0;
                        if constexpr (scb) {
                            hachi_decode_group_factor_kernel<Width>
                                <<<dim3(1, factor_splits), 256, lds, s>>>(q, prepared, factor_out, live, exact, eb,
                                    heads, kv_heads, count, pos, at, first, whole ? tokens - first : 0, room, scale,
                                    int(codec), st.sink, st.mid_len,
                                    st.d_seal_end, scb_head, st.eb_head, st.eb_kept, st.d_eb_rows,
                                    st.d_ak_q, st.d_ak_scale, st.d_rope_codes, st.d_rope_scales,
                                    st.d_av_q, st.d_av_scale, st.scb_rank_k, st.scb_rank_v, rope_n,
                                    exact_splits, compact_splits);
                        } else {
                            const int exact_grid_y = kv_heads == 1
                                ? (scb_head == 0 ? compact_splits : exact_splits)
                                : std::max(exact_splits, compact_splits);
                            hachi_decode_group_kernel<Width, false>
                                <<<dim3(kv_heads, exact_grid_y),
                                   256, lds, s>>>(q, prepared, exact_out, live, exact, eb,
                                    heads, kv_heads, count, pos, at, first, whole ? tokens - first : 0, room, scale,
                                    int(codec), st.sink, st.mid_len,
                                    st.d_seal_end, scb_head, st.eb_head, st.eb_kept, st.d_eb_rows,
                                    st.d_ak_q, st.d_ak_scale, st.d_rope_codes, st.d_rope_scales,
                                    st.d_av_q, st.d_av_scale, st.scb_rank_k, st.scb_rank_v, rope_n,
                                    exact_splits, compact_splits);
                        }
                    };
                    if (!tiled) launch_group(std::false_type{});
                    if (scb_head >= 0) launch_group(std::true_type{});
                };
                if (count == 1) launch_width(std::integral_constant<int, 1>{});
                else if (count == 2) launch_width(std::integral_constant<int, 2>{});
#if defined(__MUSA_BUILD__)
                else launch_width(std::integral_constant<int, 4>{});
#else
                else if (count <= 4) launch_width(std::integral_constant<int, 4>{});
                else launch_width(std::integral_constant<int, 8>{});
#endif
                const auto merge = skinny && packed_rank ? hachi_decode_group_merge<true> : hachi_decode_group_merge<false>;
                merge<<<dim3(heads, count), 256, 0, s>>>(
                    exact_out, factor_out, output + size_t(first) * heads * kHeadDim, st.d_vv,
                    st.d_mu_v, st.scb_rank_v, scb_head, exact_splits, compact_splits, factor_splits, kv_heads);
            }
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess)
                std::fprintf(stderr, "herd::hachi::decode_layer: grouped HIP launch failed: %s\n",
                             hipGetErrorString(err));
            return err == hipSuccess;
        }
    }
    const int splits = requested_splits > 0 ? requested_splits :
        (partials ? decode_split_count(sealed_rows, heads, tokens, ws->capacity) : 1);
    if (splits > 1 && (!partials || splits > kMaxDecodeSplits ||
        size_t(heads) * tokens > ws->capacity / splits))
        return false;

    auto launch = [&](auto split_tag, dim3 grid) {
        hachi_decode_kernel<decltype(split_tag)::value><<<grid, dim3(256), 0, s>>>(
            query, k_codes, k_scales, v_blocks, v_scales, output,
            heads, kv_heads, pos, tokens, whole, scale, at, room, int(codec),
            st.sink, st.mid_len, st.d_seal_end,
            st.scb_rank_k, st.scb_rank_v, st.scb_head, st.eb_head,
            st.eb_kept, st.d_vk, st.d_vv, st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
            st.d_mu_k, st.d_mu_v, rope_n, st.d_rope_codes, st.d_rope_scales,
            st.d_eb_rows, st.d_eb_k_codes, st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales,
            st.d_exact_k_codes, st.d_exact_k_scales, st.d_exact_v_blocks, st.d_exact_v_scales,
            partials);
    };
    if (splits == 1) launch(std::false_type{}, dim3(heads, tokens));
    else launch(std::true_type{}, dim3(heads, splits, tokens));
    hipError_t err = hipGetLastError();
    if (err == hipSuccess && splits > 1) {
        hachi_decode_merge_kernel<<<dim3(heads, tokens), dim3(256), 0, s>>>(partials, output, splits);
        err = hipGetLastError();
    }
    if (err != hipSuccess) {
        std::fprintf(stderr, "herd::hachi::decode_layer: HIP launch failed: %s\n",
                     hipGetErrorString(err));
        return false;
    }
    return true;
}

}  // namespace

namespace {
constexpr int kSlotHeads = 16, kSlotGroup = 8, kMaxSlotQueries = turbo3::Turbo3Seqs::kMax;
constexpr auto kSlotCodec = turbo3::KvCodec::kSaw4K4V;
__device__ const SkinnySlot& skinny_slot(const SkinnyCohort& plan, int row) { return plan.row[row]; }
__device__ const SkinnySlot& skinny_slot(const SkinnyCohort* plan, int row) { return plan->row[row]; }

template<int Rank, class Rows>
__global__ __launch_bounds__(256, 6) void hc_prepare_slots(Rows plan, float scale) {
    const auto& p = skinny_slot(plan, blockIdx.y);
    if (p.rank != Rank) return;
    hc_prepare_queries<Rank, true>(p.query, p.prepared, p.vk, p.mu_k, kSlotHeads, p.scb,
        Rank, kFastRoPE, int(kSlotCodec), p.exact_query, scale, blockIdx.x);
}

// One CTA owns one causal query and either an exact or a factor stripe. The
// whole cohort shares the grid, not the tile barriers of its longest chain.
template<int Rank, class Rows>
#if defined(__MUSA_BUILD__)
__global__ __launch_bounds__(128, 4)
#else
__global__ __launch_bounds__(128, 6)
#endif
void hc_scan_slots_mixed(Rows plan, float scale) {
    const auto& p = skinny_slot(plan, blockIdx.y);
    if (p.rank != Rank || int(blockIdx.x) >= p.exact_splits + p.compact_splits + p.factor_splits) return;
    hc_decode_skinny<Rank>(p.query, p.exact_out, p.live, p.exact, p.eb,
        0, p.at, p.room, scale, p.sink, p.mid, p.cutoff, p.scb, p.eb_head, p.kept,
        p.eb_rows, p.exact_splits, p.compact_splits, p.prepared, p.factor_out, p.ak, p.aks,
        p.rope, p.rs, p.av, p.avs, p.factor_splits, p.exact_query, p.delta);
}

template<class Rows>
__global__ void hc_merge_slots(Rows plan) {
    const auto& p = skinny_slot(plan, blockIdx.y);
    if (!p.rank) return;
    hc_decode_group_merge<true>(p.exact_out, p.factor_out, p.output, p.vv, p.mu_v, kFastVRank,
        p.scb, p.exact_splits, p.compact_splits, p.factor_splits, 0, 1, kSlotHeads);
}
} // namespace

bool plan_decode_slots(const DecodeSlot* slots, int count, float* scratch, size_t scratch_floats,
                       void* stream, SkinnyCohort& cohort, SkinnyLaunch& launch, int& queries) {
    if (!slots || count < 1 || count > kMaxSlotQueries || !scratch) return false;
    const auto s = reinterpret_cast<hipStream_t>(stream);
    queries = 0;
    launch = {};
    constexpr int one_head = kSlotGroup * decode_record_cells(kHeadDim);
    constexpr int factor_cells = kSlotGroup * decode_record_cells(kFastVRank);
    for (int i = 0; i < count; ++i) {
        const auto& row = slots[i].rows;
        if (!slots[i].seal) return false;
        const auto& st = *slots[i].seal;
        if (!can_safely_punch(st, 2) || st.codec != kSlotCodec || !row.at || row.keys <= 0 ||
            !row.q || !row.out || !row.k_codes || !row.k_scales || !row.v_blocks || !row.v_scales ||
            ((reinterpret_cast<uintptr_t>(row.k_codes) | reinterpret_cast<uintptr_t>(row.v_blocks) |
              reinterpret_cast<uintptr_t>(row.q)) & 15u) ||
            row.tokens < 1 || row.tokens > 4 || row.tokens > kMaxSlotQueries - queries ||
            !st.decode_workspace || st.decode_workspace->stream != s ||
            st.initial_seal_end < 128 || st.mid_len > kMaxDecodeSplits * 64 ||
            st.scb_rank_v != kFastVRank || st.rope_n_rot != kFastRoPE ||
            (st.scb_rank_k != 48 && st.scb_rank_k != 64 && st.scb_rank_k != 80)) return false;
        // Match decode_layer_impl's skinny part counts using its 4 MiB
        // reference workspace, even though each row has a private arena slice.
        const size_t query_cells = size_t(kSlotGroup) * (kFastRoPE + 3 * st.scb_rank_k / 4 + 2);
        const size_t query_offset = (query_cells + 3) & ~size_t(3);
        const size_t records = st.decode_workspace_bytes() / sizeof(float) - query_offset - kExactQueryCells;
        const int cap = int(records / (2 * one_head + factor_cells));
        if (cap < 1) return false;
        const int64_t sealed = st.initial_seal_end;
        const int target = decode_split_count(sealed, 1, 1, kMaxDecodeSplits);
        int es = decode_split_count(sealed, 1, 1, cap), cs = es, fs = es;
        if (fs > 1) {
            cs = std::min(es, decode_split_count(sealed - st.mid_len, 1, 1, target));
            // Use the lead room (not the offered rows' maximum) so a replay
            // never changes its scan grid just because a draft crosses a boundary.
            if (row.keys > 2 * sealed) cs = std::min(es, std::max(cs, target / 4));
            const size_t remaining = records - one_head * cs;
            const int exact_target = std::min(target, int(remaining / (one_head + factor_cells)));
            fs = std::min(std::clamp(st.mid_len / 64, 1, kMaxDecodeSplits),
                          int((remaining - one_head * exact_target) / factor_cells));
            const int exact_limit = std::clamp((st.eb_kept + 63) / 64, 1, kMaxDecodeSplits);
            es = std::min(exact_limit, int((remaining - factor_cells * fs) / one_head));
        }
        if (es < 1 || cs < 1 || fs < 1) return false;
        const size_t exact_cells = size_t(one_head) * (es + cs);
        const size_t num_cells = exact_cells + size_t(factor_cells) * fs;
        const size_t per = (num_cells + query_offset + kExactQueryCells + 3) & ~size_t(3);
        if (size_t(row.tokens) * per > scratch_floats) return false;
        const int rank_band = (st.scb_rank_k - 48) / 16;
        launch.splits[rank_band] = std::max(launch.splits[rank_band], es + cs + fs);
        for (int t = 0; t < row.tokens; ++t) {
            cohort.row[queries++] = {
                {row.k_codes, row.k_scales, row.v_blocks, row.v_scales},
                {reinterpret_cast<const int8_t*>(st.d_exact_k_codes), st.d_exact_k_scales,
                    st.d_exact_v_blocks, st.d_exact_v_scales},
                {reinterpret_cast<const int8_t*>(st.d_eb_k_codes), st.d_eb_k_scales,
                    st.d_eb_v_blocks, st.d_eb_v_scales},
                row.q + t * kSlotHeads * kHeadDim, row.out + t * kSlotHeads * kHeadDim,
                row.at + row.at_stride * t, row.room(t), row.at_stride ? 1 : t + 1,
                st.scb_rank_k, st.sink, st.mid_len, st.scb_head, st.eb_head, st.eb_kept,
                st.d_seal_end, st.d_eb_rows, st.d_vk, st.d_vv, st.d_mu_k, st.d_mu_v,
                st.d_ak_q, st.d_av_q, st.d_rope_codes, st.d_ak_scale, st.d_av_scale, st.d_rope_scales,
                scratch, scratch + exact_cells, scratch + num_cells, scratch + num_cells + query_offset,
                es, cs, fs};
            scratch += per;
            scratch_floats -= per;
        }
    }
    return true;
}

template<class Rows>
static void launch_decode_slots(Rows cohort, int queries, SkinnyLaunch shape,
                                float scale, void* stream) {
    const auto s = reinterpret_cast<hipStream_t>(stream);
    // Mixed-rank banks need separate specializations rather than a kernel
    // carrying all three variants' LDS and registers.
    const auto launch = [&](auto rank) {
        constexpr int R = decltype(rank)::value;
        constexpr int band = (R - 48) / 16;
        if (!shape.splits[band]) return;
        hc_prepare_slots<R><<<dim3(kSlotGroup, queries), 256, 0, s>>>(cohort, scale);
        hc_scan_slots_mixed<R><<<dim3(shape.splits[band], queries), 128, 0, s>>>(cohort, scale);
    };
    launch(std::integral_constant<int, 48>{});
    launch(std::integral_constant<int, 64>{});
    launch(std::integral_constant<int, 80>{});
    hc_merge_slots<<<dim3(kSlotHeads, queries), 256, 0, s>>>(cohort);
    hip_require(hipGetLastError(), "Hachi slots decode");
}

bool decode_slots(const DecodeSlot* slots, int count, float* scratch, size_t scratch_floats,
                  float scale, void* stream) {
    if (!std::isfinite(scale) || scale <= 0.f) return false;
    SkinnyCohort cohort{};
    SkinnyLaunch shape;
    int queries;
    if (!plan_decode_slots(slots, count, scratch, scratch_floats, stream, cohort, shape, queries)) return false;
    launch_decode_slots(cohort, queries, shape, scale, stream);
    return true;
}

void decode_slots_device(const SkinnyCohort* cohort, int queries, SkinnyLaunch launch,
                         float scale, void* stream) {
    launch_decode_slots(cohort, queries, launch, scale, stream);
}

bool decode_layer(const LayerState& st, const float* query,
                  const int8_t* k_codes, const uint16_t* k_scales,
                  const unsigned char* v_blocks, const uint16_t* v_scales,
                  float* output, int dim, int heads, int kv_heads,
                  int64_t pos, int tokens, bool whole, float scale,
                  const long long* at, int max_keys,
                  herd::turbo3::KvCodec codec, void* stream,
                  const RoPEParams& rope_params) {
    return decode_layer_impl(st, query, k_codes, k_scales, v_blocks, v_scales, output,
                             dim, heads, kv_heads, pos, tokens, whole, scale, at, max_keys,
                             codec, stream, rope_params, 0);
}

// Explicit split count for differential tests; production uses the bounded heuristic.
bool decode_layer_with_splits(const LayerState& st, const float* query,
                  const int8_t* k_codes, const uint16_t* k_scales,
                  const unsigned char* v_blocks, const uint16_t* v_scales,
                  float* output, int dim, int heads, int kv_heads,
                  int64_t pos, int tokens, bool whole, float scale,
                  const long long* at, int max_keys, herd::turbo3::KvCodec codec,
                  void* stream, const RoPEParams& rope_params, int splits) {
    return decode_layer_impl(st, query, k_codes, k_scales, v_blocks, v_scales, output,
                             dim, heads, kv_heads, pos, tokens, whole, scale, at, max_keys,
                             codec, stream, rope_params, splits);
}

bool unseal_layer(const LayerState& st, void* k_codes_mut, uint16_t* k_scales_mut,
                  unsigned char* v_blocks_mut, uint16_t* v_scales_mut,
                  int dim, int kv_heads, herd::turbo3::KvCodec codec,
                  size_t map_begin, size_t map_end, void* stream,
                  const RoPEParams& rope_params) {
    (void)rope_params;
    if (!st.sealed || st.codec != codec || dim != kHeadDim || (kv_heads != 1 && kv_heads != 2)) return false;
    if (!k_codes_mut || !v_blocks_mut) return false;
    if (codec == herd::turbo3::KvCodec::kSaw4K4V && (!k_scales_mut || !v_scales_mut)) return false;
    if (codec == herd::turbo3::KvCodec::kTurbo3V && !k_scales_mut) return false;
    if (map_begin > map_end || map_end > size_t(st.seal_end)) return false;
    if (map_begin == map_end) return true;
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int codec_id = int(codec);
    const size_t sink = size_t(st.sink);
    const size_t mid_end = sink + size_t(st.mid_len);
    if (st.eb_kept > 0 && st.eb_kept < st.mid_len &&
        std::max(map_begin, sink) < std::min(map_end, mid_end)) {
        std::fprintf(stderr, "[herd-hachi] unseal declined: dense attention cannot represent dropped EB rows\n");
        return false;
    }

    auto copy_exact_span = [&](size_t first, size_t end, size_t compact_first) {
        const size_t lo = std::max(first, map_begin);
        const size_t hi = std::min(end, map_end);
        if (lo >= hi) return;
        const size_t src_row = compact_first + (lo - first);
        auto copy_plane = [&](void* dst, const void* src, size_t row_bytes) {
            if (row_bytes == 0) return;
            hip_require(hipMemcpyAsync(static_cast<uint8_t*>(dst) + lo * row_bytes,
                                       static_cast<const uint8_t*>(src) + src_row * row_bytes,
                                       (hi - lo) * row_bytes, hipMemcpyDeviceToDevice, s),
                        "unseal exact plane");
        };
        copy_plane(k_codes_mut, st.d_exact_k_codes, size_t(st.exact_k_code_stride));
        copy_plane(k_scales_mut, st.d_exact_k_scales, size_t(st.exact_k_scale_stride) * sizeof(uint16_t));
        copy_plane(v_blocks_mut, st.d_exact_v_blocks, size_t(st.exact_v_block_stride));
        copy_plane(v_scales_mut, st.d_exact_v_scales, size_t(st.exact_v_scale_stride) * sizeof(uint16_t));
    };
    copy_exact_span(0, sink, 0);
    copy_exact_span(mid_end, size_t(st.seal_end), sink);

    const size_t lo = std::max(map_begin, sink);
    const size_t hi = std::min(map_end, mid_end);
    if (lo < hi) {
        auto* kc = static_cast<uint8_t*>(k_codes_mut);
        if (st.scb_rank_v > 0 && st.scb_head >= 0) {
            hachi_unseal_mid_kernel<<<dim3(hi - lo), dim3(256), 0, s>>>(
                kc, k_scales_mut, v_blocks_mut, v_scales_mut,
                st.d_vk, st.d_vv, st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
                st.d_mu_k, st.d_mu_v, st.scb_rank_k, st.scb_rank_v, st.scb_head,
                st.sink, int(lo - sink), kv_heads, codec_id, st.rope_n_rot, st.d_rope_codes, st.d_rope_scales);
            hip_require(hipGetLastError(), "unseal SCB launch");
        }
        if (st.eb_kept > 0) {
            hachi_unseal_scatter_kernel<<<dim3(st.eb_kept), dim3(256), 0, s>>>(
                kc, k_scales_mut, v_blocks_mut, v_scales_mut, st.d_eb_rows,
                st.d_eb_k_codes, st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales,
                st.eb_kept, st.eb_head, kv_heads, st.eb_k_code_stride, st.eb_k_scale_stride,
                st.eb_v_block_stride, st.eb_v_scale_stride, int64_t(lo), int64_t(hi));
            hip_require(hipGetLastError(), "unseal retained EB launch");
        }
    }
    hip_require(hipStreamSynchronize(s), "unseal sync");
    return true;
}

// Diagnostic export: in-place 256-dim Rademacher WHT over every 256-float row.
void wht_forward_256(float* x, int rows, void* stream) {
    if (!x || rows <= 0) return;
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hachi_wht_256_kernel<<<dim3(rows), dim3(kHeadDim), 0, s>>>(x, false);
    hip_require(hipGetLastError(), "wht_forward_256 launch");
}

void wht_inverse_256(float* x, int rows, void* stream) {
    if (!x || rows <= 0) return;
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hachi_wht_256_kernel<<<dim3(rows), dim3(kHeadDim), 0, s>>>(x, true);
    hip_require(hipGetLastError(), "wht_inverse_256 launch");
}
}  // namespace herd::hachi

