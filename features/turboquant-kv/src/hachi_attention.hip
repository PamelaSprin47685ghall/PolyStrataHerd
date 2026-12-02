#include "hachi_gpu.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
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
constexpr int kTile = 16;
constexpr int kChunkRows = 32;
constexpr int kGramSlabRows = 2048;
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
constexpr size_t kDecodePartialCapacity = (size_t(1) << 20) /
    (kDecodeWorkspaceSlots * sizeof(DecodePartial));
constexpr size_t kDecodeWorkspaceBytes = kDecodePartialCapacity * sizeof(DecodePartial);
constexpr int kMaxDecodeSplits = 16;
constexpr int kDecodeRowsPerSplit = 128;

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

__device__ __forceinline__ void hc_wht_hadamard128(float* v, int lane) {
    for (int h = 1; h < 128; h *= 2) {
        const int base = (lane / h) * (2 * h) + (lane % h);
        if (lane < 64) {
            const float a = v[base];
            const float b = v[base + h];
            v[base] = a + b;
            v[base + h] = a - b;
        }
        __syncthreads();
    }
}

// Combined 256-dim Rademacher WHT over two disjoint 128 blocks ([0,128), [128,256))
// inside ONE 256-thread block: threads [0,128) transform block 0, threads [128,256)
// transform block 1; the Hadamard loops keep per-half lanes isolated, so the two halves
// never interact (matches the two independent T_fwd ops applied to k[0..128) and
// k[128..256) in saw4.hip / turbo4.hip / turbo3.hip).
__device__ __forceinline__ void hc_wht_double128(float* v, int tid, bool inverse) {
    const int half = tid >> 7;              // 0 or 1
    const int lane = tid & 127;             // 0..127 within its half
    float* b = v + (half << 7);
    if (!inverse) {
        // T_fwd: D_s1 -> H -> D_s2/sqrt(128)
        b[lane] = b[lane] * static_cast<float>(hc_kSign1[lane]);
        __syncthreads();
        hc_wht_hadamard128(b, lane);
        b[lane] = b[lane] * (kTurboUnit * static_cast<float>(hc_kSign2[lane]));
    } else {
        // T_inv: D_s2 -> H -> D_s1/sqrt(128)
        b[lane] = b[lane] * static_cast<float>(hc_kSign2[lane]);
        __syncthreads();
        hc_wht_hadamard128(b, lane);
        b[lane] = b[lane] * (kTurboUnit * static_cast<float>(hc_kSign1[lane]));
    }
    __syncthreads();
}

__global__ void hachi_wht_256_kernel(float* __restrict__ x, bool inverse) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float* p = x + int64_t(row) * kHeadDim;
    hc_wht_double128(p, tid, inverse);
}

// Inverse Neox rotation R(-p*theta_scale^j) on [0..n_rot): for each pair
// (j, j+half), x0 = y0*cos + y1*sin, x1 = -y0*sin + y1*cos. Threads [0, half) each
// own exactly one pair (no cross-thread race, unlike the token loop version).
__device__ __forceinline__ void hc_rope_invert(float* v, int tid, int n_rot,
                                               float theta_scale, int64_t p) {
    const int half = n_rot / 2;
    if (tid >= half) return;
    const int j = tid;
    const float theta = float(p) * powf(theta_scale, float(j));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float y0 = v[j];
    const float y1 = v[j + half];
    v[j] = y0 * c + y1 * s;
    v[j + half] = -y0 * s + y1 * c;
}

// Forward Neox rotation R(+p*theta_scale^j) on [0..n_rot): mirror of inverse.
__device__ __forceinline__ void hc_rope_forward(float* v, int tid, int n_rot,
                                                float theta_scale, int64_t p) {
    const int half = n_rot / 2;
    if (tid >= half) return;
    const int j = tid;
    const float theta = float(p) * powf(theta_scale, float(j));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = v[j];
    const float x1 = v[j + half];
    v[j] = x0 * c - x1 * s;
    v[j + half] = x0 * s + x1 * c;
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
}

__device__ __forceinline__ float hc_block_max256(float v, int d, float* warp_buf) {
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
}

// ============================================================================
// Seal kernels: centered streaming Gram (G_K, G_V), EB scoring, projection
// ============================================================================

// Centered Gram, in upper-triangle 16x16 tiles mirrored to the lower half.
// Plane 0 is K and plane 1 is V. Pre-RoPE K can be supplied one slab at a
// time; all slabs share the global means and accumulate in stream order.
__global__ void hachi_gram_kernel(const int8_t* __restrict__ k_codes,
                                  const uint16_t* __restrict__ k_scales,
                                  const unsigned char* __restrict__ v_blocks,
                                  const uint16_t* __restrict__ v_scales,
                                  float* __restrict__ g_k, float* __restrict__ g_v,
                                  const float* __restrict__ mu_k, const float* __restrict__ mu_v,
                                  int kv_heads, int scb_head, int sink, int mid_len,
                                  int codec_id, const float* __restrict__ mid_k_pre,
                                  int first_plane, bool add) {
    const int tx = blockIdx.x;  // 0..15 (col tile)
    const int ty = blockIdx.y;  // 0..15 (row tile)
    if (ty > tx) return;
    const int is_v = first_plane + blockIdx.z;

    const int tid = threadIdx.x;  // 0..255
    const int lr = tid >> 4;      // 0..15
    const int lc = tid & 15;      // 0..15
    const int d_row = ty * kTile + lr;
    const int d_col = tx * kTile + lc;

    __shared__ float s_row[kChunkRows][kTile + 1];
    __shared__ float s_col[kChunkRows][kTile + 1];

    float acc = 0.0f;
    for (int base = 0; base < mid_len; base += kChunkRows) {
        const int cnt = (mid_len - base < kChunkRows) ? (mid_len - base) : kChunkRows;
        // 256 threads load up to 32 rows x 16 cols (2 loads per thread: r = lr and lr + 16).
        for (int pass = 0; pass < 2; ++pass) {
            const int r = lr + pass * 16;
            if (r < cnt) {
                const int64_t phys = int64_t(sink) + base + r;
                const int dr = ty * kTile + lc;
                const int dc = tx * kTile + lc;
                if (is_v == 0) {
                    const float kvv = mid_k_pre
                        ? mid_k_pre[(size_t(base) + r) * kHeadDim + dr]
                        : hc_unpack_k(k_codes, k_scales, phys, kv_heads, scb_head, dr, codec_id);
                    s_row[r][lc] = kvv - mu_k[dr];
                    s_col[r][lc] = (tx == ty) ? s_row[r][lc]
                                              : (mid_k_pre
                                                     ? mid_k_pre[(size_t(base) + r) * kHeadDim + dc]
                                                     : hc_unpack_k(k_codes, k_scales, phys, kv_heads, scb_head, dc, codec_id)) - mu_k[dc];
                } else {
                    s_row[r][lc] = hc_unpack_v(v_blocks, v_scales, phys, kv_heads, scb_head, dr, codec_id) - mu_v[dr];
                    s_col[r][lc] = (tx == ty) ? s_row[r][lc]
                                              : hc_unpack_v(v_blocks, v_scales, phys, kv_heads, scb_head, dc, codec_id) - mu_v[dc];
                }
            }
        }
        __syncthreads();
        for (int r = 0; r < cnt; ++r) {
            acc += s_row[r][lr] * s_col[r][lc];
        }
        __syncthreads();
    }

    float* dst = (is_v == 0) ? g_k : g_v;
    if (add) acc += dst[d_row * kHeadDim + d_col];
    dst[d_row * kHeadDim + d_col] = acc;
    if (tx != ty) {
        dst[d_col * kHeadDim + d_row] = acc;
    }
}

constexpr int kMeanRows = 32;

// Fixed row groups and a fixed merge order: unordered floating-point atomics
// perturb the centered Gram and can change the quantized factors on reseal.
template <bool PreRope>
__global__ void hachi_mean_partials(const int8_t* k_codes, const uint16_t* k_scales,
                                    const unsigned char* v_blocks, const uint16_t* v_scales,
                                    float* partials, int kv_heads, int head, int sink,
                                    int mid_len, int n_rot, float theta_scale, int codec_id) {
    const int first = int(blockIdx.x) * kMeanRows;
    const int end = min(first + kMeanRows, mid_len);
    const int d = threadIdx.x;
    float k = 0.0f, v = 0.0f;
    __shared__ float row[kHeadDim];
    for (int i = first; i < end; ++i) {
        const int64_t phys = int64_t(sink) + i;
        const float kd = hc_unpack_k(k_codes, k_scales, phys, kv_heads, head, d, codec_id);
        if constexpr (PreRope) {
            row[d] = kd;
            __syncthreads();
            if (codec_id != int(herd::turbo3::KvCodec::kTurbo3V))
                hc_wht_double128(row, d, true);
            hc_rope_invert(row, d, n_rot, theta_scale, phys);
            __syncthreads();
            k += row[d];
            __syncthreads();
        } else {
            k += kd;
        }
        v += hc_unpack_v(v_blocks, v_scales, phys, kv_heads, head, d, codec_id);
    }
    const size_t base = size_t(blockIdx.x) * (2 * kHeadDim) + d;
    partials[base] = k;
    partials[base + kHeadDim] = v;
}

__global__ void hachi_merge_means(const float* partials, float* mk, float* mv,
                                  int groups, int mid_len) {
    const int d = threadIdx.x;
    float k = 0.0f, v = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const size_t base = size_t(g) * (2 * kHeadDim) + d;
        k += partials[base];
        v += partials[base + kHeadDim];
    }
    mk[d] = k / float(mid_len);
    mv[d] = v / float(mid_len);
}

// Unpack pre-RoPE keys for one bounded Gram slab.
__global__ void hachi_mid_k_pre_kernel(const int8_t* __restrict__ k_codes,
                                       const uint16_t* __restrict__ k_scales,
                                       float* __restrict__ out_pre,
                                       int kv_heads, int head, int sink,
                                       int n_rot, float theta_scale, int codec_id) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t phys = int64_t(sink) + m;
    __shared__ float rec[kHeadDim];
    rec[tid] = hc_unpack_k(k_codes, k_scales, phys, kv_heads, head, tid, codec_id);
    __syncthreads();
    if (codec_id != int(herd::turbo3::KvCodec::kTurbo3V))
        hc_wht_double128(rec, tid, true);
    hc_rope_invert(rec, tid, n_rot, theta_scale, phys);
    __syncthreads();
    out_pre[int64_t(m) * kHeadDim + tid] = rec[tid];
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

constexpr int kEbTiles = 16;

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
    return int(std::min<int64_t>(end, int64_t(start) + w + 1));
}

// Pass 1: independent key tiles, clipped to each observation's frontier.
__global__ void hachi_eb_tile_stats(const float* obs_q, int obs_start,
                                    const int8_t* k_codes, const uint16_t* k_scales,
                                    EbStats* partials, int heads, int kv_heads, int eb_head,
                                    int seal_end, float scale, int codec_id) {
    const int w = blockIdx.x, tile = blockIdx.y, d = threadIdx.x;
    const int hpb = heads / kv_heads;
    const int r_limit = eb_causal_limit(obs_start, w, seal_end);
    const int first = int(int64_t(r_limit) * tile / kEbTiles);
    const int end = int(int64_t(r_limit) * (tile + 1) / kEbTiles);
    __shared__ float warp_buf[9];
    for (int h = 0; h < hpb; ++h) {
        const float q = obs_q[(int64_t(w) * heads + eb_head * hpb + h) * kHeadDim + d];
        EbStats stats{-INFINITY, 0.0f};
        for (int r = first; r < end; ++r) {
            const float k = hc_unpack_k(k_codes, k_scales, r, kv_heads, eb_head, d, codec_id);
            const float score = hc_block_sum256(q * k, d, warp_buf) * scale;
            if (!isfinite(score)) {
                if (d == 0) stats = {NAN, NAN};
                break;
            }
            if (d == 0) {
                if (stats.sum == 0.0f) stats = {score, 1.0f};
                else if (score > stats.max)
                    stats = {score, stats.sum * expf(stats.max - score) + 1.0f};
                else
                    stats.sum += expf(score - stats.max);
            }
        }
        if (d == 0) partials[(size_t(w) * kEbTiles + tile) * hpb + h] = stats;
    }
}

// Pass 1b: merge tile-local denominators in a common softmax frame.
__global__ void hachi_eb_merge_stats(const EbStats* partials, EbStats* stats, int hpb) {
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

// Pass 2: one contribution per observation and visible middle row, after
// taking the maximum over the physical KV head's GQA group.
__global__ void hachi_eb_accumulate_scores(const float* obs_q, int obs_start,
                                         const int8_t* k_codes, const uint16_t* k_scales,
                                         const EbStats* stats, float* scores,
                                         int heads, int kv_heads, int eb_head,
                                         int sink, int mid_len, int seal_end,
                                         float scale, int codec_id) {
    const int w = blockIdx.x, tile = blockIdx.y, d = threadIdx.x;
    const int hpb = heads / kv_heads;
    const int r_limit = eb_causal_limit(obs_start, w, seal_end);
    const int visible = r_limit > sink ? std::min(mid_len, r_limit - sink) : 0;
    const int first = int(int64_t(visible) * tile / kEbTiles);
    const int end = int(int64_t(visible) * (tile + 1) / kEbTiles);
    __shared__ float warp_buf[9];
    for (int i = first; i < end; ++i) {
        const float k = hc_unpack_k(k_codes, k_scales, sink + i, kv_heads, eb_head, d, codec_id);
        float best = 0.0f;
        for (int h = 0; h < hpb; ++h) {
            const float q = obs_q[(int64_t(w) * heads + eb_head * hpb + h) * kHeadDim + d];
            const float score = hc_block_sum256(q * k, d, warp_buf) * scale;
            if (d == 0) {
                const EbStats total = stats[size_t(w) * hpb + h];
                if (!isfinite(total.sum) || !isfinite(score)) best = NAN;
                else if (total.sum > 0.0f && isfinite(best)) {
                    best = fmaxf(best, expf(score - total.max) / total.sum);
                }
            }
        }
        if (d == 0) scores[size_t(w) * mid_len + i] = best;
    }
}

__global__ void hachi_eb_merge_scores(const float* partials, float* scores, int obs_n,
                                      int mid_len, int sink, int obs_start, int seal_end) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mid_len) return;
    float score = 0.0f;
    for (int w = 0; w < obs_n; ++w) {
        if (sink + i < eb_causal_limit(obs_start, w, seal_end))
            score += partials[size_t(w) * mid_len + i];
    }
    scores[i] = score;
}

// Projects cached SCB rows [sink, sink + mid_len) into per-row symmetric INT8 low-rank
// factors with FP16 row scales (R1 whitened formulation):
//   pk[c] = sum_d (X_K[i, d] - mu_K[d]) * (V_K[d, c] / col_scale_K[c])
//   pv[c] = sum_d (X_V[i, d] - mu_V[d]) * (V_V[d, c] / col_scale_V[c])
// col_scale[c] is the square root of the corresponding Gram variance divided
// by mid_len, with a positive floor. Non-null whitened components have unit RMS.
// The scaled right basis B[c] = V * col_scale is stored in d_vk/d_vv, so
// reconstruction is Xc ≈ A * B^T with B[d][c] = V[d][c] * col_scale[c].
// Non-finite inputs fail-closed by writing kHalfNanBits (0x7e00) to the row scale.
__global__ void hachi_project_kernel(const int8_t* __restrict__ k_codes,
                                     const uint16_t* __restrict__ k_scales,
                                     const unsigned char* __restrict__ v_blocks,
                                     const uint16_t* __restrict__ v_scales,
                                     const float* __restrict__ vk,
                                     const float* __restrict__ vv,
                                     const float* __restrict__ mu_k,
                                     const float* __restrict__ mu_v,
                                     const float* __restrict__ cs_k,
                                     const float* __restrict__ cs_v,
                                     int8_t* __restrict__ ak_q,
                                     uint16_t* __restrict__ ak_scale,
                                     int8_t* __restrict__ av_q,
                                     uint16_t* __restrict__ av_scale,
                                     int kv_heads, int scb_head, int sink, int mid_len,
                                     int rank_k, int rank_v, int codec_id, int n_rot, float theta_scale) {
    const int i = blockIdx.x;
    if (i >= mid_len) return;
    const int tid = threadIdx.x;  // 0..255
    const int64_t phys = int64_t(sink) + i;

    __shared__ float sk[kHeadDim];
    __shared__ float sv[kHeadDim];
    __shared__ float warp_buf[9];
    sk[tid] = hc_unpack_k(k_codes, k_scales, phys, kv_heads, scb_head, tid, codec_id);
    sv[tid] = hc_unpack_v(v_blocks, v_scales, phys, kv_heads, scb_head, tid, codec_id) - mu_v[tid];
    __syncthreads();
    if (n_rot > 0) {
        if (codec_id != int(herd::turbo3::KvCodec::kTurbo3V))
            hc_wht_double128(sk, tid, true);
        hc_rope_invert(sk, tid, n_rot, theta_scale, phys);
        __syncthreads();
    }
    sk[tid] -= mu_k[tid];
    __syncthreads();

    // K projection -> per-row symmetric INT8 + FP16 scale.
    {
        float pk = 0.0f;
        if (tid < rank_k) {
            for (int d = 0; d < kHeadDim; ++d) pk += sk[d] * vk[d * rank_k + tid];
            pk /= cs_k[tid] * cs_k[tid];
        }
        const float bad = (tid < rank_k && !isfinite(pk)) ? 1.0f : 0.0f;
        const bool any_bad = hc_block_sum256(bad, tid, warp_buf) > 0.0f;
        const float abs_pk = (tid < rank_k && isfinite(pk)) ? fabsf(pk) : 0.0f;
        const float max_abs = hc_block_max256(abs_pk, tid, warp_buf);
        if (any_bad) {
            if (tid == 0) ak_scale[i] = kHalfNanBits;
            if (tid < rank_k) ak_q[int64_t(i) * rank_k + tid] = 0;
        } else if (max_abs == 0.0f) {
            if (tid == 0) ak_scale[i] = __half_as_ushort(__float2half_rn(1.0f));
            if (tid < rank_k) ak_q[int64_t(i) * rank_k + tid] = 0;
        } else {
            __half sc_h = __float2half_rn(max_abs / 127.0f);
            float sc = __half2float(sc_h);
            if (!(sc > 0.0f)) {
                sc_h = __ushort_as_half(0x0001u);
                sc = __half2float(sc_h);
            } else if (!isfinite(sc)) {
                sc_h = __ushort_as_half(0x7bffu);
                sc = __half2float(sc_h);
            }
            if (tid == 0) ak_scale[i] = __half_as_ushort(sc_h);
            if (tid < rank_k) {
                const float qi = rintf(pk / sc);
                ak_q[int64_t(i) * rank_k + tid] = int8_t(fminf(127.0f, fmaxf(-127.0f, qi)));
            }
        }
    }

    // V projection -> per-row symmetric INT8 + FP16 scale.
    {
        float pv = 0.0f;
        if (tid < rank_v) {
            for (int d = 0; d < kHeadDim; ++d) pv += sv[d] * vv[d * rank_v + tid];
            pv /= cs_v[tid] * cs_v[tid];
        }
        const float bad = (tid < rank_v && !isfinite(pv)) ? 1.0f : 0.0f;
        const bool any_bad = hc_block_sum256(bad, tid, warp_buf) > 0.0f;
        const float abs_pv = (tid < rank_v && isfinite(pv)) ? fabsf(pv) : 0.0f;
        const float max_abs = hc_block_max256(abs_pv, tid, warp_buf);
        if (any_bad) {
            if (tid == 0) av_scale[i] = kHalfNanBits;
            if (tid < rank_v) av_q[int64_t(i) * rank_v + tid] = 0;
        } else if (max_abs == 0.0f) {
            if (tid == 0) av_scale[i] = __half_as_ushort(__float2half_rn(1.0f));
            if (tid < rank_v) av_q[int64_t(i) * rank_v + tid] = 0;
        } else {
            __half sc_h = __float2half_rn(max_abs / 127.0f);
            float sc = __half2float(sc_h);
            if (!(sc > 0.0f)) {
                sc_h = __ushort_as_half(0x0001u);
                sc = __half2float(sc_h);
            } else if (!isfinite(sc)) {
                sc_h = __ushort_as_half(0x7bffu);
                sc = __half2float(sc_h);
            }
            if (tid == 0) av_scale[i] = __half_as_ushort(sc_h);
            if (tid < rank_v) {
                const float qi = rintf(pv / sc);
                av_q[int64_t(i) * rank_v + tid] = int8_t(fminf(127.0f, fmaxf(-127.0f, qi)));
            }
        }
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
    const int tid = threadIdx.x;  // 0..255
    const int64_t row = int64_t(eb_rows[j]);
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
// Fast deterministic host subspace iteration + Rayleigh-Ritz on 256x256 Gram
// ============================================================================

// Exactly orthonormal in binary floating point: a full-rank seal tests the
// projection and reconstruction indices with only INT8 storage error.
void compute_full_rank_basis_256(std::vector<float>& V_out) {
    V_out.assign(size_t(kHeadDim) * size_t(kHeadDim), 0.0f);
    for (int d = 0; d < kHeadDim; ++d) {
        for (int c = 0; c < kHeadDim; ++c) {
            const unsigned parity = unsigned(__builtin_popcount(unsigned(d & c)) & 1);
            const float sign = ((c & 1) ? -1.0f : 1.0f) * (parity ? -1.0f : 1.0f);
            V_out[size_t(d) * size_t(kHeadDim) + size_t(c)] = sign * (1.0f / 16.0f);
        }
    }
}

// Dot product over one contiguous basis column. Independent double accumulators
// let the host compiler vectorize without global floating-point reassociation.
double basis_dot(const double* a, const double* b) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int i = 0; i < kHeadDim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    return (s0 + s1) + (s2 + s3);
}

// Computes the basis V[256][r] (row-major [d * r + c]) of the
// symmetric positive semidefinite 256x256 matrix G.
// Zero-eigenvalue trailing columns are returned as exact zero vectors so low-rank
// inputs never produce NaN and contribute zero noise in projection.
// For r < 256, e_out receives descending eigenvalues (zero for nullspace).
// For r == 256, it receives the variances in the fixed full-rank basis.
// col_scale_out receives the corresponding RMS with a positive floor.
void compute_top_eigenvectors_256(const float* G, int r, std::vector<float>& V_out,
                                  std::vector<float>* e_out = nullptr,
                                  std::vector<float>* col_scale_out = nullptr,
                                  int mid_len = 1) {
    r = std::clamp(r, 0, kHeadDim);
    if (e_out) e_out->assign(static_cast<size_t>(r), 0.0f);
    if (col_scale_out) col_scale_out->assign(static_cast<size_t>(r), 1.0f);
    if (r == kHeadDim) {
        compute_full_rank_basis_256(V_out);
        if (!e_out && !col_scale_out) return;
        // diag(H^T G H): Hadamard sign products depend only on i xor j.
        // Column sign flips cancel. These are variances in the stored basis,
        // not sorted eigenvalues; their sum is the trace of G.
        double diagonal[kHeadDim]{};
        for (int i = 0; i < kHeadDim; ++i)
            for (int j = 0; j < kHeadDim; ++j)
                diagonal[i ^ j] += double(G[size_t(i) * kHeadDim + j]);
        for (int half = 1; half < kHeadDim; half *= 2) {
            for (int base = 0; base < kHeadDim; base += 2 * half) {
                for (int i = base; i < base + half; ++i) {
                    const double a = diagonal[i], b = diagonal[i + half];
                    diagonal[i] = a + b;
                    diagonal[i + half] = a - b;
                }
            }
        }
        for (int c = 0; c < kHeadDim; ++c) {
            const double variance = std::max(diagonal[c] / kHeadDim, 0.0);
            if (e_out) (*e_out)[c] = float(variance);
            if (col_scale_out) (*col_scale_out)[c] =
                float(std::sqrt(std::max(variance, 1e-12) / double(mid_len)));
        }
        return;
    }
    V_out.assign(size_t(kHeadDim) * size_t(r), 0.0f);
    if (r == 0) return;

    // Oversample subspace (min(256, r+32)) for faster convergence.
    const int p = std::min(kHeadDim, r + 32);

    // Scale G before subspace iteration so the QR/Jacobi tolerances do not
    // depend on the input amplitude. The all-zero matrix has no active basis.
    double g_scale = 0.0;
    for (int d = 0; d < kHeadDim; ++d)
        g_scale = std::max(g_scale, double(G[size_t(d) * kHeadDim + d]));
    if (!(g_scale > 0.0)) return;

    // Column-major storage Q[col * 256 + row] makes dot products and MGS sequential.
    std::vector<double> Q(size_t(p) * kHeadDim, 0.0);
    std::vector<double> Y(size_t(p) * kHeadDim, 0.0);
    // Accumulate each output column with contiguous axpy updates. G is symmetric,
    // so G[k, :] is also G[:, k]. Convert once, not once per product.
    std::vector<double> gram(G, G + size_t(kHeadDim) * kHeadDim);
    const double inv_scale = 1.0 / g_scale;
    for (double& v : gram) v *= inv_scale;
    const auto apply_gram = [&](int cols) {
        for (int c = 0; c < cols; ++c) {
            const double* qc = Q.data() + size_t(c) * kHeadDim;
            double* yc = Y.data() + size_t(c) * kHeadDim;
            std::fill_n(yc, kHeadDim, 0.0);
            for (int k = 0; k < kHeadDim; ++k) {
                const double* gk = gram.data() + size_t(k) * kHeadDim;
                const double q = qc[k];
                for (int i = 0; i < kHeadDim; ++i) yc[i] += gk[i] * q;
            }
        }
    };

    // Deterministic full-rank initial probe matrix (hashed Rademacher/Gaussian-like).
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ uint64_t(r * 1315423911u);
    auto next_u = [&]() -> double {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint64_t v = rng * 0x2545F4914F6CDD1Dull;
        return double(int64_t(v >> 11)) * (1.0 / double(1ull << 52)) - 1.0;
    };
    for (int c = 0; c < p; ++c) {
        double* qc = Q.data() + size_t(c) * kHeadDim;
        for (int i = 0; i < kHeadDim; ++i) qc[i] = next_u();
    }

    // Two-pass Modified Gram-Schmidt orthonormalization on column-major matrix M (256 x cols).
    // Returns number of non-degenerate orthonormal columns (packed at front, trailing zeroed).
    auto orthonormalize = [](std::vector<double>& M, int cols) -> int {
        int valid = 0;
        for (int c = 0; c < cols; ++c) {
            double* mc = M.data() + size_t(c) * kHeadDim;
            double* dst = M.data() + size_t(valid) * kHeadDim;
            if (dst != mc) std::memcpy(dst, mc, sizeof(double) * kHeadDim);
            // Two passes of MGS for near-machine-precision orthogonality.
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < valid; ++j) {
                    const double* qj = M.data() + size_t(j) * kHeadDim;
                    const double dot = basis_dot(qj, dst);
                    for (int i = 0; i < kHeadDim; ++i) dst[i] -= dot * qj[i];
                }
            }
            const double n2 = basis_dot(dst, dst);
            if (n2 > 1e-22) {
                const double inv = 1.0 / std::sqrt(n2);
                for (int i = 0; i < kHeadDim; ++i) dst[i] *= inv;
                ++valid;
            }
        }
        for (int c = valid; c < cols; ++c) {
            std::fill_n(M.data() + size_t(c) * kHeadDim, kHeadDim, 0.0);
        }
        return valid;
    };

    int active = orthonormalize(Q, p);
    if (active == 0) return;

    // Block subspace iteration: Y = G * Q (row-major G, col-major Q).
    // 12 iterations (V5, up from 8) for tighter convergence on whitened spectrum.
    constexpr int kIters = 12;
    for (int it = 0; it < kIters; ++it) {
        apply_gram(active);
        active = orthonormalize(Y, active);
        Q.swap(Y);
        if (active == 0) return;
    }

    // Rayleigh-Ritz: form small active x active symmetric matrix B = Q^T (G Q) and
    // diagonalize with a bounded cyclic Jacobi sweep to select the exact top-r eigenpairs.
    apply_gram(active);

    std::vector<double> B(size_t(active) * size_t(active), 0.0);
    for (int a = 0; a < active; ++a) {
        const double* qa = Q.data() + size_t(a) * kHeadDim;
        for (int b = a; b < active; ++b) {
            const double* gqb = Y.data() + size_t(b) * kHeadDim;
            const double dot = basis_dot(qa, gqb);
            B[size_t(a) * active + b] = dot;
            B[size_t(b) * active + a] = dot;
        }
    }

    // Cyclic Jacobi: 15 sweeps (V5, up from 10) for tighter eigenvalue accuracy.
    std::vector<double> U(size_t(active) * size_t(active), 0.0);
    for (int i = 0; i < active; ++i) U[size_t(i) * active + i] = 1.0;

    double diag_scale = 0.0;
    for (int i = 0; i < active; ++i) diag_scale = std::max(diag_scale, std::abs(B[size_t(i) * active + i]));
    const double tol = 1e-12 * diag_scale;

    for (int sweep = 0; sweep < 15; ++sweep) {
        double max_off = 0.0;
        for (int a = 0; a < active; ++a) {
            for (int b = a + 1; b < active; ++b) {
                const double bab = B[size_t(a) * active + b];
                const double ab = std::abs(bab);
                if (ab > max_off) max_off = ab;
                if (ab <= tol) continue;

                const double baa = B[size_t(a) * active + a];
                const double bbb = B[size_t(b) * active + b];
                const double tau = (bbb - baa) / (2.0 * bab);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                B[size_t(a) * active + a] = baa - t * bab;
                B[size_t(b) * active + b] = bbb + t * bab;
                B[size_t(a) * active + b] = 0.0;
                B[size_t(b) * active + a] = 0.0;

                for (int k = 0; k < active; ++k) {
                    if (k == a || k == b) continue;
                    const double bka = B[size_t(k) * active + a];
                    const double bkb = B[size_t(k) * active + b];
                    const double na = c * bka - s * bkb;
                    const double nb = s * bka + c * bkb;
                    B[size_t(k) * active + a] = na;
                    B[size_t(a) * active + k] = na;
                    B[size_t(k) * active + b] = nb;
                    B[size_t(b) * active + k] = nb;
                }
                for (int k = 0; k < active; ++k) {
                    const double uka = U[size_t(k) * active + a];
                    const double ukb = U[size_t(k) * active + b];
                    U[size_t(k) * active + a] = c * uka - s * ukb;
                    U[size_t(k) * active + b] = s * uka + c * ukb;
                }
            }
        }
        if (max_off <= tol) break;
    }

    std::vector<int> order(static_cast<size_t>(active));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const double ea = B[size_t(a) * active + a];
        const double eb = B[size_t(b) * active + b];
        if (ea != eb) return ea > eb;
        return a < b;
    });

    const int take = std::min(r, active);
    for (int col = 0; col < take; ++col) {
        const int idx = order[size_t(col)];
        const double normalized_eig = B[size_t(idx) * active + idx];
        if (!(normalized_eig > 1e-18)) continue;  // leave nullspace columns zero
        const double eig = normalized_eig * g_scale;
        if (e_out) (*e_out)[size_t(col)] = float(eig);
        if (col_scale_out) {
            (*col_scale_out)[size_t(col)] = float(std::sqrt(std::max(eig, 1e-12) / double(mid_len)));
        }
        // v = Q * U[:, idx]
        double vec[kHeadDim]{};
        for (int k = 0; k < active; ++k) {
            const double weight = U[size_t(k) * active + idx];
            const double* qk = Q.data() + size_t(k) * kHeadDim;
            for (int i = 0; i < kHeadDim; ++i) vec[i] += qk[i] * weight;
        }
        const double n2 = basis_dot(vec, vec);
        if (n2 > 1e-22) {
            const double inv = 1.0 / std::sqrt(n2);
            for (int i = 0; i < kHeadDim; ++i) {
                V_out[size_t(i) * size_t(r) + size_t(col)] = float(vec[i] * inv);
            }
        }
    }
}

// ============================================================================
// Unseal kernels (R5)
// ============================================================================

// Exact encoded zero: zero codes for SAW/Q8, or zero norm for Turbo codebooks.
// SAW's code 0x8 and non-finite sentinel scales are never emitted here.
__device__ __forceinline__ void hc_write_zero_for_codec(uint8_t* kc, uint16_t* ks,
                                                        uint8_t* vb, uint16_t* vs,
                                                        int64_t row, int kv_heads, int kh,
                                                        int codec_id) {
    const int64_t slot = row * int64_t(kv_heads) + int64_t(kh);
    if (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V)) {
        for (int i = 0; i < 128; ++i) {
            kc[slot * 128 + i] = 0;
            if (vb) vb[slot * 128 + i] = 0;
        }
        if (ks) {
            ks[slot * 2 + 0] = 0x3c00u;
            ks[slot * 2 + 1] = 0x3c00u;
        }
        if (vs) {
            vs[slot * 2 + 0] = 0x3c00u;
            vs[slot * 2 + 1] = 0x3c00u;
        }
    } else if (codec_id == int(herd::turbo3::KvCodec::kTurbo4K3V)) {
        // two 66-byte blocks
        for (int half = 0; half < 2; ++half) {
            uint8_t* b = kc + (slot * 2 + half) * 66;
            b[0] = 0x00;
            b[1] = 0;
            for (int i = 2; i < 66; ++i) b[i] = 0;
        }
        // two 50-byte Turbo3 V blocks
        if (vb) {
            for (int half = 0; half < 2; ++half) {
                uint8_t* b = vb + (slot * 2 + half) * 50;
                b[0] = 0x00;
                b[1] = 0;
                for (int i = 2; i < 50; ++i) b[i] = 0;
            }
        }
    } else {
        // kTurbo3V: Q8_0 K (256 int8 + 8 FP16 scales) + Turbo3 V (2*50 B)
        for (int i = 0; i < 256; ++i) kc[slot * 256 + i] = 0;
        if (ks) {
            for (int i = 0; i < 8; ++i) ks[slot * 8 + i] = 0x0001u;
        }
        if (vb) {
            for (int half = 0; half < 2; ++half) {
                uint8_t* b = vb + (slot * 2 + half) * 50;
                b[0] = 0x00;
                b[1] = 0;
                for (int i = 2; i < 50; ++i) b[i] = 0;
            }
        }
    }
}

// Only the mapped middle and the EB head are writable here.
__global__ void hachi_mid_zero_kernel(uint8_t* kc, uint16_t* ks, uint8_t* vb,
                                      uint16_t* vs, const int32_t* eb_rows,
                                      int eb_kept, int64_t first_row, int kv_heads,
                                      int eb_head, int codec_id) {
    const int64_t row = first_row + int64_t(blockIdx.x);
    int lo = 0;
    int hi = eb_kept;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (eb_rows[mid] < row) lo = mid + 1;
        else hi = mid;
    }
    if (lo == eb_kept || eb_rows[lo] != row)
        hc_write_zero_for_codec(kc, ks, vb, vs, row, kv_heads, eb_head, codec_id);
}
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
//   K then goes through forward Neox RoPE (if Pre-RoPE sealed) and forward 128-pt WHT
//      (if the target codec stores in the cache domain: SAW4 / Turbo4; Q8/Turbo3 is
//      already in the post-RoPE frame so only RoPE applies).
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
    int kv_heads, int codec_id, int rope_n_rot, float rope_theta_scale) {
    const int m = mid_offset + int(blockIdx.x);
    const int tid = threadIdx.x;  // 0..255 over one K head OR one V head (both live)
    const int64_t phys = int64_t(sink) + m;
    const int64_t slot = phys * int64_t(kv_heads) + int64_t(scb_head);

    __shared__ float rec_k[kHeadDim];
    __shared__ float rec_v[kHeadDim];
    // Reconstruct K and V in parallel: thread tid computes rec_k[tid], rec_v[tid].
    float ak = 0.0f, av = 0.0f;
    if (rank_k > 0 && d_ak_q != nullptr && tid < rank_k) {
        ak = float(d_ak_q[int64_t(m) * rank_k + tid]) *
             __half2float(__ushort_as_half(d_ak_scale[m]));
    }
    if (rank_v > 0 && d_av_q != nullptr && tid < rank_v) {
        av = float(d_av_q[int64_t(m) * rank_v + tid]) *
             __half2float(__ushort_as_half(d_av_scale[m]));
    }
    __shared__ float arow_k[kMaxRank];
    __shared__ float arow_v[kMaxRank];
    if (tid < rank_k) arow_k[tid] = ak;
    if (tid < rank_v) arow_v[tid] = av;
    __syncthreads();
    {
        float sk = (d_mu_k != nullptr) ? d_mu_k[tid] : 0.0f;
        if (d_vk != nullptr) {
            for (int c = 0; c < rank_k; ++c) sk += arow_k[c] * d_vk[tid * rank_k + c];
        }
        rec_k[tid] = sk;
        float sv = (d_mu_v != nullptr) ? d_mu_v[tid] : 0.0f;
        if (d_vv != nullptr) {
            for (int c = 0; c < rank_v; ++c) sv += arow_v[c] * d_vv[tid * rank_v + c];
        }
        rec_v[tid] = sv;
    }
    __syncthreads();
    const bool use_rope = (rope_n_rot > 0 && rope_n_rot <= 256 && (rope_n_rot % 2 == 0) &&
                           rope_theta_scale > 0.0f && rope_theta_scale < 1.0f);
    const bool wht_domain = (codec_id == int(herd::turbo3::KvCodec::kSaw4K4V) ||
                             codec_id == int(herd::turbo3::KvCodec::kTurbo4K3V));

    // --- K: optionally forward RoPE, then WHT (if codec's natural domain), then encode.
    __shared__ float kwork[kHeadDim];
    kwork[tid] = rec_k[tid];
    __syncthreads();
    if (use_rope) {
        hc_rope_forward(kwork, tid, rope_n_rot, rope_theta_scale, phys);
        __syncthreads();
    }
    if (use_rope && wht_domain) {
        hc_wht_double128(kwork, tid, false);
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
            kc[code_slot + lane] = uint8_t(s_q[half][2 * lane] | (s_q[half][2 * lane + 1] << 4));
        }
        if (lane == 0) {
            ks[slot * 2 + half] = scale_bits;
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
    sq[d] = hc_signed(ud, hc_sign2, d & 127);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = sq[d];
        const float b = sq[d ^ step];
        __syncthreads();
        sq[d] = (d & step) ? (b - a) : (a + b);
        __syncthreads();
    }
    const float inv = !isfinite(l) ? NAN : (l > 1e-30f ? kTurboUnit / l : 0.0f);
    out[d] = hc_signed(sq[d] * inv, hc_sign1, d & 127);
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
    int sink, int mid_len, int exact_recent,
    int scb_rank_k, int scb_rank_v, int scb_head, int eb_head,
    int eb_kept,
    const float* __restrict__ d_vk, const float* __restrict__ d_vv,
    const int8_t* __restrict__ d_ak_q, const uint16_t* __restrict__ d_ak_scale,
    const int8_t* __restrict__ d_av_q, const uint16_t* __restrict__ d_av_scale,
    const float* __restrict__ d_mu_k, const float* __restrict__ d_mu_v,
    int rope_n_rot, float rope_theta_scale,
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
        const bool scb = kh == scb_head && scb_rank_k > 0 && scb_rank_v > 0 &&
                         d_vk && d_vv && d_ak_q && d_ak_scale && d_av_q && d_av_scale;
        if (scb && first < last) {
            const bool use_rope = (rope_n_rot > 0 && rope_n_rot <= 256 && (rope_n_rot % 2 == 0) &&
                                   rope_theta_scale > 0.0f && rope_theta_scale < 1.0f);
            __shared__ float q_pre[kHeadDim];
            __shared__ float q_nope_proj[kMaxRank];
            const int n_rot = use_rope ? rope_n_rot : 0;
            q_pre[d] = qd;
            __syncthreads();
            if (use_rope && codec_id != int(herd::turbo3::KvCodec::kTurbo3V))
                hc_wht_double128(q_pre, d, true);
            if (d < scb_rank_k) {
                float proj = 0.0f;
                for (int k = n_rot; k < kHeadDim; ++k)
                    proj += q_pre[k] * d_vk[k * scb_rank_k + d];
                q_nope_proj[d] = proj;
            }
            const float mu_k = d_mu_k ? d_mu_k[d] : 0.0f;
            const float qmu = hc_block_sum256(d >= n_rot ? q_pre[d] * mu_k : 0.0f,
                                              d, warp_buf);
            const float theta_step = d < n_rot / 2 ? powf(rope_theta_scale, float(d)) : 0.0f;
            float u_low_d = 0.0f;
            bool bad_score = false;
            __shared__ float u_low[kMaxRank];
            __shared__ float arow_k[kMaxRank];
            __shared__ float krow[kHeadDim];

            // ---- SCB token loop over this split's visible middle rows ----
            // Token score uses A = (X - mu) * V / col_scale stored as INT8 unit-RMS
            // factors; decode projection is (q . B) = q . (V * col_scale) on NoPE dims
            // plus an explicit RoPE reconstruction for dims [0..n_rot).
            // The NoPE mean is qmu; the RoPE mean is inside krow before rotating.
            // Never project the rotated dimensions a second time via q_nope_proj.
            float m_scb = -INFINITY;
            float l_scb = 0.0f;
            for (int i = first; i < last; ++i) {
                const float ak = d < scb_rank_k
                    ? float(d_ak_q[int64_t(i) * scb_rank_k + d]) *
                          __half2float(__ushort_as_half(d_ak_scale[i]))
                    : 0.0f;
                float prod = d < scb_rank_k ? q_nope_proj[d] * ak : 0.0f;
                if (use_rope) {
                    if (d < scb_rank_k) arow_k[d] = ak;
                    __syncthreads();
                    if (d < n_rot) {
                        float sum = 0.0f;
                        for (int c = 0; c < scb_rank_k; ++c)
                            sum += arow_k[c] * d_vk[d * scb_rank_k + c];
                        krow[d] = sum + mu_k;
                    }
                    __syncthreads();
                    // The score reduction retires both reads before the next row
                    // can overwrite krow. Pair owners never write rotated K to LDS.
                    const int half = n_rot / 2;
                    if (d < half) {
                        float sn, cs;
                        sincosf(float(int64_t(sink) + i) * theta_step, &sn, &cs);
                        prod += q_pre[d] * (krow[d] * cs - krow[d + half] * sn)
                              + q_pre[d + half] * (krow[d] * sn + krow[d + half] * cs);
                    }
                }
                const float dot = hc_block_sum256(prod, d, warp_buf);
                const float s = (dot + qmu) * scale;
                bad_score |= !isfinite(s);
                const float m_new = fmaxf(m_scb, s);
                const float alpha = (m_scb == -INFINITY) ? 0.0f : expf(m_scb - m_new);
                const float w = expf(s - m_new);
                l_scb = l_scb * alpha + w;
                if (d < scb_rank_v) {
                    const float av = float(d_av_q[int64_t(i) * scb_rank_v + d]) *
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
    const int64_t sealed_end = mid_full_end + int64_t(exact_recent);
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
        [owner = pool, free_slot](DecodeWorkspace* ptr) {
            if (!ptr->data) { delete ptr; return; }
            (void)hipFree(ptr->data);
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

int64_t decode_visible_bound(int64_t pos, int tokens, int room) {
    return std::clamp(pos, -int64_t(tokens), int64_t(room) - tokens) + tokens;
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

// Deterministic EB selection: descending score, ascending row, then stored ascending.
void select_eb_rows(const float* scores, int mid_len, int sink, float keep_ratio,
                    std::vector<int32_t>& rows_out) {
    const int keep = std::max(16, int(std::ceil(double(mid_len) * double(keep_ratio))));
    rows_out.resize(size_t(mid_len));
    std::iota(rows_out.begin(), rows_out.end(), int32_t(sink));
    auto cmp_score = [&](int32_t a, int32_t b) {
        const float sa = scores[size_t(a - sink)], sb = scores[size_t(b - sink)];
        return sa == sb ? a < b : sa > sb;
    };
    if (keep < mid_len) {
        std::nth_element(rows_out.begin(), rows_out.begin() + keep, rows_out.end(), cmp_score);
        rows_out.resize(size_t(keep));
        std::sort(rows_out.begin(), rows_out.end());
    }
}

// 5-tap average pooling (SnapKV average pooling) along the middle rows (radius 2),
// so the local context window of a high-attention row survives alongside the row itself.
// Input scores are causal probabilities; output is the mean over [i-2, i+2] clipped.
void pool5_avg(std::vector<float>& scores, int mid_len) {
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
    cfg.eb_keep_ratio = parse_float_env("HERD_HACHI_EB_RATIO", cfg.eb_keep_ratio, 0.0f, 1.0f);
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
    : sealed(other.sealed),
      seal_end(other.seal_end),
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
      decode_workspace(std::move(other.decode_workspace)) {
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
    decode_workspace = std::move(other.decode_workspace);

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

size_t LayerState::allocated_bytes() const {
    size_t total = 0;
    if (d_vk) total += size_t(kHeadDim) * size_t(cap_rank_k) * sizeof(float);
    if (d_vv) total += size_t(kHeadDim) * size_t(cap_rank_v) * sizeof(float);
    if (d_ak_q) total += size_t(cap_mid) * size_t(cap_rank_k) * sizeof(int8_t);
    if (d_ak_scale) total += size_t(cap_mid) * sizeof(uint16_t);
    if (d_av_q) total += size_t(cap_mid) * size_t(cap_rank_v) * sizeof(int8_t);
    if (d_av_scale) total += size_t(cap_mid) * sizeof(uint16_t);
    if (d_mu_k) total += size_t(kHeadDim) * sizeof(float);
    if (d_mu_v) total += size_t(kHeadDim) * sizeof(float);
    if (d_eb_rows) total += size_t(cap_eb) * sizeof(int32_t);
    if (d_eb_k_codes) total += size_t(cap_eb) * size_t(cap_eb_k_code_stride);
    if (d_eb_k_scales) total += size_t(cap_eb) * size_t(cap_eb_k_scale_stride) * sizeof(uint16_t);
    if (d_eb_v_blocks) total += size_t(cap_eb) * size_t(cap_eb_v_block_stride);
    if (d_eb_v_scales) total += size_t(cap_eb) * size_t(cap_eb_v_scale_stride) * sizeof(uint16_t);
    if (d_exact_k_codes) total += size_t(cap_exact) * size_t(cap_exact_k_code_stride);
    if (d_exact_k_scales) total += size_t(cap_exact) * size_t(cap_exact_k_scale_stride) * sizeof(uint16_t);
    if (d_exact_v_blocks) total += size_t(cap_exact) * size_t(cap_exact_v_block_stride);
    if (d_exact_v_scales) total += size_t(cap_exact) * size_t(cap_exact_v_scale_stride) * sizeof(uint16_t);
    return total;
}

size_t LayerState::decode_workspace_bytes() const noexcept {
    return decode_workspace ? decode_workspace->capacity * sizeof(DecodePartial) : 0;
}

void LayerState::reset() {
    // Metadata only: device buffers stay allocated so a HIP Graph that captured this
    // LayerState's pointers never replays against freed memory.
    sealed = false;
    seal_end = 0;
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
    if (d_vk) { (void)hipFree(d_vk); d_vk = nullptr; }
    if (d_vv) { (void)hipFree(d_vv); d_vv = nullptr; }
    if (d_ak_q) { (void)hipFree(d_ak_q); d_ak_q = nullptr; }
    if (d_ak_scale) { (void)hipFree(d_ak_scale); d_ak_scale = nullptr; }
    if (d_av_q) { (void)hipFree(d_av_q); d_av_q = nullptr; }
    if (d_av_scale) { (void)hipFree(d_av_scale); d_av_scale = nullptr; }
    if (d_mu_k) { (void)hipFree(d_mu_k); d_mu_k = nullptr; }
    if (d_mu_v) { (void)hipFree(d_mu_v); d_mu_v = nullptr; }
    if (d_eb_rows) { (void)hipFree(d_eb_rows); d_eb_rows = nullptr; }
    if (d_eb_k_codes) { (void)hipFree(d_eb_k_codes); d_eb_k_codes = nullptr; }
    if (d_eb_k_scales) { (void)hipFree(d_eb_k_scales); d_eb_k_scales = nullptr; }
    if (d_eb_v_blocks) { (void)hipFree(d_eb_v_blocks); d_eb_v_blocks = nullptr; }
    if (d_eb_v_scales) { (void)hipFree(d_eb_v_scales); d_eb_v_scales = nullptr; }
    if (d_exact_k_codes) { (void)hipFree(d_exact_k_codes); d_exact_k_codes = nullptr; }
    if (d_exact_k_scales) { (void)hipFree(d_exact_k_scales); d_exact_k_scales = nullptr; }
    if (d_exact_v_blocks) { (void)hipFree(d_exact_v_blocks); d_exact_v_blocks = nullptr; }
    if (d_exact_v_scales) { (void)hipFree(d_exact_v_scales); d_exact_v_scales = nullptr; }
    decode_workspace.reset();
    sealed = false;
    seal_end = 0;
    sink = 0;
    mid_len = 0;
    scb_rank_k = 0;
    scb_rank_v = 0;
    eb_kept = 0;
    exact_recent = 0;
    cap_mid = 0;
    cap_rank_k = 0;
    cap_rank_v = 0;
    cap_eb = 0;
    cap_exact = 0;
    eb_k_code_stride = 0;
    eb_k_scale_stride = 0;
    eb_v_block_stride = 0;
    eb_v_scale_stride = 0;
    cap_eb_k_code_stride = 0;
    cap_eb_k_scale_stride = 0;
    cap_eb_v_block_stride = 0;
    cap_eb_v_scale_stride = 0;
    exact_k_code_stride = 0;
    exact_k_scale_stride = 0;
    exact_v_block_stride = 0;
    exact_v_scale_stride = 0;
    cap_exact_k_code_stride = 0;
    cap_exact_k_scale_stride = 0;
    cap_exact_v_block_stride = 0;
    cap_exact_v_scale_stride = 0;
}

bool seal_layer(LayerState& st, const int8_t* k_codes, const uint16_t* k_scales,
                const unsigned char* v_blocks, const uint16_t* v_scales,
                int dim, int kv_heads, int64_t seal_end,
                herd::turbo3::KvCodec codec, const Config& cfg, void* stream,
                const float* obs_q_rot, int obs_q_count, int heads, float scale,
                const RoPEParams& rope_params, int obs_pos_start) {
    const bool use_rope_input = rope_params.active();
    if (dim != kHeadDim || kv_heads != 2) return false;
    if (!k_codes || !v_blocks) return false;
    if (codec == herd::turbo3::KvCodec::kSaw4K4V && (!k_scales || !v_scales)) return false;
    if (codec == herd::turbo3::KvCodec::kTurbo3V && !k_scales) return false;
    if (codec != herd::turbo3::KvCodec::kSaw4K4V &&
        codec != herd::turbo3::KvCodec::kTurbo4K3V &&
        codec != herd::turbo3::KvCodec::kTurbo3V) return false;
    if (cfg.eb_head >= 0 && (!(cfg.eb_keep_ratio > 0.0f) || cfg.eb_keep_ratio > 1.0f))
        return false;
    if (cfg.scb_head < -1 || cfg.scb_head >= kv_heads ||
        cfg.eb_head < -1 || cfg.eb_head >= kv_heads) {
        return false;
    }
    if (cfg.scb_head >= 0 && cfg.eb_head >= 0 && cfg.scb_head == cfg.eb_head) return false;
    if (cfg.sink < 0 || cfg.recent < 0 || seal_end <= 0 ||
        seal_end > std::numeric_limits<int>::max()) return false;
    const int64_t mid64 = seal_end - int64_t(cfg.sink) - int64_t(cfg.recent);
    if (mid64 < 32 || mid64 > std::numeric_limits<int>::max() - kChunkRows) return false;
    const int mid_len = int(mid64);

    const int rank_k = (cfg.scb_head >= 0)
        ? std::min(std::min(cfg.scb_rank_k, mid_len), kMaxRank) : 0;
    const int rank_v = (cfg.scb_head >= 0)
        ? std::min(std::min(cfg.scb_rank_v, mid_len), kMaxRank) : 0;
    const bool want_scb = rank_k > 0 && rank_v > 0;
    const bool want_eb = cfg.eb_head >= 0;
    if (!want_scb && !want_eb) return false;

    const bool use_obs = want_eb && obs_q_rot != nullptr && obs_q_count > 0;
    if (use_obs && (heads <= 0 || (heads % kv_heads) != 0 ||
                    !std::isfinite(scale) || scale <= 0.0f)) return false;
    const int obs_n = use_obs ? std::min(obs_q_count, kMaxObsQueries) : 0;
    const int ops = (obs_pos_start >= 0) ? obs_pos_start : int(seal_end) - obs_n;

    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int codec_id = int(codec);

    const bool auto_route = want_scb && want_eb && cfg.auto_route;
    struct Factor {
        std::vector<float> gram, mean, basis, eig, col_scale;
        float explained = 0.0f;
    };
    Factor factors[2][2];  // [physical head][K or V]
    std::vector<float> per_head_eb_scores[2];
    std::vector<int32_t> per_head_eb_rows[2];
    float eb_mass_by_head[2]{};
    bool eb_mass_valid_by_head[2]{};

    // One allocation, reused in stream order between Gram, EB and projection.
    // Host transfer buffers above outlive the guard even on an exception.
    struct Workspace {
        hipStream_t stream;
        float* data = nullptr;
        bool pending = false;
        ~Workspace() {
            if (pending) (void)hipStreamSynchronize(stream);
            if (data) (void)hipFree(data);
        }
        void wait(const char* operation) {
            hip_require(hipStreamSynchronize(stream), operation);
            pending = false;
        }
    } workspace{s};
    const size_t gram_cells = size_t(kHeadDim) * kHeadDim;
    const int mean_groups = 1 + (mid_len - 1) / kMeanRows;
    const size_t mean_cells = size_t(mean_groups) * 2 * kHeadDim;
    const size_t slab_cells = use_rope_input ? size_t(std::min(mid_len, kGramSlabRows)) * kHeadDim : 0;
    const size_t gram_phase = want_scb
        ? 2 * (gram_cells + kHeadDim) + std::max(mean_cells, slab_cells) : 0;
    const int hpb = use_obs ? heads / kv_heads : 0;
    const size_t obs_cells = size_t(obs_n) * hpb;
    // Place typed stats first so the score plane follows all complete records.
    const size_t stats_cells = (kEbTiles + 1) * obs_cells;
    static_assert(sizeof(EbStats) == 2 * sizeof(float) && alignof(EbStats) == alignof(float));
    const size_t eb_phase = want_eb ? 2 * stats_cells + size_t(obs_n + 1) * mid_len : 0;
    const size_t projection_phase = want_scb ? size_t(rank_k + rank_v) : 0;
    hip_require(hipMalloc(&workspace.data,
                          std::max({gram_phase, eb_phase, projection_phase}) * sizeof(float)),
                "malloc seal workspace");
    float* const scratch = workspace.data;

    auto enqueue_gram = [&](int head) {
        float* const gk = scratch;
        float* const gv = gk + gram_cells;
        float* const mk = gv + gram_cells;
        float* const mv = mk + kHeadDim;
        float* const phase = mv + kHeadDim;
        auto& key = factors[head][0];
        auto& value = factors[head][1];
        key.gram.resize(gram_cells);
        value.gram.resize(gram_cells);
        key.mean.resize(kHeadDim);
        value.mean.resize(kHeadDim);
        constexpr size_t mean_bytes = size_t(kHeadDim) * sizeof(float);
        workspace.pending = true;
        const auto means = use_rope_input ? hachi_mean_partials<true> : hachi_mean_partials<false>;
        means<<<dim3(mean_groups), dim3(kHeadDim), 0, s>>>(
            k_codes, k_scales, v_blocks, v_scales, phase, kv_heads, head, cfg.sink,
            mid_len, rope_params.n_rot, rope_params.theta_scale, codec_id);
        hip_require(hipGetLastError(), "hachi_mean_partials launch");
        hachi_merge_means<<<1, kHeadDim, 0, s>>>(phase, mk, mv, mean_groups, mid_len);
        hip_require(hipGetLastError(), "hachi_merge_means launch");
        const auto enqueue_tile_gram = [&](int sink, int rows, int plane, int planes,
                                           const float* pre, bool add) {
            hachi_gram_kernel<<<dim3(kHeadDim / kTile, kHeadDim / kTile, planes), dim3(256), 0, s>>>(
                k_codes, k_scales, v_blocks, v_scales, gk, gv, mk, mv,
                kv_heads, head, sink, rows, codec_id, pre, plane, add);
            hip_require(hipGetLastError(), "hachi_gram_kernel launch");
        };
        if (use_rope_input) enqueue_tile_gram(cfg.sink, mid_len, 1, 1, nullptr, false);
        if (use_rope_input) {
            for (int first = 0; first < mid_len;) {
                const int rows = std::min(kGramSlabRows, mid_len - first);
                hachi_mid_k_pre_kernel<<<dim3(rows), dim3(kHeadDim), 0, s>>>(
                    k_codes, k_scales, phase, kv_heads, head, cfg.sink + first,
                    rope_params.n_rot, rope_params.theta_scale, codec_id);
                hip_require(hipGetLastError(), "hachi_mid_k_pre_kernel slab launch");
                enqueue_tile_gram(cfg.sink + first, rows, 0, 1, phase, first != 0);
                first += rows;
            }
        } else {
            enqueue_tile_gram(cfg.sink, mid_len, 0, 2, nullptr, false);
        }
        constexpr size_t gram_bytes = size_t(kHeadDim) * kHeadDim * sizeof(float);
        hip_require(hipMemcpyAsync(key.gram.data(), gk, gram_bytes, hipMemcpyDeviceToHost, s), "D2H gk");
        hip_require(hipMemcpyAsync(value.gram.data(), gv, gram_bytes, hipMemcpyDeviceToHost, s), "D2H gv");
        hip_require(hipMemcpyAsync(key.mean.data(), mk, mean_bytes, hipMemcpyDeviceToHost, s), "D2H mu_k");
        hip_require(hipMemcpyAsync(value.mean.data(), mv, mean_bytes, hipMemcpyDeviceToHost, s), "D2H mu_v");
    };

    if (want_scb) {
        enqueue_gram(auto_route ? 0 : cfg.scb_head);
        if (auto_route) enqueue_gram(1);
        workspace.wait("seal Gram and mean sync");
    }

    auto enqueue_eb = [&](int head) {
        auto& scores = per_head_eb_scores[head];
        scores.resize(size_t(mid_len));
        float* const d_scores = scratch + 2 * stats_cells;
        workspace.pending = true;
        if (use_obs) {
            auto* const partials = reinterpret_cast<EbStats*>(scratch);
            auto* const stats = partials + kEbTiles * obs_cells;
            const dim3 tiles(obs_n, kEbTiles);
            hachi_eb_tile_stats<<<tiles, dim3(256), 0, s>>>(
                obs_q_rot, ops, k_codes, k_scales, partials, heads, kv_heads,
                head, int(seal_end), scale, codec_id);
            hip_require(hipGetLastError(), "EB tile stats launch");
            hachi_eb_merge_stats<<<dim3(obs_n), dim3(32), 0, s>>>(partials, stats, hpb);
            hip_require(hipGetLastError(), "EB merge stats launch");
            float* const row_partials = d_scores + mid_len;
            hachi_eb_accumulate_scores<<<tiles, dim3(256), 0, s>>>(
                obs_q_rot, ops, k_codes, k_scales, stats, row_partials, heads, kv_heads,
                head, cfg.sink, mid_len, int(seal_end), scale, codec_id);
            hip_require(hipGetLastError(), "EB partial scores launch");
            hachi_eb_merge_scores<<<1 + (mid_len - 1) / 256, 256, 0, s>>>(
                row_partials, d_scores, obs_n, mid_len, cfg.sink, ops, int(seal_end));
            hip_require(hipGetLastError(), "EB merge scores launch");
        } else {
            hachi_eb_energy_kernel<<<dim3(mid_len), dim3(256), 0, s>>>(
                k_codes, k_scales, v_blocks, v_scales, d_scores,
                kv_heads, head, cfg.sink, mid_len, codec_id);
            hip_require(hipGetLastError(), "EB energy launch");
        }
        hip_require(hipMemcpyAsync(scores.data(), d_scores, size_t(mid_len) * sizeof(float),
                                   hipMemcpyDeviceToHost, s), "D2H EB scores");
    };
    if (want_eb) {
        enqueue_eb(auto_route ? 0 : cfg.eb_head);
        if (auto_route) enqueue_eb(1);
    }

    if (want_scb) {
        const int task_count = auto_route ? 4 : 2;
        std::thread workers[3];
        std::exception_ptr errors[4];
        bool valid[4]{};
        auto solve = [&](int task) {
            try {
                auto& f = factors[auto_route ? task / 2 : cfg.scb_head][task % 2];
                double trace = 0.0;
                for (int d = 0; d < kHeadDim; ++d) trace += f.gram[size_t(d) * kHeadDim + d];
                if (!std::isfinite(trace) || !std::all_of(f.gram.begin(), f.gram.end(),
                        [](float v) { return std::isfinite(v); })) return;
                const int rank = task % 2 == 0 ? rank_k : rank_v;
                compute_top_eigenvectors_256(f.gram.data(), rank, f.basis, &f.eig,
                                            &f.col_scale, mid_len);
                const double kept = std::accumulate(f.eig.begin(), f.eig.end(), 0.0);
                if (!std::isfinite(kept)) return;
                f.explained = trace > 0.0 ? std::clamp(float(kept / trace), 0.0f, 1.0f) : 1.0f;
                valid[task] = true;
            } catch (...) {
                errors[task] = std::current_exception();
            }
        };
        const auto join = [&] {
            for (auto& worker : workers)
                if (worker.joinable()) worker.join();
        };
        try {
            for (int t = 1; t < task_count; ++t) workers[t - 1] = std::thread(solve, t);
            solve(0);
        } catch (...) {
            join();
            throw;
        }
        join();
        for (int t = 0; t < task_count; ++t) {
            if (errors[t]) std::rethrow_exception(errors[t]);
            if (!valid[t]) return false;
        }
    }

    if (want_eb) {
        workspace.wait("seal EB sync");
        const int first = auto_route ? 0 : cfg.eb_head;
        const int end = auto_route ? kv_heads : first + 1;
        for (int head = first; head < end; ++head) {
            auto& scores = per_head_eb_scores[head];
            auto& rows = per_head_eb_rows[head];
            if (!std::all_of(scores.begin(), scores.end(), [](float v) { return std::isfinite(v); }))
                return false;
            if (use_obs) pool5_avg(scores, mid_len);
            select_eb_rows(scores.data(), mid_len, cfg.sink, cfg.eb_keep_ratio, rows);
            double total = 0.0, kept = 0.0;
            for (float v : scores) total += double(v);
            for (int32_t row : rows) kept += double(scores[size_t(row - cfg.sink)]);
            eb_mass_valid_by_head[head] = total > 0.0;
            eb_mass_by_head[head] = total > 0.0 ? float(kept / total) : 0.0f;
        }
    }

    int eff_scb_head = cfg.scb_head;
    int eff_eb_head = cfg.eb_head;
    if (auto_route) {
        float err_scb[2], err_eb[2];
        for (int head = 0; head < 2; ++head) {
            err_scb[head] = 0.5f * (1.0f - factors[head][0].explained) +
                            0.5f * (1.0f - factors[head][1].explained);
            err_eb[head] = 1.0f - eb_mass_by_head[head];
        }
        eff_scb_head = route_two_heads(err_scb, err_eb);
        eff_eb_head = 1 - eff_scb_head;
    }

    // Use the chosen candidate's already-pooled scores/top-k and solved basis.
    const auto& h_eb_rows = per_head_eb_rows[want_eb ? eff_eb_head : 0];
    const float eb_mass = want_eb ? eb_mass_by_head[eff_eb_head] : 0.0f;
    const float eb_mass_scb_head = auto_route && eb_mass_valid_by_head[eff_scb_head]
        ? eb_mass_by_head[eff_scb_head] : eb_mass;
    const float eb_mass_eb_head = eb_mass;
    auto& key = factors[want_scb ? eff_scb_head : 0][0];
    auto& value = factors[want_scb ? eff_scb_head : 0][1];
    const float ev_k = key.explained, ev_v = value.explained;
    if (want_scb) {
        for (int d = 0; d < kHeadDim; ++d) {
            for (int c = 0; c < rank_k; ++c)
                key.basis[size_t(d) * rank_k + c] *= key.col_scale[c];
            for (int c = 0; c < rank_v; ++c)
                value.basis[size_t(d) * rank_v + c] *= value.col_scale[c];
        }
    }
    const int eb_kept = int(h_eb_rows.size());

    int head_k_code_stride = 0;
    int head_k_scale_stride = 0;
    int head_v_block_stride = 0;
    int head_v_scale_stride = 0;
    eb_strides_for_codec(codec, head_k_code_stride, head_k_scale_stride,
                         head_v_block_stride, head_v_scale_stride);
    const int eb_k_code_stride = eb_kept > 0 ? head_k_code_stride : 0;
    const int eb_k_scale_stride = eb_kept > 0 ? head_k_scale_stride : 0;
    const int eb_v_block_stride = eb_kept > 0 ? head_v_block_stride : 0;
    const int eb_v_scale_stride = eb_kept > 0 ? head_v_scale_stride : 0;

    const int exact_recent = int(seal_end - int64_t(cfg.sink) - int64_t(mid_len));
    const int exact_rows = cfg.sink + exact_recent;
    const int exact_k_code_stride = exact_rows > 0 ? head_k_code_stride * kv_heads : 0;
    const int exact_k_scale_stride = exact_rows > 0 ? head_k_scale_stride * kv_heads : 0;
    const int exact_v_block_stride = exact_rows > 0 ? head_v_block_stride * kv_heads : 0;
    const int exact_v_scale_stride = exact_rows > 0 ? head_v_scale_stride * kv_heads : 0;

    // 5. Ensure LayerState device buffers fit exact required SCB, compact EB, and exact sink+recent.
    // Re-sealing within existing capacities preserves all device pointers (HIP Graph safe).
    const bool need_scb_realloc = want_scb && (
        !st.d_vk || !st.d_vv || !st.d_ak_q || !st.d_ak_scale || !st.d_av_q || !st.d_av_scale ||
        !st.d_mu_k || !st.d_mu_v ||
        mid_len > st.cap_mid || rank_k > st.cap_rank_k || rank_v > st.cap_rank_v);
    const bool need_eb_realloc = (eb_kept > 0) && (
        !st.d_eb_rows || !st.d_eb_k_codes || !st.d_eb_v_blocks ||
        (eb_k_scale_stride > 0 && !st.d_eb_k_scales) ||
        (eb_v_scale_stride > 0 && !st.d_eb_v_scales) ||
        eb_kept > st.cap_eb ||
        eb_k_code_stride > st.cap_eb_k_code_stride ||
        eb_k_scale_stride > st.cap_eb_k_scale_stride ||
        eb_v_block_stride > st.cap_eb_v_block_stride ||
        eb_v_scale_stride > st.cap_eb_v_scale_stride);
    const bool need_exact_realloc = (exact_rows > 0) && (
        !st.d_exact_k_codes || !st.d_exact_v_blocks ||
        (exact_k_scale_stride > 0 && !st.d_exact_k_scales) ||
        (exact_v_scale_stride > 0 && !st.d_exact_v_scales) ||
        exact_rows > st.cap_exact ||
        exact_k_code_stride > st.cap_exact_k_code_stride ||
        exact_k_scale_stride > st.cap_exact_k_scale_stride ||
        exact_v_block_stride > st.cap_exact_v_block_stride ||
        exact_v_scale_stride > st.cap_exact_v_scale_stride);

    if (need_scb_realloc) {
        if (st.d_vk) { (void)hipFree(st.d_vk); st.d_vk = nullptr; }
        if (st.d_vv) { (void)hipFree(st.d_vv); st.d_vv = nullptr; }
        if (st.d_ak_q) { (void)hipFree(st.d_ak_q); st.d_ak_q = nullptr; }
        if (st.d_ak_scale) { (void)hipFree(st.d_ak_scale); st.d_ak_scale = nullptr; }
        if (st.d_av_q) { (void)hipFree(st.d_av_q); st.d_av_q = nullptr; }
        if (st.d_av_scale) { (void)hipFree(st.d_av_scale); st.d_av_scale = nullptr; }
        if (st.d_mu_k) { (void)hipFree(st.d_mu_k); st.d_mu_k = nullptr; }
        if (st.d_mu_v) { (void)hipFree(st.d_mu_v); st.d_mu_v = nullptr; }
        st.cap_mid = 0;
        st.cap_rank_k = 0;
        st.cap_rank_v = 0;

        hip_require(hipMalloc(&st.d_vk, size_t(kHeadDim) * size_t(rank_k) * sizeof(float)), "malloc d_vk");
        hip_require(hipMalloc(&st.d_vv, size_t(kHeadDim) * size_t(rank_v) * sizeof(float)), "malloc d_vv");
        hip_require(hipMalloc(&st.d_ak_q, size_t(mid_len) * size_t(rank_k) * sizeof(int8_t)), "malloc d_ak_q");
        hip_require(hipMalloc(&st.d_ak_scale, size_t(mid_len) * sizeof(uint16_t)), "malloc d_ak_scale");
        hip_require(hipMalloc(&st.d_av_q, size_t(mid_len) * size_t(rank_v) * sizeof(int8_t)), "malloc d_av_q");
        hip_require(hipMalloc(&st.d_av_scale, size_t(mid_len) * sizeof(uint16_t)), "malloc d_av_scale");
        hip_require(hipMalloc(&st.d_mu_k, size_t(kHeadDim) * sizeof(float)), "malloc d_mu_k");
        hip_require(hipMalloc(&st.d_mu_v, size_t(kHeadDim) * sizeof(float)), "malloc d_mu_v");
        st.cap_mid = mid_len;
        st.cap_rank_k = rank_k;
        st.cap_rank_v = rank_v;
    }

    if (need_eb_realloc) {
        if (st.d_eb_rows) { (void)hipFree(st.d_eb_rows); st.d_eb_rows = nullptr; }
        if (st.d_eb_k_codes) { (void)hipFree(st.d_eb_k_codes); st.d_eb_k_codes = nullptr; }
        if (st.d_eb_k_scales) { (void)hipFree(st.d_eb_k_scales); st.d_eb_k_scales = nullptr; }
        if (st.d_eb_v_blocks) { (void)hipFree(st.d_eb_v_blocks); st.d_eb_v_blocks = nullptr; }
        if (st.d_eb_v_scales) { (void)hipFree(st.d_eb_v_scales); st.d_eb_v_scales = nullptr; }
        st.cap_eb = 0;
        st.cap_eb_k_code_stride = 0;
        st.cap_eb_k_scale_stride = 0;
        st.cap_eb_v_block_stride = 0;
        st.cap_eb_v_scale_stride = 0;

        hip_require(hipMalloc(&st.d_eb_rows, size_t(eb_kept) * sizeof(int32_t)), "malloc d_eb_rows");
        hip_require(hipMalloc(&st.d_eb_k_codes, size_t(eb_kept) * size_t(eb_k_code_stride)), "malloc d_eb_k_codes");
        if (eb_k_scale_stride > 0) {
            hip_require(hipMalloc(&st.d_eb_k_scales, size_t(eb_kept) * size_t(eb_k_scale_stride) * sizeof(uint16_t)),
                        "malloc d_eb_k_scales");
        }
        hip_require(hipMalloc(&st.d_eb_v_blocks, size_t(eb_kept) * size_t(eb_v_block_stride)), "malloc d_eb_v_blocks");
        if (eb_v_scale_stride > 0) {
            hip_require(hipMalloc(&st.d_eb_v_scales, size_t(eb_kept) * size_t(eb_v_scale_stride) * sizeof(uint16_t)),
                        "malloc d_eb_v_scales");
        }
        st.cap_eb = eb_kept;
        st.cap_eb_k_code_stride = eb_k_code_stride;
        st.cap_eb_k_scale_stride = eb_k_scale_stride;
        st.cap_eb_v_block_stride = eb_v_block_stride;
        st.cap_eb_v_scale_stride = eb_v_scale_stride;
    }

    if (need_exact_realloc) {
        if (st.d_exact_k_codes) { (void)hipFree(st.d_exact_k_codes); st.d_exact_k_codes = nullptr; }
        if (st.d_exact_k_scales) { (void)hipFree(st.d_exact_k_scales); st.d_exact_k_scales = nullptr; }
        if (st.d_exact_v_blocks) { (void)hipFree(st.d_exact_v_blocks); st.d_exact_v_blocks = nullptr; }
        if (st.d_exact_v_scales) { (void)hipFree(st.d_exact_v_scales); st.d_exact_v_scales = nullptr; }
        st.cap_exact = 0;
        st.cap_exact_k_code_stride = 0;
        st.cap_exact_k_scale_stride = 0;
        st.cap_exact_v_block_stride = 0;
        st.cap_exact_v_scale_stride = 0;

        hip_require(hipMalloc(&st.d_exact_k_codes, size_t(exact_rows) * size_t(exact_k_code_stride)),
                    "malloc d_exact_k_codes");
        if (exact_k_scale_stride > 0) {
            hip_require(hipMalloc(&st.d_exact_k_scales,
                                  size_t(exact_rows) * size_t(exact_k_scale_stride) * sizeof(uint16_t)),
                        "malloc d_exact_k_scales");
        }
        hip_require(hipMalloc(&st.d_exact_v_blocks, size_t(exact_rows) * size_t(exact_v_block_stride)),
                    "malloc d_exact_v_blocks");
        if (exact_v_scale_stride > 0) {
            hip_require(hipMalloc(&st.d_exact_v_scales,
                                  size_t(exact_rows) * size_t(exact_v_scale_stride) * sizeof(uint16_t)),
                        "malloc d_exact_v_scales");
        }
        st.cap_exact = exact_rows;
        st.cap_exact_k_code_stride = exact_k_code_stride;
        st.cap_exact_k_scale_stride = exact_k_scale_stride;
        st.cap_exact_v_block_stride = exact_v_block_stride;
        st.cap_exact_v_scale_stride = exact_v_scale_stride;
    }

    // 6. Upload V_K, V_V, and sorted EB physical row indices; project INT8 SCB factors,
    // gather compact self-contained EB rows, and copy exact sink + recent rows (~101 KiB).
    auto copy_exact_span = [&](size_t dst_row, size_t src_row, size_t nrows) {
        if (nrows == 0) return;
        hip_require(hipMemcpyAsync(
                        st.d_exact_k_codes + dst_row * size_t(exact_k_code_stride),
                        reinterpret_cast<const uint8_t*>(k_codes) + src_row * size_t(exact_k_code_stride),
                        nrows * size_t(exact_k_code_stride), hipMemcpyDeviceToDevice, s),
                    "D2D exact_k_codes");
        if (exact_k_scale_stride > 0 && st.d_exact_k_scales && k_scales) {
            hip_require(hipMemcpyAsync(
                            st.d_exact_k_scales + dst_row * size_t(exact_k_scale_stride),
                            k_scales + src_row * size_t(exact_k_scale_stride),
                            nrows * size_t(exact_k_scale_stride) * sizeof(uint16_t),
                            hipMemcpyDeviceToDevice, s),
                        "D2D exact_k_scales");
        }
        hip_require(hipMemcpyAsync(
                        st.d_exact_v_blocks + dst_row * size_t(exact_v_block_stride),
                        v_blocks + src_row * size_t(exact_v_block_stride),
                        nrows * size_t(exact_v_block_stride), hipMemcpyDeviceToDevice, s),
                    "D2D exact_v_blocks");
        if (exact_v_scale_stride > 0 && st.d_exact_v_scales && v_scales) {
            hip_require(hipMemcpyAsync(
                            st.d_exact_v_scales + dst_row * size_t(exact_v_scale_stride),
                            v_scales + src_row * size_t(exact_v_scale_stride),
                            nrows * size_t(exact_v_scale_stride) * sizeof(uint16_t),
                            hipMemcpyDeviceToDevice, s),
                        "D2D exact_v_scales");
        }
    };
    workspace.pending = true;
    copy_exact_span(0, 0, size_t(cfg.sink));
    copy_exact_span(size_t(cfg.sink), size_t(cfg.sink) + size_t(mid_len), size_t(exact_recent));
    if (want_scb) {
        hip_require(hipMemcpyAsync(st.d_vk, key.basis.data(), key.basis.size() * sizeof(float),
                                   hipMemcpyHostToDevice, s),
                    "H2D d_vk");
        hip_require(hipMemcpyAsync(st.d_vv, value.basis.data(), value.basis.size() * sizeof(float),
                                   hipMemcpyHostToDevice, s),
                    "H2D d_vv");
        hip_require(hipMemcpyAsync(st.d_mu_k, key.mean.data(), key.mean.size() * sizeof(float),
                                   hipMemcpyHostToDevice, s),
                    "H2D d_mu_k");
        hip_require(hipMemcpyAsync(st.d_mu_v, value.mean.data(), value.mean.size() * sizeof(float),
                                   hipMemcpyHostToDevice, s),
                    "H2D d_mu_v");
        float* const d_csk = scratch;
        float* const d_csv = scratch + rank_k;
        hip_require(hipMemcpyAsync(d_csk, key.col_scale.data(), key.col_scale.size() * sizeof(float),
                                   hipMemcpyHostToDevice, s),
                    "H2D d_csk");
        hip_require(hipMemcpyAsync(d_csv, value.col_scale.data(), value.col_scale.size() * sizeof(float),
                                   hipMemcpyHostToDevice, s),
                    "H2D d_csv");
        hachi_project_kernel<<<dim3(mid_len), dim3(256), 0, s>>>(
            k_codes, k_scales, v_blocks, v_scales, st.d_vk, st.d_vv, st.d_mu_k, st.d_mu_v, d_csk, d_csv,
            st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
            kv_heads, eff_scb_head, cfg.sink, mid_len, rank_k, rank_v, codec_id,
            use_rope_input ? rope_params.n_rot : 0, rope_params.theta_scale);
        hip_require(hipGetLastError(), "hachi_project_kernel launch");
    }
    if (eb_kept > 0) {
        hip_require(hipMemcpyAsync(st.d_eb_rows, h_eb_rows.data(),
                                   h_eb_rows.size() * sizeof(int32_t),
                                   hipMemcpyHostToDevice, s),
                    "H2D d_eb_rows");
        hachi_gather_eb_kernel<<<dim3(eb_kept), dim3(256), 0, s>>>(
            k_codes, k_scales, v_blocks, v_scales, st.d_eb_rows,
            st.d_eb_k_codes, st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales,
            kv_heads, eff_eb_head, eb_kept,
            eb_k_code_stride, eb_k_scale_stride, eb_v_block_stride, eb_v_scale_stride);
        hip_require(hipGetLastError(), "hachi_gather_eb_kernel launch");
    }

    // Retire all reads before the caller can punch holes in the original KV planes.
    workspace.wait("seal project sync");
    // Keep the first workspace alive across reseals, even if a different stream
    // seals this state later. Existing graphs can still encode its address.
    if (!st.decode_workspace) st.decode_workspace = acquire_decode_workspace(s);

    st.sealed = true;
    st.seal_end = seal_end;
    st.sink = cfg.sink;
    st.mid_len = mid_len;
    st.scb_rank_k = rank_k;
    st.scb_rank_v = rank_v;
    st.scb_head = eff_scb_head;
    st.eb_head = eff_eb_head;
    st.eb_kept = eb_kept;
    st.exact_recent = exact_recent;
    st.codec = codec;
    st.rope_n_rot = use_rope_input ? rope_params.n_rot : 0;
    st.rope_theta_scale = use_rope_input ? rope_params.theta_scale : 0.0f;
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
    return true;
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
    if (dim != kHeadDim || kv_heads != 2 || heads <= 0 || (heads % kv_heads) != 0 || tokens <= 0) {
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
    // A recorded graph keeps this launch shape as its device frontier advances.
    const int64_t visible = at ? room : decode_visible_bound(pos, tokens, room);
    const int splits = requested_splits > 0 ? requested_splits :
        (partials ? decode_split_count(visible, heads, tokens, ws->capacity) : 1);
    if (splits > 1 && (!partials || splits > kMaxDecodeSplits ||
        size_t(heads) * tokens > ws->capacity / splits))
        return false;

    auto launch = [&](auto split_tag, dim3 grid) {
        hachi_decode_kernel<decltype(split_tag)::value><<<grid, dim3(256), 0, s>>>(
            query, k_codes, k_scales, v_blocks, v_scales, output,
            heads, kv_heads, pos, tokens, whole, scale, at, room, int(codec),
            st.sink, st.mid_len, st.exact_recent,
            st.scb_rank_k, st.scb_rank_v, st.scb_head, st.eb_head,
            st.eb_kept, st.d_vk, st.d_vv, st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
            st.d_mu_k, st.d_mu_v, rope_n, rope_theta,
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
    if (!st.sealed || st.codec != codec || dim != kHeadDim || kv_heads != 2) return false;
    if (!k_codes_mut || !v_blocks_mut) return false;
    if (codec == herd::turbo3::KvCodec::kSaw4K4V && (!k_scales_mut || !v_scales_mut)) return false;
    if (codec == herd::turbo3::KvCodec::kTurbo3V && !k_scales_mut) return false;
    if (map_begin > map_end || map_end > size_t(st.seal_end)) return false;
    if (map_begin == map_end) return true;
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int codec_id = int(codec);
    const size_t sink = size_t(st.sink);
    const size_t mid_end = sink + size_t(st.mid_len);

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
        if (st.scb_rank_k > 0 && st.scb_rank_v > 0 && st.scb_head >= 0) {
            hachi_unseal_mid_kernel<<<dim3(hi - lo), dim3(256), 0, s>>>(
                kc, k_scales_mut, v_blocks_mut, v_scales_mut,
                st.d_vk, st.d_vv, st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
                st.d_mu_k, st.d_mu_v, st.scb_rank_k, st.scb_rank_v, st.scb_head,
                st.sink, int(lo - sink), kv_heads, codec_id, st.rope_n_rot, st.rope_theta_scale);
            hip_require(hipGetLastError(), "unseal SCB launch");
        }
        if (st.eb_kept > 0) {
            hachi_mid_zero_kernel<<<dim3(hi - lo), dim3(1), 0, s>>>(
                kc, k_scales_mut, v_blocks_mut, v_scales_mut, st.d_eb_rows,
                st.eb_kept, int64_t(lo), kv_heads, st.eb_head, codec_id);
            hip_require(hipGetLastError(), "unseal dropped EB launch");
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

