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
#include <herd/env.hpp>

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

#include "hachi_seal_kernels.cuh"
#include "hachi_unseal_kernels.cuh"
#include "hachi_decode_kernels.cuh"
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
    cfg.enabled = herd::parse_strict_toggle_getenv("HachiWare", "HERD_HACHI", false);

    cfg.min_seal_keys = parse_int_env("HERD_HACHI_MIN_KEYS", cfg.min_seal_keys, 128, 1 << 24);
    // Backward-compatible single rank first (only when explicitly set), then independent K/V overrides.
    if (herd::env_str("HERD_HACHI_RANK") != nullptr) {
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
        if (const char* raw = herd::env_str("HERD_HACHI_AUTO_ROUTE")) {
            cfg.auto_route = herd::parse_strict_toggle_env("HachiWare", "HERD_HACHI_AUTO_ROUTE", raw, false);
        } else {
            cfg.auto_route = !(herd::env_str("HERD_HACHI_SCB_HEAD") || herd::env_str("HERD_HACHI_EB_HEAD"));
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

#include "hachi_host_tail.cuh"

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

