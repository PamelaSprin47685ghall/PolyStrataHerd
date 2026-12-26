#include "leapquant/gdn_leap_gpu.hpp"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__MUSA_BUILD__)
#include <mma.h>
#include "herd_musa_fast_math.cuh"
#else
#include <cuda/atomic>
#endif
#include "cuda_compat.hpp"
// CUDA and MUSA (32-lane subwarp shuffle semantics on mp_21) both reduce at width 32.
#define LEAP_WARP_SIZE 32
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define LEAP_WARP_SIZE (warpSize)
#endif
#if !defined(__MUSA_BUILD__)
#define STRATA_Q81_FASTMATH_DIV 1
#endif
#include <strata/kernels/q8_1_finite.hpp>

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if !defined(__CUDACC__)
// HIP build compatibility spellings for host-side profiling helpers shared with MUSA/CUDA build.
using cudaEvent_t = hipEvent_t;
using cudaStream_t = hipStream_t;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
#define cudaSuccess hipSuccess
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDestroy hipEventDestroy
#endif

namespace herd::leapquant {

namespace {

inline hipStream_t as_stream(void* stream) noexcept {
    return reinterpret_cast<hipStream_t>(stream);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
__device__ __forceinline__ uint32_t leap_ds_swizzle_xor32_u32(uint32_t u, int offset) {
    if (offset == 1)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (1  << 10) | 0x1f));
    if (offset == 2)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (2  << 10) | 0x1f));
    if (offset == 4)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (4  << 10) | 0x1f));
    if (offset == 8)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (8  << 10) | 0x1f));
    if (offset == 16) return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (16 << 10) | 0x1f));
    return __shfl_xor(u, offset, 32);
}
#endif

// Unified wave32 shuffle helpers: exact 32-lane subwarp width on HIP (wave32 & wave64 safe)
// and bit-identical 0xffffffffu warp-sync shuffles on CUDA/MUSA.
__device__ __forceinline__ float leap_shfl_xor32(float v, int offset) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xffffffffu, v, offset);
#else
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if (__builtin_constant_p(offset) &&
        (offset == 1 || offset == 2 || offset == 4 || offset == 8 || offset == 16)) {
        uint32_t u = 0u;
        __builtin_memcpy(&u, &v, sizeof(u));
        const uint32_t r = leap_ds_swizzle_xor32_u32(u, offset);
        float out = 0.0f;
        __builtin_memcpy(&out, &r, sizeof(out));
        return out;
    }
#endif
    return __shfl_xor(v, offset, 32);
#endif
}

__device__ __forceinline__ unsigned long long leap_shfl_xor32_u64(unsigned long long v, int offset) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xffffffffu, v, offset);
#else
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if (__builtin_constant_p(offset) &&
        (offset == 1 || offset == 2 || offset == 4 || offset == 8 || offset == 16)) {
        const uint32_t rlo = leap_ds_swizzle_xor32_u32(static_cast<uint32_t>(v), offset);
        const uint32_t rhi = leap_ds_swizzle_xor32_u32(static_cast<uint32_t>(v >> 32), offset);
        return (static_cast<unsigned long long>(rhi) << 32) | static_cast<unsigned long long>(rlo);
    }
#endif
    return __shfl_xor(v, offset, 32);
#endif
}

__device__ __forceinline__ float leap_shfl_down32(float v, int offset) {
#if defined(__CUDACC__)
    return __shfl_down_sync(0xffffffffu, v, offset);
#else
    return __shfl_down(v, offset, 32);
#endif
}

// Fail-closed on every HIP error.  Nothing in this file throws: the patched
// upstream Qwen35::gdn / gdn_block_pass / save_layer / recurrent_floats do not catch
// exceptions, so a throw here would reach std::terminate through an upstream ABI.
inline void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "leapquant %s: %s\n", what, hipGetErrorString(err));
        std::abort();
    }
}

inline void require_arg(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "leapquant: %s\n", what);
        std::abort();
    }
}

inline unsigned grid_div(int n, int block) noexcept {
    return static_cast<unsigned>((n + block - 1) / block);
}

bool parse_int_env(const char* name, int lo, int hi, int& out) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || *end != '\0' || v < lo || v > hi) {
        std::fprintf(stderr, "leapquant: invalid %s='%s' (expected integer in [%d, %d])\n",
                     name, raw, lo, hi);
        std::abort();
    }
    out = static_cast<int>(v);
    return true;
}

__device__ __forceinline__ float dev_half_bits(std::uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ std::uint16_t dev_bits_half(float v) {
    return static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(v)));
}

__device__ __forceinline__ float dev_sigmoid(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float dev_output_gate(float x, bool sigmoid_gate) {
    return sigmoid_gate ? dev_sigmoid(x) : x * dev_sigmoid(x);
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float musa_fold_sum128_lane(const float* squares, int lane) {
    return ((squares[lane] + squares[lane + 16]) + (squares[lane + 32] + squares[lane + 48])) +
           ((squares[lane + 64] + squares[lane + 80]) + (squares[lane + 96] + squares[lane + 112]));
}
#endif

__device__ __forceinline__ float block_sum_128(float v, float* part) {
#if defined(__MUSA_BUILD__)
    (void) part;
    // Wave 18: 8-way/16-way folded SMEM sum with dedicated broadcast slot 128
    // (cuts 8 -> 3 barriers per call and stays race-free across consecutive calls).
    __shared__ float s_sum[kHeadDim + 1];
    const int tid = int(threadIdx.x);
    s_sum[tid] = v;
    __syncthreads();
    if (tid < 16) {
        const float lo = (s_sum[tid] + s_sum[tid + 16]) + (s_sum[tid + 32] + s_sum[tid + 48]);
        asm volatile("" ::: "memory");
        s_sum[tid] = lo + ((s_sum[tid + 64] + s_sum[tid + 80]) + (s_sum[tid + 96] + s_sum[tid + 112]));
    }
    __syncthreads();
    if (tid == 0) {
        const float q0 = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
        asm volatile("" ::: "memory");
        const float q1 = (s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]);
        const float s0 = q0 + q1;
        asm volatile("" ::: "memory");
        const float q2 = (s_sum[8] + s_sum[9]) + (s_sum[10] + s_sum[11]);
        asm volatile("" ::: "memory");
        const float q3 = (s_sum[12] + s_sum[13]) + (s_sum[14] + s_sum[15]);
        s_sum[kHeadDim] = s0 + (q2 + q3);
    }
    __syncthreads();
    return s_sum[kHeadDim];
#else
    const int lane = threadIdx.x & (LEAP_WARP_SIZE - 1);
    const int warp = threadIdx.x / LEAP_WARP_SIZE;
    const int nwarps = kHeadDim / LEAP_WARP_SIZE;
    if (LEAP_WARP_SIZE == 32) {
        v += leap_shfl_xor32(v, 16);
        v += leap_shfl_xor32(v, 8);
        v += leap_shfl_xor32(v, 4);
        v += leap_shfl_xor32(v, 2);
        v += leap_shfl_xor32(v, 1);
    } else {
        for (int off = LEAP_WARP_SIZE >> 1; off > 0; off >>= 1) {
            v += __shfl_xor(v, off, LEAP_WARP_SIZE);
        }
    }
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float ans = 0.0f;
    if (LEAP_WARP_SIZE == 32) {
        ans = (part[0] + part[1]) + (part[2] + part[3]);
    } else {
        for (int i = 0; i < nwarps; ++i) ans += part[i];
    }
    __syncthreads();
    return ans;
#endif
}

// Wave X12-A: Address-space-preserving snapshot predicate & element offset helpers.
// Keeping snap base pointer separate from nullptr avoids MTGPU LLVM InferAddressSpaces
// degrading addrspace(1) -> addrspace(0) generic 8-BB scalar ST_B32 dispatch trees.
__device__ __forceinline__ bool leap_snap_hit(unsigned snaps, int row) {
    return row < 32 && ((snaps >> row) & 1u);
}

__device__ __forceinline__ std::size_t leap_snap_off(std::size_t stride, unsigned snaps, int row) {
    return std::size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
}

// Mirrors upstream kernels.cu:2910 snap_of verbatim.
__device__ __forceinline__ float* leap_snap_of(float* snap, std::size_t stride, unsigned snaps, int row) {
    return row < 32 && ((snaps >> row) & 1u)
               ? snap + std::size_t(__popc(snaps & ((1u << row) - 1u))) * stride
               : nullptr;
}

// Wave X65 D2: Compute snapshot bitmask for rows in {2, 3, 4} d_parity ping-pong.
// - When snap_stride > 0 (caller allocated >= rows - 1 slots per bank), sets bits [0, rows - 2]
//   so leap_snap_off places each intermediate step in its own distinct slot without overwrite.
// - When snap_stride == 0 (single alt_base bank), sets only bit (rows - 2) to capture the last
//   pre-commit step without redundant writes to alt_base.
__device__ __forceinline__ unsigned leap_dparity_r34_snaps(int rows, bool has_alt, std::size_t snap_stride) {
    if (!has_alt) return 0u;
    if (rows == 2) return 1u;
    if (rows == 3 || rows == 4) {
        return (snap_stride > 0u) ? ((1u << (rows - 1)) - 1u) : (1u << (rows - 2));
    }
    return 0u;
}

__device__ __forceinline__ void leap_gdn_gate(float* alpha, float* beta, const float* dt, const float* a,
                                              int h, std::size_t at) {
    const float g = alpha[at] + dt[h];
#if defined(__MUSA_BUILD__)
    alpha[at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);
#else
    alpha[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
#endif
    beta[at] = dev_sigmoid(beta[at]);
}

__device__ __forceinline__ void leap_gdn_gate_from(float* alpha_out, float* beta_out,
                                                   const float* alpha_in, const float* beta_in,
                                                   const float* dt, const float* a,
                                                   int h, std::size_t dst_at, std::size_t src_at) {
    const float g = alpha_in[src_at] + dt[h];
#if defined(__MUSA_BUILD__)
    alpha_out[dst_at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);
#else
    alpha_out[dst_at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
#endif
    beta_out[dst_at] = dev_sigmoid(beta_in[src_at]);
}

// Keep upstream's normalization order. Verify also prepares its gates in
// the same launch, without changing the order of the recurrence and snaps.
template <bool Gates = false>
__global__ void leap_gdn_norm_kernel(float* __restrict__ qkv, int k_heads, std::size_t row_n, float norm_eps,
                                      float* alpha = nullptr, float* beta = nullptr, const float* dt = nullptr,
                                      const float* a = nullptr, int heads = 0) {
    __shared__ float part[4];
    const int hk = blockIdx.x % k_heads;
    const int j = threadIdx.x;
    float* x = qkv + std::size_t(blockIdx.x / k_heads) * row_n;
    float* qp = x + std::size_t(hk) * kHeadDim + j;
    float* kp = x + std::size_t(kHeadDim) * k_heads + std::size_t(hk) * kHeadDim + j;
    const float q = *qp;
    const float k = *kp;
    const float qs = block_sum_128(q * q, part);
    const float ks = block_sum_128(k * k, part);
    *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
    *kp = k / sqrtf(ks + norm_eps);
    if constexpr (Gates) {
        const std::size_t row = blockIdx.x / k_heads;
        for (int h = hk + j * k_heads; h < heads; h += kHeadDim * k_heads)
            leap_gdn_gate(alpha, beta, dt, a, h, row * heads + h);
    }
}

// Mirrors upstream gdn_gates_kernel verbatim.
__global__ void leap_gdn_gates_kernel(float* __restrict__ alpha, float* __restrict__ beta,
                                      const float* __restrict__ dt, const float* __restrict__ a,
                                      int n_head, int n) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    leap_gdn_gate(alpha, beta, dt, a, at % n_head, at);
}

// Mirrors upstream gdn_out_kernel verbatim (dim == 128).
struct alignas(4) LeapQ8Block {
    std::uint16_t d;
    std::uint16_t s;
    std::int8_t qs[32];
};
static_assert(sizeof(LeapQ8Block) == 36, "LeapQ8Block must match native Q8_1 block");

__device__ __forceinline__ void leap_q8_put(LeapQ8Block* __restrict__ blocks, int elem, float xi) {
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other_max = leap_shfl_xor32(amax, off);
        amax = fmaxf(amax, other_max);
        sum += leap_shfl_xor32(sum, off);
    }
#if defined(__CUDACC__)
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const std::int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    const float fd = d;
    const float fs = strata::kernels::q8_1_finite(sum);
#else
    constexpr float kHalfMax = 65504.0f;
    const auto clamp_half = [](float v) { return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v; };
    const float d = clamp_half(amax / 127.0f);
    std::int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(xi / d);
        q = static_cast<std::int8_t>(qf > 127.0f ? 127.0f : qf < -127.0f ? -127.0f : qf);
    }
    const float fd = d;
    const float fs = clamp_half(sum);
#endif
    const int b = elem >> 5;
    blocks[b].qs[elem & 31] = q;
    if ((elem & 31) == 0) {
        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fd)));
        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
    }
}

#if defined(__MUSA_BUILD__)
// Wave 18: 4-way/8-way folded zero-shfl 128-thread SMEM Q8_1 quantizer (3 barriers, was 6).
__device__ __forceinline__ void leap_q8_put_128_musa(LeapQ8Block* __restrict__ blocks, int elem, float xi) {
    __shared__ float s_abs[kHeadDim];
    __shared__ float s_val[kHeadDim];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int rbase = tid - lane;
    s_abs[tid] = fabsf(xi);
    s_val[tid] = xi;
    __syncthreads();
    if (lane < 8) {
        s_abs[rbase + lane] = fmaxf(fmaxf(s_abs[rbase + lane], s_abs[rbase + lane + 8]),
                                    fmaxf(s_abs[rbase + lane + 16], s_abs[rbase + lane + 24]));
        s_val[rbase + lane] = (s_val[rbase + lane] + s_val[rbase + lane + 8]) +
                              (s_val[rbase + lane + 16] + s_val[rbase + lane + 24]);
    }
    __syncthreads();
    if (lane == 0) {
        const float* a = s_abs + rbase;
        const float* v = s_val + rbase;
        s_abs[rbase] = fmaxf(fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])),
                             fmaxf(fmaxf(a[4], a[5]), fmaxf(a[6], a[7])));
        s_val[rbase] = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    }
    __syncthreads();
    const float amax = s_abs[rbase];
    const float sum = s_val[rbase];
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const std::int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    const float fs = strata::kernels::q8_1_finite(sum);
    const int b = elem >> 5;
    blocks[b].qs[elem & 31] = q;
    if ((elem & 31) == 0) {
        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d)));
        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
    }
}
#endif

__device__ __forceinline__ void poison_q8_elem(LeapQ8Block* __restrict__ head_blocks, int elem) {
    if (!head_blocks) return;
    const int b = elem >> 5;
    head_blocks[b].qs[elem & 31] = 0;
    if ((elem & 31) == 0) {
        head_blocks[b].d = 0x7e00u;
        head_blocks[b].s = 0x7e00u;
    }
}

__global__ void leap_gdn_out_kernel(float* __restrict__ out, const float* __restrict__ z,
                                    const float* __restrict__ o_norm, float norm_eps, bool output_sigmoid,
                                    void* __restrict__ out_q8 = nullptr) {
    __shared__ float part[4];
    const std::size_t at = std::size_t(blockIdx.x) * kHeadDim + threadIdx.x;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float gate = z[at];
    const float val = o / sqrtf(os / float(kHeadDim) + norm_eps) * o_norm[threadIdx.x] * dev_output_gate(gate, output_sigmoid);
    out[at] = val;
#if defined(__MUSA_BUILD__)
    if (out_q8) leap_q8_put_128_musa(static_cast<LeapQ8Block*>(out_q8) + std::size_t(blockIdx.x) * (kHeadDim / 32), threadIdx.x, val);
#else
    if (out_q8) leap_q8_put(static_cast<LeapQ8Block*>(out_q8) + std::size_t(blockIdx.x) * (kHeadDim / 32), threadIdx.x, val);
#endif
}

// Eight adjacent lanes own one value row. Each lane holds sixteen keys in
// registers and reads one aligned INT8 vector and one FP16 scale pair.
constexpr int kTileKeys = 16;
constexpr int kRowLanes = kHeadDim / kTileKeys;
constexpr int kStateThreads = kHeadDim * kRowLanes;
constexpr int kDecodeThreads = kDecodeRows * kRowLanes;

template <int Lanes = kRowLanes>
__device__ __forceinline__ float tile_sum(float x) {
    static_assert(Lanes <= 32, "tile_sum Lanes must fit wave32");
#pragma unroll
    for (int off = Lanes / 2; off; off /= 2) x += leap_shfl_xor32(x, off);
    return x;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
constexpr int dpp8_xor(int offset) {
    int control = 0;
    for (int lane = 0; lane < 8; ++lane) control |= (lane ^ offset) << (3 * lane);
    return control;
}
#endif

// Keep the same XOR butterfly as tile_sum; gfx1030 can exchange the values
// within each aligned row of eight lanes without routing through LDS.
template<bool Verify>
__device__ __forceinline__ float skinny_row_sum(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
    static_assert(kRowLanes == 8);
    if constexpr (Verify) {
        x += __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(x), dpp8_xor(4)));
        x += __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(x), dpp8_xor(2)));
        return x + __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(x), dpp8_xor(1)));
    }
#endif
    return tile_sum(x);
}

__device__ __forceinline__ float unpack_code(std::uint32_t word, int byte, unsigned signs, int key) {
    const int low = (word >> (8 * byte)) & 0xffu;
    return float(low - int(((signs >> key) & 1u) << 8));
}

// Four consecutive wave partials for a column are contiguous. Swizzling
// the column makes the eight writer lanes use different LDS banks.
__device__ __forceinline__ int partial_column(int column) {
    return column ^ (column / kTileKeys);
}

// Shared storage is reused across factors and commits.
struct CommitTile {
    PackedHeadHeader header;
    float u[kMaxRank][kHeadDim];
    float v[kMaxRank][kHeadDim];
    float vec[kHeadDim];
    float norms[kHeadDim];
    alignas(16) float partial[kStateThreads / (32 * 4)][kHeadDim][4];
    int start;
};

// Select the highest finite norm, then the lowest row on ties.
__device__ __forceinline__ void commit_start(CommitTile& t) {
    const unsigned row = threadIdx.x;
    auto score = [&](unsigned j) {
        return (static_cast<unsigned long long>(__float_as_uint(t.norms[j])) << 32) | (kHeadDim - 1 - j);
    };
    if (row < 32) {
        auto best = score(row);
        for (unsigned j = row + 32; j < kHeadDim; j += 32) {
            const auto candidate = score(j);
            if (candidate > best) best = candidate;
        }
#pragma unroll
        for (int off = 16; off; off /= 2) {
            const auto candidate = leap_shfl_xor32_u64(best, off);
            if (candidate > best) best = candidate;
        }
        if (row == 0) t.start = (best >> 32) ? kHeadDim - 1 - int(std::uint32_t(best)) : -1;
    }
}

template <bool Resume>
__device__ __forceinline__ void commit_window(PackedHead* ph, float (&c)[kTileKeys],
                                               int rank, CommitTile& t) {
    // All waves must finish consuming the old bank before it can be overwritten.
    __syncthreads();
    constexpr int lanes = kRowLanes;
    const int tid = threadIdx.x;
    const int j = tid / lanes, g = tid % lanes, i0 = g * kTileKeys;
    constexpr int groups = kTileKeys / kGroupDim;

    for (int r = 0; r < rank; ++r) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) ss = fmaf(c[i], c[i], ss);
        ss = tile_sum<lanes>(ss);
        if (g == 0) t.norms[j] = isfinite(ss) && ss > 1e-24f ? ss : 0.0f;
        __syncthreads();
        commit_start(t);
        __syncthreads();
        if (t.start < 0) {
            if (tid < kHeadDim) t.u[r][tid] = t.v[r][tid] = 0.0f;
            continue;
        }
        const float inv = rsqrtf(t.norms[t.start]);
        if (j == t.start) {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) t.vec[i0 + i] = c[i] * inv;
        }
        __syncthreads();
        // RᵀR / max_row_norm² has spectral radius in [1,128]. Scaling
        // each transpose product this way avoids overflow before the final
        // normalization. Refine both dominant and weaker factors before
        // quantizing the residual from an arbitrary FP32 input.
        for (int iter = 0; iter < 3; ++iter) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i)
                dot = fmaf(isfinite(c[i]) ? c[i] : 0.0f, t.vec[i0 + i], dot);
            dot = tile_sum<lanes>(dot) * inv;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                float v = isfinite(c[i]) ? dot * (c[i] * inv) : 0.0f;
                if (LEAP_WARP_SIZE == 32 && lanes == 8) {
                    v += leap_shfl_xor32(v, 8);
                    v += leap_shfl_xor32(v, 16);
                } else {
                    for (int off = lanes; off < LEAP_WARP_SIZE; off *= 2)
                        v += __shfl_xor(v, off, LEAP_WARP_SIZE);
                }
                if ((tid & (LEAP_WARP_SIZE - 1)) < lanes)
                    t.partial[tid / (LEAP_WARP_SIZE * 4)][partial_column(i0 + i)][(tid / LEAP_WARP_SIZE) % 4] = v;
            }
            __syncthreads();
            if (tid < kHeadDim) {
                // Keep the original f32 summation order for the codec.
                const int column = partial_column(tid);
                float sum = 0.0f;
                for (int wave = 0; wave < kStateThreads / (LEAP_WARP_SIZE * 4); ++wave) {
                    float4 p;
                    __builtin_memcpy(&p, t.partial[wave][column], sizeof(p));
                    sum += p.x;
                    sum += p.y;
                    sum += p.z;
                    sum += p.w;
                }
                t.vec[tid] = sum;
            }
            __syncthreads();
        }
        if (tid < kHeadDim) {
            float v = t.vec[tid] * t.vec[tid];
            if (LEAP_WARP_SIZE == 32) {
                v += leap_shfl_xor32(v, 16);
                v += leap_shfl_xor32(v, 8);
                v += leap_shfl_xor32(v, 4);
                v += leap_shfl_xor32(v, 2);
                v += leap_shfl_xor32(v, 1);
            } else {
                for (int off = LEAP_WARP_SIZE / 2; off; off /= 2) v += __shfl_xor(v, off, LEAP_WARP_SIZE);
            }
            if (tid % LEAP_WARP_SIZE == 0) t.norms[tid / LEAP_WARP_SIZE] = v;
        }
        __syncthreads();
        if (tid < kHeadDim) {
            float sum = 0.0f;
            for (int i = 0; i < kHeadDim / LEAP_WARP_SIZE; ++i) sum += t.norms[i];
            t.vec[tid] *= sum > 1e-24f && isfinite(sum) ? rsqrtf(sum) : 0.0f;
        }
        __syncthreads();
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i)
            dot = fmaf(isfinite(c[i]) ? c[i] : 0.0f, t.vec[i0 + i], dot);
        const float projected = tile_sum<lanes>(dot);
        const float u = isfinite(projected) ? projected : 0.0f;
        if (g == 0) t.u[r][j] = u;
        if (tid < kHeadDim) t.v[r][tid] = t.vec[tid];
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(-u, t.vec[i0 + i], c[i]);
        // t.vec is reused for the next factor; all lanes must finish reading.
        __syncthreads();
    }
    // Degenerate factors can skip the barriers at the end of the loop.
    // Publish their zero factors before any wave reconstructs the tile.
    __syncthreads();

    // Reduce each slice independently so prefill and journal commits use the
    // same scale geometry. Non-finite elements only poison their own groups.
    // Reuse t.partial storage after reduction to save 4 KiB SMEM (fits 28 KiB mp_21).
    static_assert(sizeof(t.partial) >= 2 * sizeof(float) * kDecodeSlices * kHeadDim);
    auto* smooth = reinterpret_cast<float (*)[kHeadDim]>(&t.partial[0][0][0]);
    auto* inv_smooth = reinterpret_cast<float (*)[kHeadDim]>(&t.partial[1][0][0]);
    const int slice = j / kDecodeRows;
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) {
        float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
        a += leap_shfl_xor32(a, 8);
        a += leap_shfl_xor32(a, 16);
        if (tid % 32 < kRowLanes) t.partial[tid / 128][i0 + i][(tid / 32) % 4] = a;
    }
    __syncthreads();
    float smooth_val = 0.0f, inv_smooth_val = 0.0f;
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += t.partial[2 * s + w / 4][i][w % 4];
        const auto bits = dev_bits_half(sqrtf(sum / kDecodeRows + 1e-12f));
        ph->smooth[s][i] = bits;
        smooth_val = dev_half_bits(bits);
        inv_smooth_val = 1.0f / smooth_val;
    }
    __syncthreads();
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        smooth[s][i] = smooth_val;
        inv_smooth[s][i] = inv_smooth_val;
    }
    __syncthreads();

    std::uint16_t sign = 0u;
    auto* codes = ph->residual[j] + i0;
    auto* scales = ph->group_scale[j] + g * groups;
#pragma unroll
    for (int group = 0; group < groups; ++group) {
        float amax = 0.0f;
        bool finite = true;
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
            c[i] *= inv_smooth[slice][i0 + i];
            const float x = c[i];
            finite &= isfinite(x);
            amax = fmaxf(amax, fabsf(x));
        }
        // Fit the scalar to the initial absmax codes before rounding it to
        // FP16. This minimizes squared reconstruction error for those codes.
        float step = amax > 0.0f ? amax / 255.0f : 1.0f;
        if (finite && amax > 0.0f) {
            float xq = 0.0f, qq = 0.0f;
            const float inv = 1.0f / step;
#pragma unroll
            for (int b = 0; b < kGroupDim; ++b) {
                const float x = c[group * kGroupDim + b];
                const float q = rintf(x * inv);
                xq = fmaf(x, q, xq);
                qq = fmaf(q, q, qq);
            }
            step = xq / qq;
        }
        std::uint16_t bits = finite ? dev_bits_half(step) : kHalfNanBits;
        if (bits == 0u) bits = 1u;  // Preserve representable tiny residuals (K-012).
        const float sc = dev_half_bits(bits);
        const float inv = __fdividef(1.0f, sc);
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
            const int q = finite ? int(fminf(255.0f, fmaxf(-255.0f, rintf(c[i] * inv)))) : 0;
            codes[i] = static_cast<std::uint8_t>(q);
            sign |= std::uint16_t(q < 0) << i;
            if constexpr (Resume) c[i] = (sc * float(q)) * smooth[slice][i0 + i];
        }
        scales[group] = bits;
    }
    ph->residual_sign[j][g] = sign;
    for (int r = 0; r < rank; ++r) {
        if (tid < kHeadDim) {
            ph->comp_u[r][tid] = t.u[r][tid];
            ph->comp_v[r][tid] = t.v[r][tid];
        }
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            if constexpr (Resume) c[i] = fmaf(t.u[r][j], t.v[r][i0 + i], c[i]);
        }
    }
    if (tid < kHeadDim) {
        for (int r = rank; r < kMaxRank; ++r) ph->comp_u[r][tid] = ph->comp_v[r][tid] = 0.0f;
    }
    if (tid == 0) ph->hdr.rank = static_cast<std::uint32_t>(rank);
    // A following commit may reuse journal[0] and the shared factor tile.
    __syncthreads();
}

__device__ __forceinline__ void update_tile(float (&c)[kTileKeys], const float* k, float dc, float d) {
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(k[i], d, dc * c[i]);
}

// All threads in a head agree on whether a blank header needs this scan.
__device__ __forceinline__ bool zero_slot(const float* slot) {
    const auto* words = reinterpret_cast<const std::uint32_t*>(slot);
    bool nz = false;
    for (int i = threadIdx.x; i < int(kPackedHeadFloats); i += blockDim.x) nz |= words[i] != 0u;
    return !__syncthreads_or(nz);
}

__device__ __forceinline__ uint4 load_codes(const std::uint8_t* src) {
    if ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0)
        return *reinterpret_cast<const uint4*>(src);
    uint4 codes;
    __builtin_memcpy(&codes, src, sizeof(codes));
    return codes;
}

template <bool VectorJournal = false>
__device__ __forceinline__ void load_boundary(const PackedHead* ph, float (&c)[kTileKeys],
                                            int rank, int m, int j) {
    const int i0 = threadIdx.x % kRowLanes * kTileKeys;
    const uint4 bytes = load_codes(ph->residual[j] + i0);
    const unsigned sign = ph->residual_sign[j][i0 / kTileKeys];
    std::uint64_t halves;
    __builtin_memcpy(&halves, ph->group_scale[j] + i0 / kGroupDim, sizeof(halves));
    const std::uint32_t words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
    uint4 factors[2];
    __builtin_memcpy(&factors, ph->smooth[j / kDecodeRows] + i0, sizeof(factors));
    const std::uint32_t smooth[] = {factors[0].x, factors[0].y, factors[0].z, factors[0].w,
                                   factors[1].x, factors[1].y, factors[1].z, factors[1].w};
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) {
        const float sc = dev_half_bits(std::uint16_t(halves >> (16 * (i / kGroupDim))));
        const float ci = dev_half_bits(std::uint16_t(smooth[i / 2] >> (16 * (i % 2))));
        c[i] = (sc * unpack_code(words[i / 4], i % 4, sign, i)) * ci;
    }
    for (int r = 0; r < rank; ++r) {
        const float u = ph->comp_u[r][j];
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(u, ph->comp_v[r][i0 + i], c[i]);
    }
    for (int r = 0; r < m; ++r) {
        const auto& entry = ph->journal[r];
        const float d = dev_half_bits(entry.d[j]);
        const float dc = ph->decay[r];
        if constexpr (VectorJournal) {
            uint4 v[2];
            __builtin_memcpy(v, entry.k + i0, sizeof(v));
            const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i)
                c[i] = fmaf(dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2)))), d, dc * c[i]);
        } else {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i)
                c[i] = fmaf(dev_half_bits(entry.k[i0 + i]), d, dc * c[i]);
        }
    }
}

template <bool Resume, int Unroll = 2, int TileKeys = kTileKeys>
__device__ __forceinline__ std::uint16_t leap_quantize_slice(PackedHead* ph, float (&c)[TileKeys],
                                                   const float* inv, const float* smooth, int j, int i0) {
    std::uint16_t sign = 0u;
#pragma unroll Unroll
    for (int group = 0; group < TileKeys / kGroupDim; ++group) {
        float amax = 0.0f;
        bool finite = true;
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
            c[i] *= inv[i0 + i];
            finite &= isfinite(c[i]);
            amax = fmaxf(amax, fabsf(c[i]));
        }
        auto bits = finite ? dev_bits_half(amax > 0.0f ? amax / 255.0f : 1.0f) : kHalfNanBits;
        if (bits == 0u) bits = 1u;
        const float scale = dev_half_bits(bits);
        const float inv_scale = __fdividef(1.0f, scale);
        std::uint32_t codes = 0u;
#pragma unroll
        for (int b = 0; b < kGroupDim; ++b) {
            const int i = group * kGroupDim + b;
#if defined(__MUSA_BUILD__)
            const auto code = finite ? __float2int_rn(fminf(255.0f, fmaxf(-255.0f, c[i] * inv_scale))) : 0;
#else
            const auto code = finite ? int(fminf(255.0f, fmaxf(-255.0f, rintf(c[i] * inv_scale)))) : 0;
#endif
            codes |= (static_cast<std::uint32_t>(code) & 0xffu) << (b * 8);
            sign |= std::uint16_t(code < 0) << i;
            if constexpr (Resume) c[i] = (scale * float(code)) * smooth[i0 + i];
        }
        __builtin_memcpy(ph->residual[j] + i0 + group * kGroupDim, &codes, sizeof(codes));
        ph->group_scale[j][i0 / kGroupDim + group] = bits;
    }
    if constexpr (TileKeys == kTileKeys) ph->residual_sign[j][i0 / kTileKeys] = sign;
    return sign;
}

// The sequential verification walk uses the same slice-local codec as skinny
// decode. All output rows have a resident tile, but each group of 32 rows
// uses its own Eq.7 reduction. Shared conversion from arbitrary FP32 still
// uses the head-wide power fit.
__device__ __forceinline__ void leap_commit_recent(PackedHead* ph, float (&c)[kTileKeys],
    const float* k, float d, float dc, int m, int rank, CommitTile& tile, bool resume) {
    constexpr int rows = kDecodeRows;
    const int tid = threadIdx.x, lane = tid % kRowLanes, i0 = lane * kTileKeys;
    const int j = tid / kRowLanes, slice = j / rows;
    const int recent = min(rank, m + 1);
    // Capture older factors and journal rows before overwriting any of them.
    __syncthreads();
    for (int r = 0; r < recent; ++r) {
        const int at = m - recent + 1 + r;
        float weight = at == m ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) weight *= ph->decay[i];
        const float u = weight * (at == m ? d : dev_half_bits(ph->journal[at].d[j]));
        if (lane == 0) tile.u[r][j] = u;
        if (tid < kHeadDim) tile.v[r][tid] = at == m ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
    }
    __syncthreads();
    for (int r = 0; r < recent; ++r) {
        const float u = tile.u[r][j];
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(-u, tile.v[r][i0 + i], c[i]);
    }
    static_assert(sizeof(tile.partial) >= 2 * sizeof(float) * kDecodeSlices * kHeadDim);
    auto* smooth = reinterpret_cast<float (*)[kHeadDim]>(&tile.partial[0][0][0]);
    auto* inv = reinterpret_cast<float (*)[kHeadDim]>(&tile.partial[1][0][0]);
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) {
        float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
        a += leap_shfl_xor32(a, 8);
        a += leap_shfl_xor32(a, 16);
        if (tid % 32 < kRowLanes) tile.partial[tid / 128][i0 + i][(tid / 32) % 4] = a;
    }
    __syncthreads();
    float smooth_val = 0.0f, inv_val = 0.0f;
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += tile.partial[2 * s + w / 4][i][w % 4];
        const auto bits = dev_bits_half(sqrtf(sum / rows + 1e-12f));
        ph->smooth[s][i] = bits;
        smooth_val = dev_half_bits(bits);
        inv_val = 1.0f / smooth_val;
    }
    __syncthreads();
    if (tid < kDecodeSlices * kHeadDim) {
        const int s = tid / kHeadDim, i = tid % kHeadDim;
        smooth[s][i] = smooth_val;
        inv[s][i] = inv_val;
    }
    __syncthreads();
    if (resume) leap_quantize_slice<true>(ph, c, inv[slice], smooth[slice], j, i0);
    else leap_quantize_slice<false>(ph, c, inv[slice], nullptr, j, i0);
    for (int r = 0; r < recent; ++r) {
        if (tid < kHeadDim) { ph->comp_u[r][tid] = tile.u[r][tid]; ph->comp_v[r][tid] = tile.v[r][tid]; }
        if (resume) {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) c[i] = fmaf(tile.u[r][j], tile.v[r][i0 + i], c[i]);
        }
    }
    if (tid < kHeadDim) for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][tid] = ph->comp_v[r][tid] = 0.0f;
    if (tid == 0) ph->hdr.rank = recent;
    __syncthreads();
}

// One deferred draft record. A boundary retains its FP32 delta; otherwise
// the record holds the same half-rounded delta as a live journal append.
struct alignas(16) VerifyHead {
    float k[kHeadDim];
    float d[kHeadDim];
    float decay;
    unsigned anchor_count;
};
static_assert(sizeof(VerifyHead) == 1040);

// A virtual journal extends the live prefix with staged drafts. The base
// may be zero just after a virtual boundary, when no live entries apply.
struct ChainJournal {
    const VerifyHead* first;
    std::size_t stride;  // in floats
    int base;

    __device__ const VerifyHead& at(int entry) const {
        return *reinterpret_cast<const VerifyHead*>(reinterpret_cast<const float*>(first) +
                                                    (entry - base) * stride);
    }
    __device__ float key(const PackedHead* ph, int entry, int i) const {
        if (entry < base) return dev_half_bits(ph->journal[entry].k[i]);
        return dev_half_bits(dev_bits_half(at(entry).k[i]));
    }
    __device__ float delta(const PackedHead* ph, int entry, int row) const {
        return entry < base ? dev_half_bits(ph->journal[entry].d[row]) : at(entry).d[row];
    }
    __device__ float decay(const PackedHead* ph, int entry) const {
        return entry < base ? ph->decay[entry] : at(entry).decay;
    }
};

__device__ __forceinline__ void leap_gdn_finish_output(float value, float* row,
    const float* z, const float* norm, float eps, float* lds, bool output_sigmoid,
    LeapQ8Block* row_q8 = nullptr) {
    const int tid = threadIdx.x;
    if (tid % kRowLanes == 0) lds[tid / kRowLanes] = value;
    __syncthreads();
    float o = 0.0f;
    if (tid < kHeadDim) {
        o = lds[tid];
        const float sq = tile_sum<32>(o * o);
        if (tid % 32 == 0) lds[kHeadDim + tid / 32] = sq;
    }
    __syncthreads();
    if (tid < kHeadDim) {
        const float sq = (lds[kHeadDim] + lds[kHeadDim + 2]) + (lds[kHeadDim + 1] + lds[kHeadDim + 3]);
        const float gate = z[tid];
        const float val = o / sqrtf(sq / float(kHeadDim) + eps) * norm[tid] * dev_output_gate(gate, output_sigmoid);
        row[tid] = val;
        if (row_q8) leap_q8_put(row_q8, tid, val);
    }
    __syncthreads();
}

template <bool Batched = false, bool Verify = false>
__device__ __forceinline__ void leap_gdn_state_head_body(const float* __restrict__ qkv,
                                         const float* __restrict__ decay,
                                         const float* __restrict__ share,
                                         float* __restrict__ s_layer,
                                         float* __restrict__ out,
                                         int h, int n_head, int k_heads, int rows,
                                         float* __restrict__ snap, std::size_t stride, unsigned snaps,
                                         int window, int target_rank, CommitTile& tile,
                                         const float* z = nullptr, const float* o_norm = nullptr,
                                         float eps = 0.0f, VerifyHead* draft = nullptr,
                                         bool output_sigmoid = false,
                                         LeapQ8Block* __restrict__ out_q8 = nullptr,
                                         std::size_t z_stride = 0) {
    __shared__ float output_tile[Batched ? kHeadDim + 4 : 1];
    constexpr int lanes = kRowLanes, tile_keys = kTileKeys;
    const int tid = threadIdx.x;
    const int j = tid / lanes, g = tid % lanes, i0 = g * tile_keys;
    const std::size_t keys = std::size_t(kHeadDim) * k_heads;
    const std::size_t inner = std::size_t(kHeadDim) * n_head;
    const std::size_t row_n = 2 * keys + inner;
    float* slot = s_layer + std::size_t(h) * kPackedHeadFloats;
    auto* ph = reinterpret_cast<PackedHead*>(slot);

    if (tid == 0) tile.header = ph->hdr;
    __syncthreads();
    const PackedHeadHeader header = tile.header;
    const bool fresh = header.magic != kPackMagic;
    bool invalid = false;
    if (fresh) {
        invalid = !zero_slot(slot);
    } else {
        invalid = header.j_count >= kMaxWindow || header.rank > kMaxRank;
    }
    if (invalid) {
        if (g == 0) for (int row = 0; row < rows; ++row) {
            const std::size_t at = std::size_t(row) * inner + std::size_t(h) * kHeadDim;
            out[at + j] = __int_as_float(0x7fc00000);
            if (out_q8) poison_q8_elem(out_q8 + at / 32, j);
        }
        return;
    }

    int m = fresh ? 0 : int(header.j_count);
    const int rank = fresh ? target_rank : int(header.rank);
    float c[tile_keys]{};
    if (fresh) {
        if (tid == 0) { ph->hdr.magic = kPackMagic; ph->hdr.rank = rank; }
        if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
#pragma unroll
        for (int group = 0; group < tile_keys / kGroupDim; ++group)
            ph->group_scale[j][i0 / kGroupDim + group] = dev_bits_half(1.0f);
    } else {
        load_boundary<Batched>(ph, c, rank, m, j);
        if (m >= window) {
            commit_window<true>(ph, c, target_rank, tile);
            m = 0;
        }
    }

    const int hk = h % k_heads;
    for (int row = 0; row < rows; ++row) {
        const float* x = qkv + std::size_t(row) * row_n;
        const float* q = x + hk * kHeadDim + i0;
        const float* k = q + keys;
        const float v = x[2 * keys + h * kHeadDim + j];
        const float dc = decay[std::size_t(row) * n_head + h];
        const float be = share[std::size_t(row) * n_head + h];
        float sk = 0.0f;
#pragma unroll
        for (int i = 0; i < tile_keys; ++i) sk = fmaf(dc * c[i], k[i], sk);
        const bool boundary = m + 1 == window;
        const float raw_delta = (v - tile_sum<lanes>(sk)) * be;
        const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
        const float d = boundary ? raw_delta : dev_half_bits(half_delta);
#pragma unroll
        for (int i = 0; i < tile_keys; ++i) {
            const float key = boundary ? k[i] : dev_half_bits(dev_bits_half(k[i]));
            c[i] = fmaf(key, d, dc * c[i]);
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < tile_keys; ++i) o = fmaf(c[i], q[i], o);
        o = tile_sum<lanes>(o);

        const std::size_t at = std::size_t(row) * inner + h * kHeadDim;
        const std::size_t z_at = std::size_t(row) * (z_stride ? z_stride : inner) + h * kHeadDim;
        if constexpr (Batched)
            leap_gdn_finish_output(o, out + at, z + z_at, o_norm, eps, output_tile, output_sigmoid,
                out_q8 ? out_q8 + at / 32 : nullptr);
        else if (g == 0) out[at + j] = o;
        if constexpr (Verify) {
            if (row == 1) {
                if (g == 0) draft->d[j] = d;
                if (tid < kHeadDim) draft->k[tid] = x[keys + hk * kHeadDim + tid];
                if (tid == 0) draft->decay = dc;
                break;
            }
        }
        if (boundary) {
            // The resident tile already includes this row; there is no need
            // to publish a journal entry that the commit immediately retires.
            leap_commit_recent(ph, c, k - i0, d, dc, m, target_rank, tile, row + 1 < rows);
            m = 0;
        } else {
            auto& entry = ph->journal[m];
            if (g == 0) entry.d[j] = half_delta;
            if (tid < kHeadDim) entry.k[tid] = dev_bits_half(x[keys + hk * kHeadDim + tid]);
            if (tid == 0) ph->decay[m] = dc;
            // Later iterations and boundary commits consume journal rows written
            // by other warps; CTA-wide publication is required on CUDA.
            __syncthreads();
            ++m;
        }

        if constexpr (!Verify) if (float* mirror = leap_snap_of(snap, stride, snaps, row)) {
            if (tid == 0) ph->hdr.j_count = m;
            __syncthreads();
            auto* dst = reinterpret_cast<std::uint32_t*>(mirror + std::size_t(h) * kPackedHeadFloats);
            const auto* src = reinterpret_cast<const std::uint32_t*>(slot);
            for (int at = tid; at < int(kPackedHeadFloats); at += kStateThreads) dst[at] = src[at];
            __syncthreads();
        }
    }
    if (tid == 0) ph->hdr.j_count = m;
}

__global__ void __launch_bounds__(kStateThreads) leap_gdn_state_kernel(const float* __restrict__ qkv,
                                      const float* __restrict__ decay,
                                      const float* __restrict__ share,
                                      float* __restrict__ s,
                                      float* __restrict__ out,
                                      int n_head, int k_heads, int rows,
                                      float* __restrict__ snap, std::size_t stride, unsigned snaps,
                                      int window, int target_rank, bool output_sigmoid) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    __shared__ CommitTile tile;
    leap_gdn_state_head_body(qkv, decay, share, s, out, h, n_head, k_heads, rows,
                             snap, stride, snaps, window, target_rank, tile, nullptr, nullptr, 0.0f, nullptr,
                             output_sigmoid);
}

struct SliceResidual {
    uint4 codes;
    unsigned signs;
    uint2 scales;
};

__device__ __forceinline__ SliceResidual slice_residual(const PackedHead* ph, int row, int col) {
    uint2 scales;
    __builtin_memcpy(&scales, ph->group_scale[row] + col / kGroupDim, sizeof(scales));
    return {load_codes(ph->residual[row] + col), ph->residual_sign[row][col / kTileKeys], scales};
}

// Each slice writes disjoint value rows. A release/acquire arrival chain
// elects the last CTA to normalize the head and retire or publish its journal.
// No CTA waits for another CTA to become resident.
template <bool Verify = false, bool Chain = false, class Journal = ChainJournal>
__device__ __forceinline__ void leap_skinny_slice(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    PackedHead* ph, PackedHeadHeader header, float* __restrict__ out, int h, int k_heads, int window,
    float* boundary_delta, const std::uint16_t* anchor_key = nullptr, float anchor_decay = 0.0f,
    float* draft_delta = nullptr, const float (*committed_v)[kHeadDim] = nullptr,
    Journal* journal = nullptr, const SliceResidual* cached = nullptr) {
    __shared__ float factor_k[kMaxRank + kMaxWindow - 1], factor_q[kMaxRank + kMaxWindow - 1];
    __shared__ float decay_suffix[kMaxWindow];
    alignas(16) __shared__ float sq_key[kHeadDim];
    alignas(16) __shared__ float sk_key[kHeadDim];
    __shared__ float kq_sum;
    const int g = threadIdx.x % kRowLanes, i0 = g * kTileKeys;
    const int j = (blockIdx.x % kDecodeSlices) * (kDecodeThreads / kRowLanes) + threadIdx.x / kRowLanes;
    const int hk = h % k_heads;
    const float* q = qkv + hk * kHeadDim + i0;
    const float* k = q + k_heads * kHeadDim;
    const float dc = decay[h];
    // Project each right vector once per slice, rather than replaying every
    // journal entry for every value row of the dense tile.
    if (threadIdx.x < kHeadDim) {
        const int i = threadIdx.x;
        const auto smooth = [&] {
            if constexpr (Chain) return journal->smooth[i];
            else return ph->smooth[blockIdx.x % kDecodeSlices][i];
        }();
        const float ci = dev_half_bits(smooth);
        const int col = Verify ? (i % kTileKeys / kGroupDim * kRowLanes + i / kTileKeys) * kGroupDim + i % kGroupDim
                               : partial_column(i);
        sq_key[col] = ci * qkv[hk * kHeadDim + i];
        sk_key[col] = ci * qkv[(hk + k_heads) * kHeadDim + i];
    }
    const int r = threadIdx.x / kRowLanes;
    const int m = header.j_count, rank = header.rank;
#if defined(__MUSA_BUILD__)
    // Zero extra SMEM, zero extra barrier: single-thread suffix product avoids 4x __shfl_down.
    if (threadIdx.x == 0) {
        float acc_d = 1.0f;
        decay_suffix[m] = 1.0f;
        for (int i = m - 1; i >= 0; --i) {
            float di;
            if constexpr (Chain) di = journal->decay(ph, i);
            else di = ph->decay[i];
            if constexpr (Verify) if (anchor_key && i == m - 1) di = anchor_decay;
            acc_d *= di;
            decay_suffix[i] = acc_d;
        }
    }
#else
    if (threadIdx.x < 32 && m != 0) {
        const int lane = threadIdx.x;
        float x = 1.0f;
        if (lane < m) {
            if constexpr (Chain) x = journal->decay(ph, lane);
            else x = ph->decay[lane];
        }
        if constexpr (Verify) if (anchor_key && lane == m - 1) x = anchor_decay;
#pragma unroll
        for (int step = 1; step < kMaxWindow; step *= 2) {
            const float y = leap_shfl_down32(x, step);
            if (lane + step < 32) x *= y;
        }
        if (lane <= m) decay_suffix[lane] = x;
    } else if (threadIdx.x == 0) decay_suffix[0] = 1.0f;
#endif
    if (r < rank + m) {
        float sk = 0.0f, sq = 0.0f;
        if (r < rank) {
            const float* rhs = (Verify && committed_v ? committed_v[r] : ph->comp_v[r]) + i0;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                sk = fmaf(rhs[i], k[i], sk);
                sq = fmaf(rhs[i], q[i], sq);
            }
        } else {
            const auto* rhs = [&] {
                if constexpr (Chain) return journal->packed_key(ph, r - rank);
                else return Verify && anchor_key && r == rank + m - 1 ? anchor_key : ph->journal[r - rank].k;
            }();
            uint4 v[2];
            __builtin_memcpy(v, rhs + i0, sizeof(v));
            const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float val = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                sk = fmaf(val, k[i], sk);
                sq = fmaf(val, q[i], sq);
            }
        }
        sk = skinny_row_sum<Verify>(sk);
        sq = skinny_row_sum<Verify>(sq);
        if (g == 0) {
            factor_k[r] = sk;
            factor_q[r] = sq;
        }
    }
    const bool boundary = m + 1 == window;
    // Leave the first wave to project the earliest factors. The last
    // wave has no rank/journal work, even at the fullest live prefix.
    static_assert(kMaxRank + kMaxWindow - 1 < kDecodeRows - 32 / kRowLanes);
    if (r == (Verify ? kDecodeRows - 1 : 0)) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            const float key = boundary ? k[i] : dev_half_bits(dev_bits_half(k[i]));
            dot = fmaf(key, q[i], dot);
        }
        dot = skinny_row_sum<Verify>(dot);
        if (g == 0) kq_sum = dot;
    }
    SliceResidual residual;
    if constexpr (Chain) residual = slice_residual(ph, j, i0);
    else if constexpr (Verify) residual = *cached;
    else {
        residual.codes = load_codes(ph->residual[j] + i0);
        residual.signs = ph->residual_sign[j][g];
    }
    const std::uint32_t words[] = {residual.codes.x, residual.codes.y, residual.codes.z, residual.codes.w};
    __syncthreads();
    float sk = 0.0f, o = 0.0f;
    auto accumulate_group = [&](int group) {
        float skg = 0.0f, og = 0.0f;
        if constexpr (Verify) {
            // Eight lanes read adjacent 16-byte tiles; other rows in the
            // wave use the same addresses (LDS broadcast).
            const int col = (group * kRowLanes + g) * kGroupDim;
            alignas(16) float sk[4], sq[4];
            __builtin_memcpy(sk, sk_key + col, sizeof(sk));
            __builtin_memcpy(sq, sq_key + col, sizeof(sq));
#pragma unroll
            for (int i = 0; i < kGroupDim; ++i) {
                const float low = float((words[group] >> (8 * i)) & 0xffu);
                const float high = (residual.signs & (1u << (group * kGroupDim + i))) ? 256.0f : 0.0f;
                const float c = low - high;
                skg = fmaf(c, sk[i], skg);
                og = fmaf(c, sq[i], og);
            }
        } else {
#pragma unroll
            for (int i = group * kGroupDim; i < (group + 1) * kGroupDim; ++i) {
                const float c = unpack_code(words[i / 4], i % 4, residual.signs, i);
                const int col = partial_column(i0 + i);
                skg = fmaf(c, sk_key[col], skg);
                og = fmaf(c, sq_key[col], og);
            }
        }
        const auto scale_bits = [&] {
            if constexpr (!Verify) return ph->group_scale[j][i0 / kGroupDim + group];
            const unsigned scales = group < 2 ? residual.scales.x : residual.scales.y;
            return std::uint16_t(scales >> (16 * (group % 2)));
        }();
        const float scale = dev_half_bits(scale_bits);
        sk = fmaf(scale, skg, sk);
        o = fmaf(scale, og, o);
    };
#pragma unroll
    for (int group = 0; group < kTileKeys / kGroupDim; ++group) accumulate_group(group);
    sk *= decay_suffix[0];
    o *= decay_suffix[0];
    if (g < rank) {
        const float u = ph->comp_u[g][j] * decay_suffix[0];
        sk = fmaf(u, factor_k[g], sk);
        o = fmaf(u, factor_q[g], o);
    }
    const auto apply_delta = [&](int i) {
        const float d = Chain ? journal->delta(ph, i, j) : dev_half_bits(ph->journal[i].d[j]);
        const float dj = decay_suffix[i + 1] * d;
        sk = fmaf(dj, factor_k[rank + i], sk);
        o = fmaf(dj, factor_q[rank + i], o);
    };
    if constexpr (Verify) {
        static_assert(kMaxWindow <= 2 * kRowLanes);
        if (g < m) apply_delta(g);
        if (g + kRowLanes < m) apply_delta(g + kRowLanes);
    } else for (int i = g; i < m; i += kRowLanes) apply_delta(i);
    sk = skinny_row_sum<Verify>(sk);
    o = skinny_row_sum<Verify>(o);
    if (g == 0) {
        const float v = qkv[(2 * k_heads + h) * kHeadDim + j];
        const float projected = Verify ? fmaf(-dc, sk, v) : v - dc * sk;
        const float raw_delta = projected * share[h];
        const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
        const float d = boundary ? raw_delta : dev_half_bits(half_delta);
        out[h * kHeadDim + j] = fmaf(d, kq_sum, dc * o);
        if constexpr (Chain) {
            const int row = threadIdx.x / kRowLanes;
            if (draft_delta) draft_delta[j] = d;
            if (boundary) boundary_delta[row] = d;
            else {
                journal->deltas[m][row] = half_delta;
                if (!draft_delta) ph->journal[m].d[j] = half_delta;
            }
        } else if constexpr (Verify) {
            if (draft_delta) draft_delta[j] = d;
            else if (boundary) boundary_delta[threadIdx.x / kRowLanes] = d;
            else ph->journal[m].d[j] = half_delta;
        } else if (boundary) boundary_delta[threadIdx.x / kRowLanes] = d;
        else {
            ph->journal[m].d[j] = half_delta;
            ph->journal[m].k[j] = dev_bits_half(qkv[(hk + k_heads) * kHeadDim + j]);
        }
    }
}

// The recent key directions are already known at a journal boundary.
// Each CTA owns complete value rows, including their packed residuals.
template<bool Virtual = false, bool Verify = false>
__device__ __forceinline__ void leap_finish_slice(
    PackedHead* ph, const float* k, float dc, int m, int rank, int old_rank, const float* boundary_delta,
    const PackedHead* live = nullptr, const ChainJournal* journal = nullptr) {
    const PackedHead* src = Virtual ? live : ph;
    const int tid = threadIdx.x, lane = tid % kRowLanes, i0 = lane * kTileKeys;
    const int slice = blockIdx.x % kDecodeSlices;
    constexpr int rows = kDecodeThreads / kRowLanes;
    constexpr int subwarps = kDecodeThreads / 32;
    const int row = tid / kRowLanes, j = slice * rows + row;
    __shared__ float gain[kMaxRank];
    // Process kGroupDim=4 key columns per lane at a time (1,152 B vs 4,096 B) to halve
    // static SMEM on 28 KiB MP architectures while keeping deterministic subwarp sum order.
    __shared__ float smooth_part[kGroupDim][kRowLanes][subwarps + 1];
    __shared__ float inv[kHeadDim];
    float c[kTileKeys];
    load_boundary(src, c, old_rank, 0, j);
    // The latest updates are retained as factors, so do not reconstruct
    // those outer products only to subtract them again.
    const int recent = min(rank, m + 1);
    const int replay = min(m, m + 1 - recent);
    for (int r = 0; r < replay; ++r) {
        const float delta = Virtual ? journal->delta(src, r, j) : dev_half_bits(src->journal[r].d[j]);
        const float a = Virtual ? journal->decay(src, r) : src->decay[r];
        if constexpr (Verify) {
            alignas(16) std::uint32_t pair[kTileKeys / 2];
            __builtin_memcpy(pair, src->journal[r].k + i0, sizeof(pair));
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float key = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                c[i] = fmaf(key, delta, a * c[i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float key = Virtual ? journal->key(src, r, i0 + i) : dev_half_bits(src->journal[r].k[i0 + i]);
                c[i] = fmaf(key, delta, a * c[i]);
            }
        }
    }
    float tail = dc;
    for (int r = replay; r < m; ++r) tail *= Virtual ? journal->decay(src, r) : src->decay[r];
    const float d = boundary_delta[row];
    if (recent == 0) update_tile(c, k + i0, dc, d);
    else
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] *= tail;
    if (tid < recent) {
        const int at = m - recent + 1 + tid;
        float w = at == m ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) w *= Virtual ? journal->decay(src, i) : src->decay[i];
        gain[tid] = w;
    }
    __syncthreads();
    for (int r = 0; r < recent; ++r) {
        const int at = m - recent + 1 + r;
        const float u = gain[r] * (at == m ? d : Virtual ? journal->delta(src, at, j) :
                                                            dev_half_bits(src->journal[at].d[j]));
        if (lane == 0) ph->comp_u[r][j] = u;
    }
    if (lane == 0) for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
    static_assert(kTileKeys % kGroupDim == 0 && kGroupDim * kRowLanes == 32);
    for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
        for (int gi = 0; gi < kGroupDim; ++gi) {
            const int i = g_batch * kGroupDim + gi;
            float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
            a += leap_shfl_xor32(a, 8);
            a += leap_shfl_xor32(a, 16);
            if (tid % 32 < kRowLanes)
                smooth_part[gi][lane][tid / 32] = a;
        }
        __syncthreads();
        if (tid < kGroupDim * kRowLanes) {
            const int gi = tid / kRowLanes;
            const int ln = tid % kRowLanes;
            const int col = ln * kTileKeys + g_batch * kGroupDim + gi;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < subwarps; ++w) sum += smooth_part[gi][ln][w];
            const auto bits = dev_bits_half(sqrtf(sum / rows + 1e-12f));
            ph->smooth[slice][col] = bits;
            inv[col] = 1.0f / dev_half_bits(bits);
        }
        __syncthreads();
    }
    leap_quantize_slice<false>(ph, c, inv, nullptr, j, i0);
}

// Fuse Q/K normalization and gates; only exceptional heads need repair.
// Keeping repair here avoids pulling the dense codec into the skinny kernel.
template <int Threads>
__global__ void __launch_bounds__(Threads) leap_gdn_prepare_heads(
    float* state, float* qkv, float* alpha, float* beta, const float* dt, const float* a,
    int heads, int keys, int window, int rank, float eps) {
    const int h = blockIdx.x, tid = threadIdx.x;
    if (h < keys) {
        __shared__ float qsum[4], ksum[4];
        float q = 0.0f, k = 0.0f;
        if (tid < kHeadDim) {
            q = qkv[h * kHeadDim + tid];
            k = qkv[(h + keys) * kHeadDim + tid];
            const float qs = tile_sum<32>(q * q), ks = tile_sum<32>(k * k);
            if (tid % 32 == 0) { qsum[tid / 32] = qs; ksum[tid / 32] = ks; }
        }
        __syncthreads();
        if (tid < kHeadDim) {
            const float qs = (qsum[0] + qsum[2]) + (qsum[1] + qsum[3]);
            const float ks = (ksum[0] + ksum[2]) + (ksum[1] + ksum[3]);
            qkv[h * kHeadDim + tid] = q / sqrtf(qs + eps) * (1.0f / sqrtf(float(kHeadDim)));
            qkv[(h + keys) * kHeadDim + tid] = k / sqrtf(ks + eps);
        }
    }
    if (h >= heads) return;
    if (tid == 0) leap_gdn_gate(alpha, beta, dt, a, h, h);
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic == kPackMagic) {
        if constexpr (Threads == kHeadDim) return;
        // No repair is needed for either a ready head or an invalid header.
        // Invalid headers are poisoned by the readout without touching their slots.
        if (header.j_count < static_cast<unsigned>(window) || header.j_count >= kMaxWindow ||
            header.rank > kMaxRank) return;
    }
    if (header.magic != kPackMagic) {
        if (!zero_slot(reinterpret_cast<const float*>(ph))) return;
        if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
        if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
        for (int i = tid; i < kHeadDim * kGroupsPerRow; i += Threads)
            ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
    } else if constexpr (Threads == kStateThreads) {
        __shared__ CommitTile tile;
        float c[kTileKeys];
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
        commit_window<false>(ph, c, rank, tile);
        if (tid == 0) ph->hdr.j_count = 0;
    }
}

__device__ __forceinline__ void leap_gdn_skinny_body(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8) {
    const int h = blockIdx.x / kDecodeSlices, tid = threadIdx.x;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = header.magic == kPackMagic && header.j_count < static_cast<unsigned>(window) &&
                       header.rank <= kMaxRank;
    if (!ready) {
        const int slice = blockIdx.x % kDecodeSlices;
        constexpr int slice_elems = kHeadDim / kDecodeSlices;
        if (tid < slice_elems) {
            const int col = slice * slice_elems + tid;
            out[h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), col);
            }
        }
        return;
    }
    const bool boundary = header.j_count + 1 == static_cast<unsigned>(window);
    __shared__ float boundary_delta[kDecodeRows];
    leap_skinny_slice(qkv, decay, share, ph, header, out, h, k_heads, window, boundary_delta);
    if (boundary) {
        __syncthreads();
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        leap_finish_slice(ph, k, decay[h], header.j_count, rank, header.rank, boundary_delta);
    }

    __shared__ bool last;
    __syncthreads();
    if (tid == 0)
#if defined(__CUDACC__)
        last = leap_arrive(&ph->arrivals) ==
#else
        last = __hip_atomic_fetch_add(&ph->arrivals, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
#endif
               kDecodeSlices - 1;
    __syncthreads();
    if (!last) return;
    // The next stream operation, including SAVE/RESTORE, sees a zero counter.
    if (tid == 0) ph->arrivals = 0;

    if (boundary) {
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        const int m = header.j_count;
        const int recent = min(rank, m + 1);
        if (tid < kHeadDim) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        }
        if (tid == 0) {
            ph->hdr.j_count = 0;
            ph->hdr.rank = recent;
        }
    } else if (tid == 0) {
        ph->decay[header.j_count] = decay[h];
        ph->hdr.j_count = header.j_count + 1;
    }
    __shared__ float parts[4];
    const int at = h * kHeadDim + tid;
    float o = 0.0f;
    if (tid < kHeadDim) {
        o = out[at];
        const float square = tile_sum<32>(o * o);
        if (tid % 32 == 0) parts[tid / 32] = square;
    }
    __syncthreads();
    if (tid < kHeadDim) {
        const float sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
        const float gate = z[at];
        const float val = o / sqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(gate, output_sigmoid);
        out[at] = val;
        if (out_q8) leap_q8_put(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid, val);
    }
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr) {
    leap_gdn_skinny_body(qkv, decay, share, state, out, k_heads, window, rank,
                         z, o_norm, eps, output_sigmoid, out_q8);
}

__global__ void __launch_bounds__(kHeadDim) leap_gdn_prepare_seqs_heads(
    const SeqBatch seqs, float* __restrict__ qkv, int k_heads, std::size_t row_n, float norm_eps,
    float* __restrict__ alpha, float* __restrict__ beta, const float* __restrict__ dt,
    const float* __restrict__ a, int heads, int rank) {
    const int h = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
    if (seq >= seqs.n) return;
    const std::size_t row = static_cast<std::size_t>(seqs.first[seq]);
    if (h < k_heads) {
        __shared__ float part[4];
        float* x = qkv + row * row_n;
        float* qp = x + std::size_t(h) * kHeadDim + tid;
        float* kp = x + std::size_t(kHeadDim) * k_heads + std::size_t(h) * kHeadDim + tid;
        const float q = *qp;
        const float k = *kp;
        const float qs = block_sum_128(q * q, part);
        const float ks = block_sum_128(k * k, part);
        *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
        *kp = k / sqrtf(ks + norm_eps);
    }
    if (h >= heads) return;
    if (tid == 0) leap_gdn_gate(alpha, beta, dt, a, h, row * heads + h);
    auto* ph = reinterpret_cast<PackedHead*>(seqs.state[seq] + std::size_t(h) * kPackedHeadFloats);
    if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
        if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
        for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
        for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
            ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
    }
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_seqs_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    const SeqBatch seqs, float* __restrict__ out, int n_head, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, std::size_t z_stride = 0) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    const std::size_t zs = z_stride ? z_stride : d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_gdn_skinny_body(
        qkv + row0 * row_n, decay + row0 * n_head, share + row0 * n_head,
        seqs.state[seq], out + row0 * d_inner, k_heads, window, rank,
        z + row0 * zs, o_norm, eps, output_sigmoid, q8);
}

#if defined(__MUSA_BUILD__)
// MUSA mp_21 two-phase skinny decode eliminates per-CTA double __threadfence() + atomic
// arrival contention by relying on the implicit stream-ordered kernel boundary between
// disjoint slice updates (Phase 1) and header/RMSNorm/Q8_1 completion (Phase 2).
__device__ __forceinline__ void leap_gdn_skinny_slice_only_body(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    void* __restrict__ out_q8) {
    const int h = blockIdx.x / kDecodeSlices, tid = threadIdx.x;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = header.magic == kPackMagic && header.j_count < static_cast<unsigned>(window) &&
                       header.rank <= kMaxRank;
    if (!ready) {
        const int slice = blockIdx.x % kDecodeSlices;
        constexpr int slice_elems = kHeadDim / kDecodeSlices;
        if (tid < slice_elems) {
            const int col = slice * slice_elems + tid;
            out[h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), col);
            }
        }
        return;
    }
    const bool boundary = header.j_count + 1 == static_cast<unsigned>(window);
    __shared__ float boundary_delta[kDecodeRows];
    leap_skinny_slice(qkv, decay, share, ph, header, out, h, k_heads, window, boundary_delta);
    if (boundary) {
        __syncthreads();
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        leap_finish_slice(ph, k, decay[h], header.j_count, rank, header.rank, boundary_delta);
    }
}

__device__ __forceinline__ void leap_gdn_skinny_finish_only_body(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8) {
    const int h = blockIdx.x, tid = threadIdx.x;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = header.magic == kPackMagic && header.j_count < static_cast<unsigned>(window) &&
                       header.rank <= kMaxRank;
    if (!ready) return;  // Phase 1 already poisoned out & out_q8 without touching corrupt slot.
    const bool boundary = header.j_count + 1 == static_cast<unsigned>(window);
    if (boundary) {
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        const int m = header.j_count;
        const int recent = min(rank, m + 1);
        for (int r = 0; r < recent; ++r) {
            const int at = m - recent + 1 + r;
            ph->comp_v[r][tid] = at == m ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
        }
        for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        if (tid == 0) {
            ph->hdr.j_count = 0;
            ph->hdr.rank = recent;
        }
    } else if (tid == 0) {
        ph->decay[header.j_count] = decay[h];
        ph->hdr.j_count = header.j_count + 1;
    }
    __shared__ float parts[4];
    const int at = h * kHeadDim + tid;
    const float o = out[at];
#if defined(__MUSA_BUILD__)
    const float sum = block_sum_128(o * o, parts);
    const float gate = z[at];
    const float val = o / sqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(gate, output_sigmoid);
    out[at] = val;
    if (out_q8) leap_q8_put_128_musa(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid, val);
#else
    const float square = tile_sum<32>(o * o);
    if (tid % 32 == 0) parts[tid / 32] = square;
    __syncthreads();
    const float sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    const float gate = z[at];
    const float val = o / sqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(gate, output_sigmoid);
    out[at] = val;
    if (out_q8) leap_q8_put(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid, val);
#endif
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_slice_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    void* __restrict__ out_q8 = nullptr) {
    leap_gdn_skinny_slice_only_body(qkv, decay, share, state, out, k_heads, window, rank, out_q8);
}

__global__ void __launch_bounds__(kHeadDim) leap_gdn_skinny_finish_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr) {
    leap_gdn_skinny_finish_only_body(qkv, decay, state, out, k_heads, window, rank,
                                     z, o_norm, eps, output_sigmoid, out_q8);
}

__global__ void __launch_bounds__(kDecodeThreads) leap_gdn_skinny_seqs_slice_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    const SeqBatch seqs, float* __restrict__ out, int n_head, int k_heads, int window, int rank,
    void* __restrict__ out_q8 = nullptr) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_gdn_skinny_slice_only_body(
        qkv + row0 * row_n, decay + row0 * n_head, share + row0 * n_head,
        seqs.state[seq], out + row0 * d_inner, k_heads, window, rank, q8);
}

__global__ void __launch_bounds__(kHeadDim) leap_gdn_skinny_seqs_finish_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    const SeqBatch seqs, float* __restrict__ out, int n_head, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, std::size_t z_stride = 0) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    const std::size_t zs = z_stride ? z_stride : d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_gdn_skinny_finish_only_body(
        qkv + row0 * row_n, decay + row0 * n_head, seqs.state[seq], out + row0 * d_inner,
        k_heads, window, rank, z + row0 * zs, o_norm, eps, output_sigmoid, q8);
}
#endif

struct SeqConvBatch {
    float* past[SeqBatch::kMax] = {};
    float* snap[SeqBatch::kMax] = {};
};

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M8-B2: Zero-dynamic-index 4-slot scalar carriers for dual-card B=4/8 multi-stream (1..4 seqs/card).
// Eliminates MTGPU backend lowering of 32-slot by-value SeqBatch/SeqConvBatch arrays into 248/254 VGPRs!
struct SeqBatch4 {
    int n = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0;
    float* state0 = nullptr;
    float* state1 = nullptr;
    float* state2 = nullptr;
    float* state3 = nullptr;
    float* snap0 = nullptr;
    float* snap1 = nullptr;
    float* snap2 = nullptr;
    float* snap3 = nullptr;
};

struct SeqConvBatch4 {
    float* past0 = nullptr;
    float* past1 = nullptr;
    float* past2 = nullptr;
    float* past3 = nullptr;
    float* snap0 = nullptr;
    float* snap1 = nullptr;
    float* snap2 = nullptr;
    float* snap3 = nullptr;
};

__device__ __forceinline__ int seq4_first(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.first0;
        case 1: return b.first1;
        case 2: return b.first2;
        default: return b.first3;
    }
}

__device__ __forceinline__ int seq4_rows(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.rows0;
        case 1: return b.rows1;
        case 2: return b.rows2;
        default: return b.rows3;
    }
}

__device__ __forceinline__ float* seq4_state(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.state0;
        case 1: return b.state1;
        case 2: return b.state2;
        default: return b.state3;
    }
}

__device__ __forceinline__ float* seq4_snap(const SeqBatch4& b, int s) {
    switch (s) {
        case 0: return b.snap0;
        case 1: return b.snap1;
        case 2: return b.snap2;
        default: return b.snap3;
    }
}

__device__ __forceinline__ float* conv4_past(const SeqConvBatch4& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    std::uintptr_t p = (s == 0) ? std::uintptr_t(b.past0) : std::uintptr_t(0);
    p |= (s == 1) ? std::uintptr_t(b.past1) : std::uintptr_t(0);
    p |= (s == 2) ? std::uintptr_t(b.past2) : std::uintptr_t(0);
    p |= (s >= 3) ? std::uintptr_t(b.past3) : std::uintptr_t(0);
    return reinterpret_cast<float*>(p);
#else
    switch (s) {
        case 0: return b.past0;
        case 1: return b.past1;
        case 2: return b.past2;
        default: return b.past3;
    }
#endif
}

__device__ __forceinline__ float* conv4_snap(const SeqConvBatch4& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    std::uintptr_t p = (s == 0) ? std::uintptr_t(b.snap0) : std::uintptr_t(0);
    p |= (s == 1) ? std::uintptr_t(b.snap1) : std::uintptr_t(0);
    p |= (s == 2) ? std::uintptr_t(b.snap2) : std::uintptr_t(0);
    p |= (s >= 3) ? std::uintptr_t(b.snap3) : std::uintptr_t(0);
    return reinterpret_cast<float*>(p);
#else
    switch (s) {
        case 0: return b.snap0;
        case 1: return b.snap1;
        case 2: return b.snap2;
        default: return b.snap3;
    }
#endif
}

inline SeqBatch4 pack_seq_batch4(const SeqBatch& s) noexcept {
    SeqBatch4 out{};
    out.n = s.n;
    if (s.n > 0) { out.first0 = s.first[0]; out.rows0 = s.rows[0]; out.state0 = s.state[0]; out.snap0 = s.snap[0]; }
    if (s.n > 1) { out.first1 = s.first[1]; out.rows1 = s.rows[1]; out.state1 = s.state[1]; out.snap1 = s.snap[1]; }
    if (s.n > 2) { out.first2 = s.first[2]; out.rows2 = s.rows[2]; out.state2 = s.state[2]; out.snap2 = s.snap[2]; }
    if (s.n > 3) { out.first3 = s.first[3]; out.rows3 = s.rows[3]; out.state3 = s.state[3]; out.snap3 = s.snap[3]; }
    return out;
}

inline SeqConvBatch4 pack_seq_conv_batch4(const SeqConvBatch& c, int n) noexcept {
    SeqConvBatch4 out{};
    if (n > 0) { out.past0 = c.past[0]; out.snap0 = c.snap[0]; }
    if (n > 1) { out.past1 = c.past[1]; out.snap1 = c.snap[1]; }
    if (n > 2) { out.past2 = c.past[2]; out.snap2 = c.snap[2]; }
    if (n > 3) { out.past3 = c.past[3]; out.snap3 = c.snap[3]; }
    return out;
}

// Wave M10-A2: Zero-dynamic-index 8-slot scalar carriers for B=8 No-Draft (5..8 seqs/card).
// Eliminates MTGPU backend lowering of 32-slot by-value SeqBatch/SeqConvBatch arrays into 248/254 VGPRs!
struct SeqBatch8 {
    int n = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;
    int first4 = 0, first5 = 0, first6 = 0, first7 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0;
    int rows4 = 0, rows5 = 0, rows6 = 0, rows7 = 0;
    float* state0 = nullptr; float* state1 = nullptr; float* state2 = nullptr; float* state3 = nullptr;
    float* state4 = nullptr; float* state5 = nullptr; float* state6 = nullptr; float* state7 = nullptr;
    float* snap0 = nullptr;  float* snap1 = nullptr;  float* snap2 = nullptr;  float* snap3 = nullptr;
    float* snap4 = nullptr;  float* snap5 = nullptr;  float* snap6 = nullptr;  float* snap7 = nullptr;
};

struct SeqConvBatch8 {
    float* past0 = nullptr; float* past1 = nullptr; float* past2 = nullptr; float* past3 = nullptr;
    float* past4 = nullptr; float* past5 = nullptr; float* past6 = nullptr; float* past7 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
    float* snap4 = nullptr; float* snap5 = nullptr; float* snap6 = nullptr; float* snap7 = nullptr;
};

__device__ __forceinline__ int seq8_first(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.first0; case 1: return b.first1; case 2: return b.first2; case 3: return b.first3;
        case 4: return b.first4; case 5: return b.first5; case 6: return b.first6; default: return b.first7;
    }
}

__device__ __forceinline__ int seq8_rows(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.rows0; case 1: return b.rows1; case 2: return b.rows2; case 3: return b.rows3;
        case 4: return b.rows4; case 5: return b.rows5; case 6: return b.rows6; default: return b.rows7;
    }
}

__device__ __forceinline__ float* seq8_state(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.state0; case 1: return b.state1; case 2: return b.state2; case 3: return b.state3;
        case 4: return b.state4; case 5: return b.state5; case 6: return b.state6; default: return b.state7;
    }
}

__device__ __forceinline__ float* seq8_snap(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; case 3: return b.snap3;
        case 4: return b.snap4; case 5: return b.snap5; case 6: return b.snap6; default: return b.snap7;
    }
}

__device__ __forceinline__ float* conv8_past(const SeqConvBatch8& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    std::uintptr_t p = (s == 0) ? std::uintptr_t(b.past0) : std::uintptr_t(0);
    p |= (s == 1) ? std::uintptr_t(b.past1) : std::uintptr_t(0);
    p |= (s == 2) ? std::uintptr_t(b.past2) : std::uintptr_t(0);
    p |= (s == 3) ? std::uintptr_t(b.past3) : std::uintptr_t(0);
    p |= (s == 4) ? std::uintptr_t(b.past4) : std::uintptr_t(0);
    p |= (s == 5) ? std::uintptr_t(b.past5) : std::uintptr_t(0);
    p |= (s == 6) ? std::uintptr_t(b.past6) : std::uintptr_t(0);
    p |= (s >= 7) ? std::uintptr_t(b.past7) : std::uintptr_t(0);
    return reinterpret_cast<float*>(p);
#else
    switch (s) {
        case 0: return b.past0; case 1: return b.past1; case 2: return b.past2; case 3: return b.past3;
        case 4: return b.past4; case 5: return b.past5; case 6: return b.past6; default: return b.past7;
    }
#endif
}

__device__ __forceinline__ float* conv8_snap(const SeqConvBatch8& b, int s) {
#if defined(__HIP_PLATFORM_AMD__)
    std::uintptr_t p = (s == 0) ? std::uintptr_t(b.snap0) : std::uintptr_t(0);
    p |= (s == 1) ? std::uintptr_t(b.snap1) : std::uintptr_t(0);
    p |= (s == 2) ? std::uintptr_t(b.snap2) : std::uintptr_t(0);
    p |= (s == 3) ? std::uintptr_t(b.snap3) : std::uintptr_t(0);
    p |= (s == 4) ? std::uintptr_t(b.snap4) : std::uintptr_t(0);
    p |= (s == 5) ? std::uintptr_t(b.snap5) : std::uintptr_t(0);
    p |= (s == 6) ? std::uintptr_t(b.snap6) : std::uintptr_t(0);
    p |= (s >= 7) ? std::uintptr_t(b.snap7) : std::uintptr_t(0);
    return reinterpret_cast<float*>(p);
#else
    switch (s) {
        case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; case 3: return b.snap3;
        case 4: return b.snap4; case 5: return b.snap5; case 6: return b.snap6; default: return b.snap7;
    }
#endif
}

inline SeqBatch8 pack_seq_batch8(const SeqBatch& s) noexcept {
    SeqBatch8 out{};
    out.n = s.n;
    if (s.n > 0) { out.first0 = s.first[0]; out.rows0 = s.rows[0]; out.state0 = s.state[0]; out.snap0 = s.snap[0]; }
    if (s.n > 1) { out.first1 = s.first[1]; out.rows1 = s.rows[1]; out.state1 = s.state[1]; out.snap1 = s.snap[1]; }
    if (s.n > 2) { out.first2 = s.first[2]; out.rows2 = s.rows[2]; out.state2 = s.state[2]; out.snap2 = s.snap[2]; }
    if (s.n > 3) { out.first3 = s.first[3]; out.rows3 = s.rows[3]; out.state3 = s.state[3]; out.snap3 = s.snap[3]; }
    if (s.n > 4) { out.first4 = s.first[4]; out.rows4 = s.rows[4]; out.state4 = s.state[4]; out.snap4 = s.snap[4]; }
    if (s.n > 5) { out.first5 = s.first[5]; out.rows5 = s.rows[5]; out.state5 = s.state[5]; out.snap5 = s.snap[5]; }
    if (s.n > 6) { out.first6 = s.first[6]; out.rows6 = s.rows[6]; out.state6 = s.state[6]; out.snap6 = s.snap[6]; }
    if (s.n > 7) { out.first7 = s.first[7]; out.rows7 = s.rows[7]; out.state7 = s.state[7]; out.snap7 = s.snap[7]; }
    return out;
}

// Wave X44: ranged variant for seqs.n > 8 chunked dispatch (base..base+count-1, count <= 8).
inline SeqBatch8 pack_seq_batch8_range(const SeqBatch& s, int base, int count) noexcept {
    SeqBatch8 out{};
    out.n = count;
    if (count > 0) { out.first0 = s.first[base + 0]; out.rows0 = s.rows[base + 0]; out.state0 = s.state[base + 0]; out.snap0 = s.snap[base + 0]; }
    if (count > 1) { out.first1 = s.first[base + 1]; out.rows1 = s.rows[base + 1]; out.state1 = s.state[base + 1]; out.snap1 = s.snap[base + 1]; }
    if (count > 2) { out.first2 = s.first[base + 2]; out.rows2 = s.rows[base + 2]; out.state2 = s.state[base + 2]; out.snap2 = s.snap[base + 2]; }
    if (count > 3) { out.first3 = s.first[base + 3]; out.rows3 = s.rows[base + 3]; out.state3 = s.state[base + 3]; out.snap3 = s.snap[base + 3]; }
    if (count > 4) { out.first4 = s.first[base + 4]; out.rows4 = s.rows[base + 4]; out.state4 = s.state[base + 4]; out.snap4 = s.snap[base + 4]; }
    if (count > 5) { out.first5 = s.first[base + 5]; out.rows5 = s.rows[base + 5]; out.state5 = s.state[base + 5]; out.snap5 = s.snap[base + 5]; }
    if (count > 6) { out.first6 = s.first[base + 6]; out.rows6 = s.rows[base + 6]; out.state6 = s.state[base + 6]; out.snap6 = s.snap[base + 6]; }
    if (count > 7) { out.first7 = s.first[base + 7]; out.rows7 = s.rows[base + 7]; out.state7 = s.state[base + 7]; out.snap7 = s.snap[base + 7]; }
    return out;
}

inline SeqConvBatch8 pack_seq_conv_batch8(const SeqConvBatch& c, int n) noexcept {
    SeqConvBatch8 out{};
    if (n > 0) { out.past0 = c.past[0]; out.snap0 = c.snap[0]; }
    if (n > 1) { out.past1 = c.past[1]; out.snap1 = c.snap[1]; }
    if (n > 2) { out.past2 = c.past[2]; out.snap2 = c.snap[2]; }
    if (n > 3) { out.past3 = c.past[3]; out.snap3 = c.snap[3]; }
    if (n > 4) { out.past4 = c.past[4]; out.snap4 = c.snap[4]; }
    if (n > 5) { out.past5 = c.past[5]; out.snap5 = c.snap[5]; }
    if (n > 6) { out.past6 = c.past[6]; out.snap6 = c.snap[6]; }
    if (n > 7) { out.past7 = c.past[7]; out.snap7 = c.snap[7]; }
    return out;
}
#endif

#if defined(__MUSA_BUILD__)
// Wave G5: 1-launch 0-cross-CTA-barrier GDN-Mega for 2:1 v_heads:k_heads (Qwen4: 32:16).
// Each 512T CTA owns hk = blockIdx.x and its exact paired heads (h0=hk, h1=hk+k_heads),
// fusing conv1d + SiLU + L2-norm + alpha/beta + zero-slot init + 4-slice recurrence +
// boundary commit + RMSNorm + output gate + Q8_1 quantization with ZERO qkv/alpha/beta/out DRAM round-trips!
__device__ __forceinline__ void leap_q4_gdn_mega_musa_body(
    const float* __restrict__ qkv_gate_row,
    const float* __restrict__ beta_alpha_row,
    const float* __restrict__ conv_w,
    float* __restrict__ past_row,
    float* __restrict__ snap_past_row,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state_row,
    const float* __restrict__ o_norm,
    float* __restrict__ out_row,
    void* __restrict__ out_q8_row,
    int k_heads,
    int window,
    int rank,
    float eps,
    bool output_sigmoid) {
    const int tid = int(threadIdx.x);
    const int hk = int(blockIdx.x);
    const int v_heads = 2 * k_heads;
    const int conv_dim = 4 * k_heads * kHeadDim;
    const float* z_row = qkv_gate_row + conv_dim;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[2][kHeadDim];
    __shared__ float s_decay[2];
    __shared__ float s_share[2];
    __shared__ float s_warp[16];
    __shared__ PackedHeadHeader s_hdr[2];
    __shared__ int s_ready[2];
    __shared__ float s_decay_suffix[2][kMaxWindow];
    __shared__ float s_factor_k[2][kMaxRank + kMaxWindow - 1];
    __shared__ float s_factor_q[2][kMaxRank + kMaxWindow - 1];
    __shared__ float s_kq_sum[2];
    alignas(16) __shared__ float s_q_key[2][kHeadDim];
    alignas(16) __shared__ float s_k_key[2][kHeadDim];
    __shared__ float s_out[2][kHeadDim];
    __shared__ float s_bdelta[2][kDecodeRows];
    __shared__ float s_gain[2][kMaxRank];
    __shared__ float s_inv[2][kHeadDim];
    __shared__ float s_smooth_part[2][kGroupDim][kRowLanes][9];

    // Phase 1: 4 x 128T quarters compute conv1d + SiLU + L2-norm for Q[hk], K[hk], V[h0], V[h1].
    const int qtr = tid >> 7;
    const int d = tid & 127;
    const int b_conv = (qtr == 0) ? hk :
                       (qtr == 1) ? (k_heads + hk) :
                       (qtr == 2) ? (2 * k_heads + hk) :
                                    (3 * k_heads + hk);
    const int c_ch = b_conv * kHeadDim + d;

    const float* wc = conv_w + std::size_t(c_ch) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* pst = past_row + std::size_t(c_ch) * 3;
    float s0 = pst[0], s1 = pst[1], s2 = pst[2];
    const float x_in = qkv_gate_row[c_ch];
    const float csum = s0 * w0 + s1 * w1 + s2 * w2 + x_in * w3;
    s0 = s1;
    s1 = s2;
    s2 = x_in;
    pst[0] = s0;
    pst[1] = s1;
    pst[2] = s2;
    if (snap_past_row) {
        float* dst = snap_past_row + std::size_t(c_ch) * 3;
        dst[0] = s0;
        dst[1] = s1;
        dst[2] = s2;
    }
    const float act = csum * dev_sigmoid(csum);

    float sq = act * act;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq;

    if (tid < 2) {
        const int h = hk + tid * k_heads;
        const float raw_b = beta_alpha_row[h];
        const float raw_a = beta_alpha_row[v_heads + h];
        const float g_val = raw_a + dt[h];
        s_decay[tid] = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
        s_share[tid] = dev_sigmoid(raw_b);
        auto* ph_t = reinterpret_cast<const PackedHead*>(state_row + std::size_t(h) * kPackedHeadFloats);
        s_hdr[tid] = ph_t->hdr;
    }
    __syncthreads();

    // Cold-start zero-slot initialization (uniform check across all 512T; skipped in steady state).
    if (s_hdr[0].magic != kPackMagic || s_hdr[1].magic != kPackMagic) {
        for (int s = 0; s < 2; ++s) {
            if (s_hdr[s].magic != kPackMagic) {
                auto* ph_s = reinterpret_cast<PackedHead*>(
                    state_row + std::size_t(hk + s * k_heads) * kPackedHeadFloats);
                const auto* words = reinterpret_cast<const std::uint32_t*>(ph_s);
                bool nz = false;
                for (int i = tid; i < int(kPackedHeadFloats); i += 512) nz |= (words[i] != 0u);
                const bool is_zero = !__syncthreads_or(nz);
                if (is_zero) {
                    if (tid == 0) {
                        ph_s->hdr = {kPackMagic, 0u, static_cast<unsigned>(rank)};
                        s_hdr[s] = ph_s->hdr;
                    }
                    if (tid < kHeadDim) {
                        for (auto& sm : ph_s->smooth) sm[tid] = dev_bits_half(1.0f);
                    }
                    for (int i = tid; i < kHeadDim * kGroupsPerRow; i += 512) {
                        ph_s->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
                    }
                }
                __syncthreads();
            }
        }
    }

    if (qtr == 0) {
        const float qs = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
        s_q[d] = act / sqrtf(qs + eps) * (1.0f / sqrtf(float(kHeadDim)));
    } else if (qtr == 1) {
        const float ks = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
        s_k[d] = act / sqrtf(ks + eps);
    } else {
        s_v[qtr - 2][d] = act;
    }

    if (tid < 2) {
        const auto hh = s_hdr[tid];
        s_ready[tid] = (hh.magic == kPackMagic &&
                        hh.j_count < static_cast<unsigned>(window) &&
                        hh.rank <= kMaxRank) ? 1 : 0;
    }
    __syncthreads();

    // Phase 2: Two 256T halves (sub=0 -> h0=hk, sub=1 -> h1=hk+k_heads).
    const int sub = tid >> 8;
    const int ltid = tid & 255;
    const int g = ltid & 7;
    const int row = ltid >> 3;
    const int i0 = g * kTileKeys;
    const int h = hk + sub * k_heads;
    auto* ph = reinterpret_cast<PackedHead*>(state_row + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = s_hdr[sub];
    const bool ready = (s_ready[sub] != 0);

    if (!ready && ltid < kHeadDim) {
        out_row[h * kHeadDim + ltid] = __int_as_float(0x7fc00000);
        if (out_q8_row) {
            poison_q8_elem(static_cast<LeapQ8Block*>(out_q8_row) + std::size_t(h) * (kHeadDim / 32), ltid);
        }
    }
    if (!s_ready[0] && !s_ready[1]) return;

    const int m = ready ? int(header.j_count) : 0;
    const int old_rank = ready ? int(header.rank) : 0;
    const bool boundary = ready && (m + 1 == window);
    const bool any_boundary = (s_ready[0] && int(s_hdr[0].j_count) + 1 == window) ||
                              (s_ready[1] && int(s_hdr[1].j_count) + 1 == window);
    const float dc = s_decay[sub];

    // 2A. Head-wide metadata computed ONCE per head (eliminates 4x redundant slice work).
    if (ready && ltid == 0) {
        float acc_d = 1.0f;
        s_decay_suffix[sub][m] = 1.0f;
        for (int i = m - 1; i >= 0; --i) {
            acc_d *= ph->decay[i];
            s_decay_suffix[sub][i] = acc_d;
        }
    }

    float fk = 0.0f, fq = 0.0f;
    if (ready && row < old_rank + m) {
        if (row < old_rank) {
            const float* rhs = ph->comp_v[row] + i0;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                fk = fmaf(rhs[i], s_k[i0 + i], fk);
                fq = fmaf(rhs[i], s_q[i0 + i], fq);
            }
        } else {
            const auto* rhs = ph->journal[row - old_rank].k;
            uint4 v[2];
            __builtin_memcpy(v, rhs + i0, sizeof(v));
            const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float val = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                fk = fmaf(val, s_k[i0 + i], fk);
                fq = fmaf(val, s_q[i0 + i], fq);
            }
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        fk += __shfl_xor_sync(0xffffffffu, fk, off);
        fq += __shfl_xor_sync(0xffffffffu, fq, off);
    }
    if (ready && row < old_rank + m && g == 0) {
        s_factor_k[sub][row] = fk;
        s_factor_q[sub][row] = fq;
    }

    float kq_dot = 0.0f;
    if (ready && row == 0) {
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            const float kv = boundary ? s_k[i0 + i] : dev_half_bits(dev_bits_half(s_k[i0 + i]));
            kq_dot = fmaf(kv, s_q[i0 + i], kq_dot);
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) kq_dot += __shfl_xor_sync(0xffffffffu, kq_dot, off);
    if (ready && row == 0 && g == 0) s_kq_sum[sub] = kq_dot;

    const int recent = min(rank, m + 1);
    if (boundary && ltid < recent) {
        const int at = m - recent + 1 + ltid;
        float w = (at == m) ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) w *= ph->decay[i];
        s_gain[sub][ltid] = w;
    }
    if (ready && !boundary && ltid < kHeadDim) {
        ph->journal[m].k[ltid] = dev_bits_half(s_k[ltid]);
    }

    // 2B. Process all 4 value slices (32 rows/slice x 8 lanes/row = 256T per head).
    const int subwarp = ltid >> 5;
    const int lane32 = ltid & 31;
    for (int slice = 0; slice < kDecodeSlices; ++slice) {
        const int j = slice * kDecodeRows + row;
        if (ready && ltid < kHeadDim) {
            const float ci = dev_half_bits(ph->smooth[slice][ltid]);
            const int col = partial_column(ltid);
            s_q_key[sub][col] = ci * s_q[ltid];
            s_k_key[sub][col] = ci * s_k[ltid];
        }
        uint4 codes = make_uint4(0u, 0u, 0u, 0u);
        unsigned signs = 0u;
        std::uint64_t gscales = 0ull;
        if (ready) {
            codes = load_codes(ph->residual[j] + i0);
            signs = ph->residual_sign[j][g];
            __builtin_memcpy(&gscales, ph->group_scale[j] + i0 / kGroupDim, sizeof(gscales));
        }
        __syncthreads();

        float sk = 0.0f, o = 0.0f;
        if (ready) {
            const std::uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
            for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                float skg = 0.0f, og = 0.0f;
#pragma unroll
                for (int b = 0; b < kGroupDim; ++b) {
                    const int i = group * kGroupDim + b;
                    const float c = unpack_code(words[group], b, signs, i);
                    const int col = partial_column(i0 + i);
                    skg = fmaf(c, s_k_key[sub][col], skg);
                    og = fmaf(c, s_q_key[sub][col], og);
                }
                const float scale = dev_half_bits(std::uint16_t(gscales >> (16 * group)));
                sk = fmaf(scale, skg, sk);
                o = fmaf(scale, og, o);
            }
            const float d0 = s_decay_suffix[sub][0];
            sk *= d0;
            o *= d0;
            if (g < old_rank) {
                const float u = ph->comp_u[g][j] * d0;
                sk = fmaf(u, s_factor_k[sub][g], sk);
                o = fmaf(u, s_factor_q[sub][g], o);
            }
            for (int i = g; i < m; i += kRowLanes) {
                const float dj = s_decay_suffix[sub][i + 1] * dev_half_bits(ph->journal[i].d[j]);
                sk = fmaf(dj, s_factor_k[sub][old_rank + i], sk);
                o = fmaf(dj, s_factor_q[sub][old_rank + i], o);
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, off);
            o += __shfl_xor_sync(0xffffffffu, o, off);
        }
        if (ready && g == 0) {
            const float v_val = s_v[sub][j];
            const float raw_delta = (v_val - dc * sk) * s_share[sub];
            const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
            const float d_val = boundary ? raw_delta : dev_half_bits(half_delta);
            s_out[sub][j] = fmaf(d_val, s_kq_sum[sub], dc * o);
            if (boundary) {
                s_bdelta[sub][row] = d_val;
            } else {
                ph->journal[m].d[j] = half_delta;
            }
        }

        if (any_boundary) {
            __syncthreads();
            float c[kTileKeys];
            if (boundary) {
                load_boundary(ph, c, old_rank, 0, j);
                const int replay = min(m, m + 1 - recent);
                for (int r = 0; r < replay; ++r) {
                    const float delta = dev_half_bits(ph->journal[r].d[j]);
                    const float a_dec = ph->decay[r];
#pragma unroll
                    for (int i = 0; i < kTileKeys; ++i) {
                        const float key = dev_half_bits(ph->journal[r].k[i0 + i]);
                        c[i] = fmaf(key, delta, a_dec * c[i]);
                    }
                }
                float tail = dc;
                for (int r = replay; r < m; ++r) tail *= ph->decay[r];
                const float d_b = s_bdelta[sub][row];
                if (recent == 0) {
                    update_tile(c, s_k + i0, dc, d_b);
                } else {
#pragma unroll
                    for (int i = 0; i < kTileKeys; ++i) c[i] *= tail;
                }
                for (int r = 0; r < recent; ++r) {
                    const int at = m - recent + 1 + r;
                    const float u = s_gain[sub][r] * (at == m ? d_b : dev_half_bits(ph->journal[at].d[j]));
                    if (g == 0) ph->comp_u[r][j] = u;
                }
                if (g == 0) {
                    for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
                }
            }
            for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
                for (int gi = 0; gi < kGroupDim; ++gi) {
                    const int i = g_batch * kGroupDim + gi;
                    float aval = (boundary && isfinite(c[i])) ? fabsf(c[i]) : 0.0f;
                    aval += __shfl_xor_sync(0xffffffffu, aval, 8);
                    aval += __shfl_xor_sync(0xffffffffu, aval, 16);
                    if (lane32 < kRowLanes) s_smooth_part[sub][gi][g][subwarp] = aval;
                }
                __syncthreads();
                if (boundary && ltid < kGroupDim * kRowLanes) {
                    const int gi = ltid / kRowLanes;
                    const int ln = ltid % kRowLanes;
                    const int col = ln * kTileKeys + g_batch * kGroupDim + gi;
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) sum += s_smooth_part[sub][gi][ln][w];
                    const auto bits = dev_bits_half(sqrtf(sum / float(kDecodeRows) + 1e-12f));
                    ph->smooth[slice][col] = bits;
                    s_inv[sub][col] = 1.0f / dev_half_bits(bits);
                }
                __syncthreads();
            }
            if (boundary) {
                // Fast __float2int_rn quantizer (identical rounding to rintf, 3x faster on mp_21).
                std::uint16_t sign = 0u;
#pragma unroll 2
                for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                    float amax = 0.0f;
                    bool finite = true;
#pragma unroll
                    for (int b = 0; b < kGroupDim; ++b) {
                        const int i = group * kGroupDim + b;
                        c[i] *= s_inv[sub][i0 + i];
                        finite &= isfinite(c[i]);
                        amax = fmaxf(amax, fabsf(c[i]));
                    }
                    auto bits = finite ? dev_bits_half(amax > 0.0f ? amax / 255.0f : 1.0f) : kHalfNanBits;
                    if (bits == 0u) bits = 1u;
                    const float scale = dev_half_bits(bits);
                    const float inv_scale = __fdividef(1.0f, scale);
                    std::uint32_t qcodes = 0u;
#pragma unroll
                    for (int b = 0; b < kGroupDim; ++b) {
                        const int i = group * kGroupDim + b;
                        const int code = finite ? __float2int_rn(fminf(255.0f, fmaxf(-255.0f, c[i] * inv_scale))) : 0;
                        qcodes |= (static_cast<std::uint32_t>(code) & 0xffu) << (b * 8);
                        sign |= std::uint16_t(code < 0) << i;
                    }
                    __builtin_memcpy(ph->residual[j] + i0 + group * kGroupDim, &qcodes, sizeof(qcodes));
                    ph->group_scale[j][i0 / kGroupDim + group] = bits;
                }
                ph->residual_sign[j][g] = sign;
            }
        }
        if (slice + 1 < kDecodeSlices) __syncthreads();
    }

    // 2C. Wait for all 4 slices before retiring/advancing PackedHead header & reading s_out.
    __syncthreads();
    if (ready) {
        if (boundary) {
            if (ltid < kHeadDim) {
                for (int r = 0; r < recent; ++r) {
                    const int at = m - recent + 1 + r;
                    ph->comp_v[r][ltid] = (at == m) ? s_k[ltid] : dev_half_bits(ph->journal[at].k[ltid]);
                }
                for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][ltid] = 0.0f;
            }
            if (ltid == 0) {
                ph->hdr.j_count = 0u;
                ph->hdr.rank = static_cast<unsigned>(recent);
            }
        } else if (ltid == 0) {
            ph->decay[m] = dc;
            ph->hdr.j_count = static_cast<unsigned>(m + 1);
        }
    }

    // Phase 3: Fused RMSNorm + o_norm + output gate + direct out & out_q8 write (0 out DRAM round-trip!).
    const int o_sub = tid >> 7;
    const int o_d = tid & 127;
    const bool o_active = (o_sub < 2) && (s_ready[o_sub] != 0);
    const float o_val = o_active ? s_out[o_sub][o_d] : 0.0f;

    float o_sq = o_val * o_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
    __syncthreads();

    float val = 0.0f;
    if (o_active) {
        const int wbase = o_sub << 2;
        const float sum = (s_warp[wbase] + s_warp[wbase + 1]) + (s_warp[wbase + 2] + s_warp[wbase + 3]);
        const int oh = hk + o_sub * k_heads;
        const int at = oh * kHeadDim + o_d;
        const float gate = z_row[at];
        val = o_val / sqrtf(sum / float(kHeadDim) + eps) * o_norm[o_d] * dev_output_gate(gate, output_sigmoid);
        out_row[at] = val;
    }
    if (out_q8_row) {
        float amax = fabsf(val);
        float qsum = val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        if (o_active) {
            const int oh = hk + o_sub * k_heads;
            auto* blocks = static_cast<LeapQ8Block*>(out_q8_row) + std::size_t(oh) * (kHeadDim / 32);
            const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
            const float fs = strata::kernels::q8_1_finite(qsum);
            const int b = o_d >> 5;
            blocks[b].qs[o_d & 31] = q_i;
            if ((o_d & 31) == 0) {
                blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
            }
        }
    }
}

__global__ void __launch_bounds__(512) leap_q4_gdn_mega_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past,
    float* __restrict__ snap_past,
    std::size_t stride,
    unsigned snaps,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads,
    int window,
    int rank,
    float eps,
    bool output_sigmoid) {
    float* sp = leap_snap_of(snap_past, stride, snaps, 0);
    leap_q4_gdn_mega_musa_body(
        qkv_gate, beta_alpha, conv_w, past, sp, dt, a, state, o_norm, out, out_q8,
        k_heads, window, rank, eps, output_sigmoid);
}

__global__ void __launch_bounds__(512) leap_q4_gdn_mega_seqs_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch conv_batch,
    const SeqBatch seqs,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads,
    int window,
    int rank,
    float eps,
    bool output_sigmoid) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[seq]);
    const int v_heads = 2 * k_heads;
    const std::size_t conv_dim = std::size_t(2 * k_heads + v_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t qg_stride = conv_dim + d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    leap_q4_gdn_mega_musa_body(
        qkv_gate + row0 * qg_stride,
        beta_alpha + row0 * (2 * std::size_t(v_heads)),
        conv_w,
        conv_batch.past[seq],
        conv_batch.snap[seq],
        dt, a,
        seqs.state[seq],
        o_norm,
        out + row0 * d_inner,
        q8,
        k_heads, window, rank, eps, output_sigmoid);
}

#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave L5 (64-CTA): 1-barrier warp-shuffle conv+L2+gates for rows==1 on MUSA/HIP (replaces 3-barrier block_sum_128).
// Launched with exact conv_heads CTAs (64 = 2.0 full waves on 32-MP MTT S80); gates fold into b == 2 * k_heads
// (first V-head CTA, which skips L2-norm/__syncthreads()) after qkv_out store so conv live ranges are dead.
template <bool InitHead>
__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_l2_gates_shfl_musa_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, float* __restrict__ past,
    float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    int k_heads, int v_heads, float eps,
    float* __restrict__ snap_past, std::size_t stride, unsigned snaps,
    float* __restrict__ state = nullptr, int rank = 0) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(blockIdx.x);
    const int d = int(threadIdx.x);
    if (b >= conv_heads) return;

    const int c = b * kHeadDim + d;
    const bool is_q = b < k_heads;
    const bool is_qk = b < 2 * k_heads;
    const float* wc = conv_w + std::size_t(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + std::size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const float v = qkv_gate[c];
    const float sum = fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))));
    s0 = s1;
    s1 = s2;
    s2 = v;
    if (float* sp = leap_snap_of(snap_past, stride, snaps, 0)) {
        float* dst = sp + std::size_t(c) * 3;
        dst[0] = s0;
        dst[1] = s1;
        dst[2] = s2;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    float y = sum * dev_sigmoid(sum);
    if (is_qk) {
        __shared__ float sw[4];
        float sq = y * y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += leap_shfl_xor32(sq, off);
        if ((d & 31) == 0) sw[d >> 5] = sq;
        __syncthreads();
        const float ss = (sw[0] + sw[1]) + (sw[2] + sw[3]);
#if !defined(__MUSA_BUILD__)
        y = y * rsqrtf(ss + eps);
#else
        y = y * herd::musa_math::rsqrtf_fast(ss + eps);
#endif
        if (is_q) y *= (1.0f / sqrtf(float(kHeadDim)));
    }
    qkv_out[c] = y;

    if (b == 2 * k_heads) {
        for (int i = d; i < v_heads; i += int(blockDim.x)) {
            const float raw_b = beta_alpha[i];
            const float raw_a = beta_alpha[v_heads + i];
            const float g = raw_a + dt[i];
#if !defined(__MUSA_BUILD__)
            alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
#else
            alpha_out[i] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[i]);
#endif
            beta_out[i] = dev_sigmoid(raw_b);
        }
    }

    if constexpr (InitHead) {
        if (b < v_heads) {
            auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(b) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (d == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[d] = dev_bits_half(1.0f);
                for (int i = d; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

#endif

#if defined(__MUSA_BUILD__)
// Wave G5b: 32-MP saturated 32x512T GDN head kernel for rows==1 (B=1 & Tik-Tok B=2!).
// Each 512T CTA owns 1 value head h = blockIdx.x (ALL 32 MPs active, 16,384 threads outside 8K trough!),
// runs 2 passes x 2 slices concurrently, eliminates skinny_finish launch + out[4096] DRAM round-trip,
// uses 1-barrier warp-shuffle RMSNorm + 0-barrier warp-shuffle Q8_1 + fast __float2int_rn commit!
__global__ void __launch_bounds__(512) leap_gdn_skinny_head32_512_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state,
    float* __restrict__ out,
    int k_heads,
    int window,
    int rank,
    const float* __restrict__ z,
    const float* __restrict__ o_norm,
    float eps,
    bool output_sigmoid,
    void* __restrict__ out_q8) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    const bool ready = (header.magic == kPackMagic &&
                        header.j_count < static_cast<unsigned>(window) &&
                        header.rank <= kMaxRank);
    if (!ready) {
        if (tid < kHeadDim) {
            out[h * kHeadDim + tid] = __int_as_float(0x7fc00000);
            if (out_q8) {
                poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32), tid);
            }
        }
        return;
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_decay_suffix[kMaxWindow];
    __shared__ float s_factor_k[kMaxRank + kMaxWindow - 1];
    __shared__ float s_factor_q[kMaxRank + kMaxWindow - 1];
    __shared__ float s_kq_sum;
    alignas(16) __shared__ float s_q_key[2][kHeadDim];
    alignas(16) __shared__ float s_k_key[2][kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_bdelta[2][kDecodeRows];
    __shared__ float s_gain[kMaxRank];
    __shared__ float s_inv[2][kHeadDim];
    __shared__ float s_smooth_part[2][kGroupDim][kRowLanes][9];
    __shared__ float s_warp[16];

    if (tid < kHeadDim) {
        s_q[tid] = qkv[hk * kHeadDim + tid];
    } else if (tid < 2 * kHeadDim) {
        s_k[tid - kHeadDim] = qkv[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
    }

    const int m = int(header.j_count);
    const int old_rank = int(header.rank);
    const bool boundary = (m + 1 == window);
    const float dc = decay[h];
    const float sh = share[h];
    const int recent = min(rank, m + 1);

    if (tid == 0) {
        float acc_d = 1.0f;
        s_decay_suffix[m] = 1.0f;
        for (int i = m - 1; i >= 0; --i) {
            acc_d *= ph->decay[i];
            s_decay_suffix[i] = acc_d;
        }
    }
    if (boundary && tid < recent) {
        const int at = m - recent + 1 + tid;
        float w = (at == m) ? 1.0f : dc;
        for (int i = at + 1; i < m; ++i) w *= ph->decay[i];
        s_gain[tid] = w;
    }
    __syncthreads();

    const int sub = tid >> 8;
    const int ltid = tid & 255;
    const int g = ltid & 7;
    const int row = ltid >> 3;
    const int i0 = g * kTileKeys;

    // Head-wide factors computed ONCE in sub==0 (all 512T run uniform shfl_xor_sync!).
    float fk = 0.0f, fq = 0.0f;
    if (sub == 0 && row < old_rank + m) {
        if (row < old_rank) {
            const float* rhs = ph->comp_v[row] + i0;
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                fk = fmaf(rhs[i], s_k[i0 + i], fk);
                fq = fmaf(rhs[i], s_q[i0 + i], fq);
            }
        } else {
            const auto* rhs = ph->journal[row - old_rank].k;
            uint4 v[2];
            __builtin_memcpy(v, rhs + i0, sizeof(v));
            const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float val = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                fk = fmaf(val, s_k[i0 + i], fk);
                fq = fmaf(val, s_q[i0 + i], fq);
            }
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        fk += __shfl_xor_sync(0xffffffffu, fk, off);
        fq += __shfl_xor_sync(0xffffffffu, fq, off);
    }
    if (sub == 0 && row < old_rank + m && g == 0) {
        s_factor_k[row] = fk;
        s_factor_q[row] = fq;
    }

    float kq_dot = 0.0f;
    if (sub == 1 && row == 0) {
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) {
            const float kv = boundary ? s_k[i0 + i] : dev_half_bits(dev_bits_half(s_k[i0 + i]));
            kq_dot = fmaf(kv, s_q[i0 + i], kq_dot);
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) kq_dot += __shfl_xor_sync(0xffffffffu, kq_dot, off);
    if (sub == 1 && row == 0 && g == 0) s_kq_sum = kq_dot;
    if (!boundary && tid < kHeadDim) {
        ph->journal[m].k[tid] = dev_bits_half(s_k[tid]);
    }

    // 2 passes x 2 concurrent slices = all 4 slices across ALL 32 MPs!
    const int subwarp = ltid >> 5;
    const int lane32 = ltid & 31;
    const float* v_head = qkv + (2 * k_heads + h) * kHeadDim;
    for (int pass = 0; pass < 2; ++pass) {
        const int slice = pass * 2 + sub;
        const int j = slice * kDecodeRows + row;
        if (ltid < kHeadDim) {
            const float ci = dev_half_bits(ph->smooth[slice][ltid]);
            const int col = partial_column(ltid);
            s_q_key[sub][col] = ci * s_q[ltid];
            s_k_key[sub][col] = ci * s_k[ltid];
        }
        const uint4 codes = load_codes(ph->residual[j] + i0);
        const unsigned signs = ph->residual_sign[j][g];
        std::uint64_t gscales = 0ull;
        __builtin_memcpy(&gscales, ph->group_scale[j] + i0 / kGroupDim, sizeof(gscales));
        __syncthreads();

        float sk = 0.0f, o = 0.0f;
        const std::uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
        for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
            float skg = 0.0f, og = 0.0f;
#pragma unroll
            for (int b = 0; b < kGroupDim; ++b) {
                const int i = group * kGroupDim + b;
                const float c = unpack_code(words[group], b, signs, i);
                const int col = partial_column(i0 + i);
                skg = fmaf(c, s_k_key[sub][col], skg);
                og = fmaf(c, s_q_key[sub][col], og);
            }
            const float scale = dev_half_bits(std::uint16_t(gscales >> (16 * group)));
            sk = fmaf(scale, skg, sk);
            o = fmaf(scale, og, o);
        }
        const float d0 = s_decay_suffix[0];
        sk *= d0;
        o *= d0;
        if (g < old_rank) {
            const float u = ph->comp_u[g][j] * d0;
            sk = fmaf(u, s_factor_k[g], sk);
            o = fmaf(u, s_factor_q[g], o);
        }
        for (int i = g; i < m; i += kRowLanes) {
            const float dj = s_decay_suffix[i + 1] * dev_half_bits(ph->journal[i].d[j]);
            sk = fmaf(dj, s_factor_k[old_rank + i], sk);
            o = fmaf(dj, s_factor_q[old_rank + i], o);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, off);
            o += __shfl_xor_sync(0xffffffffu, o, off);
        }
        if (g == 0) {
            const float raw_delta = (v_head[j] - dc * sk) * sh;
            const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
            const float d_val = boundary ? raw_delta : dev_half_bits(half_delta);
            s_out[j] = fmaf(d_val, s_kq_sum, dc * o);
            if (boundary) {
                s_bdelta[sub][row] = d_val;
            } else {
                ph->journal[m].d[j] = half_delta;
            }
        }

        if (boundary) {
            __syncthreads();
            float c[kTileKeys];
            load_boundary(ph, c, old_rank, 0, j);
            const int replay = min(m, m + 1 - recent);
            for (int r = 0; r < replay; ++r) {
                const float delta = dev_half_bits(ph->journal[r].d[j]);
                const float a_dec = ph->decay[r];
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) {
                    const float key = dev_half_bits(ph->journal[r].k[i0 + i]);
                    c[i] = fmaf(key, delta, a_dec * c[i]);
                }
            }
            float tail = dc;
            for (int r = replay; r < m; ++r) tail *= ph->decay[r];
            const float d_b = s_bdelta[sub][row];
            if (recent == 0) {
                update_tile(c, s_k + i0, dc, d_b);
            } else {
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) c[i] *= tail;
            }
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                const float u = s_gain[r] * (at == m ? d_b : dev_half_bits(ph->journal[at].d[j]));
                if (g == 0) ph->comp_u[r][j] = u;
            }
            if (g == 0) {
                for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
            }
            for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
                for (int gi = 0; gi < kGroupDim; ++gi) {
                    const int i = g_batch * kGroupDim + gi;
                    float aval = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
                    aval += __shfl_xor_sync(0xffffffffu, aval, 8);
                    aval += __shfl_xor_sync(0xffffffffu, aval, 16);
                    if (lane32 < kRowLanes) s_smooth_part[sub][gi][g][subwarp] = aval;
                }
                __syncthreads();
                if (ltid < kGroupDim * kRowLanes) {
                    const int gi = ltid / kRowLanes;
                    const int ln = ltid % kRowLanes;
                    const int col = ln * kTileKeys + g_batch * kGroupDim + gi;
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) sum += s_smooth_part[sub][gi][ln][w];
                    const auto bits = dev_bits_half(sqrtf(sum / float(kDecodeRows) + 1e-12f));
                    ph->smooth[slice][col] = bits;
                    s_inv[sub][col] = 1.0f / dev_half_bits(bits);
                }
                __syncthreads();
            }
            std::uint16_t sign = 0u;
#pragma unroll 2
            for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                float amax = 0.0f;
                bool finite = true;
#pragma unroll
                for (int b = 0; b < kGroupDim; ++b) {
                    const int i = group * kGroupDim + b;
                    c[i] *= s_inv[sub][i0 + i];
                    finite &= isfinite(c[i]);
                    amax = fmaxf(amax, fabsf(c[i]));
                }
                auto bits = finite ? dev_bits_half(amax > 0.0f ? amax / 255.0f : 1.0f) : kHalfNanBits;
                if (bits == 0u) bits = 1u;
                const float scale = dev_half_bits(bits);
                const float inv_scale = __fdividef(1.0f, scale);
                std::uint32_t qcodes = 0u;
#pragma unroll
                for (int b = 0; b < kGroupDim; ++b) {
                    const int i = group * kGroupDim + b;
                    const int code = finite ? __float2int_rn(fminf(255.0f, fmaxf(-255.0f, c[i] * inv_scale))) : 0;
                    qcodes |= (static_cast<std::uint32_t>(code) & 0xffu) << (b * 8);
                    sign |= std::uint16_t(code < 0) << i;
                }
                __builtin_memcpy(ph->residual[j] + i0 + group * kGroupDim, &qcodes, sizeof(qcodes));
                ph->group_scale[j][i0 / kGroupDim + group] = bits;
            }
            ph->residual_sign[j][g] = sign;
        }
        if (pass == 0) __syncthreads();
    }

    __syncthreads();
    if (boundary) {
        if (tid < kHeadDim) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = (at == m) ? s_k[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        }
        if (tid == 0) {
            ph->hdr.j_count = 0u;
            ph->hdr.rank = static_cast<unsigned>(recent);
        }
    } else if (tid == 0) {
        ph->decay[m] = dc;
        ph->hdr.j_count = static_cast<unsigned>(m + 1);
    }

    // Fused RMSNorm + o_norm + output gate + direct out & out_q8 (0 out DRAM round-trip, 0-barrier Q8_1!)
    const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
    float o_sq = o_val * o_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
    __syncthreads();

    float val = 0.0f;
    if (tid < kHeadDim) {
        const float sum = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
        const int at = h * kHeadDim + tid;
        val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z[at], output_sigmoid);
        out[at] = val;
    }
    if (out_q8) {
        float amax = fabsf(val);
        float qsum = val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        if (tid < kHeadDim) {
            auto* blocks = static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32);
            const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
            const float fs = strata::kernels::q8_1_finite(qsum);
            const int b = tid >> 5;
            blocks[b].qs[tid & 31] = q_i;
            if ((tid & 31) == 0) {
                blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
            }
        }
    }
}

#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave L5 (64-CTA): 1-barrier warp-shuffle multi-row conv+L2+gates+InitHead for speculative windows on MUSA/HIP (rows in 2..8).
// Launched with exact conv_heads CTAs; gates fold into b == 2 * k_heads (first V-head CTA) after past store.
template <bool InitHead = true>
__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_l2_gates_shfl_window_musa_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, float* __restrict__ past,
    float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    int k_heads, int v_heads, int rows, float eps,
    float* __restrict__ snap_past, std::size_t stride, unsigned snaps,
    float* __restrict__ state, int rank) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(blockIdx.x);
    const int d = int(threadIdx.x);
    if (b >= conv_heads) return;

    const int conv_dim = conv_heads * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const int c = b * kHeadDim + d;
    const bool is_q = b < k_heads;
    const bool is_qk = b < 2 * k_heads;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    const float* wc = conv_w + std::size_t(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + std::size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    __shared__ float sw[4];
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[std::size_t(t) * qg_stride + c];
        const float sum = fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))));
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = leap_snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + std::size_t(c) * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * dev_sigmoid(sum);
        if (is_qk) {
            float sq = y * y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += leap_shfl_xor32(sq, off);
            if ((d & 31) == 0) sw[d >> 5] = sq;
            __syncthreads();
            const float ss = (sw[0] + sw[1]) + (sw[2] + sw[3]);
#if !defined(__MUSA_BUILD__)
            y = y * rsqrtf(ss + eps);
#else
            y = y * herd::musa_math::rsqrtf_fast(ss + eps);
#endif
            if (is_q) y *= q_scale;
            if (t + 1 < rows) __syncthreads();
        }
        qkv_out[std::size_t(t) * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;

    if (b == 2 * k_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += int(blockDim.x)) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
#if !defined(__MUSA_BUILD__)
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
#else
            alpha_out[at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);
#endif
            beta_out[at] = dev_sigmoid(raw_b);
        }
    }

    if constexpr (InitHead) {
        if (b < v_heads) {
            auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(b) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (d == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[d] = dev_bits_half(1.0f);
                for (int i = d; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave K (Black Magic 1) / Wave R1-B (ROCm HIP): Native Raw-FP16 32-CTA x 512T register-resident 0-LMEM GDN kernels.
// Layout: each head stores [128][128] IEEE-754 FP16 in Row-Major [v_row][k_col] (8192 floats = 32 KiB/head).
// Thread mapping: 4 threads per row (row = tid >> 2 in 0..127, g = tid & 3 in 0..3).
// Each thread holds 4 named uint4 registers (s0..s3 = 16 half2 = 32 FP16 elements) with 4-way coalesced
// stride (k_block = p*4 + g, 8 contiguous FP16s/uint4 -> 100% coalesced 128B transactions, 0 B/thread LMEM!).
// Wave M10-A2: Streaming 128-bit float4 LDS + per-word __half22float2 + __floats2half2_rn eliminates
// 32 live f00..f37 FP32 registers across the pred warp reduction (drops VGPR 120-147 -> <=64-80, 0-ULP exact!).
__device__ __forceinline__ float raw_fp16_dot8_decay(uint4 w, float dc, const float* __restrict__ k8) {
    // Wave X12-A + X14-A: Convergent "+R" fences keep head32_512 at <=71 VGPR, 0 B LMEM spill on mp_21
    // (removing them explodes mcc to V=124, PRIV=140, costing +10 ms/beat!).
    // On AMDGCN dc stays in SGPR (0 VGPR); the cross-reduction CSE barrier lives on `w` at
    // raw_fp16_update8_dotq entry so LLVM cannot keep 32 unpacked v_cvt_f32_f16 live.
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4 ka = k4[0];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(dc));
#endif
    float p;
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
        const float f0 = v.x * dc;
        const float f1 = v.y * dc;
        p = f0 * ka.x;
        p = fmaf(f1, ka.y, p);
    }
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
        const float f2 = v.x * dc;
        const float f3 = v.y * dc;
        p = fmaf(f2, ka.z, p);
        p = fmaf(f3, ka.w, p);
    }
    const float4 kb = k4[1];
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
        const float f4 = v.x * dc;
        const float f5 = v.y * dc;
        p = fmaf(f4, kb.x, p);
        p = fmaf(f5, kb.y, p);
    }
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
        const float f6 = v.x * dc;
        const float f7 = v.y * dc;
        p = fmaf(f6, kb.z, p);
        p = fmaf(f7, kb.w, p);
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(p));
#endif
    return p;
}

__device__ __forceinline__ uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta,
                                                       const float* __restrict__ k8,
                                                       const float* __restrict__ q8,
                                                       float& o_acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Wave R9-D: Block AMDGPU GVN from keeping 32 unpacked v_cvt_f32_f16(s0..s3) FP32 VGPRs
    // live across the pred ds_swizzle reduction (keeps compact 16-VGPR uint4 s0..s3 live, 0-ULP exact).
    asm volatile("" : "+v"(w.x), "+v"(w.y), "+v"(w.z), "+v"(w.w));
#endif
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4* q4 = reinterpret_cast<const float4*>(q8);
    uint4 out_w;
    {
        const float4 ka = k4[0];
        const float4 qa = q4[0];
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
            const float f0 = v.x * dc;
            const float f1 = v.y * dc;
            const float n0 = fmaf(delta, ka.x, f0);
            const float n1 = fmaf(delta, ka.y, f1);
            o_acc = fmaf(n0, qa.x, o_acc);
            o_acc = fmaf(n1, qa.y, o_acc);
            const __half2 h = __floats2half2_rn(n0, n1);
            out_w.x = *reinterpret_cast<const unsigned int*>(&h);
        }
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
            const float f2 = v.x * dc;
            const float f3 = v.y * dc;
            const float n2 = fmaf(delta, ka.z, f2);
            const float n3 = fmaf(delta, ka.w, f3);
            o_acc = fmaf(n2, qa.z, o_acc);
            o_acc = fmaf(n3, qa.w, o_acc);
            const __half2 h = __floats2half2_rn(n2, n3);
            out_w.y = *reinterpret_cast<const unsigned int*>(&h);
        }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        // Wave R14-B: Retire ka/qa + o_acc for w.x/w.y and hold w.z/w.w packed until kb/qb starts
        // via pure data-dependency barrier (no memory clobber; eliminates 71..83 VGPR cliff on
        // ROCm clang 23 -> <=64 VGPR, 2 CTA/CU, 0-ULP exact).
        asm volatile("" : "+v"(out_w.x), "+v"(out_w.y), "+v"(o_acc), "+v"(w.z), "+v"(w.w));
#elif defined(__MUSA_ARCH__)
        // Wave X66: Retire ka/qa + o_acc for w.x/w.y and hold w.z/w.w packed until kb/qb starts
        // on MUSA so mcc releases ka/qa before loading kb/qb (0-ULP exact, pure register barrier).
        asm volatile("" : "+R"(out_w.x), "+R"(out_w.y), "+R"(o_acc), "+R"(w.z), "+R"(w.w));
#endif
    }
    {
        const float4 kb = k4[1];
        const float4 qb = q4[1];
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
            const float f4 = v.x * dc;
            const float f5 = v.y * dc;
            const float n4 = fmaf(delta, kb.x, f4);
            const float n5 = fmaf(delta, kb.y, f5);
            o_acc = fmaf(n4, qb.x, o_acc);
            o_acc = fmaf(n5, qb.y, o_acc);
            const __half2 h = __floats2half2_rn(n4, n5);
            out_w.z = *reinterpret_cast<const unsigned int*>(&h);
        }
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
            const float f6 = v.x * dc;
            const float f7 = v.y * dc;
            const float n6 = fmaf(delta, kb.z, f6);
            const float n7 = fmaf(delta, kb.w, f7);
            o_acc = fmaf(n6, qb.z, o_acc);
            o_acc = fmaf(n7, qb.w, o_acc);
            const __half2 h = __floats2half2_rn(n6, n7);
            out_w.w = *reinterpret_cast<const unsigned int*>(&h);
        }
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(out_w.x));
    asm volatile("" : "+R"(out_w.y));
    asm volatile("" : "+R"(out_w.z));
    asm volatile("" : "+R"(out_w.w));
    asm volatile("" : "+R"(o_acc));
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Wave R14-B: Retire kb/qb + o_acc before next s_i starts (zero cross-chunk VGPR overlap, 0-ULP exact).
    asm volatile("" : "+v"(out_w.z), "+v"(out_w.w), "+v"(o_acc));
#endif
    return out_w;
}

// Wave X58 Lever B: 128x128 symmetric per-row INT8 + FP16 scale GDN state compression.
// Stored in-place inside the existing 32 KiB/head slot: [0, 16384) int8_t[128][128] +
// [16384, 20480) 512x4 binary16 per-8 thread-private scales = 20480 B/head (-37.5% DRAM bandwidth, 0-barrier).
static_assert(kInt8RowScaleOffset == 16384u && kRawInt8HeadBytes == 20480u,
              "Wave X61 INT8 GDN state layout must be 16384 B matrix + 4096 B per-8 fp16 scales = 20480 B/head");

__device__ __forceinline__ float raw_int8_byte_to_float(unsigned int word, int shift) {
    return float(static_cast<signed char>(static_cast<unsigned char>((word >> shift) & 0xffu)));
}

__device__ __forceinline__ unsigned int raw_int8_quant_byte(float v, float inv_sc) {
    if (!isfinite(v) || inv_sc <= 0.0f) return 0u;
    int q = int(rintf(v * inv_sc));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return static_cast<unsigned int>(static_cast<unsigned char>(static_cast<signed char>(q)));
}

__device__ __forceinline__ float raw_int8_dot8_decay(uint2 w, float sc_dc, const float* __restrict__ k8) {
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4 ka = k4[0];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(sc_dc));
#endif
    float p = (raw_int8_byte_to_float(w.x, 0) * sc_dc) * ka.x;
    p = fmaf(raw_int8_byte_to_float(w.x, 8) * sc_dc, ka.y, p);
    p = fmaf(raw_int8_byte_to_float(w.x, 16) * sc_dc, ka.z, p);
    p = fmaf(raw_int8_byte_to_float(w.x, 24) * sc_dc, ka.w, p);
    const float4 kb = k4[1];
    p = fmaf(raw_int8_byte_to_float(w.y, 0) * sc_dc, kb.x, p);
    p = fmaf(raw_int8_byte_to_float(w.y, 8) * sc_dc, kb.y, p);
    p = fmaf(raw_int8_byte_to_float(w.y, 16) * sc_dc, kb.z, p);
    p = fmaf(raw_int8_byte_to_float(w.y, 24) * sc_dc, kb.w, p);
    return p;
}

__device__ __forceinline__ uint2 raw_int8_pack_4sc(float s0, float s1, float s2, float s3) {
    const unsigned int u0 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s0)));
    const unsigned int u1 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s1)));
    const unsigned int u2 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s2)));
    const unsigned int u3 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s3)));
    return make_uint2(u0 | (u1 << 16), u2 | (u3 << 16));
}

__device__ __forceinline__ void raw_int8_unpack_4sc(uint2 p, float& s0, float& s1, float& s2, float& s3) {
    s0 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.x & 0xffffu)));
    s1 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.x >> 16)));
    s2 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.y & 0xffffu)));
    s3 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.y >> 16)));
}

// Wave X61: Single-pass fused unpack + update + dotq + per-8 amax + quantize (0-barrier, 0-SMEM, 0-recompute).
__device__ __forceinline__ uint2 raw_int8_update8_dotq_requant(uint2 w, float sc_dc, float delta,
                                                               const float* __restrict__ k8,
                                                               const float* __restrict__ q8,
                                                               float& o_acc, float& out_sc) {
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4* q4 = reinterpret_cast<const float4*>(q8);
    const float4 ka = k4[0];
    const float4 qa = q4[0];
    const float n0 = fmaf(delta, ka.x, raw_int8_byte_to_float(w.x, 0) * sc_dc);
    const float n1 = fmaf(delta, ka.y, raw_int8_byte_to_float(w.x, 8) * sc_dc);
    const float n2 = fmaf(delta, ka.z, raw_int8_byte_to_float(w.x, 16) * sc_dc);
    const float n3 = fmaf(delta, ka.w, raw_int8_byte_to_float(w.x, 24) * sc_dc);
    o_acc = fmaf(n0, qa.x, o_acc);
    o_acc = fmaf(n1, qa.y, o_acc);
    o_acc = fmaf(n2, qa.z, o_acc);
    o_acc = fmaf(n3, qa.w, o_acc);
    const float4 kb = k4[1];
    const float4 qb = q4[1];
    const float n4 = fmaf(delta, kb.x, raw_int8_byte_to_float(w.y, 0) * sc_dc);
    const float n5 = fmaf(delta, kb.y, raw_int8_byte_to_float(w.y, 8) * sc_dc);
    const float n6 = fmaf(delta, kb.z, raw_int8_byte_to_float(w.y, 16) * sc_dc);
    const float n7 = fmaf(delta, kb.w, raw_int8_byte_to_float(w.y, 24) * sc_dc);
    o_acc = fmaf(n4, qb.x, o_acc);
    o_acc = fmaf(n5, qb.y, o_acc);
    o_acc = fmaf(n6, qb.z, o_acc);
    o_acc = fmaf(n7, qb.w, o_acc);
    const float a01 = fmaxf(isfinite(n0) ? fabsf(n0) : 0.0f, isfinite(n1) ? fabsf(n1) : 0.0f);
    const float a23 = fmaxf(isfinite(n2) ? fabsf(n2) : 0.0f, isfinite(n3) ? fabsf(n3) : 0.0f);
    const float a45 = fmaxf(isfinite(n4) ? fabsf(n4) : 0.0f, isfinite(n5) ? fabsf(n5) : 0.0f);
    const float a67 = fmaxf(isfinite(n6) ? fabsf(n6) : 0.0f, isfinite(n7) ? fabsf(n7) : 0.0f);
    const float amax = fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
    float new_sc = 0.0f;
    float inv_sc = 0.0f;
    if (isfinite(amax) && amax > 0.0f) {
        const __half h_sc = __float2half_rn(amax * (1.0f / 127.0f));
        new_sc = __half2float(h_sc);
        if (isfinite(new_sc) && new_sc > 0.0f) inv_sc = 1.0f / new_sc;
        else new_sc = 0.0f;
    }
    out_sc = new_sc;
    if (inv_sc <= 0.0f) return make_uint2(0u, 0u);
    uint2 out_w;
    out_w.x = raw_int8_quant_byte(n0, inv_sc) |
              (raw_int8_quant_byte(n1, inv_sc) << 8) |
              (raw_int8_quant_byte(n2, inv_sc) << 16) |
              (raw_int8_quant_byte(n3, inv_sc) << 24);
    out_w.y = raw_int8_quant_byte(n4, inv_sc) |
              (raw_int8_quant_byte(n5, inv_sc) << 8) |
              (raw_int8_quant_byte(n6, inv_sc) << 16) |
              (raw_int8_quant_byte(n7, inv_sc) << 24);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(out_w.x));
    asm volatile("" : "+R"(out_w.y));
#endif
    return out_w;
}

__global__ void __launch_bounds__(512) leap_gdn_int8_to_fp32_musa_kernel(
    const float* __restrict__ src_int8, float* __restrict__ dst_fp32) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const unsigned char* head_bytes =
        reinterpret_cast<const unsigned char*>(src_int8 + std::size_t(h) * kRawFp16HeadFloats);
    const uint2* sp = reinterpret_cast<const uint2*>(head_bytes) + std::size_t(row) * 16u;
    const uint2 sc_pack = reinterpret_cast<const uint2*>(head_bytes + kInt8RowScaleOffset)[tid];
    float sc_arr[4];
    raw_int8_unpack_4sc(sc_pack, sc_arr[0], sc_arr[1], sc_arr[2], sc_arr[3]);
    float* dp = dst_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const uint2 w = sp[kb];
        const float blk_sc = sc_arr[p];
        float* d8 = dp + kb * 8;
        d8[0] = raw_int8_byte_to_float(w.x, 0) * blk_sc;
        d8[1] = raw_int8_byte_to_float(w.x, 8) * blk_sc;
        d8[2] = raw_int8_byte_to_float(w.x, 16) * blk_sc;
        d8[3] = raw_int8_byte_to_float(w.x, 24) * blk_sc;
        d8[4] = raw_int8_byte_to_float(w.y, 0) * blk_sc;
        d8[5] = raw_int8_byte_to_float(w.y, 8) * blk_sc;
        d8[6] = raw_int8_byte_to_float(w.y, 16) * blk_sc;
        d8[7] = raw_int8_byte_to_float(w.y, 24) * blk_sc;
    }
}

__global__ void __launch_bounds__(512) leap_gdn_fp32_to_int8_musa_kernel(
    const float* __restrict__ src_fp32, float* __restrict__ dst_int8) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const float* sp = src_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
    unsigned char* head_bytes =
        reinterpret_cast<unsigned char*>(dst_int8 + std::size_t(h) * kRawFp16HeadFloats);
    uint2* dp = reinterpret_cast<uint2*>(head_bytes) + std::size_t(row) * 16u;
    float sc_arr[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const float* s8 = sp + kb * 8;
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = s8[j];
            if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
        }
        float blk_sc = 0.0f;
        float inv_sc = 0.0f;
        if (isfinite(amax) && amax > 0.0f) {
            const __half h_sc = __float2half_rn(amax * (1.0f / 127.0f));
            blk_sc = __half2float(h_sc);
            if (isfinite(blk_sc) && blk_sc > 0.0f) inv_sc = 1.0f / blk_sc;
            else blk_sc = 0.0f;
        }
        sc_arr[p] = blk_sc;
        uint2 w = make_uint2(0u, 0u);
        if (inv_sc > 0.0f) {
            w.x = raw_int8_quant_byte(s8[0], inv_sc) |
                  (raw_int8_quant_byte(s8[1], inv_sc) << 8) |
                  (raw_int8_quant_byte(s8[2], inv_sc) << 16) |
                  (raw_int8_quant_byte(s8[3], inv_sc) << 24);
            w.y = raw_int8_quant_byte(s8[4], inv_sc) |
                  (raw_int8_quant_byte(s8[5], inv_sc) << 8) |
                  (raw_int8_quant_byte(s8[6], inv_sc) << 16) |
                  (raw_int8_quant_byte(s8[7], inv_sc) << 24);
        }
        dp[kb] = w;
    }
    reinterpret_cast<uint2*>(head_bytes + kInt8RowScaleOffset)[tid] =
        raw_int8_pack_4sc(sc_arr[0], sc_arr[1], sc_arr[2], sc_arr[3]);
}

__global__ void __launch_bounds__(512) leap_gdn_raw_fp16_to_fp32_musa_kernel(
    const float* __restrict__ src_fp16, float* __restrict__ dst_fp32) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const uint4* sp = reinterpret_cast<const uint4*>(src_fp16 + std::size_t(h) * kRawFp16HeadFloats) + std::size_t(row) * 16u;
    float* dp = dst_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const uint4 w = sp[kb];
        float* d8 = dp + kb * 8;
        d8[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu)));
        d8[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x >> 16)));
        d8[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y & 0xffffu)));
        d8[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y >> 16)));
        d8[4] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z & 0xffffu)));
        d8[5] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z >> 16)));
        d8[6] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w & 0xffffu)));
        d8[7] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16)));
    }
}

__global__ void __launch_bounds__(512) leap_gdn_fp32_to_raw_fp16_musa_kernel(
    const float* __restrict__ src_fp32, float* __restrict__ dst_fp16) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const float* sp = src_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
    uint4* dp = reinterpret_cast<uint4*>(dst_fp16 + std::size_t(h) * kRawFp16HeadFloats) + std::size_t(row) * 16u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const float* s8 = sp + kb * 8;
        uint4 w;
        w.x = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[0]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[1]))) << 16);
        w.y = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[2]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[3]))) << 16);
        w.z = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[4]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[5]))) << 16);
        w.w = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[6]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[7]))) << 16);
        dp[kb] = w;
    }
}

template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT = false, int FIXED_ROWS = 0,
          bool WRITE_PH128 = false, bool ZERO_SHFL = false, bool PARK_ARGS = false,
          bool INT8_STATE = false, bool TID_ITER_FENCE = false, bool PRED_O_0SHFL = false,
          bool WRITE_HAMAX = false>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(
    const float* __restrict__ qkv_p,
    const float* __restrict__ dec_p,
    const float* __restrict__ shr_p,
    float* __restrict__ state_h,
    float* __restrict__ out_p,
    const float* __restrict__ z_p,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ q8_p,
    int h, int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state_base, std::size_t snap_stride, unsigned snaps,
    int ph128_row_base = 0, int ph128_total_rows = 0,
    float* __restrict__ head_amax_out = nullptr) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(!(WRITE_HAMAX && (WRITE_Q8 || WRITE_PH128)),
                  "WRITE_HAMAX requires FP32-only output");
    static_assert(!(PARK_ARGS && ZERO_SHFL),
                  "PARK_ARGS reuses the ZERO_SHFL reduction storage and cannot be combined with it");
    static_assert(!(PRED_O_0SHFL && ZERO_SHFL),
                  "PRED_O_0SHFL is only for ZERO_SHFL=false");
    struct GdnPredOBufEmpty { float a[1]; };
    struct GdnPredOBufFull { float a[kHeadDim]; };
    const int tid = int(threadIdx.x);
    // Wave X12-A: Power-of-two bitmask fast path eliminates 30-inst 64-bit Newton-Raphson div in bb.3.
    const int hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    const int row = tid >> 2;
    const int g = tid & 3;
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
    const uint32_t z_stride_u = uint32_t(z_row_stride);
    int loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if constexpr (WRITE_PH128 && FIXED_ROWS >= 2) {
        // Wave R18-B1: Prevent AMDGCN from hoisting FIXED_ROWS>=2 PH128 loop invariants across
        // iterations (drops head32<F2/F3/F4,P1> from 66/76 -> <=59 VGPR, 0 spill, 2 CTA/CU).
        asm volatile("" : "+s"(loop_rows));
    }
#endif
#if defined(__MUSA_ARCH__)
    if constexpr (FIXED_ROWS >= 2) {
        asm volatile("" : "+R"(loop_rows));
    }
#endif

    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint2* sp_i8 = reinterpret_cast<uint2*>(state_h) + std::size_t(row) * 16u;
    uint2* sc_i8_ptr =
        reinterpret_cast<uint2*>(reinterpret_cast<unsigned char*>(state_h) + kInt8RowScaleOffset);
    uint4 s0{}, s1{}, s2{}, s3{};
    uint2 q0{}, q1{}, q2{}, q3{};
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    if constexpr (INT8_STATE) {
        q0 = sp_i8[g];
        q1 = sp_i8[4 + g];
        q2 = sp_i8[8 + g];
        q3 = sp_i8[12 + g];
        raw_int8_unpack_4sc(sc_i8_ptr[tid], sc0, sc1, sc2, sc3);
    } else {
        s0 = sp[g];
        s1 = sp[4 + g];
        s2 = sp[8 + g];
        s3 = sp[12 + g];
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    alignas(8) __shared__ union {
        float s_red1[ZERO_SHFL ? kHeadDim : 1];
        unsigned char park_raw[PARK_ARGS ? 112 : 1];
    } s_red1_u;
    __shared__ typename std::conditional<PRED_O_0SHFL, GdnPredOBufFull, GdnPredOBufEmpty>::type s_po_u;
    __shared__ float s_warp[16];
    // Wave X44: warp0-only PH128 tail scratch (32 lanes; single slot when PH128 is off).
    __shared__ union {
        float s_ph_amax[WRITE_PH128 ? 32 : 1];
        std::uint32_t s_ph_lsum[WRITE_PH128 ? 32 : 1];
    } s_ph_u;
    struct OvGdnParkArgsFull {
        const float* qkv_p;
        const float* dec_p;
        const float* shr_p;
        float* out_p;
        const float* z_p;
        const float* o_norm;
        void* q8_p;
        float* snap_state_base;
        std::size_t z_row_stride;
        std::size_t snap_stride;
        float eps;
        unsigned snaps;
        int h;
        int k_heads;
        int v_heads;
        int ph128_row_base;
        int ph128_total_rows;
        bool output_sigmoid;
    };
    static_assert(!PARK_ARGS || sizeof(OvGdnParkArgsFull) <= 112,
                  "PARK_ARGS storage exceeds the reused s_red1 slot");
    if constexpr (PARK_ARGS) {
        auto& s_args = *reinterpret_cast<OvGdnParkArgsFull*>(s_red1_u.park_raw);
        if (tid == 0) {
            s_args.qkv_p = qkv_p;
            s_args.dec_p = dec_p;
            s_args.shr_p = shr_p;
            s_args.out_p = out_p;
            s_args.z_p = z_p;
            s_args.o_norm = o_norm;
            s_args.q8_p = q8_p;
            s_args.snap_state_base = snap_state_base;
            s_args.z_row_stride = z_row_stride;
            s_args.snap_stride = snap_stride;
            s_args.eps = eps;
            s_args.snaps = snaps;
            s_args.h = h;
            s_args.k_heads = k_heads;
            s_args.v_heads = v_heads;
            s_args.ph128_row_base = ph128_row_base;
            s_args.ph128_total_rows = ph128_total_rows;
            s_args.output_sigmoid = output_sigmoid;
        }
        __syncthreads();
    }

    const int k_off0 = g << 3;

#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        if constexpr (PARK_ARGS) {
            const __volatile__ auto& sa =
                *reinterpret_cast<OvGdnParkArgsFull*>(s_red1_u.park_raw);
            qkv_p = sa.qkv_p;
            dec_p = sa.dec_p;
            shr_p = sa.shr_p;
            out_p = sa.out_p;
            z_p = sa.z_p;
            o_norm = sa.o_norm;
            q8_p = sa.q8_p;
            snap_state_base = sa.snap_state_base;
            z_row_stride = sa.z_row_stride;
            snap_stride = sa.snap_stride;
            eps = sa.eps;
            snaps = sa.snaps;
            h = sa.h;
            k_heads = sa.k_heads;
            v_heads = sa.v_heads;
            ph128_row_base = sa.ph128_row_base;
            ph128_total_rows = sa.ph128_total_rows;
            output_sigmoid = sa.output_sigmoid;
        }
        if constexpr (FIXED_ROWS == 0) {
#if defined(__MUSA_ARCH__)
            asm volatile("" : "+R"(t) :: "memory");
#endif
        }
        if constexpr (TID_ITER_FENCE) {
#if defined(__MUSA_ARCH__)
            int tid_iter = int(threadIdx.x);
            asm volatile("" : "+R"(tid_iter));
#endif
        }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if constexpr (FIXED_ROWS >= 2) {
            // Wave R14-B: Prevent AMDGCN from overlapping FIXED_ROWS=3,4 induction state across
            // iterations (drops F3/F4 from 65 -> <=64 VGPR, 0 spill, unlocking 2 CTA/CU).
            asm volatile("" : "+s"(t));
        }
#endif
        const float* qkv_t = qkv_p + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
            if constexpr (!INLINE_L2_QK) s_q[tid] = qk_val;
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
            if constexpr (!INLINE_L2_QK) s_k[tid - kHeadDim] = qk_val;
        } else if (tid < 3 * kHeadDim) {
            s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        }
        if constexpr (INLINE_L2_QK) {
            static_assert(kHeadDim == 128, "INLINE_L2_QK kInvSqrtHeadDim assumes kHeadDim == 128");
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f) == 0x3db504f3
            // Wave X28-B: Restore 0-shfl SMEM reduction for high-CTA seqs8 (256 CTA x 512T = 32 sub-warps/MP
            // Cluster mutex contention) while keeping 32-CTA contention-free warp-shuffle intact when ZERO_SHFL=false.
            if constexpr (ZERO_SHFL) {
                if (tid < kHeadDim) {
                    s_q[tid] = qk_val * qk_val;
                } else if (tid < 2 * kHeadDim) {
                    s_k[tid - kHeadDim] = qk_val * qk_val;
                }
                __syncthreads();
                if constexpr (EXACT_SQRT) {
                    if (tid < 16) {
                        s_out[tid] = musa_fold_sum128_lane(s_q, tid);
                    } else if (tid >= kHeadDim && tid < kHeadDim + 16) {
                        s_out[16 + (tid - kHeadDim)] = musa_fold_sum128_lane(s_k, tid - kHeadDim);
                    }
                    __syncthreads();
                    if (tid == 0 || tid == kHeadDim) {
                        const float* b = (tid == 0) ? s_out : (s_out + 16);
                        float r0 = 0.0f, r1 = 0.0f;
#pragma unroll 1
                        for (int half = 0; half < 2; ++half) {
                            const float* hb = b + half * 8;
                            const float q0 = (hb[0] + hb[1]) + (hb[2] + hb[3]);
                            const float q1 = (hb[4] + hb[5]) + (hb[6] + hb[7]);
                            if (half == 0) r0 = q0 + q1;
                            else           r1 = q0 + q1;
                        }
                        const float ss = r0 + r1;
                        s_warp[tid >> 5] = sqrtf(ss + eps);
                    }
                } else {
                    if (tid < 64) {
                        const int w = tid >> 3;
                        const int j = tid & 7;
                        const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
                        s_out[tid] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
                    }
                    __syncthreads();
                    if (tid < 8) {
                        const float* p = s_out + tid * 8;
                        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const float bj = p[j] + p[j + 4];
                            if (j == 0)      b0 = bj;
                            else if (j == 1) b1 = bj;
                            else if (j == 2) b2 = bj;
                            else             b3 = bj;
                        }
                        s_warp[tid] = (b0 + b2) + (b1 + b3);
                    }
                }
            } else {
                if constexpr (EXACT_SQRT) {
                    if (tid < kHeadDim) {
                        s_q[tid] = qk_val * qk_val;
                    } else if (tid < 2 * kHeadDim) {
                        s_k[tid - kHeadDim] = qk_val * qk_val;
                    }
                    __syncthreads();

                    // Match block_sum_128: fold the eight strided terms before the sixteen-lane tree.
                    // Wave CDM-9E (E2): Compute scalar sqrtf(ss + eps) on 2 lanes (tid==0, tid==128) and
                    // broadcast via s_warp[0]/[4] (cuts 256 -> 2 SFU sqrtf calls, 0-ULP bit-exact!).
                    const int lane = tid % kHeadDim;
                    if (tid < 2 * kHeadDim && lane < 32) {
                        const float* squares = (tid < kHeadDim) ? s_q : s_k;
                        float ss = (lane < 16) ? musa_fold_sum128_lane(squares, lane) : 0.0f;
#pragma unroll
#if defined(__MUSA_BUILD__)
                        for (int off = 1; off <= 8; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
#else
                        for (int off = 1; off <= 8; off <<= 1) ss += leap_shfl_xor32(ss, off);
#endif
                        if (lane == 0) s_warp[tid >> 5] = sqrtf(ss + eps);
                    }
                    // The barrier below publishes both denominators before any thread overwrites the squares.
                } else {
                    // Wave X12-A: Guard warp-reduce to active Warps 0..7 (eliminates 8 dead warps x 5 MUTEX_LOCK_CLUSTER).
                    if (tid < 2 * kHeadDim) {
                        float sq = qk_val * qk_val;
#pragma unroll
#if defined(__MUSA_BUILD__)
                        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
#else
                        for (int off = 16; off > 0; off >>= 1) sq += leap_shfl_xor32(sq, off);
#endif
                        if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
                    }
                }
            }
            __syncthreads();
            if (tid < kHeadDim) {
                if constexpr (EXACT_SQRT) {
                    const float denom = s_warp[0];
                    s_q[tid] = (qk_val / denom) * kInvSqrtHeadDim;
                } else {
                    const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
#if !defined(__MUSA_BUILD__)
                    s_q[tid] = qk_val * rsqrtf(ss + eps) * kInvSqrtHeadDim;
#else
                    s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
#endif
                }
            } else if (tid < 2 * kHeadDim) {
                if constexpr (EXACT_SQRT) {
                    const float denom = s_warp[4];
                    s_k[tid - kHeadDim] = qk_val / denom;
                } else {
                    const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
#if !defined(__MUSA_BUILD__)
                    s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps);
#else
                    s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
#endif
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }

#if defined(__MUSA_ARCH__)
        if constexpr (INT8_STATE) {
            asm volatile("" : "+R"(q0.x)); asm volatile("" : "+R"(q0.y));
            asm volatile("" : "+R"(q1.x)); asm volatile("" : "+R"(q1.y));
            asm volatile("" : "+R"(q2.x)); asm volatile("" : "+R"(q2.y));
            asm volatile("" : "+R"(q3.x)); asm volatile("" : "+R"(q3.y));
        } else {
            asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
            asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
            asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
            asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
            asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
            asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
            asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
            asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
        }
#endif
        const float dc = dec_p[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = shr_p[std::size_t(t) * std::size_t(v_heads) + h];
        float pred = 0.0f;
        if constexpr (INT8_STATE) {
            pred = raw_int8_dot8_decay(q0, sc0 * dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred += raw_int8_dot8_decay(q1, sc1 * dc, s_k + k_off0 + 32);
            asm volatile("" ::: "memory");
            pred += raw_int8_dot8_decay(q2, sc2 * dc, s_k + k_off0 + 64);
            asm volatile("" ::: "memory");
            pred += raw_int8_dot8_decay(q3, sc3 * dc, s_k + k_off0 + 96);
        } else {
            pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        }
        if constexpr (ZERO_SHFL) {
            if (g == 0)      s_out[row] = pred;
            else if (g == 2) s_red1_u.s_red1[row] = pred;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + pred;
            else if (g == 3) s_red1_u.s_red1[row] = s_red1_u.s_red1[row] + pred;
            __syncthreads();
            pred = s_out[row] + s_red1_u.s_red1[row];
        } else if constexpr (PRED_O_0SHFL) {
            if (g == 0)      s_out[row] = pred;
            else if (g == 2) s_po_u.a[row] = pred;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + pred;
            else if (g == 3) s_po_u.a[row] = s_po_u.a[row] + pred;
            __syncthreads();
            pred = s_out[row] + s_po_u.a[row];
        } else {
#if defined(__MUSA_BUILD__)
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
#else
            pred += leap_shfl_xor32(pred, 1);
            pred += leap_shfl_xor32(pred, 2);
#endif
        }

        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        if constexpr (INT8_STATE) {
            if (v_heads > 0) {
                q0 = raw_int8_update8_dotq_requant(q0, sc0 * dc, delta, s_k + k_off0, s_q + k_off0, o, sc0);
            }
            asm volatile("" ::: "memory");
            q1 = raw_int8_update8_dotq_requant(q1, sc1 * dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o, sc1);
            asm volatile("" ::: "memory");
            q2 = raw_int8_update8_dotq_requant(q2, sc2 * dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o, sc2);
            asm volatile("" ::: "memory");
            q3 = raw_int8_update8_dotq_requant(q3, sc3 * dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o, sc3);
        } else {
            // Wave X33-C2 (Variant A2): runtime-true CTA-uniform guard splits bb.157 so the pred barrier
            // and the ZERO_SHFL WAR __syncthreads() no longer share one basic block (eliminates the
            // invalid 1,3,0,0 BARRIER_LM encoding and maxBarPerBB=2 deadlock while preserving every
            // barrier and strict 0-ULP arithmetic).
            if (v_heads > 0) {
                s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
            }
            asm volatile("" ::: "memory");
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
            asm volatile("" ::: "memory");
            s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
            asm volatile("" ::: "memory");
            s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
        }
        float o_val = 0.0f;
        if constexpr (ZERO_SHFL) {
            __syncthreads();
            if (g == 0)      s_out[row] = o;
            else if (g == 2) s_red1_u.s_red1[row] = o;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + o;
            else if (g == 3) s_red1_u.s_red1[row] = s_red1_u.s_red1[row] + o;
            __syncthreads();

            // Wave M5-B1 + Wave X2 + Wave X28-B: Disjoint s_warp[8..11] + 0-shfl RMSNorm via dead s_v[0..127].
            if (tid < kHeadDim) {
                o_val = s_out[tid] + s_red1_u.s_red1[tid];
                s_v[tid] = o_val * o_val;
            }
            __syncthreads();
            if (tid < 4) {
                const float* p = s_v + tid * 32;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float u_lo = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                    const float u_hi = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                    const float bj = u_lo + u_hi;
                    if (j == 0)      b0 = bj;
                    else if (j == 1) b1 = bj;
                    else if (j == 2) b2 = bj;
                    else             b3 = bj;
                }
                s_warp[8 + tid] = (b0 + b2) + (b1 + b3);
            }
            __syncthreads();
        } else if constexpr (PRED_O_0SHFL) {
            __syncthreads();
            if (g == 0)      s_out[row] = o;
            else if (g == 2) s_po_u.a[row] = o;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + o;
            else if (g == 3) s_po_u.a[row] = s_po_u.a[row] + o;
            __syncthreads();
            if (tid < kHeadDim) {
                o_val = s_out[tid] + s_po_u.a[tid];
                float o_sq = o_val * o_val;
#pragma unroll
#if defined(__MUSA_BUILD__)
                for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
#else
                for (int off = 16; off > 0; off >>= 1) o_sq += leap_shfl_xor32(o_sq, off);
#endif
                if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
            }
            __syncthreads();
        } else {
#if defined(__MUSA_BUILD__)
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
#else
            o += leap_shfl_xor32(o, 1);
            o += leap_shfl_xor32(o, 2);
#endif

            if (g == 0) s_out[row] = o;
            __syncthreads();

            // Wave M5-B1: Disjoint s_warp[8..11] for RMSNorm breaks WAR with next-row INLINE_L2_QK s_warp[0..7],
            // eliminating the inter-row __syncthreads() across rows >= 2 with zero extra SMEM!
            if (tid < kHeadDim) {
                o_val = s_out[tid];
                float o_sq = o_val * o_val;
#pragma unroll
#if defined(__MUSA_BUILD__)
                for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
#else
                for (int off = 16; off > 0; off >>= 1) o_sq += leap_shfl_xor32(o_sq, off);
#endif
                if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
            }
            __syncthreads();
        }

        float val = 0.0f;
        const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
        if (tid < kHeadDim) {
            const float z_val = z_p[uint32_t(t) * z_stride_u + uint32_t(h) * uint32_t(kHeadDim) + uint32_t(tid)];
            const float on_val = o_norm[tid];
            const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
#if defined(__MUSA_BUILD__)
            val = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps) * on_val * dev_output_gate(z_val, output_sigmoid);
#else
            val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * on_val * dev_output_gate(z_val, output_sigmoid);
#endif
            if constexpr (!WRITE_PH128) {
                out_p[out_base + tid] = val;
            } else {
                if (out_p) out_p[out_base + tid] = val;
            }
        }
        if constexpr (WRITE_HAMAX) {
            if (head_amax_out) {
                if (tid < kHeadDim) {
                    float am = fabsf(val);
#pragma unroll
#if defined(__MUSA_BUILD__)
                    for (int off = 16; off > 0; off >>= 1) {
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                    }
#else
                    for (int off = 16; off > 0; off >>= 1) {
                        am = fmaxf(am, leap_shfl_xor32(am, off));
                    }
#endif
                    if ((tid & 31) == 0) s_warp[12 + (tid >> 5)] = am;
                }
                __syncthreads();
                if (tid == 0) {
                    const float hmax = fmaxf(fmaxf(s_warp[12], s_warp[13]), fmaxf(s_warp[14], s_warp[15]));
                    head_amax_out[uint32_t(t) * uint32_t(v_heads) + uint32_t(h)] = hmax;
                }
            }
        }
        if constexpr (WRITE_PH128) {
            // Wave X12-A: Native addrspace(1) q8_p + dead s_out[0..127] single-barrier PH128 (+0 B SMEM).
            // Eliminates 4-warp MUTEX contention (tid<128 only stores s_out[tid]=val), generic ST_B32
            // dispatch, and inter-row Barrier B (s_out is untouched by next-row qkv/INLINE_L2_QK
            // before its barrier, letting Warps 1..15 overlap snap ST_B128 + next-row qkv with Warp 0).
            if (q8_p) {
                if (tid < kHeadDim) {
                    s_out[tid] = val;
                }
                __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
                if (tid < 32) {
                    // Wave R18-B1: HIP Wave32 single-load shuffle reduction for 128-dim head amax & sum
                    // (eliminates 32x32 O(32) scan, drops VGPR <= 59, 0 spill, 0 rcpf, bit-exact 0-ULP).
                    const float4* const so4 = reinterpret_cast<const float4*>(s_out);
                    const float4 qv = so4[tid];
                    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)),
                                     fmaxf(fabsf(qv.z), fabsf(qv.w)));
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float amax = am;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    uint32_t packed = 0x80808080u;
                    uint32_t lsum = 4u * 128u;
                    if (amax > 0.0f) {
                        auto q_byte = [&](float v) -> uint32_t {
                            int q = int(rintf(v * inv));
                            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                            return uint32_t(q + 128);
                        };
                        uint32_t b = q_byte(qv.x);
                        packed = b;
                        lsum = b;
                        b = q_byte(qv.y);
                        packed |= (b << 8);
                        lsum += b;
                        b = q_byte(qv.z);
                        packed |= (b << 16);
                        lsum += b;
                        b = q_byte(qv.w);
                        packed |= (b << 24);
                        lsum += b;
                    }
                    lsum += __shfl_xor(lsum, 16, 32);
                    lsum += __shfl_xor(lsum, 8, 32);
                    lsum += __shfl_xor(lsum, 4, 32);
                    lsum += __shfl_xor(lsum, 2, 32);
                    lsum += __shfl_xor(lsum, 1, 32);
                    auto* base_u8 = static_cast<uint8_t*>(q8_p);
                    const uint32_t ph_tot = (ph128_total_rows > 0) ? uint32_t(ph128_total_rows) : uint32_t(loop_rows);
                    const uint32_t ph_row = uint32_t(ph128_row_base + t);
                    const uint32_t dst_u32_off = (ph_row * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                    reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
                    if (tid == 0) {
                        const uint32_t h_sum = lsum;
                        const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const uint32_t h_slot = ph_row * uint32_t(v_heads) + uint32_t(h);
                        const uint32_t sc_off = ph_tot * d_inner;
                        const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                        reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                        reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
                    }
                }
#else
                {
                    // Wave X44: MUSA/CUDA 32-lane SMEM reduction (0-shfl per the 512T iron law).
                    // The bare block balances braces across the HIP/non-HIP split: HIP keeps
                    // its `if (tid < 32)` guard, while here all threads must reach the two
                    // convergent __syncthreads() below (a barrier inside `tid < 32` would hang).
                    // amax is a max and h_sum an integer sum, so combining per-lane partials is
                    // bit-identical (0-ULP): each lane reads only its own float4 of s_out,
                    // quantizes only its own 4 values, and partials combine in lane order.
                    // s_ph_* scratch is warp0-only and warp0 program order plus the next row
                    // existing barriers keep it race-free without a trailing barrier.
                    const float4* const so4 = reinterpret_cast<const float4*>(s_out);
                    float4 qv{};
                    if (tid < 32) {
                        qv = so4[tid];
                        float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
                        am = fmaxf(am, fabsf(qv.z));
                        am = fmaxf(am, fabsf(qv.w));
                        s_ph_u.s_ph_amax[tid] = am;
                    }
                    __syncthreads();
                    float amax = 0.0f;
                    if (tid < 32) {
                        float am = 0.0f;
                        for (int k = 0; k < 32; ++k) am = fmaxf(am, s_ph_u.s_ph_amax[k]);
                        amax = am;
                    }
                    __syncthreads();
                    if (tid < 32) {
#if defined(__MUSA_BUILD__)
                        const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
#else
                        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif
                        auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                            int q = __float2int_rn(v * inv);
#else
                            int q = int(rintf(v * inv));
#endif
                            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                            return uint32_t(q + 128);
                        };
                        uint32_t packed = 0x80808080u;
                        uint32_t lsum = 4u * 128u;
                        if (amax > 0.0f) {
                            uint32_t b = q_byte(qv.x);
                            packed = b;
                            lsum = b;
                            b = q_byte(qv.y);
                            packed |= (b << 8);
                            lsum += b;
                            b = q_byte(qv.z);
                            packed |= (b << 16);
                            lsum += b;
                            b = q_byte(qv.w);
                            packed |= (b << 24);
                            lsum += b;
                        }
                        s_ph_u.s_ph_lsum[tid] = lsum;
                        auto* base_u8 = static_cast<uint8_t*>(q8_p);
                        const uint32_t ph_row = uint32_t(ph128_row_base + t);
                        const uint32_t dst_u32_off = (ph_row * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                        reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t h_sum = 128u * 128u;
                        if (amax > 0.0f) {
                            uint32_t s = 0u;
                            for (int k = 0; k < 32; ++k) s += s_ph_u.s_ph_lsum[k];
                            h_sum = s;
                        }
                        auto* base_u8 = static_cast<uint8_t*>(q8_p);
                        const uint32_t ph_tot = (ph128_total_rows > 0) ? uint32_t(ph128_total_rows) : uint32_t(loop_rows);
                        const uint32_t ph_row = uint32_t(ph128_row_base + t);
                        const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const uint32_t h_slot = ph_row * uint32_t(v_heads) + uint32_t(h);
                        const uint32_t sc_off = ph_tot * d_inner;
                        const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                        reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                        reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
                    }
                }
#endif
            }
        }
        if constexpr (WRITE_Q8) {
#if defined(__MUSA_BUILD__)
            if constexpr (ZERO_SHFL) {
                if (q8_p) {
                    if (tid < kHeadDim) s_q[tid] = val;
                    __syncthreads();
                    if (tid < 4) {
                        const float* p = s_q + tid * 32;
                        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const float a0 = p[j], a1 = p[j + 16], a2 = p[j + 8], a3 = p[j + 24];
                            const float b0 = p[j + 4], b1 = p[j + 20], b2 = p[j + 12], b3 = p[j + 28];
                            const float am_lo = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                            const float am_hi = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
                            const float amj = fmaxf(am_lo, am_hi);
                            const float qs_lo = (a0 + a1) + (a2 + a3);
                            const float qs_hi = (b0 + b1) + (b2 + b3);
                            const float qsj = qs_lo + qs_hi;
                            if (j == 0)      { m0 = amj; q0 = qsj; }
                            else if (j == 1) { m1 = amj; q1 = qsj; }
                            else if (j == 2) { m2 = amj; q2 = qsj; }
                            else             { m3 = amj; q3 = qsj; }
                        }
                        s_k[tid] = fmaxf(fmaxf(m0, m2), fmaxf(m1, m3));
                        s_k[4 + tid] = (q0 + q2) + (q1 + q3);
                    }
                    __syncthreads();
                    if (tid < kHeadDim) {
                        const int b = tid >> 5;
                        const float amax = s_k[b];
                        const float qsum = s_k[4 + b];
                        auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                    if (t + 1 < loop_rows) __syncthreads();
                }
            } else {
                if (q8_p && tid < kHeadDim) {
                    float amax = fabsf(val);
                    float qsum = val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                    }
                    auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                    const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                    const float fs = strata::kernels::q8_1_finite(qsum);
                    const int b = tid >> 5;
                    blocks[b].qs[tid & 31] = q_i;
                    if ((tid & 31) == 0) {
                        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                    }
                }
            }
#else
            if (q8_p && tid < kHeadDim) {
                float amax = fabsf(val);
                float qsum = val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, leap_shfl_xor32(amax, off));
                    qsum += leap_shfl_xor32(qsum, off);
                }
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                const float fs = strata::kernels::q8_1_finite(qsum);
                const int b = tid >> 5;
                blocks[b].qs[tid & 31] = q_i;
                if ((tid & 31) == 0) {
                    blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                    blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                }
            }
#endif
        }
        if (snap_state_base && leap_snap_hit(snaps, t)) {
            float* snap_h = snap_state_base + std::size_t(h) * kRawFp16HeadFloats +
                            leap_snap_off(snap_stride, snaps, t);
            if constexpr (INT8_STATE) {
                uint2* snp_i8 = reinterpret_cast<uint2*>(snap_h) + std::size_t(row) * 16u;
                snp_i8[g] = q0;
                snp_i8[4 + g] = q1;
                snp_i8[8 + g] = q2;
                snp_i8[12 + g] = q3;
                reinterpret_cast<uint2*>(
                    reinterpret_cast<unsigned char*>(snap_h) + kInt8RowScaleOffset)[tid] =
                    raw_int8_pack_4sc(sc0, sc1, sc2, sc3);
            } else {
                uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
                snp[g] = s0;
                snp[4 + g] = s1;
                snp[8 + g] = s2;
                snp[12 + g] = s3;
            }
        }
    }

    if constexpr (INT8_STATE) {
        sp_i8[g] = q0;
        sp_i8[4 + g] = q1;
        sp_i8[8 + g] = q2;
        sp_i8[12 + g] = q3;
        sc_i8_ptr[tid] = raw_int8_pack_4sc(sc0, sc1, sc2, sc3);
    } else {
        sp[g] = s0;
        sp[4 + g] = s1;
        sp[8 + g] = s2;
        sp[12 + g] = s3;
    }
}

template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true,
          int FIXED_ROWS = 0, bool WRITE_PH128 = false, bool INT8_STATE = false,
          bool PARK_ARGS = false, bool TID_ITER_FENCE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    SeqBatch seqs,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, int rows_in,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in,
    int total_rows = 0) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(FIXED_ROWS == 0 ||
                  (((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8)) &&
                   !USE_SEQS && INLINE_L2_QK && !WRITE_Q8),
                  "FIXED_ROWS requires single-sequence inline-L2 no-Q8 rows 1..8");
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    int rows = (FIXED_ROWS == 0) ? rows_in : FIXED_ROWS;
    unsigned snaps = snaps_in;
    float* state_h = nullptr;
    float* snap_state_base = nullptr;
    const float* qkv_p = qkv;
    const float* dec_p = decay;
    const float* shr_p = share;
    float* out_p = out;
    const float* z_p = z_base;
    void* q8_p = (WRITE_Q8 || WRITE_PH128) ? out_q8 : nullptr;
    int ph128_first = 0;

    if constexpr (USE_SEQS) {
        const int s = int(blockIdx.y);
        if (s >= seqs.n) return;
        const int first = seqs.first[s];
        ph128_first = first;
        rows = seqs.rows[s];
        state_h = seqs.state[s] + std::size_t(h) * kRawFp16HeadFloats;
        snap_state_base = seqs.snap[s];
        snaps = snap_state_base ? 1u : 0u;
        qkv_p = qkv + std::size_t(first) * row_n;
        dec_p = decay + std::size_t(first) * std::size_t(v_heads);
        shr_p = share + std::size_t(first) * std::size_t(v_heads);
        out_p = WRITE_PH128 ? nullptr : (out + std::size_t(first) * d_inner);
        z_p = z_base + std::size_t(first) * z_row_stride;
        if constexpr (WRITE_Q8) {
            q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
        }
    } else {
        state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        snap_state_base = snap_state;
    }

    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE, TID_ITER_FENCE>(
        qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snap_state_base,
        USE_SEQS ? std::size_t(0) : snap_stride, snaps, ph128_first, total_rows);
}

// Wave X94 (2B-1, O-24): Standalone head32 512T FIXED_ROWS=2 kernel emitting per-head
// amax[t * v_heads + h] via s_warp[12..15] (+0 B SMEM, 0 atomics, strict 0-ULP).
template <bool PARK_ARGS = false, bool TID_ITER_FENCE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_hamax_r2_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    float* __restrict__ head_amax_out,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in) {
    const int h = int(blockIdx.x);
    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    leap_q4_gdn_raw_fp16_head32_512_musa_body<
        true, false, false, 2, false, false, PARK_ARGS, false, TID_ITER_FENCE, false, true>(
        qkv, decay, share, state_h, out, z_base, z_row_stride, o_norm, nullptr,
        h, k_heads, v_heads, 2, eps, output_sigmoid, snap_state, snap_stride, snaps_in,
        0, 0, head_amax_out);
}

#if defined(__MUSA_BUILD__)
#include "gdn_head32_staged.cuh"

// Wave X100: Standalone strict-equivalent raw-FP16 head32 v-split producer (64 CTA x 256T).
// Each CTA owns one 64-row tile of one head and preserves the active 4-thread/row state mapping,
// INLINE_L2_QK reductions, dot/update order, snapshot writes, and final state writeback. It writes
// unnormalized output plus four o_sq segments for the existing exact-gate scale consumer.
__global__ void __launch_bounds__(256, 4)
leap_q4_gdn_raw_fp16_head32_vsplit2_256_r2_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    int k_heads, int v_heads,
    float eps,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    const int h = int(blockIdx.x) >> 1;
    const int tile = int(blockIdx.x) & 1;
    const int tid = int(threadIdx.x);
    const int local_row = tid >> 2;
    const int g = tid & 3;
    const int row = tile * 64 + local_row;
    const int hk = h & (k_heads - 1);
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
    const int k_off0 = g << 3;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[64];
    __shared__ float s_out[64];
    __shared__ float s_warp[8];
    static_assert(sizeof(s_q) + sizeof(s_k) + sizeof(s_v) + sizeof(s_out) + sizeof(s_warp) == 1568u,
                  "head32 vsplit2_256 raw SMEM must stay 1,568 B");

    float* state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0{}, s1{}, s2{}, s3{};

#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        asm volatile("" : "+R"(t) :: "memory");
        const float* qkv_t = qkv + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        }
        if (tid < 64) {
            s_v[tid] = qkv_t[(2 * k_heads + h) * kHeadDim + tile * 64 + tid];
        }

        if (tid < 2 * kHeadDim) {
            float sq = qk_val * qk_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
        }
        __syncthreads();

        constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
        if (tid < kHeadDim) {
            const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
        } else if (tid < 2 * kHeadDim) {
            const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
            s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
        }
        __syncthreads();

        if (t == 0) {
            s0 = sp[g];
            s1 = sp[4 + g];
            s2 = sp[8 + g];
            s3 = sp[12 + g];
        }
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));

        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);

        const float delta = (s_v[local_row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        asm volatile("" ::: "memory");
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        asm volatile("" ::: "memory");
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (g == 0) s_out[local_row] = o;
        __syncthreads();

        if (tid < 64) {
            const float o_val = s_out[tid];
            out[uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim) + uint32_t(tile * 64 + tid)] = o_val;
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) {
                const int seg = tile * 2 + (tid >> 5);
                float* ss_outputs = ss_out;
                const std::size_t out_idx = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * 4u + std::size_t(seg);
                ss_outputs[out_idx] = o_sq;
            }
        }

        if (snap_state && leap_snap_hit(snaps, t)) {
            float* snap_h = snap_state + std::size_t(h) * kRawFp16HeadFloats +
                            leap_snap_off(snap_stride, snaps, t);
            uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
            snp[12 + g] = s3;
        }
        __syncthreads();
    }

    sp[g] = s0;
    sp[4 + g] = s1;
    sp[8 + g] = s2;
    sp[12 + g] = s3;
}
#endif

#if defined(__MUSA_BUILD__)
// Wave X96 (Campaign 3 Stage 2, O-24): Standalone sibling-tree raw-FP16 GDN state-only kernel
// for FIXED_ROWS in {3, 4} with parent = {-1, 0, 0[, 0]}.
// - t == 0: load S_init from state_h -> step row 0 -> store post-row0 S_root to snap_slot[0].
// - t == 1: step row 1 from in-register S_root -> store S_cand0 to snap_slot[1].
// - t >= 2: reload S_root from snap_slot[0] (4x uint4 hot SLC hit, +0 VGPR, +0 VRAM) -> step row t;
//           if t < FIXED_ROWS - 1 store to snap_slot[t], else store final S_cand{rows-2} to state_h.
// Strict 0-ULP arithmetic parity with head32_512_musa_body<INLINE_L2_QK=true, WRITE_Q8=false>,
// priv=0, atom=0, .has_barrier=true.
template <int FIXED_ROWS>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride) {
    static_assert(FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel requires FIXED_ROWS in {3, 4}");
    static_assert(kHeadDim == 128, "sibling_rN assumes kHeadDim == 128");
    constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f) == 0x3db504f3

    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    const int row = tid >> 2;
    const int g = tid & 3;
    const int k_off0 = g * 8;
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
    const uint32_t z_stride_u = uint32_t(z_row_stride);
    int loop_rows = FIXED_ROWS;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(loop_rows));
#endif

    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    float* const snap_h0 = snap_state + std::size_t(h) * kRawFp16HeadFloats;
    uint4* const sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4* const snp0 = reinterpret_cast<uint4*>(snap_h0) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    uint4 s1 = sp[4 + g];
    uint4 s2 = sp[8 + g];
    uint4 s3 = sp[12 + g];

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[12];

    for (int t = 0; t < loop_rows; ++t) {
        if (t >= 2) {
            // Reload post-row0 root state S_root from snap_slot[0] (hot SLC hit, +0 VGPR).
            s0 = snp0[g];
            s1 = snp0[4 + g];
            s2 = snp0[8 + g];
            s3 = snp0[12 + g];
        }

        const float* qkv_t = qkv + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        } else if (tid < 3 * kHeadDim) {
            s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        }

        if (tid < 2 * kHeadDim) {
            float sq = qk_val * qk_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < kHeadDim) {
            const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
        } else if (tid < 2 * kHeadDim) {
            const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
            s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
        }
        __syncthreads();

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
#endif
        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);

        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        if (v_heads > 0) {
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        }
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        asm volatile("" ::: "memory");
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        asm volatile("" ::: "memory");
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);

        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (g == 0) s_out[row] = o;
        __syncthreads();

        float o_val = 0.0f;
        if (tid < kHeadDim) {
            o_val = s_out[tid];
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
        }
        __syncthreads();

        const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
        if (tid < kHeadDim) {
            const float z_val = z_base[uint32_t(t) * z_stride_u + uint32_t(h) * uint32_t(kHeadDim) + uint32_t(tid)];
            const float on_val = o_norm[tid];
            const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
            out[out_base + tid] = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps) * on_val *
                                  dev_output_gate(z_val, output_sigmoid);
        }

        if (t < loop_rows - 1) {
            uint4* const snp = reinterpret_cast<uint4*>(snap_h0 + std::size_t(t) * snap_stride) +
                               std::size_t(row) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
            snp[12 + g] = s3;
        }
    }

    sp[g] = s0;
    sp[4 + g] = s1;
    sp[8 + g] = s2;
    sp[12 + g] = s3;
}
#endif

#endif

#if defined(__MUSA_BUILD__)
// Wave M10-Q3: Zero-atomic, zero-SLC-barrier 1-pass Split-V GDN Raw-FP16 state kernel.
// Wave CDM-14: SMEM `s_args` parking + `FIXED_ROWS=2` specialization drops Split-V VGPRs from
// ~100 -> <=64 (restoring full 2/4 CTA/MP occupancy on mp_21) while preserving 0 LMEM, 0 atomics,
// and static SMEM <= 1,712 B (V2) / 1,456 B (V4) (well below the 3,072 B 4-Cluster cliff).
// V2 (64x512T, 2 CTA/MP = 32 warps/MP, SMEM 1,712 B) and V4 (128x256T, 4 CTA/MP = 32 warps/MP, SMEM 1,456 B).
// 8 threads/row halves live FP16 state VGPRs (4 -> 2 uint4 = 8 VGPR, 0 LMEM) and applies exact
// multiplicative commutativity `o * o_norm * dev_output_gate(z)` once per head here (eliminating 64x
// redundant z/expf in wo), emitting 4x32-row partial sum-of-squares `ss_out[rows, v_heads, 4]` for wo inv_rms.
template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256),
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires (2, 512) or (4, 256)");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires FIXED_ROWS in {0, 2, 3, 4}");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_out[kRowsPerCta];
#if defined(__MUSA_BUILD__)
    __shared__ float s_red[128]; // 512 B 0-shfl scratch ([0..63] L2/pred/o, [64..71] warp sums; V4: 1,936 B, V2: 2,192 B <= 2,200 B!)
#else
    __shared__ float s_warp[8];
#endif
    __shared__ struct {
        uint64_t qkv;
        uint64_t decay;
        uint64_t share;
        uint64_t state_h;
        uint64_t out;
        uint64_t ss_out;
        uint64_t z_base;
        uint64_t o_norm;
        uint64_t snap_state_h;
        std::size_t snap_stride;
        uint32_t z_row_stride;
        uint32_t d_inner;
        uint32_t row_n;
        float eps;
        int k_heads;
        int v_heads;
        int rows;
        int h;
        int sub_v;
        unsigned snaps;
        uint16_t hk;
        uint16_t v0;
        uint8_t output_sigmoid;
    } s_args;

    if (tid == 0) {
        const int h_i = int(blockIdx.x);
        const int sub_v_i = int(blockIdx.y);
        const uint32_t d_inner_v = uint32_t(v_heads) * uint32_t(kHeadDim);
        const uint32_t row_n_v = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
        float* const state_h_p = state_fp16 + std::size_t(h_i) * kRawFp16HeadFloats;
        float* const snap_h_p = snap_state ? (snap_state + std::size_t(h_i) * kRawFp16HeadFloats) : nullptr;
        s_args.qkv = reinterpret_cast<uint64_t>(qkv);
        s_args.decay = reinterpret_cast<uint64_t>(decay);
        s_args.share = reinterpret_cast<uint64_t>(share);
        s_args.state_h = reinterpret_cast<uint64_t>(state_h_p);
        s_args.out = reinterpret_cast<uint64_t>(out);
        s_args.ss_out = reinterpret_cast<uint64_t>(ss_out);
        s_args.z_base = reinterpret_cast<uint64_t>(z_base);
        s_args.o_norm = reinterpret_cast<uint64_t>(o_norm);
        s_args.snap_state_h = reinterpret_cast<uint64_t>(snap_h_p);
        s_args.snap_stride = snap_stride;
        s_args.z_row_stride = uint32_t(z_row_stride);
        s_args.d_inner = d_inner_v;
        s_args.row_n = row_n_v;
        s_args.eps = eps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.rows = rows;
        s_args.h = h_i;
        s_args.sub_v = sub_v_i;
        s_args.snaps = snaps;
        s_args.hk = uint16_t(h_i % k_heads);
        s_args.v0 = uint16_t(sub_v_i * kRowsPerCta);
        s_args.output_sigmoid = output_sigmoid ? 1u : 0u;
    }
    __syncthreads();
    // On-chip __shared__ s_args read barrier blocks LLVM LICM from hoisting pointers into live VGPRs.
    const __volatile__ auto& sa = s_args;
#if defined(__MUSA_BUILD__)
    // Wave X71 static invariant audit: verify s_args stays bounded and V4 (4,256) static SMEM
    // stays safely <= 2,200 B (well below the 3,072 B 4-Cluster cliff on mp_21).
    static_assert(sizeof(s_args) <= 256u, "Split-V s_args exceeds 256 B budget");
    static_assert(!(V_SPLITS == 4 && BLOCK_T == 256) ||
                      (sizeof(s_q) + sizeof(s_k) + sizeof(s_v) + sizeof(s_out) + sizeof(s_red) + sizeof(s_args)) <= 2200u,
                  "Split-V V4 static SMEM exceeds 2,200 B budget");
#endif

    uint4 s0, s1;
    {
        const int row = int(sa.v0) + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        s0 = sp[g];
        s1 = sp[8 + g];
    }

    const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;
#pragma unroll 1
    for (int t = 0; t < n_rows; ++t) {
#if defined(__MUSA_BUILD__)
        // Wave X5-P0: Block MTGPU LLVM LICM from hoisting 16+ tid-derived SMEM index VGPRs
        // out of the row loop across the update8_dotq peak (drops V4 <4,256,*,*> <= 64 VGPR).
        int tid_iter = int(threadIdx.x);
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(tid_iter));
#endif
        const int tid = tid_iter;
        const int local_r = tid >> 3;
        const int g = tid & 7;
#endif
        {
            const int hk_l = sa.hk;
            const int kh_l = sa.k_heads;
            const int h_l = sa.h;
            const int v0_l = int(sa.v0);
            const float* qkv_t = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.qkv)) + uint32_t(t) * sa.row_n;
            float qk_val = 0.0f;
            if (tid < kHeadDim) {
                qk_val = qkv_t[hk_l * kHeadDim + tid];
            } else if (tid < 2 * kHeadDim) {
                qk_val = qkv_t[(hk_l + kh_l) * kHeadDim + (tid - kHeadDim)];
            }
            if constexpr (BLOCK_T == 512) {
                if (tid >= 2 * kHeadDim && tid < 2 * kHeadDim + kRowsPerCta) {
                    const int lv = tid - 2 * kHeadDim;
                    s_v[lv] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + lv];
                }
            } else {
                if (tid < kRowsPerCta) {
                    s_v[tid] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + tid];
                }
            }
#if defined(__MUSA_BUILD__)
            // Wave X3-B + X5-P0 (CF-06): 0-shfl 0-ULP SMEM L2 reduction with single shared rsqrtf_fast.
            if (tid < kHeadDim) {
                s_q[tid] = qk_val * qk_val;
            } else if (tid < 2 * kHeadDim) {
                s_k[tid - kHeadDim] = qk_val * qk_val;
            }
            __syncthreads();
            if (tid < 64) {
                const int w = tid >> 3;
                const int j = tid & 7;
                const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
                s_red[tid] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
            }
            __syncthreads();
            if (tid < 8) {
                const float* p = s_red + tid * 8;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float bj = p[j] + p[j + 4];
                    if (j == 0)      b0 = bj;
                    else if (j == 1) b1 = bj;
                    else if (j == 2) b2 = bj;
                    else             b3 = bj;
                }
                s_red[64 + tid] = (b0 + b2) + (b1 + b3);
            }
            __syncthreads();

            const float eps_l = sa.eps;
            if (tid < 2 * kHeadDim) {
                const bool is_q = (tid < kHeadDim);
                const int base_s = is_q ? 64 : 68;
                const float ss = (s_red[base_s + 0] + s_red[base_s + 1]) +
                                 (s_red[base_s + 2] + s_red[base_s + 3]);
                const float inv_n = herd::musa_math::rsqrtf_fast(ss + eps_l);
                if (is_q) {
                    s_q[tid] = qk_val * inv_n * 0.08838834764831845f;
                } else {
                    s_k[tid - kHeadDim] = qk_val * inv_n;
                }
            }
#else
            float sq = qk_val * qk_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0 && tid < 2 * kHeadDim) s_warp[tid >> 5] = sq;
            __syncthreads();

            const float eps_l = sa.eps;
            if (tid < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[tid] = qk_val * rsqrtf(ss + eps_l) * (1.0f / sqrtf(float(kHeadDim)));
            } else if (tid < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps_l);
            }
#endif
        }
        __syncthreads();

        const uint32_t th_idx = uint32_t(t) * uint32_t(sa.v_heads) + uint32_t(sa.h);
        const float dc = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.decay))[th_idx];

        const int k_off0 = g * 8;
        float p0 = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        float p1 = raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 64);
#if defined(__MUSA_BUILD__)
        // Wave X3-B + X5-P0 (CF-06): 0-shfl 0-ULP 8-lane pred reduction preserving exact ((p0+p0_hi)+p1)+p1_hi order.
        if constexpr (V_SPLITS == 4) {
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = p0;
            __syncthreads();
            float acc_p = 0.0f;
            if (g < 4) acc_p = (p0 + s_red[local_r * 4 + g]) + p1;
            __syncthreads();
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = p1;
            __syncthreads();
            if (g < 4) s_red[local_r * 4 + g] = acc_p + s_red[local_r * 4 + g];
            __syncthreads();
            if (g == 0) {
                const int b = local_r * 4;
                s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
            }
            __syncthreads();
        } else {
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const int r_in = local_r - pass * 32;
                const bool in_pass = (r_in >= 0 && r_in < 32);
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = p0;
                __syncthreads();
                float acc_p = 0.0f;
                if (in_pass && g < 4) acc_p = (p0 + s_red[r_in * 4 + g]) + p1;
                __syncthreads();
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = p1;
                __syncthreads();
                if (in_pass && g < 4) s_red[r_in * 4 + g] = acc_p + s_red[r_in * 4 + g];
                __syncthreads();
                if (in_pass && g == 0) {
                    const int b = r_in * 4;
                    s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
                }
                __syncthreads();
            }
        }
        const float pred = s_out[local_r];
#else
        float p0_hi = __shfl_xor_sync(0xffffffffu, p0, 4);
        float p1_hi = __shfl_xor_sync(0xffffffffu, p1, 4);
        float pred = ((p0 + p0_hi) + p1) + p1_hi;
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);
        pred = __shfl_sync(0xffffffffu, pred, (tid & ~7) | (g & 3));
#endif

        const float sh = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.share))[th_idx];
        const float delta = (s_v[local_r] - pred) * sh;
        float o0 = 0.0f;
        float o1 = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o0);
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o1);
#if defined(__MUSA_BUILD__)
        // Convergent WAR barrier: all lanes finish reading s_out[local_r] before o reduction reuses s_red/s_out!
        __syncthreads();
        if constexpr (V_SPLITS == 4) {
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = o0;
            __syncthreads();
            float acc_o = 0.0f;
            if (g < 4) acc_o = (o0 + s_red[local_r * 4 + g]) + o1;
            __syncthreads();
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = o1;
            __syncthreads();
            if (g < 4) s_red[local_r * 4 + g] = acc_o + s_red[local_r * 4 + g];
            __syncthreads();
            if (g == 0) {
                const int b = local_r * 4;
                s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
            }
            __syncthreads();
        } else {
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const int r_in = local_r - pass * 32;
                const bool in_pass = (r_in >= 0 && r_in < 32);
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = o0;
                __syncthreads();
                float acc_o = 0.0f;
                if (in_pass && g < 4) acc_o = (o0 + s_red[r_in * 4 + g]) + o1;
                __syncthreads();
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = o1;
                __syncthreads();
                if (in_pass && g < 4) s_red[r_in * 4 + g] = acc_o + s_red[r_in * 4 + g];
                __syncthreads();
                if (in_pass && g == 0) {
                    const int b = r_in * 4;
                    s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
                }
                __syncthreads();
            }
        }
#else
        float o0_hi = __shfl_xor_sync(0xffffffffu, o0, 4);
        float o1_hi = __shfl_xor_sync(0xffffffffu, o1, 4);
        float o = ((o0 + o0_hi) + o1) + o1_hi;
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);

        if (g == 0) s_out[local_r] = o;
        __syncthreads();
#endif

#if defined(__MUSA_BUILD__)
        if (tid < kRowsPerCta) {
            const float ov = s_out[tid];
            s_red[tid] = ov * ov;
        }
        __syncthreads();
        if (tid < kRowsPerCta) {
            {
                if ((tid & 31) == 0) {
                    const float* p = s_red + tid;
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        const float q0 = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                        const float q1 = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                        const float bj = q0 + q1;
                        if (j == 0)      b0 = bj;
                        else if (j == 1) b1 = bj;
                        else if (j == 2) b2 = bj;
                        else             b3 = bj;
                    }
                    const float o_sq = (b0 + b2) + (b1 + b3);
                    const int sub_v_o = sa.sub_v;
                    const int seg = (V_SPLITS == 2) ? (sub_v_o * 2 + (tid >> 5)) : sub_v_o;
                    auto* ss_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out));
                    ss_p[(uint32_t(t) * uint32_t(sa.v_heads) + uint32_t(sa.h)) * 4u + uint32_t(seg)] = o_sq;
                }
            }
            asm volatile("" ::: "memory");
            {
                float out_val;
                if constexpr (APPLY_GATE) {
                    const uint32_t z_idx = uint32_t(t) * sa.z_row_stride +
                                           uint32_t(sa.h) * uint32_t(kHeadDim) + uint32_t(sa.v0) + uint32_t(tid);
                    const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                    const float g_val = dev_output_gate(zb_p[z_idx], sa.output_sigmoid != 0u);
                    asm volatile("" ::: "memory");
                    const auto* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                    out_val = (s_out[tid] * on_p[uint32_t(sa.v0) + uint32_t(tid)]) * g_val;
                } else {
                    out_val = s_out[tid];
                }
                asm volatile("" ::: "memory");
                const uint32_t out_idx = uint32_t(t) * sa.d_inner +
                                         uint32_t(sa.h) * uint32_t(kHeadDim) + uint32_t(sa.v0) + uint32_t(tid);
                auto* out_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.out));
                out_p[out_idx] = out_val;
            }
        }
#else
        if (tid < kRowsPerCta) {
            const int h_o = sa.h;
            const int vh_o = sa.v_heads;
            const int v0_o = int(sa.v0);
            const int sub_v_o = int(sa.sub_v);
            const float o_val = s_out[tid];
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) {
                const int seg = (V_SPLITS == 2) ? (sub_v_o * 2 + (tid >> 5)) : sub_v_o;
                auto* ss_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out));
                ss_p[(std::size_t(t) * std::size_t(vh_o) + std::size_t(h_o)) * 4u + std::size_t(seg)] = o_sq;
            }
            const std::size_t out_idx = std::size_t(t) * std::size_t(sa.d_inner) + std::size_t(h_o) * kHeadDim + std::size_t(v0_o + tid);
            auto* out_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.out));
            if constexpr (APPLY_GATE) {
                const auto* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                out_p[out_idx] = o_val * on_p[v0_o + tid] *
                    dev_output_gate(zb_p[std::size_t(t) * std::size_t(sa.z_row_stride) + std::size_t(h_o) * kHeadDim + v0_o + tid],
                                    sa.output_sigmoid != 0u);
            } else {
                out_p[out_idx] = o_val;
            }
        }
#endif

        auto* snap_h_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.snap_state_h));
        if (float* dst_snap = leap_snap_of(snap_h_p, sa.snap_stride, sa.snaps, t)) {
            const int row = int(sa.v0) + local_r;
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[8 + g] = s1;
        }
#if defined(__MUSA_BUILD__)
        // Convergent cross-row WAR barrier before next row overwrites s_q/s_k/s_v/s_red.
        __syncthreads();
#endif
    }

    {
        const int row = int(sa.v0) + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        sp[g] = s0;
        sp[8 + g] = s1;
    }
}

#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M8-B2 + Wave M10-S4B + Wave X8-B2: 4-slot scalar multi-seq kernel (0 dynamic array indexing ->
// 0 B LMEM, 0-ULP!). INLINE_L2_QK=true enables O-07 seqs4 state-only path; WRITE_PH128=true fuses
// per-head 128-element compact U8 quantization for b4/b8 (eliminating 30x/beat fast_quant_compact_u8).
template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false,
          int FIXED_ROWS = 0, bool PARK_ARGS = false, bool INT8_STATE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch4 seqs4,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel requires FIXED_ROWS in {0, 2, 3, 4}");
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq4_first(seqs4, s);
    const int rows = seq4_rows(seqs4, s);
    float* state_base = seq4_state(seqs4, s);
    float* snap_base = seq4_snap(seqs4, s);
    float* state_h = state_base + std::size_t(h) * kRawFp16HeadFloats;
    const unsigned snaps = snap_base ? 1u : 0u;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out + std::size_t(first) * d_inner);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, INLINE_L2_QK, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE>(
        qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps,
        first, total_rows);
}

#endif

#if defined(__MUSA_BUILD__)
// Wave X11-A: 4-Byte d_parity 2-Bank GDN FP16 state ping-pong kernel (0 cold-record penalty, 0-ULP).
// When rows == 1 (even with parity == 1 and non-null bank1), reads/writes cur_base in-place and
// NEVER touches alt_base (eliminates wlen==1 && parity==1 stale-bank0 pitfall).
template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false,
          int FIXED_ROWS = 0, bool PARK_ARGS = false, bool INT8_STATE = false,
          bool R34_SNAPS = false, bool PRED_O_0SHFL = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0,
    std::size_t snap_stride = 0u) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel requires FIXED_ROWS in {0, 2, 3, 4}");
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq4_first(seqs4, s);
    const int rows = seq4_rows(seqs4, s);
    float* bank0 = seq4_state(seqs4, s);
    float* bank1 = seq4_snap(seqs4, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    const unsigned snaps = R34_SNAPS
        ? leap_dparity_r34_snaps(rows, alt_base != nullptr, snap_stride)
        : ((rows == 2 && alt_base != nullptr) ? 1u : 0u);
    float* state_h = cur_base + std::size_t(h) * kRawFp16HeadFloats;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out + std::size_t(first) * d_inner);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, INLINE_L2_QK, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE, false, PRED_O_0SHFL>(
        qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
        h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, R34_SNAPS ? snap_stride : 0u, snaps,
        first, total_rows);
}

// Wave X11-A: GPU0 1-layer PLE ple_hist 4-Byte d_parity 2-Bank kernel (0-shfl, 0-ULP).
// Preserves exact q4_ple_conv_res arithmetic; writes alt_base ONLY when rows == 2 && t == 0.
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_seqs4_dparity_musa_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ hidden,
    int channels, int conv_k, int dil) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) return;

    const int first = seq4_first(seqs4, s);
    const int rows = seq4_rows(seqs4, s);
    float* bank0 = seq4_state(seqs4, s);
    float* bank1 = seq4_snap(seqs4, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    float* cur_hc = cur_base + std::size_t(c) * std::size_t(hlen);
    float* alt_hc = alt_base ? (alt_base + std::size_t(c) * std::size_t(hlen)) : nullptr;

    float h[16];
    for (int r = 0; r < hlen; ++r) h[r] = cur_hc[r];
    const float* wc = w_conv + std::size_t(c) * std::size_t(conv_k);
    for (int t = 0; t < rows; ++t) {
        const std::size_t idx = std::size_t(first + t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        // Strict 0-ULP parity with upstream q4_ple_conv_res (expf, NOT fast __expf): eliminates 1-ULP
        // layer-0 PLE argmax drift between d_parity=1 and d_parity=0 across B=8 and B=16.
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (t == 0 && rows == 2 && alt_hc != nullptr) {
            for (int r = 0; r < hlen; ++r) alt_hc[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) cur_hc[r] = h[r];
}

// Wave X20-B: 8-slot PLE ple_hist 2-bank d_parity ping-pong kernel.
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_seqs8_dparity_musa_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ hidden,
    int channels, int conv_k, int dil) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) return;

    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* bank0 = seq8_state(seqs8, s);
    float* bank1 = seq8_snap(seqs8, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    float* cur_hc = cur_base + std::size_t(c) * std::size_t(hlen);
    float* alt_hc = alt_base ? (alt_base + std::size_t(c) * std::size_t(hlen)) : nullptr;

    float h[16];
    for (int r = 0; r < hlen; ++r) h[r] = cur_hc[r];
    const float* wc = w_conv + std::size_t(c) * std::size_t(conv_k);
    for (int t = 0; t < rows; ++t) {
        const std::size_t idx = std::size_t(first + t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        // Strict 0-ULP parity with upstream q4_ple_conv_res (expf, NOT fast __expf).
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (t == 0 && rows == 2 && alt_hc != nullptr) {
            for (int r = 0; r < hlen; ++r) alt_hc[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) cur_hc[r] = h[r];
}

// Wave X93: Standalone O-24 0-ULP single-seq PLE conv_res kernel (conv_k=4, dil=3, hlen=9)
// with .has_barrier=true to eliminate GPU0 node#18 +29us forceSplitKick(localBarrier).
// Uses scalar registers h0..h8 (0 B LMEM / .private_memory_size=0, 0 atomics, <=32V).
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_bar_safe_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    float* __restrict__ hist,
    float* __restrict__ hidden,
    int channels,
    int rows,
    float* __restrict__ snap,
    std::size_t stride,
    unsigned snaps) {
    // Convergent dead barrier: guarantees ELF .has_barrier=true with 0 runtime barrier cost.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;

    float* const hc_ptr = hist + std::size_t(c) * 9u;
    float h0 = hc_ptr[0];
    float h1 = hc_ptr[1];
    float h2 = hc_ptr[2];
    float h3 = hc_ptr[3];
    float h4 = hc_ptr[4];
    float h5 = hc_ptr[5];
    float h6 = hc_ptr[6];
    float h7 = hc_ptr[7];
    float h8 = hc_ptr[8];

    const float* const wc = w_conv + std::size_t(c) * 4u;
    const float w0 = wc[0];
    const float w1 = wc[1];
    const float w2 = wc[2];
    const float w3 = wc[3];

    for (int t = 0; t < rows; ++t) {
        const std::size_t idx = std::size_t(t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        sum = fmaf(h0, w0, sum);
        sum = fmaf(h3, w1, sum);
        sum = fmaf(h6, w2, sum);
        sum = fmaf(x_cur, w3, sum);
        // Strict 0-ULP parity with upstream q4_sigmoid (expf, NOT __expf).
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x_cur;

        if (snap != nullptr && t < 32 && (snaps & (1u << t))) {
            float* const sp = snap + std::size_t(__popc(snaps & ((1u << t) - 1u))) * stride;
            float* const dst = sp + std::size_t(c) * 9u;
            dst[0] = h0;
            dst[1] = h1;
            dst[2] = h2;
            dst[3] = h3;
            dst[4] = h4;
            dst[5] = h5;
            dst[6] = h6;
            dst[7] = h7;
            dst[8] = h8;
        }
    }

    hc_ptr[0] = h0;
    hc_ptr[1] = h1;
    hc_ptr[2] = h2;
    hc_ptr[3] = h3;
    hc_ptr[4] = h4;
    hc_ptr[5] = h5;
    hc_ptr[6] = h6;
    hc_ptr[7] = h7;
    hc_ptr[8] = h8;
}

// Wave X96 (Campaign 3 Stage 2, O-24): Standalone sibling-tree (.has_barrier=true, 0-ULP)
// single-seq PLE conv_res kernel (conv_k=4, dil=3, hlen=9, rows in {3, 4}, parent = {-1, 0, 0[, 0]}).
// Reloads post-row0 h0..h8 from snap_slot[0] for t >= 2 (+0 VGPR, hot SLC hit, priv=0, atom=0).
__global__ void __launch_bounds__(256, 4) leap_q4_ple_conv_res_sibling_bar_safe_kernel(
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ w_conv,
    float* __restrict__ hist,
    float* __restrict__ hidden,
    int channels,
    int rows,
    float* __restrict__ snap,
    std::size_t stride) {
    // Convergent dead barrier: guarantees ELF .has_barrier=true with 0 runtime barrier cost.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= channels) return;

    float* const hc_ptr = hist + std::size_t(c) * 9u;
    float* const snap0_c = snap + std::size_t(c) * 9u;
    float h0 = hc_ptr[0];
    float h1 = hc_ptr[1];
    float h2 = hc_ptr[2];
    float h3 = hc_ptr[3];
    float h4 = hc_ptr[4];
    float h5 = hc_ptr[5];
    float h6 = hc_ptr[6];
    float h7 = hc_ptr[7];
    float h8 = hc_ptr[8];

    const float* const wc = w_conv + std::size_t(c) * 4u;
    const float w0 = wc[0];
    const float w1 = wc[1];
    const float w2 = wc[2];
    const float w3 = wc[3];

    for (int t = 0; t < rows; ++t) {
        if (t >= 2) {
            h0 = snap0_c[0];
            h1 = snap0_c[1];
            h2 = snap0_c[2];
            h3 = snap0_c[3];
            h4 = snap0_c[4];
            h5 = snap0_c[5];
            h6 = snap0_c[6];
            h7 = snap0_c[7];
            h8 = snap0_c[8];
        }
        const std::size_t idx = std::size_t(t) * std::size_t(channels) + std::size_t(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        sum = fmaf(h0, w0, sum);
        sum = fmaf(h3, w1, sum);
        sum = fmaf(h6, w2, sum);
        sum = fmaf(x_cur, w3, sum);
        // Strict 0-ULP parity with upstream q4_sigmoid (expf, NOT __expf).
        const float act = sum * (1.0f / (1.0f + expf(-sum)));
        hidden[idx] += gated[idx] + act;

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x_cur;

        if (t < rows - 1) {
            float* const dst = snap + std::size_t(t) * stride + std::size_t(c) * 9u;
            dst[0] = h0;
            dst[1] = h1;
            dst[2] = h2;
            dst[3] = h3;
            dst[4] = h4;
            dst[5] = h5;
            dst[6] = h6;
            dst[7] = h7;
            dst[8] = h8;
        }
    }

    hc_ptr[0] = h0;
    hc_ptr[1] = h1;
    hc_ptr[2] = h2;
    hc_ptr[3] = h3;
    hc_ptr[4] = h4;
    hc_ptr[5] = h5;
    hc_ptr[6] = h6;
    hc_ptr[7] = h7;
    hc_ptr[8] = h8;
}

#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M10-A2 + Wave R12-C + Wave R18-B1: Unified 8-slot scalar multi-seq kernel for B=8
// (1..8 seqs/card, 0 dynamic array indexing -> eliminates 32-slot 248 VGPR cliff, 0 B LMEM,
// streaming FP16 0-ULP; INLINE_L2_QK pairs with O-07 seqs8; WRITE_PH128 enables PerHead128 fused
// out on both MUSA and HIP; ZERO_SHFL drops warp shuffles).
template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false, bool ZERO_SHFL = false,
          bool INT8_STATE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch8 seqs8,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* state_base = seq8_state(seqs8, s);
    float* snap_base = seq8_snap(seqs8, s);
    float* state_h = state_base + std::size_t(h) * kRawFp16HeadFloats;
    const unsigned snaps = snap_base ? 1u : 0u;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out ? (out + std::size_t(first) * d_inner) : nullptr);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128, false, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps,
            first, total_rows);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps,
            first, total_rows);
    }
}

// Wave X20-B: 8-slot GDN FP16 state with 2-bank d_parity ping-pong (0-ULP, rows==1 in-place).
template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false, bool ZERO_SHFL = false,
          bool INT8_STATE = false, bool R34_SNAPS = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0,
    std::size_t snap_stride = 0u) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* bank0 = seq8_state(seqs8, s);
    float* bank1 = seq8_snap(seqs8, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    const unsigned snaps = R34_SNAPS
        ? leap_dparity_r34_snaps(rows, alt_base != nullptr, snap_stride)
        : ((rows == 2 && alt_base != nullptr) ? 1u : 0u);
    float* state_h = cur_base + std::size_t(h) * kRawFp16HeadFloats;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    float* out_p = WRITE_PH128 ? nullptr : (out ? (out + std::size_t(first) * d_inner) : nullptr);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }

    if constexpr (!INLINE_L2_QK && !ZERO_SHFL) {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128, false, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, R34_SNAPS ? snap_stride : 0u, snaps,
            first, total_rows);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, 0, WRITE_PH128, ZERO_SHFL, false, INT8_STATE>(
            qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
            h, k_heads, v_heads, rows, eps, output_sigmoid, alt_base, R34_SNAPS ? snap_stride : 0u, snaps,
            first, total_rows);
    }
}

#endif

#if defined(__MUSA_BUILD__)
// Wave K (Road 2A): Single-launch 32-CTA x 512T fully-fused GDN Mega kernel on MUSA.
// Fuses conv4 + SiLU + L2 norm + alpha/beta gates + Raw-FP16 recurrence + RMSNorm + o_norm +
// output_gate(z) + optional Q8_1 + past/state snapshots into ONE kernel (0 qkv_tmp/alpha_tmp/beta_tmp
// DRAM round-trips, -15 graph nodes/card, 16,384T saturating all 32 MPs, 0 B/thread LMEM).
// Concurrency safety: shared q[hk]/k[hk] conv past updates use spin-free, deadlock-free last-arriver
// writeback via per-hk 64B cache-line-padded atomicAdd(&pair_bar[hk * 16], 1u) with self-reset to 0
// for 100% idempotent MUSA Graph replay across arbitrary CTA scheduling orders.
// Register-pressure discipline: for rows==1 hot path, compute conv4+SiLU+L2 first and stash updated
// past into SMEM (4.5 KiB) BEFORE loading the 4x uint4 Raw-FP16 state registers so conv4 and state
// live ranges never overlap (eliminates +326 us/layer register-pressure penalty on mp_21!).
template <bool MULTI_ROW>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state_fp16,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_past,
    float* __restrict__ snap_state,
    std::size_t snap_stride,
    unsigned snaps_p,
    unsigned snaps_s,
    std::uint32_t* __restrict__ pair_bar) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int peers = v_heads / k_heads;
    const int row = tid >> 2;
    const int g = tid & 3;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim) + d_inner;
    const unsigned sn_p = snap_past ? snaps_p : 0u;
    const unsigned sn_s = snap_state ? snaps_s : 0u;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    __shared__ float sw_q[4];
    __shared__ float sw_k[4];
    __shared__ bool s_is_last;

    const int k_off0 = g * 8;

    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    float* const snap_state_h = snap_state ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
    __half2* sh_h2 = reinterpret_cast<__half2*>(state_h);
    uint4* sp = reinterpret_cast<uint4*>(sh_h2) + std::size_t(row) * 16u;

    if constexpr (!MULTI_ROW) {
        // ---- Phase 1 (rows == 1): Conv4 + SiLU + L2 -> s_q/s_k/s_v, stash updated past in SMEM ----
        // Zero live-range overlap with s0..s3 state registers!
        __shared__ float s_ps0[3 * kHeadDim];
        __shared__ float s_ps1[3 * kHeadDim];
        __shared__ float s_ps2[3 * kHeadDim];
        {
            float y = 0.0f;
            if (tid < 3 * kHeadDim) {
                const int cc = (tid < kHeadDim)
                    ? (hk * kHeadDim + tid)
                    : ((tid < 2 * kHeadDim)
                        ? ((k_heads + hk) * kHeadDim + (tid - kHeadDim))
                        : ((2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)));
                const float* wc = conv_w + std::size_t(cc) * 4u;
                const float* st_in = past + std::size_t(cc) * 3u;
                const float p0 = st_in[0], p1 = st_in[1], p2 = st_in[2];
                const float v_in = qkv_gate[cc];
                const float sum = fmaf(v_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
                s_ps0[tid] = p1;
                s_ps1[tid] = p2;
                s_ps2[tid] = v_in;
                y = sum * dev_sigmoid(sum);
                if (tid >= 2 * kHeadDim) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = p1;
                        dst[1] = p2;
                        dst[2] = v_in;
                    }
                    s_v[tid - 2 * kHeadDim] = y;
                } else {
                    float sq = y * y;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    if ((tid & 31) == 0) {
                        if (tid < kHeadDim) sw_q[tid >> 5] = sq;
                        else sw_k[(tid - kHeadDim) >> 5] = sq;
                    }
                }
            }
            __syncthreads();
            if (tid < kHeadDim) {
                const float ss = (sw_q[0] + sw_q[1]) + (sw_q[2] + sw_q[3]);
#if defined(__MUSA_BUILD__)
                s_q[tid] = (y * herd::musa_math::rsqrtf_fast(ss + eps)) * q_scale;
#else
                s_q[tid] = (y * rsqrtf(ss + eps)) * q_scale;
#endif
            } else if (tid < 2 * kHeadDim) {
                const float ss = (sw_k[0] + sw_k[1]) + (sw_k[2] + sw_k[3]);
#if defined(__MUSA_BUILD__)
                s_k[tid - kHeadDim] = y * herd::musa_math::rsqrtf_fast(ss + eps);
#else
                s_k[tid - kHeadDim] = y * rsqrtf(ss + eps);
#endif
            }
            __syncthreads();
        }

        // ---- Phase 2 (rows == 1): Raw-FP16 state recurrence (identical register footprint to 2-kernel!) ----
        {
            uint4 s0 = sp[g];
            uint4 s1 = sp[4 + g];
            uint4 s2 = sp[8 + g];
            uint4 s3 = sp[12 + g];

            const float raw_b = beta_alpha[h];
            const float raw_a = beta_alpha[v_heads + h];
            const float g_val = raw_a + dt[h];
#if defined(__MUSA_BUILD__)
            const float dc = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g_val) * a[h]);
#else
            const float dc = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
#endif
            const float sh = dev_sigmoid(raw_b);

            float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0)
                       + raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32)
                       + raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64)
                       + raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);

            const float delta = (s_v[row] - pred) * sh;
            float o = 0.0f;
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
            s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
            s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);

            sp[g] = s0;
            sp[4 + g] = s1;
            sp[8 + g] = s2;
            sp[12 + g] = s3;
            if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, sn_s, 0)) {
                uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                snp[g] = s0;
                snp[4 + g] = s1;
                snp[8 + g] = s2;
                snp[12 + g] = s3;
            }
            if (g == 0) s_out[row] = o;
            __syncthreads();

            const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
            __syncthreads();

            float val = 0.0f;
            const std::size_t out_base = std::size_t(h) * kHeadDim;
            if (tid < kHeadDim) {
                const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                const float z_val = qkv_gate[std::size_t(conv_dim) + out_base + tid];
                val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
                out[out_base + tid] = val;
            }
            if (out_q8) {
                float amax = fabsf(val);
                float qsum = val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                }
                if (tid < kHeadDim) {
                    auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                    const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                    const float fs = strata::kernels::q8_1_finite(qsum);
                    const int b = tid >> 5;
                    blocks[b].qs[tid & 31] = q_i;
                    if ((tid & 31) == 0) {
                        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                    }
                }
            }
        }

        // ---- Phase 3 (rows == 1): Write back exclusive v[h] past + spin-free last-arriver q/k past ----
        if (tid >= 2 * kHeadDim && tid < 3 * kHeadDim) {
            const int cc = (2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim);
            float* st_out = past + std::size_t(cc) * 3u;
            st_out[0] = s_ps0[tid];
            st_out[1] = s_ps1[tid];
            st_out[2] = s_ps2[tid];
        }
        __syncthreads();
        if (tid == 0) {
            __musa_barrier_slc();
            const std::uint32_t prev = atomicAdd(&pair_bar[hk * 16], 1u);
            s_is_last = (prev == static_cast<std::uint32_t>(peers - 1));
        }
        __syncthreads();
        if (s_is_last) {
            if (tid < 2 * kHeadDim) {
                const int cc = (tid < kHeadDim)
                    ? (hk * kHeadDim + tid)
                    : ((k_heads + hk) * kHeadDim + (tid - kHeadDim));
                float* st_out = past + std::size_t(cc) * 3u;
                st_out[0] = s_ps0[tid];
                st_out[1] = s_ps1[tid];
                st_out[2] = s_ps2[tid];
                if (snap_past && sn_p) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = s_ps0[tid];
                        dst[1] = s_ps1[tid];
                        dst[2] = s_ps2[tid];
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                pair_bar[hk * 16] = 0u;
                __musa_barrier_slc();
            }
        }
        return;
    }

    // ---- MULTI_ROW path (rows in 2..8): preserves orig_ps0/1/2 for exact snap_past replay ----
    int conv_c = -1;
    float cw0 = 0.0f, cw1 = 0.0f, cw2 = 0.0f, cw3 = 0.0f;
    float ps0 = 0.0f, ps1 = 0.0f, ps2 = 0.0f;
    float orig_ps0 = 0.0f, orig_ps1 = 0.0f, orig_ps2 = 0.0f;
    if (tid < 3 * kHeadDim) {
        if (tid < kHeadDim) {
            conv_c = hk * kHeadDim + tid;
        } else if (tid < 2 * kHeadDim) {
            conv_c = (k_heads + hk) * kHeadDim + (tid - kHeadDim);
        } else {
            conv_c = (2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim);
        }
        const float* wc = conv_w + std::size_t(conv_c) * 4u;
        cw0 = wc[0];
        cw1 = wc[1];
        cw2 = wc[2];
        cw3 = wc[3];
        const float* st_in = past + std::size_t(conv_c) * 3u;
        ps0 = st_in[0];
        ps1 = st_in[1];
        ps2 = st_in[2];
        orig_ps0 = ps0;
        orig_ps1 = ps1;
        orig_ps2 = ps2;
    }

    uint4 s0 = sp[g];
    uint4 s1 = sp[4 + g];
    uint4 s2 = sp[8 + g];
    uint4 s3 = sp[12 + g];

    for (int t = 0; t < rows; ++t) {
        const float* qg_t = qkv_gate + std::size_t(t) * qg_stride;
        float y = 0.0f;
        if (tid < 3 * kHeadDim) {
            const float v_in = qg_t[conv_c];
            const float sum = fmaf(v_in, cw3, fmaf(ps2, cw2, fmaf(ps1, cw1, __fmul_rn(ps0, cw0))));
            ps0 = ps1;
            ps1 = ps2;
            ps2 = v_in;
            y = sum * dev_sigmoid(sum);
            if (tid >= 2 * kHeadDim) {
                if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, t)) {
                    float* dst = sp_p + std::size_t(conv_c) * 3u;
                    dst[0] = ps0;
                    dst[1] = ps1;
                    dst[2] = ps2;
                }
                s_v[tid - 2 * kHeadDim] = y;
            } else {
                float sq = y * y;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((tid & 31) == 0) {
                    if (tid < kHeadDim) sw_q[tid >> 5] = sq;
                    else sw_k[(tid - kHeadDim) >> 5] = sq;
                }
            }
        }
        __syncthreads();

        if (tid < kHeadDim) {
            const float ss = (sw_q[0] + sw_q[1]) + (sw_q[2] + sw_q[3]);
#if defined(__MUSA_BUILD__)
            s_q[tid] = (y * herd::musa_math::rsqrtf_fast(ss + eps)) * q_scale;
#else
            s_q[tid] = (y * rsqrtf(ss + eps)) * q_scale;
#endif
        } else if (tid < 2 * kHeadDim) {
            const float ss = (sw_k[0] + sw_k[1]) + (sw_k[2] + sw_k[3]);
#if defined(__MUSA_BUILD__)
            s_k[tid - kHeadDim] = y * herd::musa_math::rsqrtf_fast(ss + eps);
#else
            s_k[tid - kHeadDim] = y * rsqrtf(ss + eps);
#endif
        }
        __syncthreads();

        const float* ba_t = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
        const float raw_b = ba_t[h];
        const float raw_a = ba_t[v_heads + h];
        const float g_val = raw_a + dt[h];
#if defined(__MUSA_BUILD__)
        const float dc = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g_val) * a[h]);
#else
        const float dc = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
#endif
        const float sh = dev_sigmoid(raw_b);

        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0)
                   + raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32)
                   + raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64)
                   + raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);

        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);

        if (g == 0) s_out[row] = o;
        __syncthreads();

        const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
        float o_sq = o_val * o_val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
        if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
        __syncthreads();

        float val = 0.0f;
        const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
        if (tid < kHeadDim) {
            const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            const float z_val = qg_t[std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
            val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
            out[out_base + tid] = val;
        }
        if (out_q8) {
            float amax = fabsf(val);
            float qsum = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
            }
            if (tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                const float fs = strata::kernels::q8_1_finite(qsum);
                const int b = tid >> 5;
                blocks[b].qs[tid & 31] = q_i;
                if ((tid & 31) == 0) {
                    blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                    blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                }
            }
        }
        if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, sn_s, t)) {
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
            snp[12 + g] = s3;
        }
        if (t + 1 < rows) __syncthreads();
    }

    sp[g] = s0;
    sp[4 + g] = s1;
    sp[8 + g] = s2;
    sp[12 + g] = s3;

    // v[h] past is exclusively owned by CTA h -> write back directly with zero contention.
    if (tid >= 2 * kHeadDim && tid < 3 * kHeadDim) {
        float* st_out = past + std::size_t(conv_c) * 3u;
        st_out[0] = ps0;
        st_out[1] = ps1;
        st_out[2] = ps2;
    }

    // Spin-free, deadlock-free last-arriver writeback for shared q[hk] / k[hk] conv past & snap_past.
    __syncthreads();
    if (tid == 0) {
        __musa_barrier_slc();
        const std::uint32_t prev = atomicAdd(&pair_bar[hk * 16], 1u);
        s_is_last = (prev == static_cast<std::uint32_t>(peers - 1));
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < 2 * kHeadDim) {
            float* st_out = past + std::size_t(conv_c) * 3u;
            st_out[0] = ps0;
            st_out[1] = ps1;
            st_out[2] = ps2;
            if (snap_past && sn_p) {
                float r0 = orig_ps0;
                float r1 = orig_ps1;
                float r2 = orig_ps2;
                for (int t = 0; t < rows; ++t) {
                    const float v_in = qkv_gate[std::size_t(t) * qg_stride + std::size_t(conv_c)];
                    r0 = r1;
                    r1 = r2;
                    r2 = v_in;
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, t)) {
                        float* dst = sp_p + std::size_t(conv_c) * 3u;
                        dst[0] = r0;
                        dst[1] = r1;
                        dst[2] = r2;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            pair_bar[hk * 16] = 0u;
            __musa_barrier_slc();
        }
    }
}

inline bool musa_gdn_mega_fused_enabled() noexcept {
    // Default OFF based on 2x MTT S80 A/B (pair_bar atomics + 20T divergence cost +0.45 ms/step vs split Raw-FP16);
    // opt-in via HERD_MUSA_GDN_MEGA_FUSED=1.
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MEGA_FUSED");
        return v && v[0] == '1';
    }();
    return enabled;
}

inline std::uint32_t* musa_gdn_pair_barrier(int k_heads, void* stream = nullptr) noexcept {
    if (k_heads <= 0 || k_heads > 64) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::atomic<std::uint32_t*> bars[8]{};
    if (std::uint32_t* p = bars[dev].load(std::memory_order_acquire)) return p;
    if (stream && leap_gdn_stream_is_capturing(stream)) return nullptr;
    static std::atomic<bool> bar_lock{false};
    while (bar_lock.exchange(true, std::memory_order_acquire)) {}
    std::uint32_t* p = bars[dev].load(std::memory_order_relaxed);
    if (!p) {
        void* raw = nullptr;
        if (cudaMalloc(&raw, 4096u) == cudaSuccess && raw != nullptr) {
            const cudaError_t merr = stream
                ? cudaMemsetAsync(raw, 0, 4096u, as_stream(stream))
                : cudaMemset(raw, 0, 4096u);
            const cudaError_t serr = (merr == cudaSuccess)
                ? (stream ? cudaStreamSynchronize(as_stream(stream)) : cudaDeviceSynchronize())
                : merr;
            if (serr == cudaSuccess) {
                p = static_cast<std::uint32_t*>(raw);
                bars[dev].store(p, std::memory_order_release);
            } else {
                (void)cudaFree(raw);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    bar_lock.store(false, std::memory_order_release);
    return p;
}

// Wave L4C: Low-VGPR 64/128-CTA split-V Raw-FP16 GDN kernels (Scheme 1 & Scheme 2) on MUSA.
// Breaks the 32-CTA x 512T (regs=138, 1 CTA/MP) occupancy wall by mapping 16 threads per v-row
// (1x uint4 = 8 FP16 per pass, #pragma unroll 1 across passes, 0 local stack arrays -> 0 B LMEM).
// Cross-CTA output RMSNorm reduction and shared q/k conv-past writeback use cache-line-isolated
// spin-free last-arriver counters with __musa_barrier_slc() inside tid==0 and self-reset to 0
// for 100% idempotent MUSA Graph replay.
constexpr int kMaxSplitVHeads = 64;
constexpr int kMaxSplitKHeads = 64;
constexpr int kMaxSplitRows = 8;

struct alignas(64) GdnSplitHeadRed {
    float part_sq[kMaxSplitRows][4];
    alignas(64) std::uint32_t arrived;
};
static_assert(sizeof(GdnSplitHeadRed) == 192u, "GdnSplitHeadRed must span 3x64B cache lines");
static_assert(alignof(GdnSplitHeadRed) == 64u, "GdnSplitHeadRed must be 64B aligned");

struct GdnSplitWs {
    GdnSplitHeadRed* head_red = nullptr;
    std::uint32_t* qk_bar = nullptr;
    float* o_scratch = nullptr;
};

inline int musa_gdn_split_v_mode() noexcept {
    // 0 = legacy head32_512 [default on mp_21: S80 A/B proved multi-CTA __musa_barrier_slc() flushes
    //     cost +4.21 ms (S=2) / +5.05 ms (S=4+mega), while V=0 hits 53.52 tok/s with 0-ULP parity],
    // 1 = 32x512 4-pass zero-atomic (53.23 tok/s, -40 us), 2 = 64x512 S=2,
    // 3 = 128x256 S=4 2-pass, 4 = 128x512 S=4 1-pass.
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V");
        if (!v || v[0] == '\0') return 0;
        if (v[0] >= '0' && v[0] <= '4' && v[1] == '\0') return v[0] - '0';
        return 0;
    }();
    return mode;
}

// Wave X64 D1-H: Fail-closed 2-Kernel zero-barrier Split-V=2/4 toggle for Raw-FP16 GDN.
// Default OFF (0). Accepts only "2" or "4"; any other non-empty value warns and falls back to 0.
inline int musa_gdn_split_v_2k_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V_2K");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '4' && v[1] == '\0') return 4;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_SPLIT_V_2K='%s' (expected 0|2|4); fail-closed to 0\n",
                     v);
        return 0;
    }();
    return mode;
}

inline bool musa_gdn_seqs8_inline_l2_enabled() noexcept {
    // Wave X22-A: Default OFF (opt-in via HERD_MUSA_GDN_SEQS8_INLINE_L2=1).
    // Wave X21-A A/B on 2x MTT S80 B=16 proved moving q/k L2 norm from the V=51 512-CTA conv
    // kernel into the V=105 512T state kernel (2x v-head duplicate norm + 2 extra barriers)
    // regressed 17xGDN 22.64 -> 23.13 ms/beat and wall_tps 279.17 -> 266.40 tok/s.
    // Fail-closed env: unset/""/"0" -> false, "1" -> true, any other value aborts.
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SEQS8_INLINE_L2");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_SEQS8_INLINE_L2='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X28-B: Fail-closed opt-in toggle for 0-shfl SMEM reduction in 256-CTA x 512T seqs8 GDN state kernels.
// Default OFF based on 2x MTT S80 mp_21 verification: ZERO_SHFL=true raises 512T barriers 3->8/row, keeps SMEM=2644 B
// and VGPR 105->106, and triggers MTGPU StructurizeCFG+CONDEND_ALWAYS+BARRIER_LM $pe corruption/hang on GPU0.
// Opt-in only: unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_seqs8_zero_shfl_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SEQS8_ZERO_SHFL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_SEQS8_ZERO_SHFL='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X71 (GDN-CAND-1): Default-OFF fail-closed opt-in to park single-sequence head32 loop-invariant
// arguments in the reused s_red1_u.park_raw SMEM slot (+108 B SMEM, +1 initial __syncthreads()).
// Unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_head32_park_args_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_PARK_ARGS");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_PARK_ARGS='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X71 (GDN-CAND-2): Default-OFF fail-closed opt-in to emit a per-iteration tid_iter +R fence
// at the top of the head32 row loop (modeled on Split-V Wave X5-P0). Zero SMEM overhead.
// Unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_head32_tid_fence_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_TID_FENCE");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_TID_FENCE='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X85: Default-OFF fail-closed toggle to replace only the 16-warp pred+o 4-lane __shfl_xor_sync
// in head32_512_seqs4_dparity (FIXED_ROWS=2, !WRITE_PH128, !INT8_STATE) with dedicated 512 B SMEM (0-ULP,
// avoids s_red1_u.park_raw aliasing and full ZERO_SHFL 124V+32B spill).
inline bool musa_gdn_head32_pred_o_0shfl_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_PRED_O_0SHFL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_PRED_O_0SHFL='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X72: Default-OFF fail-closed opt-in for 2-kernel zero-sync Row-Split=4 raw-FP16 GDN.
// Unset/""/"0" -> false, "1" -> true, any other value aborts.
inline bool musa_gdn_head32_rs4_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_RS4");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_RS4='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X95 (2B-2): Default-OFF fail-closed opt-in for low-VGPR head32 raw-FP16 GDN kernels.
// Unset/""/"0" -> 0 (off), "1" -> single-kernel 32x512T lazy-SMEM-param (<=64V, 0-ULP),
// "2" -> RS4 128x256T lazy-SMEM-param (<=52V, <=2560B SMEM, 4 CTA/MP) + 14V tail.
inline int musa_gdn_head32_lowreg_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_LOWREG");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_LOWREG='%s' (expected 0|1|2); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode;
}

// Wave X100: Default-OFF fail-closed opt-in for the strict 64x256T head32 v-split producer.
inline bool musa_gdn_head32_vsplit2_256_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32_VSPLIT2_256");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant: invalid HERD_MUSA_GDN_HEAD32_VSPLIT2_256='%s' (expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

struct GdnRs4Ws {
    float* o_raw = nullptr;
    float* o_sq_part = nullptr;
};

inline const GdnRs4Ws* musa_gdn_rs4_ws(int v_heads, int rows, void* stream = nullptr) noexcept {
    if (v_heads <= 0 || v_heads > kMaxSplitVHeads || rows <= 0 || rows > kMaxSplitRows) {
        return nullptr;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::atomic<GdnRs4Ws*> ws_by_dev[8]{};
    static GdnRs4Ws ws_storage[8]{};
    if (GdnRs4Ws* p = ws_by_dev[dev].load(std::memory_order_acquire)) return p;
    if (stream && leap_gdn_stream_is_capturing(stream)) return nullptr;
    static std::atomic<bool> ws_lock{false};
    while (ws_lock.exchange(true, std::memory_order_acquire)) {
        while (ws_lock.load(std::memory_order_relaxed)) {}
    }
    GdnRs4Ws* p = ws_by_dev[dev].load(std::memory_order_relaxed);
    if (!p) {
        constexpr std::size_t kORawBytes =
            sizeof(float) * std::size_t(kMaxSplitVHeads) * std::size_t(kMaxSplitRows) * std::size_t(kHeadDim);
        constexpr std::size_t kOSqPartBytes =
            sizeof(float) * std::size_t(kMaxSplitVHeads) * std::size_t(kMaxSplitRows) * 4u;
        constexpr std::size_t kTotalBytes = kORawBytes + kOSqPartBytes;
        void* raw = nullptr;
        if (cudaMalloc(&raw, kTotalBytes) == cudaSuccess && raw != nullptr) {
            const cudaError_t merr = stream
                ? cudaMemsetAsync(raw, 0, kTotalBytes, as_stream(stream))
                : cudaMemset(raw, 0, kTotalBytes);
            const cudaError_t serr = (merr == cudaSuccess)
                ? (stream ? cudaStreamSynchronize(as_stream(stream)) : cudaDeviceSynchronize())
                : merr;
            if (serr == cudaSuccess) {
                auto* base = static_cast<std::uint8_t*>(raw);
                ws_storage[dev].o_raw = reinterpret_cast<float*>(base);
                ws_storage[dev].o_sq_part = reinterpret_cast<float*>(base + kORawBytes);
                p = &ws_storage[dev];
                ws_by_dev[dev].store(p, std::memory_order_release);
            } else {
                (void)cudaFree(raw);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    ws_lock.store(false, std::memory_order_release);
    return p;
}

#if defined(__MUSA_BUILD__)
// Wave X95 (2B-2, Mode 1): Single-kernel 32x512T FIXED_ROWS=2 raw-FP16 GDN with
// phase-lazy SMEM parameter loading (breaks the +36V loop-invariant carry-over wall:
// FIXED_ROWS=1 is 57V vs FIXED_ROWS=2 93V). Zero extra launch, strict 0-ULP.
__global__ void __launch_bounds__(512, 2)
leap_q4_gdn_raw_fp16_head32_512_lowreg_r2_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    struct LowRegArgs {
        const float* qkv;
        const float* decay;
        const float* share;
        float* state_h;
        float* out;
        const float* z_base;
        const float* o_norm;
        float* snap_state;
        std::size_t z_row_stride;
        std::size_t snap_stride;
        float eps;
        unsigned snaps;
        int k_heads;
        int v_heads;
        uint32_t row_n;
        uint32_t d_inner;
        int hk;
        int output_sigmoid;
    };
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[12];
    __shared__ LowRegArgs s_args;

    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_args.qkv = qkv;
        s_args.decay = decay;
        s_args.share = share;
        s_args.state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        s_args.out = out;
        s_args.z_base = z_base;
        s_args.o_norm = o_norm;
        s_args.snap_state = snap_state;
        s_args.z_row_stride = z_row_stride;
        s_args.snap_stride = snap_stride;
        s_args.eps = eps;
        s_args.snaps = snaps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
        s_args.d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
        s_args.hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
        s_args.output_sigmoid = output_sigmoid ? 1 : 0;
    }
    __syncthreads();

    uint4 s0, s1, s2, s3;
    {
        const int row0 = tid >> 2;
        const int g0 = tid & 3;
        const volatile LowRegArgs* vp = &s_args;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(row0) * 16u;
        s0 = sp[g0];
        s1 = sp[4 + g0];
        s2 = sp[8 + g0];
        s3 = sp[12 + g0];
    }

    int loop_rows = 2;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(loop_rows));
#endif

#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        // Phase 1: QKV load + inline L2 norm (only qkv/hk/k_heads/v_heads/row_n/eps live).
        {
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
            const volatile LowRegArgs* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lhk = vp->hk;
            const int lkh = vp->k_heads;
            const float* qkv_t = vp->qkv + uint32_t(t) * vp->row_n;
            float qk_val = 0.0f;
            if (lt < kHeadDim) {
                qk_val = qkv_t[lhk * kHeadDim + lt];
            } else if (lt < 2 * kHeadDim) {
                qk_val = qkv_t[(lhk + lkh) * kHeadDim + (lt - kHeadDim)];
            } else if (lt < 3 * kHeadDim) {
                s_v[lt - 2 * kHeadDim] = qkv_t[(2 * lkh + lh) * kHeadDim + (lt - 2 * kHeadDim)];
            }
            if (lt < 2 * kHeadDim) {
                float sq = qk_val * qk_val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((lt & 31) == 0) s_warp[lt >> 5] = sq;
            }
            __syncthreads();
            const float leps = vp->eps;
            if (lt < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[lt] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps) * kInvSqrtHeadDim;
            } else if (lt < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[lt - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps);
            }
            __syncthreads();
        }

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
#endif

        // Phase 2: Dot8 + Update8_DotQ (zero output/snap/qkv pointers live in VGPRs!).
        {
            const volatile LowRegArgs* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lrow = lt >> 2;
            const int lg = lt & 3;
            const int k_off0 = lg << 3;
            const std::size_t hv_idx = std::size_t(t) * std::size_t(vp->v_heads) + std::size_t(lh);
            const float dc = vp->decay[hv_idx];
            const float sh = vp->share[hv_idx];
            float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);

            const float delta = (s_v[lrow] - pred) * sh;
            float o = 0.0f;
            if (vp->v_heads > 0) {
                s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
            }
            asm volatile("" ::: "memory");
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
            asm volatile("" ::: "memory");
            s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
            asm volatile("" ::: "memory");
            s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            if (lg == 0) s_out[lrow] = o;
            __syncthreads();
        }

        // Phase 3: RMSNorm + Gate + Out store (loaded lazily from SMEM after dotq retires).
        {
            const volatile LowRegArgs* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            float o_val = 0.0f;
            if (lt < kHeadDim) {
                o_val = s_out[lt];
                float o_sq = o_val * o_val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
                if ((lt & 31) == 0) s_warp[8 + (lt >> 5)] = o_sq;
            }
            __syncthreads();
            if (lt < kHeadDim) {
                const float z_val = vp->z_base[uint32_t(t) * uint32_t(vp->z_row_stride) +
                                               uint32_t(lh) * uint32_t(kHeadDim) + uint32_t(lt)];
                const float on_val = vp->o_norm[lt];
                const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
                const float val = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + vp->eps) *
                                  on_val * dev_output_gate(z_val, vp->output_sigmoid != 0);
                const uint32_t out_base = uint32_t(t) * vp->d_inner + uint32_t(lh) * uint32_t(kHeadDim);
                vp->out[out_base + uint32_t(lt)] = val;
            }
        }

        // Phase 4: Optional snapshot store (loaded lazily from SMEM).
        {
            const volatile LowRegArgs* vp = &s_args;
            float* const sbase = vp->snap_state;
            const unsigned lsnaps = vp->snaps;
            if (sbase && leap_snap_hit(lsnaps, t)) {
                const int lt = int(threadIdx.x);
                const int lh = int(blockIdx.x);
                const int lrow = lt >> 2;
                const int lg = lt & 3;
                float* snap_h = sbase + std::size_t(lh) * kRawFp16HeadFloats +
                                leap_snap_off(vp->snap_stride, lsnaps, t);
                uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(lrow) * 16u;
                snp[lg] = s0;
                snp[4 + lg] = s1;
                snp[8 + lg] = s2;
                snp[12 + lg] = s3;
            }
        }
    }

    {
        const volatile LowRegArgs* vp = &s_args;
        const int lt = int(threadIdx.x);
        const int lrow = lt >> 2;
        const int lg = lt & 3;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(lrow) * 16u;
        sp[lg] = s0;
        sp[4 + lg] = s1;
        sp[8 + lg] = s2;
        sp[12 + lg] = s3;
    }
}

// Wave X95 (2B-2, Mode 2): RS4 128x256T FIXED_ROWS=2 raw-FP16 GDN state kernel.
// 32 rows/CTA x 8 threads/row (2 uint4 = 8 VGPR state/thread), 0-shfl, 0-atomic,
// SMEM <= 2,560 B (< 3,072 B 4-Cluster cliff), target <= 48-56V -> 4 CTAs/MP (32 warps/MP)!
__global__ void __launch_bounds__(256, 4)
leap_q4_gdn_raw_fp16_head32_rs4_lowreg_r2_state_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ o_raw,
    float* __restrict__ o_sq_part,
    int k_heads, int v_heads,
    float eps,
    float* __restrict__ snap_state_base, std::size_t snap_stride, unsigned snaps) {
    struct Rs4Args {
        const float* qkv;
        const float* decay;
        const float* share;
        float* state_h;
        float* o_raw;
        float* o_sq_part;
        float* snap_state_base;
        std::size_t snap_stride;
        float eps;
        unsigned snaps;
        int k_heads;
        int v_heads;
        uint32_t row_n;
        int hk;
    };
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_red[256];
    __shared__ float s_pv[32];
    __shared__ float s_sq[32];
    __shared__ float s_warp[8];
    __shared__ Rs4Args s_args;

    const int h = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_args.qkv = qkv;
        s_args.decay = decay;
        s_args.share = share;
        s_args.state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        s_args.o_raw = o_raw;
        s_args.o_sq_part = o_sq_part;
        s_args.snap_state_base = snap_state_base;
        s_args.snap_stride = snap_stride;
        s_args.eps = eps;
        s_args.snaps = snaps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
        s_args.hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    }
    __syncthreads();

    uint4 s0, s1;
    {
        const volatile Rs4Args* vp = &s_args;
        const int row = by * 32 + (tid >> 3);
        const int g = tid & 7;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(row) * 16u;
        s0 = sp[g];
        s1 = sp[8 + g];
    }

    int loop_rows = 2;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(loop_rows));
#endif

#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        // Phase 1: QKV + 0-shfl L2 norm (reusing s_red[0..63] as scratch).
        {
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
            const volatile Rs4Args* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lby = int(blockIdx.y);
            const int lhk = vp->hk;
            const int lkh = vp->k_heads;
            const float* qkv_t = vp->qkv + uint32_t(t) * vp->row_n;
            float qk_val = 0.0f;
            if (lt < kHeadDim) {
                qk_val = qkv_t[lhk * kHeadDim + lt];
                s_q[lt] = qk_val * qk_val;
            } else {
                qk_val = qkv_t[(lhk + lkh) * kHeadDim + (lt - kHeadDim)];
                s_k[lt - kHeadDim] = qk_val * qk_val;
            }
            if (lt < 32) {
                s_v[lt] = qkv_t[(2 * lkh + lh) * kHeadDim + lby * 32 + lt];
            }
            __syncthreads();
            if (lt < 64) {
                const int w = lt >> 3;
                const int j = lt & 7;
                const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
                s_red[lt] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
            }
            __syncthreads();
            if (lt < 8) {
                const float* p = s_red + lt * 8;
                const float b0 = p[0] + p[4];
                const float b1 = p[1] + p[5];
                const float b2 = p[2] + p[6];
                const float b3 = p[3] + p[7];
                s_warp[lt] = (b0 + b2) + (b1 + b3);
            }
            __syncthreads();
            const float leps = vp->eps;
            if (lt < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[lt] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps) * kInvSqrtHeadDim;
            } else {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[lt - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + leps);
            }
            __syncthreads();
        }

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
#endif

        // Phase 2: Dot8 + 8-way SMEM reduce + Update8_DotQ + 8-way SMEM reduce.
        {
            const volatile Rs4Args* vp = &s_args;
            const int lt = int(threadIdx.x);
            const int lh = int(blockIdx.x);
            const int lby = int(blockIdx.y);
            const int row_local = lt >> 3;
            const int lg = lt & 7;
            const int k_off0 = lg << 3;
            const std::size_t hv_idx = std::size_t(t) * std::size_t(vp->v_heads) + std::size_t(lh);
            const float dc = vp->decay[hv_idx];
            const float sh = vp->share[hv_idx];
            float pred_part = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred_part += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 64);
            s_red[lt] = pred_part;
            __syncthreads();
            if (lg == 0) {
                const float* pr = s_red + row_local * 8;
                s_pv[row_local] = ((pr[0] + pr[1]) + (pr[2] + pr[3])) +
                                  ((pr[4] + pr[5]) + (pr[6] + pr[7]));
            }
            __syncthreads();

            const float delta = (s_v[row_local] - s_pv[row_local]) * sh;
            float o_part = 0.0f;
            if (vp->v_heads > 0) {
                s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o_part);
            }
            asm volatile("" ::: "memory");
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o_part);
            s_red[lt] = o_part;
            __syncthreads();
            if (lg == 0) {
                const float* pr = s_red + row_local * 8;
                const float o_val = ((pr[0] + pr[1]) + (pr[2] + pr[3])) +
                                    ((pr[4] + pr[5]) + (pr[6] + pr[7]));
                const std::size_t o_off = hv_idx * std::size_t(kHeadDim);
                vp->o_raw[o_off + std::size_t(lby * 32 + row_local)] = o_val;
                s_sq[row_local] = o_val * o_val;
            }
            __syncthreads();
            if (lt == 0) {
                float r0 = ((s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3])) +
                           ((s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]));
                float r1 = ((s_sq[8] + s_sq[9]) + (s_sq[10] + s_sq[11])) +
                           ((s_sq[12] + s_sq[13]) + (s_sq[14] + s_sq[15]));
                float r2 = ((s_sq[16] + s_sq[17]) + (s_sq[18] + s_sq[19])) +
                           ((s_sq[20] + s_sq[21]) + (s_sq[22] + s_sq[23]));
                float r3 = ((s_sq[24] + s_sq[25]) + (s_sq[26] + s_sq[27])) +
                           ((s_sq[28] + s_sq[29]) + (s_sq[30] + s_sq[31]));
                vp->o_sq_part[hv_idx * 4u + std::size_t(lby)] = (r0 + r1) + (r2 + r3);
            }
        }

        // Phase 3: Optional snapshot store.
        {
            const volatile Rs4Args* vp = &s_args;
            float* const sbase = vp->snap_state_base;
            const unsigned lsnaps = vp->snaps;
            if (sbase && leap_snap_hit(lsnaps, t)) {
                const int lt = int(threadIdx.x);
                const int lh = int(blockIdx.x);
                const int row = int(blockIdx.y) * 32 + (lt >> 3);
                const int lg = lt & 7;
                float* snap_h = sbase + std::size_t(lh) * kRawFp16HeadFloats +
                                leap_snap_off(vp->snap_stride, lsnaps, t);
                uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
                snp[lg] = s0;
                snp[8 + lg] = s1;
            }
        }
        if (t + 1 < loop_rows) {
            __syncthreads();
        }
    }

    {
        const volatile Rs4Args* vp = &s_args;
        const int lt = int(threadIdx.x);
        const int row = int(blockIdx.y) * 32 + (lt >> 3);
        const int lg = lt & 7;
        uint4* sp = reinterpret_cast<uint4*>(vp->state_h) + std::size_t(row) * 16u;
        sp[lg] = s0;
        sp[8 + lg] = s1;
    }
}

// Wave X72: 2-kernel Row-Split=4 raw-FP16 GDN.
// State kernel: grid=(v_heads, 4), block=512 (32 rows/CTA x 16 threads/row, 1 uint4/thread).
// Zero cross-CTA sync and zero warp shuffles.
__global__ void __launch_bounds__(512, 2)
leap_q4_gdn_raw_fp16_head32_rs4_state_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ o_raw,
    float* __restrict__ o_sq_part,
    int k_heads, int v_heads, int rows,
    float eps,
    float* __restrict__ snap_state_base, std::size_t snap_stride, unsigned snaps) {
    constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
    const int h = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    const int row_local = tid >> 4;
    const int g = tid & 15;
    const int row = by * 32 + row_local;
    const int k_off0 = g << 3;
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);

    float* state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[8];
    __shared__ float s_red[512];
    __shared__ float s_pv[32];
    __shared__ float s_sq[32];

    for (int t = 0; t < rows; ++t) {
        const float* qkv_t = qkv + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
            s_q[tid] = qk_val * qk_val;
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
            s_k[tid - kHeadDim] = qk_val * qk_val;
        } else if (tid < 2 * kHeadDim + 32) {
            const int vl = tid - 2 * kHeadDim;
            s_v[vl] = qkv_t[(2 * k_heads + h) * kHeadDim + by * 32 + vl];
        }
        __syncthreads();
        if (tid < 64) {
            const int w = tid >> 3;
            const int j = tid & 7;
            const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
            s_out[tid] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
        }
        __syncthreads();
        if (tid < 8) {
            const float* p = s_out + tid * 8;
            const float b0 = p[0] + p[4];
            const float b1 = p[1] + p[5];
            const float b2 = p[2] + p[6];
            const float b3 = p[3] + p[7];
            s_warp[tid] = (b0 + b2) + (b1 + b3);
        }
        __syncthreads();
        if (tid < kHeadDim) {
            const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
        } else if (tid < 2 * kHeadDim) {
            const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
            s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
        }
        __syncthreads();

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
#endif
        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        const float pred_part = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        s_red[tid] = pred_part;
        __syncthreads();
        if (g == 0) {
            const float* pr = s_red + row_local * 16;
            const float q0 = (pr[0] + pr[1]) + (pr[2] + pr[3]);
            const float q1 = (pr[4] + pr[5]) + (pr[6] + pr[7]);
            const float q2 = (pr[8] + pr[9]) + (pr[10] + pr[11]);
            const float q3 = (pr[12] + pr[13]) + (pr[14] + pr[15]);
            s_pv[row_local] = (q0 + q1) + (q2 + q3);
        }
        __syncthreads();

        const float delta = (s_v[row_local] - s_pv[row_local]) * sh;
        float o_part = 0.0f;
        if (v_heads > 0) {
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o_part);
        }
        s_red[tid] = o_part;
        __syncthreads();
        if (g == 0) {
            const float* pr = s_red + row_local * 16;
            const float q0 = (pr[0] + pr[1]) + (pr[2] + pr[3]);
            const float q1 = (pr[4] + pr[5]) + (pr[6] + pr[7]);
            const float q2 = (pr[8] + pr[9]) + (pr[10] + pr[11]);
            const float q3 = (pr[12] + pr[13]) + (pr[14] + pr[15]);
            const float o_val = (q0 + q1) + (q2 + q3);
            const std::size_t o_off = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * std::size_t(kHeadDim);
            o_raw[o_off + std::size_t(row)] = o_val;
            s_sq[row_local] = o_val * o_val;
        }
        __syncthreads();
        if (tid == 0) {
            float r0 = ((s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3])) +
                       ((s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]));
            float r1 = ((s_sq[8] + s_sq[9]) + (s_sq[10] + s_sq[11])) +
                       ((s_sq[12] + s_sq[13]) + (s_sq[14] + s_sq[15]));
            float r2 = ((s_sq[16] + s_sq[17]) + (s_sq[18] + s_sq[19])) +
                       ((s_sq[20] + s_sq[21]) + (s_sq[22] + s_sq[23]));
            float r3 = ((s_sq[24] + s_sq[25]) + (s_sq[26] + s_sq[27])) +
                       ((s_sq[28] + s_sq[29]) + (s_sq[30] + s_sq[31]));
            const std::size_t sq_off = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * 4u + std::size_t(by);
            o_sq_part[sq_off] = (r0 + r1) + (r2 + r3);
        }
        if (snap_state_base && leap_snap_hit(snaps, t)) {
            float* snap_h = snap_state_base + std::size_t(h) * kRawFp16HeadFloats +
                            leap_snap_off(snap_stride, snaps, t);
            uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
            snp[g] = s0;
        }
        if (t + 1 < rows) {
            __syncthreads();
        }
    }
    sp[g] = s0;
}

// Tail kernel: grid=(v_heads, rows), block=128. Strictly sums o_sq_part as (p0+p1)+(p2+p3).
template <bool WRITE_PH128>
__global__ void __launch_bounds__(128, 4)
leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel(
    const float* __restrict__ o_raw,
    const float* __restrict__ o_sq_part,
    float* __restrict__ out_p,
    const float* __restrict__ z_p,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ q8_p,
    int v_heads, int rows,
    float eps, bool output_sigmoid) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const std::size_t sq_base = (std::size_t(t) * std::size_t(v_heads) + std::size_t(h)) * 4u;
    const float p0 = o_sq_part[sq_base + 0u];
    const float p1 = o_sq_part[sq_base + 1u];
    const float p2 = o_sq_part[sq_base + 2u];
    const float p3 = o_sq_part[sq_base + 3u];
    const float sum = (p0 + p1) + (p2 + p3);
    const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
    const float o_val = o_raw[out_base + uint32_t(tid)];
    const float z_val = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * std::size_t(kHeadDim) + std::size_t(tid)];
    const float on_val = o_norm[tid];
    const float val = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps) * on_val *
                      dev_output_gate(z_val, output_sigmoid);
    if constexpr (!WRITE_PH128) {
        out_p[out_base + uint32_t(tid)] = val;
    } else {
        if (out_p) out_p[out_base + uint32_t(tid)] = val;
        if (q8_p) {
            __shared__ float s_out[kHeadDim];
            __shared__ float s_ph_amax[32];
            __shared__ uint32_t s_ph_lsum[32];
            s_out[tid] = val;
            __syncthreads();
            const float4* const so4 = reinterpret_cast<const float4*>(s_out);
            float4 qv{};
            if (tid < 32) {
                qv = so4[tid];
                float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
                am = fmaxf(am, fabsf(qv.z));
                am = fmaxf(am, fabsf(qv.w));
                s_ph_amax[tid] = am;
            }
            __syncthreads();
            float amax = 0.0f;
            if (tid < 32) {
                float am = 0.0f;
                for (int k = 0; k < 32; ++k) am = fmaxf(am, s_ph_amax[k]);
                amax = am;
            }
            __syncthreads();
            if (tid < 32) {
                const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
                auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                    int q = __float2int_rn(v * inv);
#else
                    int q = int(rintf(v * inv));
#endif
                    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    return uint32_t(q + 128);
                };
                uint32_t packed = 0x80808080u;
                uint32_t lsum = 4u * 128u;
                if (amax > 0.0f) {
                    uint32_t b = q_byte(qv.x); packed = b; lsum = b;
                    b = q_byte(qv.y); packed |= (b << 8); lsum += b;
                    b = q_byte(qv.z); packed |= (b << 16); lsum += b;
                    b = q_byte(qv.w); packed |= (b << 24); lsum += b;
                }
                s_ph_lsum[tid] = lsum;
                auto* base_u8 = static_cast<uint8_t*>(q8_p);
                const uint32_t dst_u32_off = (uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t h_sum = 128u * 128u;
                if (amax > 0.0f) {
                    uint32_t s = 0u;
                    for (int k = 0; k < 32; ++k) s += s_ph_lsum[k];
                    h_sum = s;
                }
                auto* base_u8 = static_cast<uint8_t*>(q8_p);
                const uint32_t ph_tot = uint32_t(rows);
                const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const uint32_t h_slot = uint32_t(t) * uint32_t(v_heads) + uint32_t(h);
                const uint32_t sc_off = ph_tot * d_inner;
                const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

inline bool musa_gdn_split_mega_enabled() noexcept {
    // Default OFF based on 2x MTT S80 A/B (128-CTA __musa_barrier_slc() + qk_bar contention costs +5.05 ms/tok).
    // Opt-in via HERD_MUSA_GDN_SPLIT_MEGA=1 for reproducible A/B testing.
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_MEGA");
        return v && v[0] == '1';
    }();
    return enabled;
}

inline const GdnSplitWs* musa_gdn_split_ws(int v_heads, int k_heads, void* stream = nullptr) noexcept {
    if (v_heads < 0 || v_heads > kMaxSplitVHeads || k_heads <= 0 || k_heads > kMaxSplitKHeads) {
        return nullptr;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::atomic<GdnSplitWs*> ws_by_dev[8]{};
    static GdnSplitWs ws_storage[8]{};
    if (GdnSplitWs* p = ws_by_dev[dev].load(std::memory_order_acquire)) return p;
    if (stream && leap_gdn_stream_is_capturing(stream)) return nullptr;
    static std::atomic<bool> ws_lock{false};
    while (ws_lock.exchange(true, std::memory_order_acquire)) {
        while (ws_lock.load(std::memory_order_relaxed)) {}
    }
    GdnSplitWs* p = ws_by_dev[dev].load(std::memory_order_relaxed);
    if (!p) {
        constexpr std::size_t kHeadRedBytes = sizeof(GdnSplitHeadRed) * std::size_t(kMaxSplitVHeads);
        constexpr std::size_t kQkBarBytes = sizeof(std::uint32_t) * 16u * std::size_t(kMaxSplitKHeads);
        constexpr std::size_t kOScratchBytes =
            sizeof(float) * std::size_t(kMaxSplitVHeads) * std::size_t(kMaxSplitRows) * std::size_t(kHeadDim);
        constexpr std::size_t kTotalBytes = kHeadRedBytes + kQkBarBytes + kOScratchBytes;
        void* raw = nullptr;
        if (cudaMalloc(&raw, kTotalBytes) == cudaSuccess && raw != nullptr) {
            const cudaError_t merr = stream
                ? cudaMemsetAsync(raw, 0, kTotalBytes, as_stream(stream))
                : cudaMemset(raw, 0, kTotalBytes);
            const cudaError_t serr = (merr == cudaSuccess)
                ? (stream ? cudaStreamSynchronize(as_stream(stream)) : cudaDeviceSynchronize())
                : merr;
            if (serr == cudaSuccess) {
                auto* base = static_cast<std::uint8_t*>(raw);
                ws_storage[dev].head_red = reinterpret_cast<GdnSplitHeadRed*>(base);
                ws_storage[dev].qk_bar = reinterpret_cast<std::uint32_t*>(base + kHeadRedBytes);
                ws_storage[dev].o_scratch = reinterpret_cast<float*>(base + kHeadRedBytes + kQkBarBytes);
                p = &ws_storage[dev];
                ws_by_dev[dev].store(p, std::memory_order_release);
            } else {
                (void)cudaFree(raw);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    ws_lock.store(false, std::memory_order_release);
    return p;
}

#if defined(__MUSA_BUILD__)
// Wave X64 D1-H: 2-Kernel zero-barrier, zero-atomic, zero-shfl Split-V=2/4 Raw-FP16 GDN.
// Kernel 1 computes independent V-tiles (S=2: 64 rows/CTA x 256T; S=4: 32 rows/CTA x 128T),
// preserving d_parity 2-bank ping-pong and rows==2 alt_base snap writeback. Raw o_t and per-tile
// partial sum-of-squares are written to GdnSplitWs with zero cross-CTA synchronization.
template <int V_SPLITS>
__global__ void __launch_bounds__((V_SPLITS == 2) ? 256 : 128, 4)
leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    GdnSplitHeadRed* __restrict__ head_red,
    float* __restrict__ o_scratch,
    int k_heads, int v_heads,
    float eps) {
    static_assert(V_SPLITS == 2 || V_SPLITS == 4, "Split-V 2K requires V_SPLITS in {2, 4}");
    constexpr int kTileRows = kHeadDim / V_SPLITS;
    constexpr float kInvSqrtHeadDim = 0.08838834764831845f;

    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int h = int(blockIdx.x) / V_SPLITS;
    const int tile = int(blockIdx.x) % V_SPLITS;
    const int hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    const int tid = int(threadIdx.x);
    const int local_row = tid >> 2;
    const int g = tid & 3;
    const int row = tile * kTileRows + local_row;
    const int k_off0 = g << 3;
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);

    struct Splitv2kK1ParkArgs {
        const float* qkv_p;
        const float* dec_p;
        const float* shr_p;
        float* state_h;
        float* alt_base;
        GdnSplitHeadRed* head_red;
        float* o_scratch;
        uint32_t row_n;
        int first;
        int row_cnt;
        int h;
        int hk;
        int tile;
        int k_heads;
        int v_heads;
        unsigned snaps;
        float eps;
    };
    static_assert(sizeof(Splitv2kK1ParkArgs) <= 112,
                  "Splitv2kK1ParkArgs exceeds 112 B SMEM budget");

    alignas(8) __shared__ unsigned char s_park_raw[sizeof(Splitv2kK1ParkArgs)];
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kTileRows];
    __shared__ float s_red0[kTileRows];
    __shared__ float s_red1[kTileRows];
    __shared__ float s_qk_red[32];
    __shared__ float s_denom[2];

    const int first = seq4_first(seqs4, s);
    const int row_cnt = seq4_rows(seqs4, s);
    float* bank0 = seq4_state(seqs4, s);
    float* bank1 = seq4_snap(seqs4, s);
    const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);
    float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;
    const unsigned snaps = (row_cnt == 2 && alt_base != nullptr) ? 1u : 0u;
    float* state_h = cur_base + std::size_t(h) * kRawFp16HeadFloats;

    if (tid == 0) {
        auto& pa = *reinterpret_cast<Splitv2kK1ParkArgs*>(s_park_raw);
        pa.qkv_p = qkv + std::size_t(first) * row_n;
        pa.dec_p = decay + std::size_t(first) * std::size_t(v_heads);
        pa.shr_p = share + std::size_t(first) * std::size_t(v_heads);
        pa.state_h = state_h;
        pa.alt_base = alt_base;
        pa.head_red = head_red;
        pa.o_scratch = o_scratch;
        pa.row_n = row_n;
        pa.first = first;
        pa.row_cnt = row_cnt;
        pa.h = h;
        pa.hk = hk;
        pa.tile = tile;
        pa.k_heads = k_heads;
        pa.v_heads = v_heads;
        pa.snaps = snaps;
        pa.eps = eps;
    }
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    uint4 s1 = sp[4 + g];
    uint4 s2 = sp[8 + g];
    uint4 s3 = sp[12 + g];
    __syncthreads();

#pragma unroll 1
    for (int t = 0; t < (*reinterpret_cast<const __volatile__ Splitv2kK1ParkArgs*>(s_park_raw)).row_cnt; ++t) {
        const __volatile__ auto& pa =
            *reinterpret_cast<const Splitv2kK1ParkArgs*>(s_park_raw);
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        {
            const float* qkv_t = pa.qkv_p + uint32_t(t) * pa.row_n;
            const int hk_p = pa.hk;
            const int kh_p = pa.k_heads;
            if constexpr (V_SPLITS == 2) {
                if (tid < kHeadDim) {
                    q_raw = qkv_t[hk_p * kHeadDim + tid];
                    s_q[tid] = q_raw * q_raw;
                } else {
                    k_raw = qkv_t[(hk_p + kh_p) * kHeadDim + (tid - kHeadDim)];
                    s_k[tid - kHeadDim] = k_raw * k_raw;
                }
            } else {
                q_raw = qkv_t[hk_p * kHeadDim + tid];
                k_raw = qkv_t[(hk_p + kh_p) * kHeadDim + tid];
                s_q[tid] = q_raw * q_raw;
                s_k[tid] = k_raw * k_raw;
            }
            if (tid < kTileRows) {
                s_v[tid] = qkv_t[(2 * kh_p + pa.h) * kHeadDim + pa.tile * kTileRows + tid];
            }
        }
        __syncthreads();

        if (tid < 16) {
            s_qk_red[tid] = musa_fold_sum128_lane(s_q, tid);
        } else if (tid < 32) {
            s_qk_red[tid] = musa_fold_sum128_lane(s_k, tid - 16);
        }
        __syncthreads();

        if (tid < 2) {
            const float* b = s_qk_red + (tid << 4);
            float r0 = 0.0f, r1 = 0.0f;
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const float* hb = b + half * 8;
                const float q0 = (hb[0] + hb[1]) + (hb[2] + hb[3]);
                const float q1 = (hb[4] + hb[5]) + (hb[6] + hb[7]);
                if (half == 0) r0 = q0 + q1;
                else           r1 = q0 + q1;
            }
            s_denom[tid] = sqrtf((r0 + r1) + pa.eps);
        }
        __syncthreads();

        if constexpr (V_SPLITS == 2) {
            if (tid < kHeadDim) {
                s_q[tid] = (q_raw / s_denom[0]) * kInvSqrtHeadDim;
            } else {
                s_k[tid - kHeadDim] = k_raw / s_denom[1];
            }
        } else {
            s_q[tid] = (q_raw / s_denom[0]) * kInvSqrtHeadDim;
            s_k[tid] = k_raw / s_denom[1];
        }
        __syncthreads();

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
#endif
        const float dc = pa.dec_p[std::size_t(t) * std::size_t(pa.v_heads) + pa.h];
        const float sh = pa.shr_p[std::size_t(t) * std::size_t(pa.v_heads) + pa.h];
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);

        if (g == 0)      s_red0[local_row] = pred;
        else if (g == 2) s_red1[local_row] = pred;
        __syncthreads();
        if (g == 1)      s_red0[local_row] = s_red0[local_row] + pred;
        else if (g == 3) s_red1[local_row] = s_red1[local_row] + pred;
        __syncthreads();
        pred = s_red0[local_row] + s_red1[local_row];

        const float delta = (s_v[local_row] - pred) * sh;
        float o = 0.0f;
        if (pa.v_heads > 0) {
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        }
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        asm volatile("" ::: "memory");
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        asm volatile("" ::: "memory");
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);

        __syncthreads();
        if (g == 0)      s_red0[local_row] = o;
        else if (g == 2) s_red1[local_row] = o;
        __syncthreads();
        if (g == 1)      s_red0[local_row] = s_red0[local_row] + o;
        else if (g == 3) s_red1[local_row] = s_red1[local_row] + o;
        __syncthreads();

        const int global_row = pa.first + t;
        if (tid < kTileRows) {
            const float o_val = s_red0[tid] + s_red1[tid];
            const std::size_t o_off = (std::size_t(global_row) * std::size_t(pa.v_heads) + std::size_t(pa.h)) * std::size_t(kHeadDim) + std::size_t(pa.tile * kTileRows + tid);
            pa.o_scratch[o_off] = o_val;
            s_v[tid] = o_val * o_val;
        }
        __syncthreads();
        if (tid == 0) {
            float psum = 0.0f;
            constexpr int kChunks = kTileRows / 32;
            for (int c = 0; c < kChunks; ++c) {
                const float* p = s_v + c * 32;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float u_lo = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                    const float u_hi = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                    const float bj = u_lo + u_hi;
                    if (j == 0)      b0 = bj;
                    else if (j == 1) b1 = bj;
                    else if (j == 2) b2 = bj;
                    else             b3 = bj;
                }
                psum += (b0 + b2) + (b1 + b3);
            }
            GdnSplitHeadRed* head_red = pa.head_red;
            const int h = pa.h;
            const int tile = pa.tile;
            head_red[h].part_sq[global_row][tile] = psum;
        }
        {
            float* alt_base = pa.alt_base;
            const unsigned snaps = pa.snaps;
            if (alt_base != nullptr && leap_snap_hit(snaps, t)) {
                const int row_s = pa.tile * kTileRows + local_row;
                float* snap_h = alt_base + std::size_t(pa.h) * kRawFp16HeadFloats;
            uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row_s) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
                snp[12 + g] = s3;
            }
        }
        if (t + 1 < pa.row_cnt) __syncthreads();
    }

    const __volatile__ auto& pa_end =
        *reinterpret_cast<const Splitv2kK1ParkArgs*>(s_park_raw);
    const int row_w = pa_end.tile * kTileRows + local_row;
    uint4* sp_w = reinterpret_cast<uint4*>(pa_end.state_h) + std::size_t(row_w) * 16u;
    sp_w[g] = s0;
    sp_w[4 + g] = s1;
    sp_w[8 + g] = s2;
    sp_w[12 + g] = s3;
}

// Kernel 2: Lightweight RMSNorm + output gate + optional PH128/Q8 writeback (0-shfl, 0-atomic, 0-slc).
template <int V_SPLITS, bool WRITE_Q8, bool WRITE_PH128>
__global__ void __launch_bounds__(128, 4)
leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel(
    const GdnSplitHeadRed* __restrict__ head_red,
    const float* __restrict__ o_scratch,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_xq,
    int v_heads,
    int total_rows,
    float eps,
    bool output_sigmoid) {
    static_assert(V_SPLITS == 2 || V_SPLITS == 4, "Split-V 2K K2 requires V_SPLITS in {2, 4}");
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    const int h = int(blockIdx.x);
    const int global_row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const std::size_t o_off = (std::size_t(global_row) * std::size_t(v_heads) + std::size_t(h)) * std::size_t(kHeadDim) + std::size_t(tid);
    const float* psq = head_red[h].part_sq[global_row];
    float ss = 0.0f;
    if constexpr (V_SPLITS == 2) {
        ss = psq[0] + psq[1];
    } else {
        ss = (psq[0] + psq[1]) + (psq[2] + psq[3]);
    }
    const float inv_rms = herd::musa_math::rsqrtf_fast(ss / float(kHeadDim) + eps);
    const float o_val = o_scratch[o_off];
    const float z_val = z_base[std::size_t(global_row) * z_row_stride + std::size_t(h) * std::size_t(kHeadDim) + std::size_t(tid)];
    const float val = o_val * inv_rms * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
    const uint32_t out_base = uint32_t(global_row) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
    if constexpr (!WRITE_PH128) {
        out[out_base + tid] = val;
    } else {
        if (out != nullptr) out[out_base + tid] = val;
    }

    if constexpr (WRITE_PH128) {
        if (out_xq != nullptr) {
            __shared__ float s_out[kHeadDim];
            __shared__ union {
                float amax[32];
                std::uint32_t lsum[32];
            } s_ph;
            s_out[tid] = val;
            __syncthreads();
            float4 qv{};
            if (tid < 32) {
                qv = reinterpret_cast<const float4*>(s_out)[tid];
                float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
                am = fmaxf(am, fabsf(qv.z));
                am = fmaxf(am, fabsf(qv.w));
                s_ph.amax[tid] = am;
            }
            __syncthreads();
            float amax = 0.0f;
            if (tid < 32) {
                float am = 0.0f;
                for (int k = 0; k < 32; ++k) am = fmaxf(am, s_ph.amax[k]);
                amax = am;
            }
            __syncthreads();
            if (tid < 32) {
                const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
                auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                    int q = __float2int_rn(v * inv);
#else
                    int q = int(rintf(v * inv));
#endif
                    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    return uint32_t(q + 128);
                };
                uint32_t packed = 0x80808080u;
                uint32_t lsum = 4u * 128u;
                if (amax > 0.0f) {
                    uint32_t b = q_byte(qv.x);
                    packed = b;
                    lsum = b;
                    b = q_byte(qv.y);
                    packed |= (b << 8);
                    lsum += b;
                    b = q_byte(qv.z);
                    packed |= (b << 16);
                    lsum += b;
                    b = q_byte(qv.w);
                    packed |= (b << 24);
                    lsum += b;
                }
                s_ph.lsum[tid] = lsum;
                auto* base_u8 = static_cast<uint8_t*>(out_xq);
                const uint32_t dst_u32_off = (uint32_t(global_row) * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t h_sum = 128u * 128u;
                if (amax > 0.0f) {
                    uint32_t s = 0u;
                    for (int k = 0; k < 32; ++k) s += s_ph.lsum[k];
                    h_sum = s;
                }
                auto* base_u8 = static_cast<uint8_t*>(out_xq);
                const uint32_t ph_tot = uint32_t(total_rows);
                const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const uint32_t h_slot = uint32_t(global_row) * uint32_t(v_heads) + uint32_t(h);
                const uint32_t sc_off = ph_tot * d_inner;
                const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
            }
        }
    } else if constexpr (WRITE_Q8) {
        if (out_xq != nullptr) {
            __shared__ float s_val[kHeadDim];
            __shared__ float s_qred[8];
            s_val[tid] = val;
            __syncthreads();
            if (tid < 4) {
                const float* p = s_val + tid * 32;
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float a0 = p[j], a1 = p[j + 16], a2 = p[j + 8], a3 = p[j + 24];
                    const float b0 = p[j + 4], b1 = p[j + 20], b2 = p[j + 12], b3 = p[j + 28];
                    const float am_lo = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                    const float am_hi = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
                    const float amj = fmaxf(am_lo, am_hi);
                    const float qs_lo = (a0 + a1) + (a2 + a3);
                    const float qs_hi = (b0 + b1) + (b2 + b3);
                    const float qsj = qs_lo + qs_hi;
                    if (j == 0)      { m0 = amj; q0 = qsj; }
                    else if (j == 1) { m1 = amj; q1 = qsj; }
                    else if (j == 2) { m2 = amj; q2 = qsj; }
                    else             { m3 = amj; q3 = qsj; }
                }
                s_qred[tid] = fmaxf(fmaxf(m0, m2), fmaxf(m1, m3));
                s_qred[4 + tid] = (q0 + q2) + (q1 + q3);
            }
            __syncthreads();
            const int b = tid >> 5;
            const float amax = s_qred[b];
            const float qsum = s_qred[4 + b];
            auto* blocks = static_cast<LeapQ8Block*>(out_xq) + out_base / 32;
            const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
            const float fs = strata::kernels::q8_1_finite(qsum);
            blocks[b].qs[tid & 31] = q_i;
            if ((tid & 31) == 0) {
                blocks[b].d = static_cast<unsigned short>(__half_as_ushort(__float2half(d_q)));
                blocks[b].s = static_cast<unsigned short>(__half_as_ushort(__float2half(fs)));
            }
        }
    }
}
#endif

template <int V_SPLITS, int BLOCK_T, bool USE_SEQS, bool WRITE_Q8, bool HAS_SNAP>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    SeqBatch seqs,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, int rows_in,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in,
    GdnSplitHeadRed* __restrict__ head_red,
    float* __restrict__ o_scratch) {
    static_assert(V_SPLITS == 1 || V_SPLITS == 2 || V_SPLITS == 4, "V_SPLITS must be 1, 2, or 4");
    static_assert(BLOCK_T == 256 || BLOCK_T == 512, "BLOCK_T must be 256 or 512");
    static_assert(!USE_SEQS || V_SPLITS == 1, "USE_SEQS requires V_SPLITS == 1");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    constexpr int kRowsPerPass = BLOCK_T / 16;
    constexpr int kPasses = kRowsPerCta / kRowsPerPass;
    constexpr int kWarpsPerSub = kRowsPerCta / 32;
    static_assert(kRowsPerCta % kRowsPerPass == 0 && kPasses >= 1, "Invalid split-V geometry");

    const int h = int(blockIdx.x);
    const int sub_v = (V_SPLITS == 1) ? 0 : int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int local_r = tid >> 4;
    const int g = tid & 15;
    const int k_off = g * 8;
    const int v0 = sub_v * kRowsPerCta;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    int rows = rows_in;
    unsigned snaps = snaps_in;
    float* state_h = nullptr;
    float* snap_state_h = nullptr;
    const float* qkv_p = qkv;
    const float* dec_p = decay;
    const float* shr_p = share;
    float* out_p = out;
    const float* z_p = z_base;
    void* q8_p = out_q8;

    if constexpr (USE_SEQS) {
        const int s = int(blockIdx.y);
        if (s >= seqs.n) return;
        const int first = seqs.first[s];
        rows = seqs.rows[s];
        state_h = seqs.state[s] + std::size_t(h) * kRawFp16HeadFloats;
        if constexpr (HAS_SNAP) {
            snap_state_h = seqs.snap[s] ? (seqs.snap[s] + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
            snaps = seqs.snap[s] ? 1u : 0u;
        }
        qkv_p = qkv + std::size_t(first) * row_n;
        dec_p = decay + std::size_t(first) * std::size_t(v_heads);
        shr_p = share + std::size_t(first) * std::size_t(v_heads);
        out_p = out + std::size_t(first) * d_inner;
        z_p = z_base + std::size_t(first) * z_row_stride;
        if constexpr (WRITE_Q8) {
            q8_p = static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32;
        }
    } else {
        (void)seqs;
        state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        if constexpr (HAS_SNAP) {
            snap_state_h = snap_state ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
        }
    }
    if constexpr (!HAS_SNAP) {
        (void)snap_state;
        (void)snap_stride;
        (void)snaps;
        (void)snap_state_h;
    }
    if constexpr (!WRITE_Q8) {
        (void)q8_p;
    }
    if constexpr (V_SPLITS == 1) {
        (void)head_red;
        (void)o_scratch;
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_o_sub[kMaxSplitRows][kRowsPerCta];
    __shared__ float s_warp[4];
    __shared__ bool s_is_last;

    for (int t0 = 0; t0 < rows; t0 += kMaxSplitRows) {
        const int rem = rows - t0;
        const int tile_rows = (rem < kMaxSplitRows) ? rem : kMaxSplitRows;

        if (tile_rows == 1) {
            const float* const qkv_t = qkv_p + std::size_t(t0) * row_n;
            if constexpr (BLOCK_T >= 384) {
                if (tid < kHeadDim) {
                    s_q[tid] = qkv_t[hk * kHeadDim + tid];
                } else if (tid < 2 * kHeadDim) {
                    s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                } else if (tid < 2 * kHeadDim + kRowsPerCta) {
                    const int lv = tid - 2 * kHeadDim;
                    s_v[lv] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + lv)];
                }
            } else {
                if (tid < kHeadDim) {
                    s_q[tid] = qkv_t[hk * kHeadDim + tid];
                } else if (tid < 2 * kHeadDim) {
                    s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                }
                if (tid < kRowsPerCta) {
                    s_v[tid] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + tid)];
                }
            }
            __syncthreads();

            const float dc = dec_p[std::size_t(t0) * std::size_t(v_heads) + h];
            const float sh = shr_p[std::size_t(t0) * std::size_t(v_heads) + h];
            __half2* const sh_h2 = reinterpret_cast<__half2*>(state_h);

#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                const int lv = p * kRowsPerPass + local_r;
                const int row = v0 + lv;
                uint4* const sp = reinterpret_cast<uint4*>(sh_h2) + std::size_t(row) * 16u;
                uint4 s_reg = sp[g];

                float pred = raw_fp16_dot8_decay(s_reg, dc, s_k + k_off);
                pred += __shfl_xor_sync(0xffffffffu, pred, 1);
                pred += __shfl_xor_sync(0xffffffffu, pred, 2);
                pred += __shfl_xor_sync(0xffffffffu, pred, 4);
                pred += __shfl_xor_sync(0xffffffffu, pred, 8);

                const float delta = (s_v[lv] - pred) * sh;
                float o = 0.0f;
                s_reg = raw_fp16_update8_dotq(s_reg, dc, delta, s_k + k_off, s_q + k_off, o);
                o += __shfl_xor_sync(0xffffffffu, o, 1);
                o += __shfl_xor_sync(0xffffffffu, o, 2);
                o += __shfl_xor_sync(0xffffffffu, o, 4);
                o += __shfl_xor_sync(0xffffffffu, o, 8);

                sp[g] = s_reg;
                if constexpr (HAS_SNAP) {
                    if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, snaps, t0)) {
                        uint4* const snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                        snp[g] = s_reg;
                    }
                }
                if (g == 0) s_o_sub[0][lv] = o;
            }
            __syncthreads();
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                const int lv = p * kRowsPerPass + local_r;
                const int row = v0 + lv;
                uint4* const sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
                uint4 s_reg = sp[g];

                for (int ti = 0; ti < tile_rows; ++ti) {
                    if (p > 0 || ti > 0) __syncthreads();
                    const int t = t0 + ti;
                    const float* const qkv_t = qkv_p + std::size_t(t) * row_n;
                    if constexpr (BLOCK_T >= 384) {
                        if (tid < kHeadDim) {
                            s_q[tid] = qkv_t[hk * kHeadDim + tid];
                        } else if (tid < 2 * kHeadDim) {
                            s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                        } else if (tid < 2 * kHeadDim + kRowsPerCta) {
                            const int vl = tid - 2 * kHeadDim;
                            s_v[vl] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + vl)];
                        }
                    } else {
                        if (tid < kHeadDim) {
                            s_q[tid] = qkv_t[hk * kHeadDim + tid];
                        } else if (tid < 2 * kHeadDim) {
                            s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
                        }
                        if (tid < kRowsPerCta) {
                            s_v[tid] = qkv_t[(2 * k_heads + h) * kHeadDim + (v0 + tid)];
                        }
                    }
                    __syncthreads();

                    const float dc = dec_p[std::size_t(t) * std::size_t(v_heads) + h];
                    const float sh = shr_p[std::size_t(t) * std::size_t(v_heads) + h];

                    float pred = raw_fp16_dot8_decay(s_reg, dc, s_k + k_off);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 1);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 2);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 4);
                    pred += __shfl_xor_sync(0xffffffffu, pred, 8);

                    const float delta = (s_v[lv] - pred) * sh;
                    float o = 0.0f;
                    s_reg = raw_fp16_update8_dotq(s_reg, dc, delta, s_k + k_off, s_q + k_off, o);
                    o += __shfl_xor_sync(0xffffffffu, o, 1);
                    o += __shfl_xor_sync(0xffffffffu, o, 2);
                    o += __shfl_xor_sync(0xffffffffu, o, 4);
                    o += __shfl_xor_sync(0xffffffffu, o, 8);

                    if (g == 0) s_o_sub[ti][lv] = o;
                    if constexpr (HAS_SNAP) {
                        if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, snaps, t)) {
                            uint4* const snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                            snp[g] = s_reg;
                        }
                    }
                }
                sp[g] = s_reg;
            }
            __syncthreads();
        }

        if constexpr (V_SPLITS == 1) {
            for (int ti = 0; ti < tile_rows; ++ti) {
                const int t = t0 + ti;
                float o_val = 0.0f;
                if (tid < kHeadDim) {
                    o_val = s_o_sub[ti][tid];
                    float o_sq = o_val * o_val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
                    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
                }
                __syncthreads();

                const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
                if (tid < kHeadDim) {
                    const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                    const float z_val = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out_p[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
                if (ti + 1 < tile_rows || t0 + tile_rows < rows) __syncthreads();
            }
        } else {
            // V_SPLITS in {2, 4}: host guarantees rows <= kMaxSplitRows (single tile, t0 == 0).
            for (int t = 0; t < tile_rows; ++t) {
                if (tid < kRowsPerCta) {
                    const float ov = s_o_sub[t][tid];
                    o_scratch[(std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim +
                              std::size_t(v0 + tid)] = ov;
                    float sq = ov * ov;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    if ((tid & 31) == 0) {
                        head_red[h].part_sq[t][sub_v * kWarpsPerSub + (tid >> 5)] = sq;
                    }
                }
            }

            __syncthreads();
            if (tid == 0) {
                __musa_barrier_slc();
                const std::uint32_t prev = atomicAdd(&head_red[h].arrived, 1u);
                s_is_last = (prev == static_cast<std::uint32_t>(V_SPLITS - 1));
                if (s_is_last) __musa_barrier_slc();
            }
            __syncthreads();
            if (!s_is_last) return;

            for (int t = 0; t < tile_rows; ++t) {
                const volatile float* const o_src =
                    o_scratch + (std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim;
                const volatile float* const psq = head_red[h].part_sq[t];
                const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
                if (tid < kHeadDim) {
                    const float o_val = o_src[tid];
                    const float sum_o = (psq[0] + psq[1]) + (psq[2] + psq[3]);
                    const float z_val = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out_p[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
            }

            __syncthreads();
            if (tid == 0) {
                head_red[h].arrived = 0u;
                __musa_barrier_slc();
            }
            return;
        }
    }
}

template <int V_SPLITS, int BLOCK_T, bool MULTI_ROW, bool WRITE_Q8, bool HAS_SNAP>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 3 : 2)
leap_q4_gdn_fp16_splitv_mega_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state_fp16,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_past,
    float* __restrict__ snap_state,
    std::size_t snap_stride,
    unsigned snaps_p,
    unsigned snaps_s,
    GdnSplitHeadRed* __restrict__ head_red,
    std::uint32_t* __restrict__ qk_bar,
    float* __restrict__ o_scratch) {
    static_assert(V_SPLITS == 1 || V_SPLITS == 2 || V_SPLITS == 4, "V_SPLITS must be 1, 2, or 4");
    static_assert(BLOCK_T == 256 || BLOCK_T == 512, "BLOCK_T must be 256 or 512");
    constexpr int kRows = MULTI_ROW ? 2 : 1;
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    constexpr int kRowsPerPass = BLOCK_T / 16;
    constexpr int kPasses = kRowsPerCta / kRowsPerPass;
    constexpr int kWarpsPerSub = kRowsPerCta / 32;
    static_assert(kRowsPerCta % kRowsPerPass == 0 && kPasses >= 1, "Invalid split-V mega geometry");

    const int h = int(blockIdx.x);
    const int sub_v = (V_SPLITS == 1) ? 0 : int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int peers = v_heads / k_heads;
    const int local_r = tid >> 4;
    const int g = tid & 15;
    const int k_off = g * 8;
    const int v0 = sub_v * kRowsPerCta;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim) + d_inner;
    const unsigned sn_p = (HAS_SNAP && snap_past) ? snaps_p : 0u;
    const unsigned sn_s = (HAS_SNAP && snap_state) ? snaps_s : 0u;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    if constexpr (!HAS_SNAP) {
        (void)snap_past;
        (void)snap_state;
        (void)snap_stride;
        (void)snaps_p;
        (void)snaps_s;
        (void)sn_p;
        (void)sn_s;
    }
    if constexpr (!WRITE_Q8) {
        (void)out_q8;
    }
    if constexpr (V_SPLITS == 1) {
        (void)head_red;
        (void)o_scratch;
    }

    __shared__ float s_q[kRows][kHeadDim];
    __shared__ float s_k[kRows][kHeadDim];
    __shared__ float s_v[kRows][kRowsPerCta];
    __shared__ float s_o_sub[kRows][kRowsPerCta];
    __shared__ float s_dc[kRows];
    __shared__ float s_sh[kRows];
    __shared__ float sw_q[4];
    __shared__ float sw_k[4];
    __shared__ float sw_q1[4];
    __shared__ float sw_k1[4];
    __shared__ float s_warp[4];
    __shared__ bool s_is_last_v;
    __shared__ bool s_is_last_qk;

    // ---- Phase 1: Read-only q/k Conv4+SiLU+L2, exclusive v-slice Conv4+past write, tid==0 dc/sh ----
    // No s_ps0/1/2 SMEM bloat; isolated scope guarantees zero live-range overlap with Phase 2 s_reg.
    {
        float y0 = 0.0f;
        float y1 = 0.0f;
        if (tid < 2 * kHeadDim) {
            const int cc = (tid < kHeadDim)
                ? (hk * kHeadDim + tid)
                : ((k_heads + hk) * kHeadDim + (tid - kHeadDim));
            const float* const wc = conv_w + std::size_t(cc) * 4u;
            const float* const st_in = past + std::size_t(cc) * 3u;
            const float p0 = st_in[0];
            const float p1 = st_in[1];
            const float p2 = st_in[2];
            const float v0_in = qkv_gate[cc];
            const float sum0 = fmaf(v0_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
            y0 = sum0 * dev_sigmoid(sum0);
            float sq0 = y0 * y0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq0 += __shfl_xor_sync(0xffffffffu, sq0, off);
            if ((tid & 31) == 0) {
                if (tid < kHeadDim) sw_q[tid >> 5] = sq0;
                else sw_k[(tid - kHeadDim) >> 5] = sq0;
            }
            if constexpr (MULTI_ROW) {
                const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                const float sum1 = fmaf(v1_in, wc[3], fmaf(v0_in, wc[2], fmaf(p2, wc[1], __fmul_rn(p1, wc[0]))));
                y1 = sum1 * dev_sigmoid(sum1);
                float sq1 = y1 * y1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
                if ((tid & 31) == 0) {
                    if (tid < kHeadDim) sw_q1[tid >> 5] = sq1;
                    else sw_k1[(tid - kHeadDim) >> 5] = sq1;
                }
            }
        } else if constexpr (BLOCK_T >= 384) {
            if (tid < 2 * kHeadDim + kRowsPerCta) {
                const int lv = tid - 2 * kHeadDim;
                const int cc = (2 * k_heads + h) * kHeadDim + (v0 + lv);
                const float* const wc = conv_w + std::size_t(cc) * 4u;
                float* const st_io = past + std::size_t(cc) * 3u;
                const float p0 = st_io[0];
                const float p1 = st_io[1];
                const float p2 = st_io[2];
                const float v0_in = qkv_gate[cc];
                const float sum0 = fmaf(v0_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
                s_v[0][lv] = sum0 * dev_sigmoid(sum0);
                if constexpr (HAS_SNAP) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* const dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = p1;
                        dst[1] = p2;
                        dst[2] = v0_in;
                    }
                }
                if constexpr (MULTI_ROW) {
                    const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                    const float sum1 = fmaf(v1_in, wc[3], fmaf(v0_in, wc[2], fmaf(p2, wc[1], __fmul_rn(p1, wc[0]))));
                    s_v[1][lv] = sum1 * dev_sigmoid(sum1);
                    if constexpr (HAS_SNAP) {
                        if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 1)) {
                            float* const dst = sp_p + std::size_t(cc) * 3u;
                            dst[0] = p2;
                            dst[1] = v0_in;
                            dst[2] = v1_in;
                        }
                    }
                    st_io[0] = p2;
                    st_io[1] = v0_in;
                    st_io[2] = v1_in;
                } else {
                    st_io[0] = p1;
                    st_io[1] = p2;
                    st_io[2] = v0_in;
                }
            }
        }
        __syncthreads();

        if (tid < kHeadDim) {
            const float ss0 = (sw_q[0] + sw_q[1]) + (sw_q[2] + sw_q[3]);
            s_q[0][tid] = (y0 * rsqrtf(ss0 + eps)) * q_scale;
            if constexpr (MULTI_ROW) {
                const float ss1 = (sw_q1[0] + sw_q1[1]) + (sw_q1[2] + sw_q1[3]);
                s_q[1][tid] = (y1 * rsqrtf(ss1 + eps)) * q_scale;
            }
        } else if (tid < 2 * kHeadDim) {
            const int c = tid - kHeadDim;
            const float ss0 = (sw_k[0] + sw_k[1]) + (sw_k[2] + sw_k[3]);
            s_k[0][c] = y0 * rsqrtf(ss0 + eps);
            if constexpr (MULTI_ROW) {
                const float ss1 = (sw_k1[0] + sw_k1[1]) + (sw_k1[2] + sw_k1[3]);
                s_k[1][c] = y1 * rsqrtf(ss1 + eps);
            }
        }

        if constexpr (BLOCK_T < 384) {
            if (tid < kRowsPerCta) {
                const int cc = (2 * k_heads + h) * kHeadDim + (v0 + tid);
                const float* const wc = conv_w + std::size_t(cc) * 4u;
                float* const st_io = past + std::size_t(cc) * 3u;
                const float p0 = st_io[0];
                const float p1 = st_io[1];
                const float p2 = st_io[2];
                const float v0_in = qkv_gate[cc];
                const float sum0 = fmaf(v0_in, wc[3], fmaf(p2, wc[2], fmaf(p1, wc[1], __fmul_rn(p0, wc[0]))));
                s_v[0][tid] = sum0 * dev_sigmoid(sum0);
                if constexpr (HAS_SNAP) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                        float* const dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = p1;
                        dst[1] = p2;
                        dst[2] = v0_in;
                    }
                }
                if constexpr (MULTI_ROW) {
                    const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                    const float sum1 = fmaf(v1_in, wc[3], fmaf(v0_in, wc[2], fmaf(p2, wc[1], __fmul_rn(p1, wc[0]))));
                    s_v[1][tid] = sum1 * dev_sigmoid(sum1);
                    if constexpr (HAS_SNAP) {
                        if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 1)) {
                            float* const dst = sp_p + std::size_t(cc) * 3u;
                            dst[0] = p2;
                            dst[1] = v0_in;
                            dst[2] = v1_in;
                        }
                    }
                    st_io[0] = p2;
                    st_io[1] = v0_in;
                    st_io[2] = v1_in;
                } else {
                    st_io[0] = p1;
                    st_io[1] = p2;
                    st_io[2] = v0_in;
                }
            }
        }

        // Single-thread scalar gate computation eliminates 256x-512x SFU contention.
        if (tid == 0) {
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const float* const ba_t = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
                const float raw_b = ba_t[h];
                const float raw_a = ba_t[v_heads + h];
                const float g_val = raw_a + dt[h];
                s_dc[t] = expf((g_val > 20.0f ? g_val : logf(1.0f + expf(g_val))) * a[h]);
                s_sh[t] = dev_sigmoid(raw_b);
            }
        }
        __syncthreads();
    }

    // ---- Phase 2: 16T/row 1x uint4/pass Raw-FP16 recurrence (0 syncs inside pass loop) ----
    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    __half2* const sh_h2 = reinterpret_cast<__half2*>(state_h);
    float* const snap_state_h = (HAS_SNAP && snap_state)
        ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
    if constexpr (!HAS_SNAP) {
        (void)snap_state_h;
    }

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
        const int lv = p * kRowsPerPass + local_r;
        const int row = v0 + lv;
        uint4* const sp = reinterpret_cast<uint4*>(sh_h2) + std::size_t(row) * 16u;
        uint4 s_reg = sp[g];

#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float dc = s_dc[t];
            const float sh = s_sh[t];
            float pred = raw_fp16_dot8_decay(s_reg, dc, s_k[t] + k_off);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred += __shfl_xor_sync(0xffffffffu, pred, 4);
            pred += __shfl_xor_sync(0xffffffffu, pred, 8);

            const float delta = (s_v[t][lv] - pred) * sh;
            float o = 0.0f;
            s_reg = raw_fp16_update8_dotq(s_reg, dc, delta, s_k[t] + k_off, s_q[t] + k_off, o);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            o += __shfl_xor_sync(0xffffffffu, o, 8);

            if (g == 0) s_o_sub[t][lv] = o;
            if constexpr (HAS_SNAP) {
                if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, sn_s, t)) {
                    uint4* const snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
                    snp[g] = s_reg;
                }
            }
        }
        sp[g] = s_reg;
    }
    __syncthreads();

    // ---- Phase 3: Write o_scratch/part_sq + merged dual-role spin-free last-arriver ----
    if constexpr (V_SPLITS > 1) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            if (tid < kRowsPerCta) {
                const float ov = s_o_sub[t][tid];
                o_scratch[(std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim +
                          std::size_t(v0 + tid)] = ov;
                float sq = ov * ov;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((tid & 31) == 0) {
                    head_red[h].part_sq[t][sub_v * kWarpsPerSub + (tid >> 5)] = sq;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        __musa_barrier_slc();
        bool last_v = true;
        if constexpr (V_SPLITS > 1) {
            const std::uint32_t pv = atomicAdd(&head_red[h].arrived, 1u);
            last_v = (pv == static_cast<std::uint32_t>(V_SPLITS - 1));
        }
        const std::uint32_t pqk = atomicAdd(&qk_bar[hk * 16], 1u);
        const bool last_qk = (pqk == static_cast<std::uint32_t>(peers * V_SPLITS - 1));
        s_is_last_v = last_v;
        s_is_last_qk = last_qk;
        if ((V_SPLITS > 1 && last_v) || last_qk) {
            __musa_barrier_slc();
        }
    }
    __syncthreads();
    if (!s_is_last_v && !s_is_last_qk) return;

    if (s_is_last_v) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
            const float* const qg_t = qkv_gate + std::size_t(t) * qg_stride;
            if constexpr (V_SPLITS == 1) {
                float o_val = 0.0f;
                if (tid < kHeadDim) {
                    o_val = s_o_sub[t][tid];
                    float o_sq = o_val * o_val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
                    if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
                }
                __syncthreads();
                if (tid < kHeadDim) {
                    const float sum_o = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                    const float z_val = qg_t[std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
                if constexpr (MULTI_ROW) {
                    if (t + 1 < kRows) __syncthreads();
                }
            } else {
                const volatile float* const o_src =
                    o_scratch + (std::size_t(h) * std::size_t(kMaxSplitRows) + std::size_t(t)) * kHeadDim;
                const volatile float* const psq = head_red[h].part_sq[t];
                if (tid < kHeadDim) {
                    const float o_val = o_src[tid];
                    const float sum_o = (psq[0] + psq[1]) + (psq[2] + psq[3]);
                    const float z_val = qg_t[std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
                    const float val = o_val * rsqrtf(sum_o / float(kHeadDim) + eps) * o_norm[tid] *
                                      dev_output_gate(z_val, output_sigmoid);
                    out[out_base + tid] = val;
                    if constexpr (WRITE_Q8) {
                        float amax = fabsf(val);
                        float qsum = val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                        }
                        auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        const int b = tid >> 5;
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                }
            }
        }
    }

    if (s_is_last_qk) {
        // Re-read unmodified past[q/k] from hot SLC, write snap_past[q/k] first, then overwrite past[q/k].
        if (tid < 2 * kHeadDim) {
            const int cc = (tid < kHeadDim)
                ? (hk * kHeadDim + tid)
                : ((k_heads + hk) * kHeadDim + (tid - kHeadDim));
            float* const st_io = past + std::size_t(cc) * 3u;
            float r0 = st_io[0];
            float r1 = st_io[1];
            float r2 = st_io[2];
            const float v0_in = qkv_gate[cc];
            r0 = r1;
            r1 = r2;
            r2 = v0_in;
            if constexpr (HAS_SNAP) {
                if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 0)) {
                    float* const dst = sp_p + std::size_t(cc) * 3u;
                    dst[0] = r0;
                    dst[1] = r1;
                    dst[2] = r2;
                }
            }
            if constexpr (MULTI_ROW) {
                const float v1_in = qkv_gate[qg_stride + std::size_t(cc)];
                r0 = r1;
                r1 = r2;
                r2 = v1_in;
                if constexpr (HAS_SNAP) {
                    if (float* sp_p = leap_snap_of(snap_past, snap_stride, sn_p, 1)) {
                        float* const dst = sp_p + std::size_t(cc) * 3u;
                        dst[0] = r0;
                        dst[1] = r1;
                        dst[2] = r2;
                    }
                }
            }
            st_io[0] = r0;
            st_io[1] = r1;
            st_io[2] = r2;
        }
    }

    __syncthreads();
    if (tid == 0) {
        if constexpr (V_SPLITS > 1) {
            if (s_is_last_v) head_red[h].arrived = 0u;
        }
        if (s_is_last_qk) qk_bar[hk * 16] = 0u;
        __musa_barrier_slc();
    }
}

template <int V_SPLITS, int BLOCK_T>
inline void dispatch_musa_gdn_splitv_flags(
    const float* qkv, const float* decay, const float* share,
    float* state_fp16, const SeqBatch& seqs,
    float* out, const float* z_base, std::size_t z_row_stride,
    const float* o_norm, void* out_q8,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* snap_state, std::size_t snap_stride, unsigned snaps,
    bool has_snap,
    GdnSplitHeadRed* head_red, float* o_scratch,
    dim3 grid, hipStream_t st) {
    const bool write_q8 = (out_q8 != nullptr);
    if constexpr (BLOCK_T == 256) {
        if (write_q8) {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, true, true><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, true, false><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        } else {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, false, true><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 256, false, false, false><<<grid, 256, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        }
    } else {
        if (write_q8) {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, true, true><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, true, false><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        } else {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, false, true><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<V_SPLITS, 512, false, false, false><<<grid, 512, 0, st>>>(
                    qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
                    k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps, head_red, o_scratch);
            }
        }
    }
}

inline void launch_musa_gdn_splitv(
    int mode,
    const float* qkv, const float* decay, const float* share,
    float* state_fp16, const SeqBatch& seqs,
    float* out, const float* z_base, std::size_t z_row_stride,
    const float* o_norm, void* out_q8,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* snap_state, std::size_t snap_stride, unsigned snaps,
    const GdnSplitWs* ws, hipStream_t st) {
    const bool has_snap = (snap_state != nullptr && snaps != 0u);
    const int eff_mode = (mode >= 2 && ws != nullptr && rows <= kMaxSplitRows) ? mode : 1;
    if (eff_mode == 3) {
        dispatch_musa_gdn_splitv_flags<4, 256>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, ws->head_red, ws->o_scratch, dim3(static_cast<unsigned>(v_heads), 4u), st);
    } else if (eff_mode == 2) {
        dispatch_musa_gdn_splitv_flags<2, 512>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, ws->head_red, ws->o_scratch, dim3(static_cast<unsigned>(v_heads), 2u), st);
    } else if (eff_mode == 4) {
        dispatch_musa_gdn_splitv_flags<4, 512>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, ws->head_red, ws->o_scratch, dim3(static_cast<unsigned>(v_heads), 4u), st);
    } else {
        dispatch_musa_gdn_splitv_flags<1, 512>(
            qkv, decay, share, state_fp16, seqs, out, z_base, z_row_stride, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, snap_stride, snaps,
            has_snap, nullptr, nullptr, dim3(static_cast<unsigned>(v_heads), 1u), st);
    }
}

template <int V_SPLITS, int BLOCK_T, bool MULTI_ROW>
inline void dispatch_musa_gdn_splitv_mega_flags(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* past, const float* dt, const float* a, float* state_fp16,
    const float* o_norm, float* out, void* out_q8,
    int k_heads, int v_heads, float eps, bool output_sigmoid,
    float* snap_past, float* snap_state, std::size_t snap_stride,
    unsigned snaps_p, unsigned snaps_s,
    const GdnSplitWs* ws, dim3 grid, hipStream_t st) {
    const bool write_q8 = (out_q8 != nullptr);
    const bool has_snap = ((snap_past != nullptr && snaps_p != 0u) || (snap_state != nullptr && snaps_s != 0u));
    if (write_q8) {
        if (has_snap) {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, true, true><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        } else {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, true, false><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        }
    } else {
        if (has_snap) {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, false, true><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        } else {
            leap_q4_gdn_fp16_splitv_mega_musa_kernel<V_SPLITS, BLOCK_T, MULTI_ROW, false, false><<<grid, BLOCK_T, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws->head_red, ws->qk_bar, ws->o_scratch);
        }
    }
}

inline void launch_musa_gdn_splitv_mega(
    int mode,
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* past, const float* dt, const float* a, float* state_fp16,
    const float* o_norm, float* out, void* out_q8,
    int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* snap_past, float* snap_state, std::size_t snap_stride,
    unsigned snaps_p, unsigned snaps_s,
    const GdnSplitWs* ws, hipStream_t st) {
    const unsigned vh = static_cast<unsigned>(v_heads);
    if (rows == 2) {
        if (mode == 3) {
            dispatch_musa_gdn_splitv_mega_flags<4, 256, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else if (mode == 2) {
            dispatch_musa_gdn_splitv_mega_flags<2, 512, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 2u), st);
        } else if (mode == 4) {
            dispatch_musa_gdn_splitv_mega_flags<4, 512, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else {
            dispatch_musa_gdn_splitv_mega_flags<1, 512, true>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 1u), st);
        }
    } else {
        if (mode == 3) {
            dispatch_musa_gdn_splitv_mega_flags<4, 256, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else if (mode == 2) {
            dispatch_musa_gdn_splitv_mega_flags<2, 512, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 2u), st);
        } else if (mode == 4) {
            dispatch_musa_gdn_splitv_mega_flags<4, 512, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 4u), st);
        } else {
            dispatch_musa_gdn_splitv_mega_flags<1, 512, false>(
                qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_q8,
                k_heads, v_heads, eps, output_sigmoid, snap_past, snap_state, snap_stride, snaps_p, snaps_s,
                ws, dim3(vh, 1u), st);
        }
    }
}

// Wave J4: Zero-LMEM 32x512T skinny multi-row GDN window kernel on MUSA (rows in 2..8):
//   - Replaces 132 B/thread LMEM + 22 KiB SMEM leap_gdn_state_kernel AND leap_q4_out_sigmoid_quant_kernel!
//   - Uses exact same skinny PackedHead recurrence as rows==1 decode, fuses RMSNorm + o_norm + sigmoid + out_q8,
//     and performs 512T vectorized uint4 PackedHead snapshot copies on snap_bits.
__global__ void __launch_bounds__(512) leap_q4_gdn_window_head32_512_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state,
    float* __restrict__ out,
    int k_heads,
    int v_heads,
    int rows,
    int window,
    int rank,
    const float* __restrict__ qkv_gate,
    int conv_dim,
    const float* __restrict__ o_norm,
    float eps,
    bool output_sigmoid,
    void* __restrict__ out_q8,
    float* __restrict__ snap_state,
    std::size_t stride,
    unsigned snaps) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim) + d_inner;

    float* slot = state + std::size_t(h) * kPackedHeadFloats;
    auto* ph = reinterpret_cast<PackedHead*>(slot);
    const PackedHeadHeader init_hdr = ph->hdr;
    const bool ready = (init_hdr.magic == kPackMagic &&
                        init_hdr.j_count < static_cast<unsigned>(window) &&
                        init_hdr.rank <= kMaxRank);
    if (!ready) {
        if (tid < kHeadDim) {
            for (int t = 0; t < rows; ++t) {
                const std::size_t at = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
                out[at + tid] = __int_as_float(0x7fc00000);
                if (out_q8) {
                    poison_q8_elem(static_cast<LeapQ8Block*>(out_q8) + at / 32, tid);
                }
            }
        }
        return;
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_decay_suffix[kMaxWindow];
    __shared__ float s_factor_k[kMaxRank + kMaxWindow - 1];
    __shared__ float s_factor_q[kMaxRank + kMaxWindow - 1];
    __shared__ float s_kq_sum;
    alignas(16) __shared__ float s_q_key[2][kHeadDim];
    alignas(16) __shared__ float s_k_key[2][kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_bdelta[2][kDecodeRows];
    __shared__ float s_gain[kMaxRank];
    __shared__ float s_inv[2][kHeadDim];
    __shared__ float s_smooth_part[2][kGroupDim][kRowLanes][9];
    __shared__ float s_warp[16];

    const int sub = tid >> 8;
    const int ltid = tid & 255;
    const int g = ltid & 7;
    const int row = ltid >> 3;
    const int i0 = g * kTileKeys;
    const int subwarp = ltid >> 5;
    const int lane32 = ltid & 31;

    int m = int(init_hdr.j_count);
    int old_rank = int(init_hdr.rank);

    for (int t = 0; t < rows; ++t) {
        const float* qkv_t = qkv + std::size_t(t) * row_n;
        if (tid < kHeadDim) {
            s_q[tid] = qkv_t[hk * kHeadDim + tid];
        } else if (tid < 2 * kHeadDim) {
            s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        }

        const bool boundary = (m + 1 == window);
        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        const int recent = min(rank, m + 1);

        if (tid == 0) {
            float acc_d = 1.0f;
            s_decay_suffix[m] = 1.0f;
            for (int i = m - 1; i >= 0; --i) {
                acc_d *= ph->decay[i];
                s_decay_suffix[i] = acc_d;
            }
        }
        if (boundary && tid < recent) {
            const int at = m - recent + 1 + tid;
            float w = (at == m) ? 1.0f : dc;
            for (int i = at + 1; i < m; ++i) w *= ph->decay[i];
            s_gain[tid] = w;
        }
        __syncthreads();

        float fk = 0.0f, fq = 0.0f;
        if (sub == 0 && row < old_rank + m) {
            if (row < old_rank) {
                const float* rhs = ph->comp_v[row] + i0;
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) {
                    fk = fmaf(rhs[i], s_k[i0 + i], fk);
                    fq = fmaf(rhs[i], s_q[i0 + i], fq);
                }
            } else {
                const auto* rhs = ph->journal[row - old_rank].k;
                uint4 v[2];
                __builtin_memcpy(v, rhs + i0, sizeof(v));
                const std::uint32_t pair[] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
                for (int i = 0; i < kTileKeys; ++i) {
                    const float val = dev_half_bits(std::uint16_t(pair[i / 2] >> (16 * (i % 2))));
                    fk = fmaf(val, s_k[i0 + i], fk);
                    fq = fmaf(val, s_q[i0 + i], fq);
                }
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            fk += __shfl_xor_sync(0xffffffffu, fk, off);
            fq += __shfl_xor_sync(0xffffffffu, fq, off);
        }
        if (sub == 0 && row < old_rank + m && g == 0) {
            s_factor_k[row] = fk;
            s_factor_q[row] = fq;
        }

        float kq_dot = 0.0f;
        if (sub == 1 && row == 0) {
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                const float kv = boundary ? s_k[i0 + i] : dev_half_bits(dev_bits_half(s_k[i0 + i]));
                kq_dot = fmaf(kv, s_q[i0 + i], kq_dot);
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) kq_dot += __shfl_xor_sync(0xffffffffu, kq_dot, off);
        if (sub == 1 && row == 0 && g == 0) s_kq_sum = kq_dot;
        if (!boundary && tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(s_k[tid]);
        }

        const float* v_head = qkv_t + (2 * k_heads + h) * kHeadDim;
        for (int pass = 0; pass < 2; ++pass) {
            const int slice = pass * 2 + sub;
            const int j = slice * kDecodeRows + row;
            if (ltid < kHeadDim) {
                const float ci = dev_half_bits(ph->smooth[slice][ltid]);
                const int col = partial_column(ltid);
                s_q_key[sub][col] = ci * s_q[ltid];
                s_k_key[sub][col] = ci * s_k[ltid];
            }
            const uint4 codes = load_codes(ph->residual[j] + i0);
            const unsigned signs = ph->residual_sign[j][g];
            std::uint64_t gscales = 0ull;
            __builtin_memcpy(&gscales, ph->group_scale[j] + i0 / kGroupDim, sizeof(gscales));
            __syncthreads();

            float sk = 0.0f, o = 0.0f;
            const std::uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
            for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                float skg = 0.0f, og = 0.0f;
#pragma unroll
                for (int b = 0; b < kGroupDim; ++b) {
                    const int i = group * kGroupDim + b;
                    const float c = unpack_code(words[group], b, signs, i);
                    const int col = partial_column(i0 + i);
                    skg = fmaf(c, s_k_key[sub][col], skg);
                    og = fmaf(c, s_q_key[sub][col], og);
                }
                const float scale = dev_half_bits(std::uint16_t(gscales >> (16 * group)));
                sk = fmaf(scale, skg, sk);
                o = fmaf(scale, og, o);
            }
            const float d0 = s_decay_suffix[0];
            sk *= d0;
            o *= d0;
            if (g < old_rank) {
                const float u = ph->comp_u[g][j] * d0;
                sk = fmaf(u, s_factor_k[g], sk);
                o = fmaf(u, s_factor_q[g], o);
            }
            for (int i = g; i < m; i += kRowLanes) {
                const float dj = s_decay_suffix[i + 1] * dev_half_bits(ph->journal[i].d[j]);
                sk = fmaf(dj, s_factor_k[old_rank + i], sk);
                o = fmaf(dj, s_factor_q[old_rank + i], o);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sk += __shfl_xor_sync(0xffffffffu, sk, off);
                o += __shfl_xor_sync(0xffffffffu, o, off);
            }
            if (g == 0) {
                const float raw_delta = (v_head[j] - dc * sk) * sh;
                const auto half_delta = boundary ? 0u : dev_bits_half(raw_delta);
                const float d_val = boundary ? raw_delta : dev_half_bits(half_delta);
                s_out[j] = fmaf(d_val, s_kq_sum, dc * o);
                if (boundary) {
                    s_bdelta[sub][row] = d_val;
                } else {
                    ph->journal[m].d[j] = half_delta;
                }
            }

            if (boundary) {
                __syncthreads();
                float c[kTileKeys];
                load_boundary(ph, c, old_rank, 0, j);
                const int replay = min(m, m + 1 - recent);
                for (int r = 0; r < replay; ++r) {
                    const float delta = dev_half_bits(ph->journal[r].d[j]);
                    const float a_dec = ph->decay[r];
#pragma unroll
                    for (int i = 0; i < kTileKeys; ++i) {
                        const float key = dev_half_bits(ph->journal[r].k[i0 + i]);
                        c[i] = fmaf(key, delta, a_dec * c[i]);
                    }
                }
                float tail = dc;
                for (int r = replay; r < m; ++r) tail *= ph->decay[r];
                const float d_b = s_bdelta[sub][row];
                if (recent == 0) {
                    update_tile(c, s_k + i0, dc, d_b);
                } else {
#pragma unroll
                    for (int i = 0; i < kTileKeys; ++i) c[i] *= tail;
                }
                for (int r = 0; r < recent; ++r) {
                    const int at = m - recent + 1 + r;
                    const float u = s_gain[r] * (at == m ? d_b : dev_half_bits(ph->journal[at].d[j]));
                    if (g == 0) ph->comp_u[r][j] = u;
                }
                if (g == 0) {
                    for (int r = recent; r < kMaxRank; ++r) ph->comp_u[r][j] = 0.0f;
                }
                for (int g_batch = 0; g_batch < kTileKeys / kGroupDim; ++g_batch) {
#pragma unroll
                    for (int gi = 0; gi < kGroupDim; ++gi) {
                        const int i = g_batch * kGroupDim + gi;
                        float aval = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
                        aval += __shfl_xor_sync(0xffffffffu, aval, 8);
                        aval += __shfl_xor_sync(0xffffffffu, aval, 16);
                        if (lane32 < kRowLanes) s_smooth_part[sub][gi][g][subwarp] = aval;
                    }
                    __syncthreads();
                    if (ltid < kGroupDim * kRowLanes) {
                        const int gi = ltid / kRowLanes;
                        const int ln = ltid % kRowLanes;
                        const int col = ln * kTileKeys + g_batch * kGroupDim + gi;
                        float sum = 0.0f;
#pragma unroll
                        for (int w = 0; w < 8; ++w) sum += s_smooth_part[sub][gi][ln][w];
                        const auto bits = dev_bits_half(sqrtf(sum / float(kDecodeRows) + 1e-12f));
                        ph->smooth[slice][col] = bits;
                        s_inv[sub][col] = 1.0f / dev_half_bits(bits);
                    }
                    __syncthreads();
                }
                std::uint16_t sign = 0u;
#pragma unroll 2
                for (int group = 0; group < kTileKeys / kGroupDim; ++group) {
                    float amax = 0.0f;
                    bool finite = true;
#pragma unroll
                    for (int b = 0; b < kGroupDim; ++b) {
                        const int i = group * kGroupDim + b;
                        c[i] *= s_inv[sub][i0 + i];
                        finite &= isfinite(c[i]);
                        amax = fmaxf(amax, fabsf(c[i]));
                    }
                    auto bits = finite ? dev_bits_half(amax > 0.0f ? amax / 255.0f : 1.0f) : kHalfNanBits;
                    if (bits == 0u) bits = 1u;
                    const float scale = dev_half_bits(bits);
                    const float inv_scale = __fdividef(1.0f, scale);
                    std::uint32_t qcodes = 0u;
#pragma unroll
                    for (int b = 0; b < kGroupDim; ++b) {
                        const int i = group * kGroupDim + b;
                        const int code = finite ? __float2int_rn(fminf(255.0f, fmaxf(-255.0f, c[i] * inv_scale))) : 0;
                        qcodes |= (static_cast<std::uint32_t>(code) & 0xffu) << (b * 8);
                        sign |= std::uint16_t(code < 0) << i;
                    }
                    __builtin_memcpy(ph->residual[j] + i0 + group * kGroupDim, &qcodes, sizeof(qcodes));
                    ph->group_scale[j][i0 / kGroupDim + group] = bits;
                }
                ph->residual_sign[j][g] = sign;
            }
            if (pass == 0) __syncthreads();
        }

        __syncthreads();
        if (boundary) {
            if (tid < kHeadDim) {
                for (int r = 0; r < recent; ++r) {
                    const int at = m - recent + 1 + r;
                    ph->comp_v[r][tid] = (at == m) ? s_k[tid] : dev_half_bits(ph->journal[at].k[tid]);
                }
                for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
            }
            if (tid == 0) {
                ph->hdr.j_count = 0u;
                ph->hdr.rank = static_cast<unsigned>(recent);
            }
            m = 0;
            old_rank = recent;
        } else {
            if (tid == 0) {
                ph->decay[m] = dc;
                ph->hdr.j_count = static_cast<unsigned>(m + 1);
            }
            ++m;
        }

        // Fused RMSNorm + o_norm + output gate + direct out & out_q8 (0 out DRAM round-trip, 0-barrier Q8_1!)
        const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
        float o_sq = o_val * o_val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
        if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;
        __syncthreads();

        float val = 0.0f;
        const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
        if (tid < kHeadDim) {
            const float sum = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            const float z_val = qkv_gate[std::size_t(t) * qg_stride + std::size_t(conv_dim) + std::size_t(h) * kHeadDim + tid];
            val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
            out[out_base + tid] = val;
        }
        if (out_q8) {
            float amax = fabsf(val);
            float qsum = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
            }
            if (tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) + out_base / 32;
                const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                const float fs = strata::kernels::q8_1_finite(qsum);
                const int b = tid >> 5;
                blocks[b].qs[tid & 31] = q_i;
                if ((tid & 31) == 0) {
                    blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                    blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                }
            }
        }

        if (float* mirror = leap_snap_of(snap_state, stride, snaps, t)) {
            __syncthreads();
            float* dst_f = mirror + std::size_t(h) * kPackedHeadFloats;
            if (((reinterpret_cast<std::uintptr_t>(dst_f) | reinterpret_cast<std::uintptr_t>(slot)) & 15u) == 0u &&
                (kPackedHeadFloats & 3u) == 0u) {
                auto* dst4 = reinterpret_cast<uint4*>(dst_f);
                const auto* src4 = reinterpret_cast<const uint4*>(slot);
                constexpr int n_u4 = int(kPackedHeadFloats / 4u);
                for (int at = tid; at < n_u4; at += 512) dst4[at] = src4[at];
            } else {
                auto* dst = reinterpret_cast<std::uint32_t*>(dst_f);
                const auto* src = reinterpret_cast<const std::uint32_t*>(slot);
                for (int at = tid; at < int(kPackedHeadFloats); at += 512) dst[at] = src[at];
            }
        }
        if (t + 1 < rows) __syncthreads();
    }
}

// Wave G5b: 1-barrier warp-shuffle skinny_finish fallback (replaces 6-barrier SMEM finish_musa_kernel).
__global__ void __launch_bounds__(kHeadDim, 8) leap_gdn_skinny_finish_shfl_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay,
    float* __restrict__ state, float* __restrict__ out, int k_heads, int window, int rank,
    const float* __restrict__ z, const float* __restrict__ o_norm, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr) {
    const int h = int(blockIdx.x), tid = int(threadIdx.x);
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    const bool ready = (header.magic == kPackMagic &&
                        header.j_count < static_cast<unsigned>(window) &&
                        header.rank <= kMaxRank);
    if (!ready) return;
    const bool boundary = (header.j_count + 1 == static_cast<unsigned>(window));
    if (boundary) {
        const float* k = qkv + (k_heads + h % k_heads) * kHeadDim;
        const int m = int(header.j_count);
        const int recent = min(rank, m + 1);
        for (int r = 0; r < recent; ++r) {
            const int at = m - recent + 1 + r;
            ph->comp_v[r][tid] = (at == m) ? k[tid] : dev_half_bits(ph->journal[at].k[tid]);
        }
        for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        if (tid == 0) {
            ph->hdr.j_count = 0;
            ph->hdr.rank = recent;
        }
    } else if (tid == 0) {
        ph->decay[header.j_count] = decay[h];
        ph->hdr.j_count = header.j_count + 1;
    }
    const int at = h * kHeadDim + tid;
    const float o = out[at];
    __shared__ float sw[4];
    float sq = o * o;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    const float sum = (sw[0] + sw[1]) + (sw[2] + sw[3]);
    const float val = o * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z[at], output_sigmoid);
    out[at] = val;
    if (out_q8) {
        float amax = fabsf(val), qsum = val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        auto* blocks = static_cast<LeapQ8Block*>(out_q8) + std::size_t(h) * (kHeadDim / 32);
        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
        const float fs = strata::kernels::q8_1_finite(qsum);
        const int b = tid >> 5;
        blocks[b].qs[tid & 31] = q_i;
        if ((tid & 31) == 0) {
            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
        }
    }
}

inline int musa_gdn_mega_mode() noexcept {
    // 0 = off, 1 = auto (default: GDN-Mega for seqs.n >= 2 where >=32 CTAs saturate all 32 MPs),
    // 2 = force (also use 16x512T for rows==1)
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MEGA");
        if (!v || !*v) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 1;
    }();
    return mode;
}

inline bool musa_gdn_head32_enabled() noexcept {
    // Hardware A/B on mp_21 proved conv_shfl + 128x256 slice(__float2int_rn) + finish_shfl
    // beats 32x512T 2-pass on rows==1 (+0.36 tok/s B=1, +0.49 tok/s B=2) due to 2x boundary-commit parallelism.
    // Opt-in via HERD_MUSA_GDN_HEAD32=1.
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_HEAD32");
        return (v && v[0] == '1' && v[1] == '\0');
    }();
    return enabled;
}
#endif

template <bool InitSkinny, bool SKIP_L2_NORM = false>
__device__ __forceinline__ void leap_q4_conv_norm_gates_seq_body(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past_seq,
    float* __restrict__ snap_seq,
    float* __restrict__ state_seq,
    int first,
    int cnt,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps,
    int rank) {
    const int g = blockIdx.x, tid = threadIdx.x;
    const int conv_heads = 2 * k_heads + n_head;
    if (g >= conv_heads) return;
    const uint32_t conv_dim = static_cast<uint32_t>(conv_heads) * static_cast<uint32_t>(kHeadDim);
    const uint32_t d_inner = static_cast<uint32_t>(n_head) * static_cast<uint32_t>(kHeadDim);
    const uint32_t qg_stride = conv_dim + d_inner;
    const int c = g * kHeadDim + tid;
    float* p = past_seq + std::size_t(3) * c;
    const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    float s0 = p[0], s1 = p[1], s2 = p[2];
    __shared__ float part[4];
#pragma unroll 1
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w4.x + s1 * w4.y + s2 * w4.z + x * w4.w;
        const float act = y * dev_sigmoid(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_seq) {
            float* ps = snap_seq + std::size_t(3) * c;
            ps[0] = s0;
            ps[1] = s1;
            ps[2] = s2;
        }
        if (g < 2 * k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[row * conv_dim + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
                constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
#if defined(__MUSA_BUILD__)
                float out_v = act * herd::musa_math::rsqrtf_fast(sq + norm_eps);
#elif defined(__HIP_DEVICE_COMPILE__)
                float out_v = act * rsqrtf(sq + norm_eps);
#else
                float out_v = act / sqrtf(sq + norm_eps);
#endif
                if (g < k_heads) out_v *= kInvSqrtHeadDim;
                qkv_tmp[row * conv_dim + c] = out_v;
            }
        } else {
            qkv_tmp[row * conv_dim + c] = act;
            if (tid == 0) {
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
    }
    p[0] = s0;
    p[1] = s1;
    p[2] = s2;
    if constexpr (InitSkinny) {
        if (g >= 2 * k_heads) {
            const int h = g - 2 * k_heads;
            auto* ph = reinterpret_cast<PackedHead*>(state_seq + std::size_t(h) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
                for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

template <bool InitSkinny>
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch conv_batch,
    const SeqBatch seqs,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps,
    int rank) {
    const int seq = blockIdx.y;
    if (seq >= seqs.n) return;
    leap_q4_conv_norm_gates_seq_body<InitSkinny>(
        qkv_gate, beta_alpha, conv_w, conv_batch.past[seq], conv_batch.snap[seq], seqs.state[seq],
        seqs.first[seq], seqs.rows[seq], qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, rank);
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave M8-B2: 4-slot scalar conv+norm+gates kernel (0 dynamic array indexing -> drops VGPR 254 -> ~25, 0 B LMEM, 0-ULP!).
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch4 conv4,
    const SeqBatch4 seqs4,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs4.n) return;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, conv4_past(conv4, seq), conv4_snap(conv4, seq), nullptr,
        seq4_first(seqs4, seq), seq4_rows(seqs4, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

// Wave M10-A2: 8-slot scalar conv+norm+gates kernel for B=8 No-Draft (5..8 seqs/card, 0 dynamic array indexing ->
// eliminates 32-slot 254 VGPR cliff, 0 B LMEM, 0-ULP!).
__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_norm_gates_seqs8_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, conv8_past(conv8, seq), conv8_snap(conv8, seq), nullptr,
        seq8_first(seqs8, seq), seq8_rows(seqs8, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

// Wave X20-B: 4/8-slot conv+norm+gates with 2-bank d_parity ping-pong.
// Rows==1 passes snap_past=nullptr so an in-place single-row step never writes alt bank0.
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_dparity_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch4 conv4,
    const SeqBatch4 seqs4,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs4.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv4_past(conv4, seq);
    float* bank1 = conv4_snap(conv4, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq4_rows(seqs4, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq4_first(seqs4, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim, 8) leap_q4_conv_norm_gates_seqs8_dparity_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv8_past(conv8, seq);
    float* bank1 = conv8_snap(conv8, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq8_rows(seqs8, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq8_first(seqs8, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

// Wave X21-A: seqs8 conv+norm+gates kernels that skip q/k L2 norm (paired with INLINE_L2_QK=true
// in the seqs8 state kernel). Exact past/snap & v/alpha/beta semantics preserved.
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_nol2_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    leap_q4_conv_norm_gates_seq_body<false, true>(
        qkv_gate, beta_alpha, conv_w, conv8_past(conv8, seq), conv8_snap(conv8, seq), nullptr,
        seq8_first(seqs8, seq), seq8_rows(seqs8, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch8 conv8,
    const SeqBatch8 seqs8,
    const std::uint8_t* __restrict__ d_parity,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head,
    int k_heads,
    float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    const bool flip = (d_parity != nullptr) && (d_parity[seq] != 0u);
    float* bank0 = conv8_past(conv8, seq);
    float* bank1 = conv8_snap(conv8, seq);
    float* cur_past = (flip && bank1 != nullptr) ? bank1 : bank0;
    float* alt_past = (flip && bank1 != nullptr) ? bank0 : bank1;
    const int rows = seq8_rows(seqs8, seq);
    float* snap_past = (rows == 2 && alt_past != nullptr) ? alt_past : nullptr;
    leap_q4_conv_norm_gates_seq_body<false, true>(
        qkv_gate, beta_alpha, conv_w, cur_past, snap_past, nullptr,
        seq8_first(seqs8, seq), rows, qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps, 0);
}
#endif

__global__ void __launch_bounds__(kStateThreads) leap_gdn_state_seqs_kernel(const float* __restrict__ qkv,
                                           const float* __restrict__ decay,
                                           const float* __restrict__ share,
                                           const SeqBatch seqs,
                                           float* __restrict__ out,
                                           int n_head, int k_heads,
                                           int window, int target_rank, const float* z,
                                           const float* norm, float eps, bool output_sigmoid,
                                           void* __restrict__ out_q8 = nullptr,
                                           std::size_t z_stride = 0) {
    const int h = blockIdx.x;
    const int k = blockIdx.y;
    if (h >= n_head || k >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[k]);
    const std::size_t keys = std::size_t(kHeadDim) * static_cast<std::size_t>(k_heads);
    const std::size_t d_inner = std::size_t(kHeadDim) * static_cast<std::size_t>(n_head);
    const std::size_t zs = z_stride ? z_stride : d_inner;
    const std::size_t row_n = 2 * keys + d_inner;
    const float* q = qkv + row0 * row_n;
    const float* dc = decay + row0 * n_head;
    const float* sh = share + row0 * n_head;
    float* o = out + row0 * d_inner;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
    const unsigned sn = seqs.snap[k] ? 1u : 0u;
    __shared__ CommitTile tile;
    leap_gdn_state_head_body<true>(q, dc, sh, seqs.state[k], o, h, n_head, k_heads, seqs.rows[k],
        seqs.snap[k], 0u, sn, window, target_rank, tile, z + row0 * zs, norm, eps, nullptr,
        output_sigmoid, q8, zs);
}

__device__ __forceinline__ int verify_offer_index(unsigned offers, int slot) {
    return __popc(offers & ((1u << slot) - 1));
}

__host__ __device__ std::size_t verify_stride(int heads, int channels) {
    return std::size_t(heads) * sizeof(VerifyHead) / sizeof(float) + channels;
}

__device__ __forceinline__ void leap_verify_conv_channel(const float* proj, const float* conv,
    float* past, float* draft, int c, int proj_stride, float& anchor, float& proposed) {
    const float* w = conv + 4 * c;
    past += 3 * c;
    const float s0 = past[0], s1 = past[1], s2 = past[2], x0 = proj[c];
    const float y0 = s0 * w[0] + s1 * w[1] + s2 * w[2] + x0 * w[3];
    anchor = y0 * dev_sigmoid(y0);
    past[0] = s1;
    past[1] = s2;
    past[2] = x0;
    if (draft) {
        const float x1 = proj[c + proj_stride];
        const float y1 = s1 * w[0] + s2 * w[1] + x0 * w[2] + x1 * w[3];
        proposed = y1 * dev_sigmoid(y1);
        draft[c] = x1;
    }
}

struct ChainPosition {
    int count;
    int record;
    int virtual_slot;
};

__device__ __forceinline__ ChainPosition chain_position(unsigned offers, int slot) {
    const unsigned prefix = offers & ((1u << (2 * slot)) - 1);
    // Sum two-bit fields: high bits weigh twice; at least two drafts
    // (high bit set) is the only case that can need a virtual head.
    const int multi = __popc(prefix & 0xaaaau);
    return {int((offers >> (2 * slot)) & 3u), int(__popc(prefix & 0x5555u)) + 2 * multi, multi};
}

__device__ const VerifyBatch& verify_batch(const VerifyBatch& batch) { return batch; }
__device__ const VerifyBatch& verify_batch(const VerifyBatch* batch) { return *batch; }

// Reduce both projection vectors together. The final butterfly combines
// wave partials in the same order as block_sum_128, without a second
// wave-only reduction and broadcast for each vector.
__device__ __forceinline__ float2 verify_qk_squares(float q, float k) {
    __shared__ float2 partials[kHeadDim / 32];
    const int lane = threadIdx.x % LEAP_WARP_SIZE, wave = threadIdx.x / LEAP_WARP_SIZE;
    q *= q; k *= k;
    if (LEAP_WARP_SIZE == 32) {
        q += leap_shfl_xor32(q, 16); k += leap_shfl_xor32(k, 16);
        q += leap_shfl_xor32(q, 8);  k += leap_shfl_xor32(k, 8);
        q += leap_shfl_xor32(q, 4);  k += leap_shfl_xor32(k, 4);
        q += leap_shfl_xor32(q, 2);  k += leap_shfl_xor32(k, 2);
        q += leap_shfl_xor32(q, 1);  k += leap_shfl_xor32(k, 1);
    } else {
        for (int off = LEAP_WARP_SIZE / 2; off; off /= 2) {
            q += __shfl_xor(q, off, LEAP_WARP_SIZE);
            k += __shfl_xor(k, off, LEAP_WARP_SIZE);
        }
    }
    if (lane == 0) partials[wave] = {q, k};
    __syncthreads();
    const float2 a = partials[0], b = partials[1];
    float2 sum;
    if (LEAP_WARP_SIZE == 32) {
        const float2 c = partials[2], d = partials[3];
        sum = {(a.x + c.x) + (b.x + d.x), (a.y + c.y) + (b.y + d.y)};
    } else {
        sum = {a.x + b.x, a.y + b.y};
    }
    __syncthreads();
    return sum;
}

template<class Batch>
__global__ void __launch_bounds__(kHeadDim) leap_verify_prepare_kernel(Batch source, float* workspace,
    const float* __restrict__ proj, const float* __restrict__ conv, float* __restrict__ qkv,
    float* alpha, float* beta, const float* dt, const float* a,
    int heads, int keys, int channels, int rank, float eps, bool sliced,
    int proj_stride = 0, const float* alpha_in = nullptr, const float* beta_in = nullptr, int gate_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, group = blockIdx.x, tid = threadIdx.x;
    if (sliced && group < heads) {
        auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(group) * kPackedHeadFloats);
        if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
            if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
            if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
            for (int i = tid; i < kHeadDim * kGroupsPerRow; i += blockDim.x)
                ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
        }
    }
    const bool offer = (batch.offers >> slot) & 1u;
    const int p = verify_offer_index(batch.offers, slot), row = slot + p;
    const int p_stride = proj_stride ? proj_stride : channels;
    proj += std::size_t(row) * p_stride;
    qkv += std::size_t(row) * channels;
    float* past = batch.past[slot];
    float* draft = offer ? workspace + (p + 1) * verify_stride(heads, channels) - channels : nullptr;
    if (group < heads) {
        const int c = (2 * keys + group) * kHeadDim + tid;
        float value, proposed;
        leap_verify_conv_channel(proj, conv, past, draft, c, p_stride, value, proposed);
        qkv[c] = value;
        if (offer) qkv[c + channels] = proposed;
        if (tid == 0) {
            if (gate_stride > 0) {
                leap_gdn_gate_from(alpha, beta, alpha_in, beta_in, dt, a, group,
                                   std::size_t(row) * heads + group, std::size_t(row) * gate_stride + group);
                if (offer)
                    leap_gdn_gate_from(alpha, beta, alpha_in, beta_in, dt, a, group,
                                       std::size_t(row + 1) * heads + group, std::size_t(row + 1) * gate_stride + group);
            } else {
                leap_gdn_gate(alpha, beta, dt, a, group, std::size_t(row) * heads + group);
                if (offer) leap_gdn_gate(alpha, beta, dt, a, group, std::size_t(row + 1) * heads + group);
            }
        }
    }
    if (group < keys) {
        const int qc = group * kHeadDim + tid, kc = qc + keys * kHeadDim;
        float q[2], k[2];
        leap_verify_conv_channel(proj, conv, past, draft, qc, p_stride, q[0], q[1]);
        leap_verify_conv_channel(proj, conv, past, draft, kc, p_stride, k[0], k[1]);
        for (int r = 0; r <= offer; ++r) {
            const auto sums = verify_qk_squares(q[r], k[r]);
            qkv[r * channels + qc] = q[r] / sqrtf(sums.x + eps) * (1.0f / sqrtf(float(kHeadDim)));
            qkv[r * channels + kc] = k[r] / sqrtf(sums.y + eps);
        }
    }
}

template<class Batch>
__global__ void __launch_bounds__(kStateThreads) leap_verify_state_kernel(Batch source, float* workspace,
    const float* qkv, const float* alpha, const float* beta, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int window, int rank, float eps,
    bool output_sigmoid, void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x, slot = blockIdx.y;
    const int p = verify_offer_index(batch.offers, slot), row = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const std::size_t inner = std::size_t(heads) * kHeadDim;
    const std::size_t zs = z_stride ? std::size_t(z_stride) : inner;
    const std::size_t at = std::size_t(row) * inner;
    auto* draft = offer ? reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h : nullptr;
    auto* q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + at / 32 : nullptr;
    __shared__ CommitTile tile;
    leap_gdn_state_head_body<true, true>(qkv + row * channels, alpha + row * heads, beta + row * heads,
        batch.state[slot], out + at, h, heads, keys, 1 + offer, nullptr, 0, 0, window, rank, tile,
        z + std::size_t(row) * zs, norm, eps, draft, output_sigmoid, q8, zs);
}

__device__ __forceinline__ float verify_wave_square_sum(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
    x += leap_shfl_xor32(x, 16);
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x128, 15, 15, false)); // row_ror:8
    return skinny_row_sum<true>(x);
#else
    return tile_sum<32>(x);
#endif
}

// Each 128-thread group normalizes one row. On pairs, all eight waves
// participate in a single reduction round with the same four-part sum.
__device__ __forceinline__ void leap_verify_normalize(float* out, LeapQ8Block* row_q8, const float* z,
    const float* norm, int inner, int count, float eps, bool output_sigmoid, int z_stride = 0) {
    constexpr int groups = kDecodeThreads / kHeadDim;
    static_assert(groups == 2);
    const int zs = z_stride ? z_stride : inner;
    __shared__ float parts[groups][4];
    const int tid = threadIdx.x, i = tid % kHeadDim, group = tid / kHeadDim;
    for (int first = 0; first < count; first += groups) {
        const int row = first + group;
        const bool active = row < count;
        const int at = row * inner + i;
        float value;
        if (active) {
            value = out[at];
            const float square = verify_wave_square_sum(value * value);
            if (i % 32 == 0) parts[group][i / 32] = square;
        }
        __syncthreads();
        if (active) {
            const float* p = parts[group];
            const float sum = (p[0] + p[2]) + (p[1] + p[3]);
            const float gate = z[std::size_t(row) * zs + i];
            const float val = value / sqrtf(sum / float(kHeadDim) + eps) * norm[i] * dev_output_gate(gate, output_sigmoid);
            out[at] = val;
            if (row_q8) leap_q8_put(row_q8 + std::size_t(row) * (inner / 32), i, val);
        }
        if (first + groups < count) __syncthreads();
    }
}

// The W=16 fast path splits one head into four independent value tiles.
// A last-arrival CTA publishes shared header/key metadata and normalizes
// outputs, after all slices have stopped reading the old metadata.
template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_sliced_kernel(Batch source, float* workspace,
    const float* qkv, const float* alpha, const float* beta, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x / kDecodeSlices, slice = blockIdx.x % kDecodeSlices;
    const int slot = blockIdx.y, tid = threadIdx.x;
    const int p = verify_offer_index(batch.offers, slot), row0 = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const int hk = h % keys;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    const int inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    out += row0 * inner;
    z += std::size_t(row0) * zs + h * kHeadDim;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) {
        if (offer && slice == 0 && tid == 0)
            (reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h)->anchor_count = kMaxWindow;
        if (tid < kDecodeRows) for (int r = 0; r <= offer; ++r) {
            const int col = slice * kDecodeRows + tid;
            out[r * inner + h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) +
                               (std::size_t(row0 + r) * inner + std::size_t(h) * kHeadDim) / 32;
                poison_q8_elem(blocks, col);
            }
        }
        return;
    }
    auto* draft = offer ? reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h : nullptr;
    const float* k0 = qkv + row0 * channels + (hk + keys) * kHeadDim;
    const int m = header.j_count;
    const bool boundary = m + 1 == kMaxWindow;
    const float dc0 = alpha[row0 * heads + h];
    const int recent = min(rank, m + 1);
    __shared__ float delta[kDecodeRows];
    const int gate0 = row0 * heads;
    const int row = slice * kDecodeRows + tid / kRowLanes, col = (tid % kRowLanes) * kTileKeys;
    auto residual = slice_residual(ph, row, col);
    leap_skinny_slice<true>(qkv + row0 * channels, alpha + gate0, beta + gate0,
        ph, header, out, h, keys, kMaxWindow, delta, nullptr, 0.0f, nullptr, nullptr,
        static_cast<ChainJournal*>(nullptr), &residual);
    if (boundary) {
        __syncthreads();
        leap_finish_slice<false, true>(ph, k0, dc0, m, rank, header.rank, delta);
    }
    if (offer) {
        __shared__ float committed_v[kMaxRank][kHeadDim];
        alignas(16) __shared__ std::uint16_t anchor_key[kHeadDim];
        auto hrow = header;
        if (boundary) {
            hrow.j_count = 0;
            hrow.rank = recent;
            if (tid < kHeadDim) for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                committed_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
        } else {
            hrow.j_count = m + 1;
            if (tid < kHeadDim) anchor_key[tid] = dev_bits_half(k0[tid]);
        }
        __syncthreads();
        const int gate = gate0 + heads;
        if (boundary) residual = slice_residual(ph, row, col);
        leap_skinny_slice<true>(qkv + (row0 + 1) * channels, alpha + gate, beta + gate,
            ph, hrow, out + inner, h, keys, kMaxWindow, delta, boundary ? nullptr : anchor_key, dc0,
            draft->d, boundary ? committed_v : nullptr, static_cast<ChainJournal*>(nullptr), &residual);
        if (slice == 0) {
            if (tid < kHeadDim) draft->k[tid] = k0[channels + tid];
            if (tid == 0) {
                draft->decay = alpha[gate + h];
                draft->anchor_count = hrow.j_count;
            }
        }
    }
    __shared__ bool last;
    __syncthreads();
    if (tid == 0)
#if defined(__CUDACC__)
        last = leap_arrive(&ph->arrivals) ==
#else
        last = __hip_atomic_fetch_add(&ph->arrivals, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
#endif
               kDecodeSlices - 1;
    __syncthreads();
    if (!last) return;
    if (tid == 0) {
        ph->arrivals = 0;
        if (boundary) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
        else { ph->decay[m] = dc0; ph->hdr.j_count = m + 1; }
    }
    if (tid < kHeadDim) {
        if (boundary) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        } else ph->journal[m].k[tid] = dev_bits_half(k0[tid]);
    }
    auto* row_q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (std::size_t(row0) * inner + std::size_t(h) * kHeadDim) / 32 : nullptr;
    leap_verify_normalize(out + h * kHeadDim, row_q8, z, norm, inner, 1 + offer, eps, output_sigmoid, zs);
}

#if defined(__MUSA_BUILD__)
// MUSA mp_21 zero-fence two-phase V1 sliced verify: eliminates 2x __threadfence() + atomic
// arrival barrier per head by splitting into stream-ordered slice + finish kernels.
template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_sliced_slice_musa_kernel(Batch source, float* workspace,
    const float* qkv, const float* alpha, const float* beta, float* out,
    int heads, int keys, int channels, int rank, void* __restrict__ out_q8 = nullptr) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x / kDecodeSlices, slice = blockIdx.x % kDecodeSlices;
    const int slot = blockIdx.y, tid = threadIdx.x;
    const int p = verify_offer_index(batch.offers, slot), row0 = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const int hk = h % keys;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    const int inner = heads * kHeadDim;
    out += row0 * inner;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) {
        if (offer && slice == 0 && tid == 0)
            (reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h)->anchor_count = kMaxWindow;
        if (tid < kDecodeRows) for (int r = 0; r <= offer; ++r) {
            const int col = slice * kDecodeRows + tid;
            out[r * inner + h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) +
                               (std::size_t(row0 + r) * inner + std::size_t(h) * kHeadDim) / 32;
                poison_q8_elem(blocks, col);
            }
        }
        return;
    }
    auto* draft = offer ? reinterpret_cast<VerifyHead*>(workspace + p * verify_stride(heads, channels)) + h : nullptr;
    const float* k0 = qkv + row0 * channels + (hk + keys) * kHeadDim;
    const int m = header.j_count;
    const bool boundary = m + 1 == kMaxWindow;
    const float dc0 = alpha[row0 * heads + h];
    const int recent = min(rank, m + 1);
    __shared__ float delta[kDecodeRows];
    const int gate0 = row0 * heads;
    const int row = slice * kDecodeRows + tid / kRowLanes, col = (tid % kRowLanes) * kTileKeys;
    auto residual = slice_residual(ph, row, col);
    leap_skinny_slice<true>(qkv + row0 * channels, alpha + gate0, beta + gate0,
        ph, header, out, h, keys, kMaxWindow, delta, nullptr, 0.0f, nullptr, nullptr,
        static_cast<ChainJournal*>(nullptr), &residual);
    if (boundary) {
        __syncthreads();
        leap_finish_slice<false, true>(ph, k0, dc0, m, rank, header.rank, delta);
    }
    if (offer) {
        __shared__ float committed_v[kMaxRank][kHeadDim];
        alignas(16) __shared__ std::uint16_t anchor_key[kHeadDim];
        auto hrow = header;
        if (boundary) {
            hrow.j_count = 0;
            hrow.rank = recent;
            if (tid < kHeadDim) for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                committed_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
        } else {
            hrow.j_count = m + 1;
            if (tid < kHeadDim) anchor_key[tid] = dev_bits_half(k0[tid]);
        }
        __syncthreads();
        const int gate = gate0 + heads;
        if (boundary) residual = slice_residual(ph, row, col);
        leap_skinny_slice<true>(qkv + (row0 + 1) * channels, alpha + gate, beta + gate,
            ph, hrow, out + inner, h, keys, kMaxWindow, delta, boundary ? nullptr : anchor_key, dc0,
            draft->d, boundary ? committed_v : nullptr, static_cast<ChainJournal*>(nullptr), &residual);
        if (slice == 0) {
            if (tid < kHeadDim) draft->k[tid] = k0[channels + tid];
            if (tid == 0) {
                draft->decay = alpha[gate + h];
                draft->anchor_count = hrow.j_count;
            }
        }
    }
}

template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_sliced_finish_musa_kernel(Batch source,
    const float* qkv, const float* alpha, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int h = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    const int p = verify_offer_index(batch.offers, slot), row0 = slot + p;
    const bool offer = (batch.offers >> slot) & 1u;
    const int hk = h % keys;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    const PackedHeadHeader header = ph->hdr;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) return;
    const int inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    const float* k0 = qkv + row0 * channels + (hk + keys) * kHeadDim;
    const int m = header.j_count;
    const bool boundary = m + 1 == kMaxWindow;
    const float dc0 = alpha[row0 * heads + h];
    const int recent = min(rank, m + 1);
    if (tid == 0) {
        if (boundary) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
        else { ph->decay[m] = dc0; ph->hdr.j_count = m + 1; }
    }
    if (tid < kHeadDim) {
        if (boundary) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? k0[tid] : dev_half_bits(ph->journal[at].k[tid]);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        } else ph->journal[m].k[tid] = dev_bits_half(k0[tid]);
    }
    auto* row_q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (std::size_t(row0) * inner + std::size_t(h) * kHeadDim) / 32 : nullptr;
    leap_verify_normalize(out + row0 * inner + h * kHeadDim, row_q8,
                          z + std::size_t(row0) * zs + h * kHeadDim, norm, inner, 1 + offer, eps, output_sigmoid, zs);
}
#endif

// The convolution walk commits only row zero; the rest of the projected
// inputs are retained as a deferred carry, one channel per record.
struct VerifyConv {
    float x0, x1, x2;
    const float* w;
    __device__ float push(float x) {
        const float y = x0 * w[0] + x1 * w[1] + x2 * w[2] + x * w[3];
        x0 = x1; x1 = x2; x2 = x;
        return y * dev_sigmoid(y);
    }
    __device__ void publish(float* past) const {
        past[0] = x0; past[1] = x1; past[2] = x2;
    }
};

__device__ __forceinline__ void leap_chain_init(PackedHead* ph, int rank) {
    const int tid = threadIdx.x;
    if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
        if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
        for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
        for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
            ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
    }
}

template<class Batch>
__global__ void __launch_bounds__(kHeadDim) leap_chain_prepare_kernel(Batch source, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, int heads, int keys, int channels, int rank, float eps,
    int proj_stride = 0, const float* alpha_in = nullptr, const float* beta_in = nullptr, int gate_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, group = blockIdx.x, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record;
    const auto stride = verify_stride(heads, channels);
    const int p_stride = proj_stride ? proj_stride : channels;
    const float* x = proj + std::size_t(row0) * p_stride;
    float* q = qkv + std::size_t(row0) * channels;
    float* past = batch.past[slot];
    if (group < heads) {
        leap_chain_init(reinterpret_cast<PackedHead*>(batch.state[slot]) + group, rank);
        const int c = (2 * keys + group) * kHeadDim + tid;
        float* p = past + c * 3;
        VerifyConv carry{p[0], p[1], p[2], conv + 4 * c};
        for (int r = 0; r <= pos.count; ++r) {
            const float v = x[std::size_t(r) * p_stride + c];
            q[r * channels + c] = carry.push(v);
            if (r == 0) carry.publish(p);
            else {
                float* record = workspace + (pos.record + r - 1) * stride;
                record[stride - channels + c] = v;
            }
            if (tid == 0) {
                if (gate_stride > 0)
                    leap_gdn_gate_from(alpha, beta, alpha_in, beta_in, dt, a, group,
                                       std::size_t(row0 + r) * heads + group,
                                       std::size_t(row0 + r) * gate_stride + group);
                else
                    leap_gdn_gate(alpha, beta, dt, a, group, std::size_t(row0 + r) * heads + group);
            }
        }
    }
    if (group < keys) {
        const int qc = group * kHeadDim + tid, kc = qc + keys * kHeadDim;
        float* qp = past + qc * 3;
        float* kp = past + kc * 3;
        VerifyConv qcarry{qp[0], qp[1], qp[2], conv + 4 * qc};
        VerifyConv kcarry{kp[0], kp[1], kp[2], conv + 4 * kc};
        for (int r = 0; r <= pos.count; ++r) {
            const int row = r * channels;
            const std::size_t xrow = std::size_t(r) * p_stride;
            const float xq = x[xrow + qc], xk = x[xrow + kc];
            const float vq = qcarry.push(xq), vk = kcarry.push(xk);
            if (r == 0) { qcarry.publish(qp); kcarry.publish(kp); }
            else {
                float* staged = workspace + (pos.record + r) * stride - channels;
                staged[qc] = xq;
                staged[kc] = xk;
            }
            const auto sums = verify_qk_squares(vq, vk);
            q[row + qc] = vq / sqrtf(sums.x + eps) * (1.0f / sqrtf(float(kHeadDim)));
            q[row + kc] = vk / sqrtf(sums.y + eps);
        }
    }
}

__device__ __forceinline__ bool chain_last(unsigned* arrivals) {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
#if defined(__CUDACC__)
        last = leap_arrive(arrivals) == kDecodeSlices - 1;
#else
        last = __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) == kDecodeSlices - 1;
#endif
    }
    __syncthreads();
    return last;
}

// A tile stages its packed journal once; draft updates stay slice-local
// until accepted or discarded by settlement.
struct ReadoutJournal {
    alignas(16) std::uint16_t keys[kMaxWindow - 1][kHeadDim];
    alignas(16) std::uint16_t deltas[kMaxWindow - 1][kDecodeRows];
    float gates[kMaxWindow - 1];
    std::uint16_t smooth[kHeadDim];

    __device__ const std::uint16_t* packed_key(const PackedHead*, int j) const { return keys[j]; }
    __device__ float key(const PackedHead*, int j, int i) const { return dev_half_bits(keys[j][i]); }
    __device__ float delta(const PackedHead*, int j, int i) const { return dev_half_bits(deltas[j][i % kDecodeRows]); }
    __device__ float decay(const PackedHead*, int j) const { return gates[j]; }
};

// Quantize half a lane's columns at a time to keep the boundary codec
// and the surrounding draft loop below the register occupancy limit.
__device__ __forceinline__ void leap_chain_finish(PackedHead* dst, const PackedHead* src,
    const float* k, float dc, int recent, int old_rank, const float* boundary_delta,
    const ReadoutJournal& journal) {
    constexpr int width = kTileKeys / 2, columns = kHeadDim / 2, m = kMaxWindow - 1;
    const int tid = threadIdx.x, lane = tid % kRowLanes, row = tid / kRowLanes;
    const int slice = blockIdx.x % kDecodeSlices, j = slice * kDecodeRows + row;
    const int replay = min(m, m + 1 - recent);
    const float d = boundary_delta[row];
    float tail = dc;
    for (int r = replay; r < m; ++r) tail *= journal.gates[r];
    alignas(16) __shared__ float partial[kDecodeThreads / 128][columns][4];
    __shared__ float inv[kHeadDim];
#pragma unroll 1
    for (int first = 0; first < kTileKeys; first += width) {
        const int col0 = lane * kTileKeys + first;
        uint2 words;
        __builtin_memcpy(&words, src->residual[j] + col0, sizeof(words));
        const unsigned sign = src->residual_sign[j][lane] >> first;
        const auto* scales = src->group_scale[j] + col0 / kGroupDim;
        const auto* smooth = src->smooth[slice] + col0;
        float c[width];
#pragma unroll
        for (int i = 0; i < width; ++i) {
            const float s = dev_half_bits(scales[i / kGroupDim]);
            c[i] = (s * unpack_code(i < kGroupDim ? words.x : words.y, i % kGroupDim, sign, i)) * dev_half_bits(smooth[i]);
        }
        for (int r = 0; r < old_rank; ++r) {
            const float u = src->comp_u[r][j];
            const float* v = src->comp_v[r] + col0;
#pragma unroll
            for (int i = 0; i < width; ++i) c[i] = fmaf(u, v[i], c[i]);
        }
        for (int r = 0; r < replay; ++r) {
            const float a = journal.gates[r], delta = journal.delta(src, r, j);
            const auto* key = journal.keys[r] + col0;
#pragma unroll
            for (int i = 0; i < width; ++i) c[i] = fmaf(dev_half_bits(key[i]), delta, a * c[i]);
        }
#pragma unroll
        for (int i = 0; i < width; ++i)
            c[i] = recent == 0 ? fmaf(k[col0 + i], d, dc * c[i]) : c[i] * tail;
#pragma unroll
        for (int i = 0; i < width; ++i) {
            float a = isfinite(c[i]) ? fabsf(c[i]) : 0.0f;
            a += leap_shfl_xor32(a, 8);
            a += leap_shfl_xor32(a, 16);
            if (tid % 32 < kRowLanes) partial[tid / 128][(lane * width + i) ^ lane][tid / 32 % 4] = a;
        }
        __syncthreads();
        if (tid < columns) {
            const int col = tid / width * kTileKeys + first + tid % width;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kDecodeThreads / 128; ++w) {
                float4 p;
                __builtin_memcpy(&p, partial[w][tid ^ (tid / width)], sizeof(p));
                sum += p.x;
                sum += p.y;
                sum += p.z;
                sum += p.w;
            }
            const auto bits = dev_bits_half(sqrtf(sum / kDecodeRows + 1e-12f));
            dst->smooth[slice][col] = bits;
            inv[col] = 1.0f / dev_half_bits(bits);
        }
        __syncthreads();
        const auto signs = leap_quantize_slice<false>(dst, c, inv, nullptr, j, col0);
        auto& mask = dst->residual_sign[j][lane];
        if (first == 0) mask = signs | (src == dst ? mask & 0xff00u : 0u);
        else mask = (mask & 0xffu) | (signs << width);
        __syncthreads();
    }
    if (lane == 0) {
        for (int r = 0; r < recent; ++r) {
            const int at = m - recent + 1 + r;
            float w = at == m ? 1.0f : dc;
            for (int i = at + 1; i < m; ++i) w *= journal.gates[i];
            dst->comp_u[r][j] = w * (at == m ? d : journal.delta(src, at, j));
        }
        for (int r = recent; r < kMaxRank; ++r) dst->comp_u[r][j] = 0.0f;
    }
}

struct ChainReadout {
    const float* qkv;
    const float* decay;
    const float* share;
    PackedHead* state;
    float* out;
    const float (*right)[kHeadDim];
    PackedHeadHeader header;
    float* draft;
    int head, keys;
};

__device__ __forceinline__ void leap_chain_readout(const ChainReadout* row, float* delta,
    ReadoutJournal* journal) {
    leap_skinny_slice<true, true>(row->qkv, row->decay, row->share, row->state, row->header,
        row->out, row->head, row->keys, kMaxWindow, delta, nullptr, 0.0f,
        row->draft, row->right, journal);
}

// Each CTA owns the same slice throughout the chain, including at a virtual
// boundary. Only the final head-wide normalization and live metadata need a
// last-arrival election; no CTA waits for a peer to get scheduled.
template<class Batch>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(kDecodeThreads) __attribute__((amdgpu_waves_per_eu(6))) leap_verify_chain_kernel(Batch source,
#else
__global__ void __launch_bounds__(kDecodeThreads) __attribute__((amdgpu_waves_per_eu(10))) leap_verify_chain_kernel(Batch source,
#endif
    float* workspace, PackedHead* virtual_heads, const float* qkv, const float* alpha,
    const float* beta, const float* z, const float* norm, float* out,
    int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, h = blockIdx.x / kDecodeSlices;
    const int slice = blockIdx.x % kDecodeSlices, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record, inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    auto* live = reinterpret_cast<PackedHead*>(batch.state[slot]) + h;
    const auto initial = live->hdr;
    const auto stride = verify_stride(heads, channels);
    auto record = [&](int row) {
        return reinterpret_cast<VerifyHead*>(workspace + (pos.record + row - 1) * stride) + h;
    };
    out += row0 * inner;
    z += std::size_t(row0) * zs + h * kHeadDim;
    if (initial.magic != kPackMagic || initial.j_count >= kMaxWindow || initial.rank > kMaxRank) {
        if (slice == 0 && tid == 0 && pos.count) record(1)->anchor_count = kMaxWindow;
        if (tid < kDecodeRows) for (int r = 0; r <= pos.count; ++r) {
            const int col = slice * kDecodeRows + tid;
            out[r * inner + h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) +
                               (std::size_t(row0 + r) * inner + std::size_t(h) * kHeadDim) / 32;
                poison_q8_elem(blocks, col);
            }
        }
        return;
    }
    qkv += row0 * channels;
    alpha += row0 * heads;
    beta += row0 * heads;
    const float* k0 = qkv + (h % keys + keys) * kHeadDim;
    const int m = initial.j_count;
    const bool anchor_boundary = m == kMaxWindow - 1;
    const int recent = min(rank, kMaxWindow);
    __shared__ float right[kMaxRank][kHeadDim];
    __shared__ ReadoutJournal journal;
    __shared__ float delta[kDecodeRows];
    __shared__ ChainReadout readout;
    const auto save_right = [&](const float* k, int count, const ReadoutJournal& journal) {
        if (tid < kHeadDim) for (int i = 0; i < recent; ++i) {
            const int at = count - recent + 1 + i;
            right[i][tid] = at == count ? k[tid] : journal.key(live, at, tid);
        }
        __syncthreads();
    };
    constexpr int entries_per_wave = 2, copies_per_key = kHeadDim / 8;
    const int column = tid % copies_per_key * 8;
    const int first = tid / copies_per_key;
    // One 16-lane segment loads a complete key; its first four lanes
    // also load this slice's aligned delta tile.
    static_assert(entries_per_wave * copies_per_key == 32);
    if (first < m) {
        uint4 key;
        __builtin_memcpy(&key, live->journal[first].k + column, sizeof(key));
        __builtin_memcpy(journal.keys[first] + column, &key, sizeof(key));
        if (column < kDecodeRows) {
            uint4 delta;
            __builtin_memcpy(&delta, live->journal[first].d + slice * kDecodeRows + column, sizeof(delta));
            __builtin_memcpy(journal.deltas[first] + column, &delta, sizeof(delta));
        }
    }
    if (tid < m) journal.gates[tid] = live->decay[tid];
    if (tid < kHeadDim) journal.smooth[tid] = live->smooth[slice][tid];
    auto* state = live;
    const float (*committed_v)[kHeadDim] = nullptr;
    auto header = initial;
    for (int r = 0; r <= pos.count; ++r) {
        auto* draft = r ? record(r) : nullptr;
        const float* k = k0 + r * channels;
        const float* decay = alpha + r * heads;
        const bool boundary = header.j_count == kMaxWindow - 1;
        if (tid == 0) readout = {qkv + r * channels, decay, beta + r * heads, state,
            out + r * inner, committed_v, header, draft ? draft->d : nullptr, h, keys};
        __syncthreads();
        leap_chain_readout(&readout, delta, &journal);
        if (!boundary && r < pos.count) {
            if (tid < kHeadDim) journal.keys[header.j_count][tid] = dev_bits_half(k[tid]);
            if (tid == 0) journal.gates[header.j_count] = decay[h];
        }
        if (draft && slice == 0) {
            if (tid < kHeadDim) draft->k[tid] = k[tid];
            if (tid == 0) { draft->decay = decay[h]; draft->anchor_count = header.j_count; }
        }
        if (boundary && (!r || r < pos.count)) {
            auto* next = r ? virtual_heads + pos.virtual_slot * heads + h : live;
            __syncthreads();
            leap_chain_finish(next, state, k, decay[h], recent, header.rank, delta, journal);
            if (r < pos.count) {
                save_right(k, header.j_count, journal);
                committed_v = right;
                state = next;
                if (tid < kHeadDim) journal.smooth[tid] = next->smooth[slice][tid];
                header = {kPackMagic, 0, static_cast<unsigned>(recent)};
            }
        } else {
            ++header.j_count;
        }
        __syncthreads();
    }

    if (!chain_last(&live->arrivals)) return;
    if (tid == 0) {
        live->arrivals = 0;
        if (anchor_boundary) { live->hdr.j_count = 0; live->hdr.rank = recent; }
        else { live->decay[m] = alpha[h]; live->hdr.j_count = m + 1; }
    }
    if (tid < kHeadDim) {
        if (anchor_boundary) {
            for (int i = 0; i < recent; ++i) {
                const int at = m - recent + 1 + i;
                live->comp_v[i][tid] = at == m ? k0[tid] : dev_half_bits(live->journal[at].k[tid]);
            }
            for (int i = recent; i < kMaxRank; ++i) live->comp_v[i][tid] = 0.0f;
        } else live->journal[m].k[tid] = dev_bits_half(k0[tid]);
    }
    auto* row_q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (std::size_t(row0) * inner + std::size_t(h) * kHeadDim) / 32 : nullptr;
    leap_verify_normalize(out + h * kHeadDim, row_q8, z, norm, inner, pos.count + 1, eps, output_sigmoid, zs);
}

#if defined(__MUSA_BUILD__)
// MUSA mp_21 zero-fence two-phase V2 chain verify: eliminates 2x __threadfence() + atomic
// arrival barrier in chain_last() per head.
template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_chain_slice_musa_kernel(Batch source,
    float* workspace, PackedHead* virtual_heads, const float* qkv, const float* alpha,
    const float* beta, float* out, int heads, int keys, int channels, int rank,
    void* __restrict__ out_q8 = nullptr) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, h = blockIdx.x / kDecodeSlices;
    const int slice = blockIdx.x % kDecodeSlices, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record, inner = heads * kHeadDim;
    auto* live = reinterpret_cast<PackedHead*>(batch.state[slot]) + h;
    const auto initial = live->hdr;
    const auto stride = verify_stride(heads, channels);
    auto record = [&](int row) {
        return reinterpret_cast<VerifyHead*>(workspace + (pos.record + row - 1) * stride) + h;
    };
    out += row0 * inner;
    if (initial.magic != kPackMagic || initial.j_count >= kMaxWindow || initial.rank > kMaxRank) {
        if (slice == 0 && tid == 0 && pos.count) record(1)->anchor_count = kMaxWindow;
        if (tid < kDecodeRows) for (int r = 0; r <= pos.count; ++r) {
            const int col = slice * kDecodeRows + tid;
            out[r * inner + h * kHeadDim + col] = __int_as_float(0x7fc00000);
            if (out_q8) {
                auto* blocks = static_cast<LeapQ8Block*>(out_q8) +
                               (std::size_t(row0 + r) * inner + std::size_t(h) * kHeadDim) / 32;
                poison_q8_elem(blocks, col);
            }
        }
        return;
    }
    qkv += row0 * channels;
    alpha += row0 * heads;
    beta += row0 * heads;
    const float* k0 = qkv + (h % keys + keys) * kHeadDim;
    const int m = initial.j_count;
    const int recent = min(rank, kMaxWindow);
    __shared__ float right[kMaxRank][kHeadDim];
    __shared__ ReadoutJournal journal;
    __shared__ float delta[kDecodeRows];
    __shared__ ChainReadout readout;
    const auto save_right = [&](const float* k, int count, const ReadoutJournal& jnl) {
        if (tid < kHeadDim) for (int i = 0; i < recent; ++i) {
            const int at = count - recent + 1 + i;
            right[i][tid] = at == count ? k[tid] : jnl.key(live, at, tid);
        }
        __syncthreads();
    };
    constexpr int copies_per_key = kHeadDim / 8;
    const int column = tid % copies_per_key * 8;
    const int first = tid / copies_per_key;
    if (first < m) {
        uint4 key;
        __builtin_memcpy(&key, live->journal[first].k + column, sizeof(key));
        __builtin_memcpy(journal.keys[first] + column, &key, sizeof(key));
        if (column < kDecodeRows) {
            uint4 d4;
            __builtin_memcpy(&d4, live->journal[first].d + slice * kDecodeRows + column, sizeof(d4));
            __builtin_memcpy(journal.deltas[first] + column, &d4, sizeof(d4));
        }
    }
    if (tid < m) journal.gates[tid] = live->decay[tid];
    if (tid < kHeadDim) journal.smooth[tid] = live->smooth[slice][tid];
    auto* state = live;
    const float (*committed_v)[kHeadDim] = nullptr;
    auto header = initial;
    for (int r = 0; r <= pos.count; ++r) {
        auto* draft = r ? record(r) : nullptr;
        const float* k = k0 + r * channels;
        const float* decay = alpha + r * heads;
        const bool boundary = header.j_count == kMaxWindow - 1;
        if (tid == 0) readout = {qkv + r * channels, decay, beta + r * heads, state,
            out + r * inner, committed_v, header, draft ? draft->d : nullptr, h, keys};
        __syncthreads();
        leap_chain_readout(&readout, delta, &journal);
        if (!boundary && r < pos.count) {
            if (tid < kHeadDim) journal.keys[header.j_count][tid] = dev_bits_half(k[tid]);
            if (tid == 0) journal.gates[header.j_count] = decay[h];
        }
        if (draft && slice == 0) {
            if (tid < kHeadDim) draft->k[tid] = k[tid];
            if (tid == 0) { draft->decay = decay[h]; draft->anchor_count = header.j_count; }
        }
        if (boundary && (!r || r < pos.count)) {
            auto* next = r ? virtual_heads + pos.virtual_slot * heads + h : live;
            __syncthreads();
            leap_chain_finish(next, state, k, decay[h], recent, header.rank, delta, journal);
            if (r < pos.count) {
                save_right(k, header.j_count, journal);
                committed_v = right;
                state = next;
                if (tid < kHeadDim) journal.smooth[tid] = next->smooth[slice][tid];
                header = {kPackMagic, 0, static_cast<unsigned>(recent)};
            }
        } else {
            ++header.j_count;
        }
        __syncthreads();
    }
}

template<class Batch>
__global__ void __launch_bounds__(kDecodeThreads) leap_verify_chain_finish_musa_kernel(Batch source,
    const float* qkv, const float* alpha, const float* z, const float* norm,
    float* out, int heads, int keys, int channels, int rank, float eps, bool output_sigmoid,
    void* __restrict__ out_q8 = nullptr, int z_stride = 0) {
    const auto& batch = verify_batch(source);
    const int slot = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const auto pos = chain_position(batch.offers, slot);
    const int row0 = slot + pos.record, inner = heads * kHeadDim;
    const int zs = z_stride ? z_stride : inner;
    auto* live = reinterpret_cast<PackedHead*>(batch.state[slot]) + h;
    const auto initial = live->hdr;
    if (initial.magic != kPackMagic || initial.j_count >= kMaxWindow || initial.rank > kMaxRank) return;
    const float* k0 = qkv + row0 * channels + (h % keys + keys) * kHeadDim;
    const int m = initial.j_count;
    const bool anchor_boundary = m == kMaxWindow - 1;
    const int recent = min(rank, kMaxWindow);
    if (tid == 0) {
        if (anchor_boundary) { live->hdr.j_count = 0; live->hdr.rank = recent; }
        else { live->decay[m] = alpha[row0 * heads + h]; live->hdr.j_count = m + 1; }
    }
    if (tid < kHeadDim) {
        if (anchor_boundary) {
            for (int i = 0; i < recent; ++i) {
                const int at = m - recent + 1 + i;
                live->comp_v[i][tid] = at == m ? k0[tid] : dev_half_bits(live->journal[at].k[tid]);
            }
            for (int i = recent; i < kMaxRank; ++i) live->comp_v[i][tid] = 0.0f;
        } else live->journal[m].k[tid] = dev_bits_half(k0[tid]);
    }
    auto* row_q8 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (std::size_t(row0) * inner + std::size_t(h) * kHeadDim) / 32 : nullptr;
    leap_verify_normalize(out + row0 * inner + h * kHeadDim, row_q8,
                          z + std::size_t(row0) * zs + h * kHeadDim, norm, inner, pos.count + 1, eps, output_sigmoid, zs);
}

__global__ void __launch_bounds__(kDecodeThreads) leap_verify_keep_sliced_slice_musa_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, tid = threadIdx.x, slice = blockIdx.x % kDecodeSlices;
    const std::size_t layer = blockIdx.z;
    workspace += layer * workspace_floats;
    if (!((kept >> slot) & 1u)) return;
    const int h = blockIdx.x / kDecodeSlices, p = verify_offer_index(batch.offers, slot);
    const float* record = workspace + p * verify_stride(heads, channels);
    const auto* draft = reinterpret_cast<const VerifyHead*>(record) + h;
    const unsigned m = draft->anchor_count;
    if (m >= kMaxWindow) return;
    const bool boundary = m + 1 == kMaxWindow;
    if (!boundary && slice != 0) return;
    if (slice == 0) {
        const float* conv = record + verify_stride(heads, channels) - channels;
        for (int c = h * kDecodeThreads + tid; c < channels; c += heads * kDecodeThreads) {
            float* past = batch.past[slot] + layer * layer_floats + 3 * c;
            past[0] = past[1];
            past[1] = past[2];
            past[2] = conv[c];
        }
    }
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + layer * layer_floats + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) return;
    const float dc = draft->decay;
    if (!boundary) {
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft->k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft->d[tid]);
        }
        if (tid == 0) { ph->decay[m] = dc; ph->hdr.j_count = m + 1; }
        return;
    }
    leap_finish_slice(ph, draft->k, dc, m, rank, header.rank, draft->d + slice * kDecodeRows);
}

__global__ void __launch_bounds__(kHeadDim) leap_verify_keep_sliced_finish_musa_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const std::size_t layer = blockIdx.z;
    workspace += layer * workspace_floats;
    if (!((kept >> slot) & 1u)) return;
    const int p = verify_offer_index(batch.offers, slot);
    const float* record = workspace + p * verify_stride(heads, channels);
    const auto* draft = reinterpret_cast<const VerifyHead*>(record) + h;
    const unsigned m = draft->anchor_count;
    if (m + 1 != kMaxWindow) return;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + layer * layer_floats + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) return;
    const int recent = min(rank, int(m) + 1);
    for (int r = 0; r < recent; ++r) {
        const int at = int(m) - recent + 1 + r;
        ph->comp_v[r][tid] = at == int(m) ? draft->k[tid] : dev_half_bits(ph->journal[at].k[tid]);
    }
    for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
    if (tid == 0) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
}

__global__ void __launch_bounds__(kDecodeThreads) leap_chain_keep_slice_musa_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, h = blockIdx.x / kDecodeSlices;
    const int slice = blockIdx.x % kDecodeSlices, tid = threadIdx.x;
    const int count = (kept >> (2 * slot)) & 3u;
    if (!count) return;
    const auto stride = verify_stride(heads, channels);
    const float* record = workspace + blockIdx.z * workspace_floats + chain_position(batch.offers, slot).record * stride;
    const auto* first = reinterpret_cast<const VerifyHead*>(record) + h;
    if (slice == 0) {
        const float* conv = record + stride - channels;
        for (int c = h * kDecodeThreads + tid; c < channels; c += heads * kDecodeThreads) {
            float* past = batch.past[slot] + blockIdx.z * layer_floats + 3 * c;
            VerifyConv carry{past[0], past[1], past[2], nullptr};
            for (int r = 0; r < count; ++r) {
                carry.x0 = carry.x1;
                carry.x1 = carry.x2;
                carry.x2 = conv[r * stride + c];
            }
            carry.publish(past);
        }
    }
    const int base = first->anchor_count;
    if (base >= kMaxWindow) return;
    const bool crosses = base + count >= kMaxWindow;
    if (!crosses && slice != 0) return;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + blockIdx.z * layer_floats) + h;
    const ChainJournal journal{first, stride, base};
    if (crosses) {
        constexpr int m = kMaxWindow - 1;
        const auto& draft = journal.at(m);
        leap_finish_slice<true>(ph, draft.k, draft.decay, m, rank, ph->hdr.rank,
            draft.d + slice * kDecodeRows, ph, &journal);
        return;
    }
    for (int i = base; i < base + count; ++i) {
        const auto& draft = journal.at(i);
        const int m = i % kMaxWindow;
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft.k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft.d[tid]);
        }
        if (tid == 0) ph->decay[m] = draft.decay;
    }
    if (tid == 0) ph->hdr.j_count = (base + count) % kMaxWindow;
}

__global__ void __launch_bounds__(kHeadDim) leap_chain_keep_finish_musa_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const int count = (kept >> (2 * slot)) & 3u;
    if (!count) return;
    const auto stride = verify_stride(heads, channels);
    const float* record = workspace + blockIdx.z * workspace_floats + chain_position(batch.offers, slot).record * stride;
    const auto* first = reinterpret_cast<const VerifyHead*>(record) + h;
    const int base = first->anchor_count;
    if (base >= kMaxWindow || base + count < kMaxWindow) return;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + blockIdx.z * layer_floats) + h;
    const ChainJournal journal{first, stride, base};
    const int recent = min(rank, kMaxWindow);
    constexpr int m = kMaxWindow - 1;
    const auto& bd = journal.at(m);
    for (int r = 0; r < recent; ++r) {
        const int at = m - recent + 1 + r;
        ph->comp_v[r][tid] = at == m ? bd.k[tid] : journal.key(ph, at, tid);
    }
    for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
    __syncthreads();
    for (int i = base; i < base + count; ++i) {
        if (i == kMaxWindow - 1) continue;
        const auto& draft = journal.at(i);
        const int j = i % kMaxWindow;
        ph->journal[j].k[tid] = dev_bits_half(draft.k[tid]);
        ph->journal[j].d[tid] = dev_bits_half(draft.d[tid]);
        if (tid == 0) ph->decay[j] = draft.decay;
    }
    if (tid == 0) {
        ph->hdr.rank = recent;
        ph->hdr.j_count = (base + count) % kMaxWindow;
    }
}
#endif

__global__ void __launch_bounds__(kDecodeThreads) leap_verify_keep_sliced_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, tid = threadIdx.x, slice = blockIdx.x % kDecodeSlices;
    const std::size_t layer = blockIdx.z;
    workspace += layer * workspace_floats;
    if (!((kept >> slot) & 1u)) return;
    const int h = blockIdx.x / kDecodeSlices, p = verify_offer_index(batch.offers, slot);
    const float* record = workspace + p * verify_stride(heads, channels);
    const auto* draft = reinterpret_cast<const VerifyHead*>(record) + h;
    const unsigned m = draft->anchor_count;
    if (m >= kMaxWindow) return;
    const bool boundary = m + 1 == kMaxWindow;
    if (!boundary && slice != 0) return;
    if (slice == 0) {
        const float* conv = record + verify_stride(heads, channels) - channels;
        for (int c = h * kDecodeThreads + tid; c < channels; c += heads * kDecodeThreads) {
            float* past = batch.past[slot] + layer * layer_floats + 3 * c;
            past[0] = past[1];
            past[1] = past[2];
            past[2] = conv[c];
        }
    }
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + layer * layer_floats + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic != kPackMagic || header.j_count >= kMaxWindow || header.rank > kMaxRank) return;
    const float dc = draft->decay;
    if (!boundary) {
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft->k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft->d[tid]);
        }
        if (tid == 0) { ph->decay[m] = dc; ph->hdr.j_count = m + 1; }
        return;
    }
    leap_finish_slice(ph, draft->k, dc, m, rank, header.rank, draft->d + slice * kDecodeRows);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0)
#if defined(__CUDACC__)
        last = leap_arrive(&ph->arrivals) ==
#else
        last = __hip_atomic_fetch_add(&ph->arrivals, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
#endif
               kDecodeSlices - 1;
    __syncthreads();
    if (!last) return;
    if (tid == 0) ph->arrivals = 0;
    const int recent = min(rank, int(m) + 1);
    if (tid < kHeadDim) {
        for (int r = 0; r < recent; ++r) {
            const int at = int(m) - recent + 1 + r;
            ph->comp_v[r][tid] = at == int(m) ? draft->k[tid] : dev_half_bits(ph->journal[at].k[tid]);
        }
        for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
    }
    if (tid == 0) { ph->hdr.j_count = 0; ph->hdr.rank = recent; }
}

// Only a boundary needs all four slices. Across <=3 kept rows there
// can be at most one; use the deferred prefix to encode it, then have the
// last slice publish the journal entries in original order (including the
// retired prefix bytes, which are part of the serialized PackedHead).
__global__ void __launch_bounds__(kDecodeThreads) leap_chain_keep_kernel(VerifyBatch batch,
    const float* workspace, unsigned kept, int heads, int channels, int rank,
    std::size_t layer_floats, std::size_t workspace_floats) {
    const int slot = blockIdx.y, h = blockIdx.x / kDecodeSlices;
    const int slice = blockIdx.x % kDecodeSlices, tid = threadIdx.x;
    const int count = (kept >> (2 * slot)) & 3u;
    if (!count) return;
    const auto stride = verify_stride(heads, channels);
    const float* record = workspace + blockIdx.z * workspace_floats + chain_position(batch.offers, slot).record * stride;
    const auto* first = reinterpret_cast<const VerifyHead*>(record) + h;
    if (slice == 0) {
        const float* conv = record + stride - channels;
        for (int c = h * kDecodeThreads + tid; c < channels; c += heads * kDecodeThreads) {
            float* past = batch.past[slot] + blockIdx.z * layer_floats + 3 * c;
            VerifyConv carry{past[0], past[1], past[2], nullptr};
            for (int r = 0; r < count; ++r) {
                carry.x0 = carry.x1;
                carry.x1 = carry.x2;
                carry.x2 = conv[r * stride + c];
            }
            carry.publish(past);
        }
    }
    const int base = first->anchor_count;
    if (base >= kMaxWindow) return;
    const bool crosses = base + count >= kMaxWindow;
    if (!crosses && slice != 0) return;
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + blockIdx.z * layer_floats) + h;
    const ChainJournal journal{first, stride, base};
    const int recent = min(rank, kMaxWindow);
    if (crosses) {
        constexpr int m = kMaxWindow - 1;
        const auto& draft = journal.at(m);
        leap_finish_slice<true>(ph, draft.k, draft.decay, m, rank, ph->hdr.rank,
            draft.d + slice * kDecodeRows, ph, &journal);
        if (!chain_last(&ph->arrivals)) return;
        if (tid < kHeadDim) {
            for (int r = 0; r < recent; ++r) {
                const int at = m - recent + 1 + r;
                ph->comp_v[r][tid] = at == m ? draft.k[tid] : journal.key(ph, at, tid);
            }
            for (int r = recent; r < kMaxRank; ++r) ph->comp_v[r][tid] = 0.0f;
        }
        if (tid == 0) { ph->arrivals = 0; ph->hdr.rank = recent; }
    }
    for (int i = base; i < base + count; ++i) {
        if (i == kMaxWindow - 1) continue;
        const auto& draft = journal.at(i);
        const int m = i % kMaxWindow;
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft.k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft.d[tid]);
        }
        if (tid == 0) ph->decay[m] = draft.decay;
    }
    if (tid == 0) ph->hdr.j_count = (base + count) % kMaxWindow;
}

__global__ void __launch_bounds__(kStateThreads) leap_verify_keep_kernel(VerifyBatch batch, const float* workspace,
    unsigned kept, int heads, int channels, int window, int rank) {
    const int h = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    if (!((kept >> slot) & 1u)) return;
    const int p = verify_offer_index(batch.offers, slot);
    const float* src = workspace + p * verify_stride(heads, channels);
    const auto* draft = reinterpret_cast<const VerifyHead*>(src) + h;
    // Piggyback conv carry on the same grid, including ordinary journal steps.
    for (int c = h * kStateThreads + tid; c < channels; c += heads * kStateThreads) {
        float* past = batch.past[slot] + 3 * c;
        past[0] = past[1];
        past[1] = past[2];
        past[2] = src[std::size_t(heads) * sizeof(VerifyHead) / sizeof(float) + c];
    }
    auto* ph = reinterpret_cast<PackedHead*>(batch.state[slot] + std::size_t(h) * kPackedHeadFloats);
    __shared__ CommitTile tile;
    if (tid == 0) tile.header = ph->hdr;
    __syncthreads();
    const PackedHeadHeader header = tile.header;
    if (header.magic != kPackMagic || header.j_count >= static_cast<unsigned>(window) || header.rank > kMaxRank)
        return;
    const int m = header.j_count;
    const float dc = draft->decay;
    if (m + 1 < window) {
        if (tid < kHeadDim) {
            ph->journal[m].k[tid] = dev_bits_half(draft->k[tid]);
            ph->journal[m].d[tid] = dev_bits_half(draft->d[tid]);
        }
        if (tid == 0) { ph->decay[m] = dc; ph->hdr.j_count = m + 1; }
    } else {
        const int j = tid / kRowLanes, i0 = tid % kRowLanes * kTileKeys;
        float c[kTileKeys];
        load_boundary<true>(ph, c, header.rank, m, j);
        const float d = draft->d[j];
        update_tile(c, draft->k + i0, dc, d);
        leap_commit_recent(ph, c, draft->k, d, dc, m, rank, tile, false);
        if (tid == 0) ph->hdr.j_count = 0;
    }
}

__global__ void __launch_bounds__(kStateThreads) leap_upgrade_from_fp32_kernel(
    const float* __restrict__ src_fp32, float* __restrict__ dst_compact, int target_rank) {
    __shared__ CommitTile tile;
    const int tid = threadIdx.x;
    const float* src = src_fp32 + std::size_t(blockIdx.x) * kFp32HeadFloats + tid * kTileKeys;
    auto* ph = reinterpret_cast<PackedHead*>(dst_compact + std::size_t(blockIdx.x) * kPackedHeadFloats);
    float c[kTileKeys];
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) c[i] = src[i];
    commit_window<false>(ph, c, target_rank, tile);
    if (tid == 0) {
        ph->hdr.magic = kPackMagic;
        ph->hdr.j_count = 0;
    }
    auto* words = reinterpret_cast<std::uint32_t*>(ph);
    for (int i = offsetof(PackedHead, journal) / sizeof(*words) + tid;
         i < int(offsetof(PackedHead, residual_sign) / sizeof(*words)); i += kStateThreads) words[i] = 0;
    if (tid == 0) ph->arrivals = 0;
}

__global__ void __launch_bounds__(kStateThreads) leap_materialize_kernel(
    const float* __restrict__ src_compact, float* __restrict__ dst_fp32) {
    const int tid = threadIdx.x;
    const float* src = src_compact + std::size_t(blockIdx.x) * kPackedHeadFloats;
    float* dst = dst_fp32 + std::size_t(blockIdx.x) * kFp32HeadFloats + tid * kTileKeys;
    const auto* ph = reinterpret_cast<const PackedHead*>(src);
    const PackedHeadHeader header = ph->hdr;
    float c[kTileKeys]{};
    if (header.magic == kPackMagic && header.j_count < kMaxWindow && header.rank <= kMaxRank) {
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
    } else if (header.magic == kPackMagic || !zero_slot(src)) {
#pragma unroll
        for (int i = 0; i < kTileKeys; ++i) c[i] = __int_as_float(0x7fc00000);
    }
#pragma unroll
    for (int i = 0; i < kTileKeys; ++i) dst[i] = c[i];
}

// D(t,s) is the product of alpha[s+1..t]; D(t,-1) includes alpha[0].
// Solve (I + L)d = beta * (V - D(t,-1) K S_in), where
// L[t,s] = beta[t] D(t,s) dot(K[t], K[s]) for s < t. Apply the same
// solved increments to the readout and the carried state. Multiplying
// intervals directly (not dividing prefixes) preserves exact resets.
constexpr int kWyRows = 64;
constexpr int kWyHalf = 32;
constexpr int kWyChunks = 4;
#if defined(__MUSA_BUILD__)
constexpr int kWyValues = 16;
constexpr int kWyThreads = 512;
#else
constexpr int kWyValues = 32;
constexpr int kWyThreads = 256;
#endif
constexpr int kWyRowGroups = kWyValues / 8;
constexpr int kWyGramThreads = 128;
constexpr int kWyPanel = 16;
constexpr int kWyGramPanel = 32;

struct WyChunk {
    // Three 32x32 tiles, indexed by (target half, source half):
    // (0,0), (1,0), (1,1). Target time is contiguous in the solve.
    float2 dots[3][kWyHalf][kWyHalf];
    float prefix[kWyRows];
    float carry[kWyRows];
};

__global__ void __launch_bounds__(kWyGramThreads) leap_wy_coefficients(
    const float* __restrict__ qkv, const float* __restrict__ alpha, const float* __restrict__ beta,
    WyChunk* __restrict__ coeff, int rows, int heads, int keys) {
    constexpr int D = kHeadDim, H = kWyHalf;
    __shared__ union {
        struct { float q[kWyGramPanel][H + 1], k[kWyGramPanel][H + 1], rhs[kWyGramPanel][H + 1]; } gram;
        float decay[kWyRows][H];
    } tile_data;
    __shared__ float alpha_tile[kWyRows];
    const int hk = blockIdx.x, first = blockIdx.y * kWyRows;
    const int tid = threadIdx.x, tile = blockIdx.z;
    const int tbase = tile == 0 ? 0 : H, sbase = tile == 2 ? H : 0;
    const int count = min(rows - first, kWyRows);
    if (tbase >= count || hk >= heads) return;
    const int width = (2 * keys + heads) * D;
    // Each wave accumulates an 8-source x 32-target register tile.
    const int t0 = tid % 8, s0 = (tid % 32) / 8 + (tid / 32) * 8;
    float kk[2][4]{}, qk[2][4]{};
    for (int start = 0; start < D; start += kWyGramPanel) {
        for (int i = tid; i < H * kWyGramPanel; i += kWyGramThreads) {
            const int r = i / kWyGramPanel, x = i % kWyGramPanel;
            const int t = tbase + r, s = sbase + r;
            float qi = 0.0f, ki = 0.0f, ri = 0.0f;
            if (t < count) {
                const auto* src = qkv + std::size_t(first + t) * width + hk * D + start + x;
                qi = src[0];
                ki = src[keys * D];
            }
            if (sbase == tbase) ri = ki;
            else if (s < count)
                ri = qkv[std::size_t(first + s) * width + (keys + hk) * D + start + x];
            tile_data.gram.q[x][r] = qi;
            tile_data.gram.k[x][r] = ki;
            tile_data.gram.rhs[x][r] = ri;
        }
        __syncthreads();
#pragma unroll 4
        for (int x = 0; x < kWyGramPanel; ++x) {
            const float a = tile_data.gram.rhs[x][s0], b = tile_data.gram.rhs[x][s0 + 4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int r = t0 + 8 * t;
                const float v = tile_data.gram.k[x][r], u = tile_data.gram.q[x][r];
                kk[0][t] = fmaf(a, v, kk[0][t]);
                kk[1][t] = fmaf(b, v, kk[1][t]);
                qk[0][t] = fmaf(a, u, qk[0][t]);
                qk[1][t] = fmaf(b, u, qk[1][t]);
            }
        }
        __syncthreads();
    }
    // GQA repeats Q and K across several value heads. Apply each head's
    // gates to the shared dot products instead of recomputing its Gram tile.
    for (int h = hk; h < heads; h += keys) {
        auto& w = coeff[blockIdx.y * heads + h];
        if (tid < count) alpha_tile[tid] = alpha[(first + tid) * heads + h];
        __syncthreads();
        if (tid < H && tbase + tid < count) {
            const int tr = tbase + tid;
            float d = 1.0f;
            for (int sr = tr; sr >= 0; --sr) {
                if (sr >= sbase) tile_data.decay[sr][tid] = d;
                if (tile != 1 && tr == count - 1) w.carry[sr] = d;
                d *= alpha_tile[sr];
            }
            if (tile != 1) w.prefix[tr] = d;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int tr = tbase + t0 + 8 * t;
            if (tr >= count) break;
            const float b = beta[(first + tr) * heads + h];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int sr = sbase + s0 + 4 * j;
                if (sr > tr) continue;
                const float d = tile_data.decay[sr][tr - tbase];
                w.dots[tile][sr - sbase][tr - tbase] = {
                    sr == tr ? 0.0f : kk[j][t] * (b * d), qk[j][t] * d};
            }
        }
        __syncthreads();
    }
}

union WyTile {
    struct {
        float q[kWyPanel][kWyRows], k[kWyPanel][kWyRows];
    } project;
    float2 solve[kWyHalf][kWyHalf];
    float carry[kWyHalf][kWyRows];
#if defined(__MUSA_BUILD__)
    uint8_t imma_b[kWyRows][kHeadDim];   // 64 x 128 = 8192 B (exact overlap with WyTile!)
    uint8_t imma_kt[kHeadDim][kWyRows];  // 128 x 64 = 8192 B (exact overlap with WyTile!)
#endif
};

#if defined(__MUSA_BUILD__)
static_assert(sizeof(WyTile) == 8192, "WyTile must remain <= 8 KiB on MUSA");

struct MusaWyImmaSmem {
    uint8_t a_u8[kWyValues][kHeadDim]; // 16 x 128 = 2048 B
    float a_sc[kWyValues];             // 64 B
    uint32_t a_sum[kWyValues];         // 64 B
    float b_sc[kHeadDim];              // 512 B
    uint32_t b_sum[kHeadDim];          // 512 B
};
static_assert(sizeof(WyTile) + kWyValues * kHeadDim * sizeof(float) +
              kWyValues * kWyRows * sizeof(float) + sizeof(MusaWyImmaSmem) + 128 <= 24576,
              "Wave D MUSA leap_wy_state SMEM must stay <= 24 KiB!");
#endif

// The same wave owns its four value rows in both half-chunks, so the
// inter-half dependency is also a wave shuffle, not an LDS round-trip.
template <bool Full, bool LoadHalf = false, bool StoreHalf = false>
__global__ void __launch_bounds__(kWyThreads) leap_wy_state(
    const float* __restrict__ qkv, const float* __restrict__ beta, const WyChunk* __restrict__ coeff,
    float* __restrict__ fp32, float* __restrict__ out, int rows, int heads, int keys,
    float* __restrict__ raw_fp16 = nullptr) {
    constexpr int C = kWyRows, H = kWyHalf, D = kHeadDim, V = kWyValues, P = kWyPanel;
    constexpr int Waves = kWyThreads / H;
    constexpr int VperW = V / Waves;
    static_assert(V % Waves == 0, "kWyValues must be divisible by kWyThreads / kWyHalf");
    __shared__ WyTile tile;
    __shared__ float state[V][D], delta[V][C];
#if defined(__MUSA_BUILD__)
    __shared__ float s_bcast[2][Waves][VperW];
    __shared__ MusaWyImmaSmem imma_sm;
    static_assert(V == 16 && C == 64 && D == 128 && kWyThreads == 512 && VperW == 1,
                  "Wave D MUSA IMMA leap_wy_state expects V=16, C=64, D=128, threads=512");
#endif
    const int tid = threadIdx.x, lane = tid % H, wave = tid / H;
    const int h = blockIdx.x, first_j = blockIdx.y * V, hk = h % keys;
    const int width = (2 * keys + heads) * D, inner = heads * D;
    float* dst = fp32 + (std::size_t(h) * D + first_j) * D;
    if constexpr (LoadHalf) {
        const __half* hsrc = reinterpret_cast<const __half*>(raw_fp16) + (std::size_t(h) * D + first_j) * D;
        for (int i = tid; i < V * D; i += kWyThreads) state[i / D][(i % D) ^ (i / D)] = __half2float(hsrc[i]);
    } else {
        for (int i = tid; i < V * D; i += kWyThreads) state[i / D][(i % D) ^ (i / D)] = dst[i];
    }
    __syncthreads();
    for (int first = 0; first < rows; first += C) {
        const int count = Full ? C : min(rows - first, C);
        const bool second = count > H;
        const auto& w = coeff[(first / C) * heads + h];
        float d[2][VperW]{}, o[2][VperW]{};
#if defined(__MUSA_BUILD__)
        // Wave D: <=24 KiB SMEM UINT8 IMMA projection (state[16x128] @ K^T and @ Q^T)
        {
            const int hw_wave = tid >> 7; // 0..3 (4 hardware 128-lane waves)
            const int hw_lane = tid & 127;
            const int a_r16 = (hw_lane >> 2) & 15;
            const int a_k4 = hw_lane & 3;
            const int b_c8 = (hw_lane >> 2) & 7;
            const int b_k4 = hw_lane & 3;
            const int out_j = hw_lane >> 3;
            const int out_c8 = hw_lane & 7;

            // 1. Quantize state[16][128] once -> imma_sm.a_u8[16][128] (512 threads = 16 rows x 32 thr/row)
            {
                const int r = tid >> 5;
                const int l32 = tid & 31;
                float rv[4];
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = state[r][(l32 * 4 + i) ^ r];
                    rv[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                tile.carry[r][l32] = amax;
                __syncthreads();

                float ramax = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) ramax = fmaxf(ramax, tile.carry[r][i]);
                const float sc = (ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / ramax) : 0.0f;
                uint32_t lsum = 0u;
                if (sc > 0.0f) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int q = __float2int_rn(rv[i] * inv);
                        q = max(-127, min(127, q));
                        const uint8_t u = uint8_t(q + 128);
                        imma_sm.a_u8[r][l32 * 4 + i] = u;
                        lsum += uint32_t(u);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) imma_sm.a_u8[r][l32 * 4 + i] = 128u;
                    lsum = 4u * 128u;
                }
                tile.carry[16 + r][l32] = float(lsum);
                __syncthreads();
                if (l32 == 0) {
                    uint32_t tot = 0u;
#pragma unroll
                    for (int i = 0; i < 32; ++i) tot += uint32_t(tile.carry[16 + r][i]);
                    imma_sm.a_sc[r] = sc;
                    imma_sm.a_sum[r] = tot;
                }
                __syncthreads();
            }

            // 2. pass 0: state @ K^T -> d; pass 1: state @ Q^T -> o
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int t = tid >> 3; // 0..63
                const int l8 = tid & 7; // 0..7 (16 elems/thr)
                float rv[16];
                float amax = 0.0f;
                if (t < count) {
                    const float* src = qkv + std::size_t(first + t) * width +
                                       ((pass == 0 ? keys : 0) + hk) * D + l8 * 16;
#pragma unroll
                    for (int v4 = 0; v4 < 4; ++v4) {
                        const float4 f4 = *reinterpret_cast<const float4*>(src + v4 * 4);
                        rv[v4 * 4 + 0] = f4.x; rv[v4 * 4 + 1] = f4.y;
                        rv[v4 * 4 + 2] = f4.z; rv[v4 * 4 + 3] = f4.w;
                        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w))));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) rv[i] = 0.0f;
                }
                delta[t >> 2][(t & 3) * 8 + l8] = amax;
                __syncthreads();

                float ramax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) ramax = fmaxf(ramax, delta[t >> 2][(t & 3) * 8 + i]);
                const float sc = (ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / ramax) : 0.0f;
                uint32_t lsum = 0u;
                if (sc > 0.0f) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        int q = __float2int_rn(rv[i] * inv);
                        q = max(-127, min(127, q));
                        const uint8_t u = uint8_t(q + 128);
                        tile.imma_b[t][l8 * 16 + i] = u;
                        lsum += uint32_t(u);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) tile.imma_b[t][l8 * 16 + i] = 128u;
                    lsum = 16u * 128u;
                }
                delta[t >> 2][32 + (t & 3) * 8 + l8] = float(lsum);
                __syncthreads();
                if (l8 == 0) {
                    uint32_t tot = 0u;
#pragma unroll
                    for (int i = 0; i < 8; ++i) tot += uint32_t(delta[t >> 2][32 + (t & 3) * 8 + i]);
                    imma_sm.b_sc[t] = sc;
                    imma_sm.b_sum[t] = tot;
                }
                __syncthreads();

                int32_t acc0 = 0, acc1 = 0;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int32_t av = *reinterpret_cast<const int32_t*>(&imma_sm.a_u8[a_r16][ks * 16 + a_k4 * 4]);
                    int32_t bv0 = *reinterpret_cast<const int32_t*>(&tile.imma_b[hw_wave * 16 + 0 + b_c8][ks * 16 + b_k4 * 4]);
                    int32_t bv1 = *reinterpret_cast<const int32_t*>(&tile.imma_b[hw_wave * 16 + 8 + b_c8][ks * 16 + b_k4 * 4]);
                    __musa_imma_m16n8k16_mma(&acc0, &av, &bv0, &acc0, 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&acc1, &av, &bv1, &acc1, 0, 0, 0, false, 0, 1);
                }
                const int t0 = hw_wave * 16 + out_c8;
                const int t1 = t0 + 8;
                constexpr uint32_t kBiasD = uint32_t(D) * 16384u;
                const int32_t sd0 = int32_t(uint32_t(acc0) - ((imma_sm.a_sum[out_j] + imma_sm.b_sum[t0]) << 7) + kBiasD);
                const int32_t sd1 = int32_t(uint32_t(acc1) - ((imma_sm.a_sum[out_j] + imma_sm.b_sum[t1]) << 7) + kBiasD);
                delta[out_j][t0] = float(sd0) * (imma_sm.a_sc[out_j] * imma_sm.b_sc[t0]);
                delta[out_j][t1] = float(sd1) * (imma_sm.a_sc[out_j] * imma_sm.b_sc[t1]);
                __syncthreads();

                if (pass == 0) {
                    d[0][0] = delta[wave][lane];
                    d[1][0] = second ? delta[wave][H + lane] : 0.0f;
                } else {
                    o[0][0] = delta[wave][lane];
                    o[1][0] = second ? delta[wave][H + lane] : 0.0f;
                }
                __syncthreads();
            }
        }
#else
        for (int start = 0; start < D; start += P) {
            for (int i = tid; i < (second ? C : H) * P; i += kWyThreads) {
                const int t = i / P, x = i % P;
                float q = 0.0f, k = 0.0f;
                if (t < count) {
                    const auto* src = qkv + std::size_t(first + t) * width + hk * D + start + x;
                    q = src[0];
                    k = src[keys * D];
                }
                tile.project.q[x][t ^ (x * 2)] = q;
                tile.project.k[x][t ^ (x * 2)] = k;
            }
            __syncthreads();
#pragma unroll 4
            for (int x = 0; x < P; ++x) {
                const int t = lane ^ (x * 2);
                const float k0 = tile.project.k[x][t], q0 = tile.project.q[x][t];
                const float k1 = second ? tile.project.k[x][H + t] : 0.0f;
                const float q1 = second ? tile.project.q[x][H + t] : 0.0f;
#pragma unroll
                for (int v = 0; v < VperW; ++v) {
                    const int j = wave * VperW + v;
                    const float f = state[j][(start + x) ^ j];
                    d[0][v] = fmaf(f, k0, d[0][v]);
                    o[0][v] = fmaf(f, q0, o[0][v]);
                    if (second) {
                        d[1][v] = fmaf(f, k1, d[1][v]);
                        o[1][v] = fmaf(f, q1, o[1][v]);
                    }
                }
            }
            __syncthreads();
        }
#endif
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = half * H + lane;
            if (r >= count) continue;
            const float* v = qkv + std::size_t(first + r) * width + 2 * keys * D + h * D + first_j + wave * VperW;
            const float p = w.prefix[r], b = beta[(first + r) * heads + h];
#pragma unroll
            for (int j = 0; j < VperW; ++j) {
                d[half][j] = (v[j] - p * d[half][j]) * b;
                o[half][j] *= p;
            }
        }
        auto solve = [&](auto tile_id) {
            constexpr int stripe = decltype(tile_id)::value, target = stripe != 0, source = stripe == 2;
            for (int i = tid; i < H * H; i += kWyThreads) {
                const int s = i / H, t = i % H;
                tile.solve[s][t] = s + source * H <= t + target * H && t + target * H < count
                    ? w.dots[stripe][s][t] : float2{0.0f, 0.0f};
            }
#if defined(__MUSA_BUILD__)
            // For stripe==1 (target=1, source=0), d[0] is completely fixed: stage once in unused delta[][]
            // to eliminate all slow MUSA __shfl calls and per-step barriers in the inner loop.
            // #pragma unroll 1 prevents mp_21 register explosion/local spill at kWyThreads=512 (68 regs, 0B spill).
            if constexpr (stripe == 1) {
#pragma unroll
                for (int v = 0; v < VperW; ++v) delta[wave * VperW + v][lane] = d[0][v];
            }
            __syncthreads();
            const int end = min(count - source * H, H);
            if constexpr (stripe == 1) {
#pragma unroll 1
                for (int s = 0; s < end; ++s) {
                    const auto a = tile.solve[s][lane];
#pragma unroll
                    for (int v = 0; v < VperW; ++v) {
                        const float ds = delta[wave * VperW + v][s];
                        d[target][v] = fmaf(-a.x, ds, d[target][v]);
                        o[target][v] = fmaf(a.y, ds, o[target][v]);
                    }
                }
            } else {
                // Triangular stripes (0 and 2): double-buffered s_bcast[s & 1] avoids MUSA software __shfl
                // with only one __syncthreads() per step and zero read/write hazards across consecutive steps.
#pragma unroll 1
                for (int s = 0; s < end; ++s) {
                    const auto a = tile.solve[s][lane];
                    const int slot = s & 1;
                    if (lane == s) {
#pragma unroll
                        for (int v = 0; v < VperW; ++v) s_bcast[slot][wave][v] = d[source][v];
                    }
                    __syncthreads();
#pragma unroll
                    for (int v = 0; v < VperW; ++v) {
                        const float ds = s_bcast[slot][wave][v];
                        d[target][v] = fmaf(-a.x, ds, d[target][v]);
                        o[target][v] = fmaf(a.y, ds, o[target][v]);
                    }
                }
            }
            __syncthreads();
#else
            __syncthreads();
            const int end = min(count - source * H, H);
            for (int s = 0; s < end; ++s) {
                const auto a = tile.solve[s][lane];
#pragma unroll
                for (int v = 0; v < VperW; ++v) {
                    const float ds = __shfl(d[source][v], s, H);
                    d[target][v] = fmaf(-a.x, ds, d[target][v]);
                    o[target][v] = fmaf(a.y, ds, o[target][v]);
                }
            }
            __syncthreads();
#endif
        };
        solve(std::integral_constant<int, 0>{});
        if (second) {
            solve(std::integral_constant<int, 1>{});
            solve(std::integral_constant<int, 2>{});
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = half * H + lane;
            if (r >= count) continue;
            const float g = w.carry[r];
#pragma unroll
            for (int v = 0; v < VperW; ++v) {
                const int j = wave * VperW + v;
                delta[j][r ^ j] = g * d[half][v];
                out[std::size_t(first + r) * inner + h * D + first_j + j] = o[half][v];
            }
        }
        __syncthreads();
        // S_out = prefix(last) * S_in + K^T (D(last,t) * d).
        const float past = w.prefix[count - 1];
#if defined(__MUSA_BUILD__)
        // Wave D: <=24 KiB SMEM UINT8 IMMA state update: state[16x128] = past * state + delta[16x64] @ K[64x128]
        {
            // 1. Quantize delta[16][64] -> imma_sm.a_u8[16][64] (512 threads = 16 rows x 32 thr/row, 2 elems/thr)
            {
                const int r = tid >> 5;
                const int l32 = tid & 31;
                const int c0 = l32 * 2;
                const int c1 = c0 + 1;
                const float v0 = (c0 < count) ? delta[r][c0 ^ r] : 0.0f;
                const float v1 = (c1 < count) ? delta[r][c1 ^ r] : 0.0f;
                tile.carry[r][l32] = fmaxf(fabsf(v0), fabsf(v1));
                __syncthreads();

                float ramax = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) ramax = fmaxf(ramax, tile.carry[r][i]);
                const float sc = (ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / ramax) : 0.0f;
                uint8_t u0 = 128u, u1 = 128u;
                if (sc > 0.0f) {
                    int q0 = __float2int_rn(v0 * inv);
                    int q1 = __float2int_rn(v1 * inv);
                    q0 = max(-127, min(127, q0));
                    q1 = max(-127, min(127, q1));
                    u0 = uint8_t(q0 + 128);
                    u1 = uint8_t(q1 + 128);
                }
                imma_sm.a_u8[r][c0] = u0;
                imma_sm.a_u8[r][c1] = u1;
                tile.carry[16 + r][l32] = float(uint32_t(u0) + uint32_t(u1));
                __syncthreads();
                if (l32 == 0) {
                    uint32_t tot = 0u;
#pragma unroll
                    for (int i = 0; i < 32; ++i) tot += uint32_t(tile.carry[16 + r][i]);
                    imma_sm.a_sc[r] = sc;
                    imma_sm.a_sum[r] = tot;
                }
                __syncthreads();
            }

            // 2. Coalesced load & transpose-quantize K[64][128] -> tile.imma_kt[128][64]
            //    (512 threads = 4 time-groups x 128 contiguous D-cols; reuses freed delta[16][64] as 4 KiB scratch!)
            {
                const int t_grp = tid >> 7;  // 0..3
                const int d_col = tid & 127; // 0..127 (128-wide coalesced global loads!)
                float rv[16];
                float amax = 0.0f;
                const std::size_t k_col_off = std::size_t(keys + hk) * D + d_col;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int t = t_grp * 16 + i;
                    const float v = (t < count) ? qkv[std::size_t(first + t) * width + k_col_off] : 0.0f;
                    rv[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                float* d_flat = &delta[0][0];
                d_flat[t_grp * 128 + d_col] = amax;
                __syncthreads();

                float camax = fmaxf(fmaxf(d_flat[0 * 128 + d_col], d_flat[1 * 128 + d_col]),
                                    fmaxf(d_flat[2 * 128 + d_col], d_flat[3 * 128 + d_col]));
                const float sc = (camax > 0.0f) ? (camax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc > 0.0f) ? (127.0f / camax) : 0.0f;
                uint32_t lsum = 0u;
                if (sc > 0.0f) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        int q = __float2int_rn(rv[i] * inv);
                        q = max(-127, min(127, q));
                        const uint8_t u = uint8_t(q + 128);
                        tile.imma_kt[d_col][t_grp * 16 + i] = u;
                        lsum += uint32_t(u);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) tile.imma_kt[d_col][t_grp * 16 + i] = 128u;
                    lsum = 16u * 128u;
                }
                d_flat[512 + t_grp * 128 + d_col] = float(lsum);
                __syncthreads();
                if (t_grp == 0) {
                    const uint32_t tot = uint32_t(d_flat[512 + 0 * 128 + d_col]) +
                                         uint32_t(d_flat[512 + 1 * 128 + d_col]) +
                                         uint32_t(d_flat[512 + 2 * 128 + d_col]) +
                                         uint32_t(d_flat[512 + 3 * 128 + d_col]);
                    imma_sm.b_sc[d_col] = sc;
                    imma_sm.b_sum[d_col] = tot;
                }
                __syncthreads();
            }

            // 3. 4-wave IMMA update: 16x64 @ 128x64^T -> 16x128 (4 int32 accs/wave, 16 IMMA ops/wave!)
            const int hw_wave = tid >> 7;
            const int hw_lane = tid & 127;
            const int a_r16 = (hw_lane >> 2) & 15;
            const int a_k4 = hw_lane & 3;
            const int b_c8 = (hw_lane >> 2) & 7;
            const int b_k4 = hw_lane & 3;
            const int out_j = hw_lane >> 3;
            const int out_c8 = hw_lane & 7;

            int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int32_t av = *reinterpret_cast<const int32_t*>(&imma_sm.a_u8[a_r16][ks * 16 + a_k4 * 4]);
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int32_t bv = *reinterpret_cast<const int32_t*>(
                        &tile.imma_kt[hw_wave * 32 + nb * 8 + b_c8][ks * 16 + b_k4 * 4]);
                    __musa_imma_m16n8k16_mma(&acc[nb], &av, &bv, &acc[nb], 0, 0, 0, false, 0, 1);
                }
            }
            constexpr uint32_t kBiasC = uint32_t(C) * 16384u;
            const float a_sc_j = imma_sm.a_sc[out_j];
            const uint32_t a_sum_j = imma_sm.a_sum[out_j];
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int d_col = hw_wave * 32 + nb * 8 + out_c8;
                const int32_t sd = int32_t(uint32_t(acc[nb]) - ((a_sum_j + imma_sm.b_sum[d_col]) << 7) + kBiasC);
                const float upd = float(sd) * (a_sc_j * imma_sm.b_sc[d_col]);
                state[out_j][d_col ^ out_j] = fmaf(past, state[out_j][d_col ^ out_j], upd);
            }
            __syncthreads();
        }
#else
        const int x0 = tid % 8 + (wave / kWyRowGroups) * 32;
        const int j0 = (lane / 8) + (wave % kWyRowGroups) * 8;
        for (int start = 0; start < D; start += C) {
            float f[2][4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                f[0][x] = past * state[j0][(start + x0 + x * 8) ^ j0];
                f[1][x] = past * state[j0 + 4][(start + x0 + x * 8) ^ (j0 + 4)];
            }
            for (int half = 0; half * H < count; ++half) {
                const int limit = min(count - half * H, H);
                for (int i = tid; i < limit * C; i += kWyThreads) {
                    const int t = i / C, x = i % C;
                    tile.carry[t][x] = qkv[std::size_t(first + half * H + t) * width + (keys + hk) * D + start + x];
                }
                __syncthreads();
#pragma unroll 4
                for (int t = 0; t < limit; ++t) {
                    const int r = half * H + t;
                    const float a = delta[j0][r ^ j0], b = delta[j0 + 4][r ^ (j0 + 4)];
#pragma unroll
                    for (int x = 0; x < 4; ++x) {
                        const float k = tile.carry[t][x0 + x * 8];
                        f[0][x] = fmaf(a, k, f[0][x]);
                        f[1][x] = fmaf(b, k, f[1][x]);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                state[j0][(start + x0 + x * 8) ^ j0] = f[0][x];
                state[j0 + 4][(start + x0 + x * 8) ^ (j0 + 4)] = f[1][x];
            }
            __syncthreads();
        }
#endif
    }
    if constexpr (StoreHalf) {
        __half* hdst = reinterpret_cast<__half*>(raw_fp16) + (std::size_t(h) * D + first_j) * D;
        for (int i = tid; i < V * D; i += kWyThreads) hdst[i] = __float2half_rn(state[i / D][(i % D) ^ (i / D)]);
    } else {
        for (int i = tid; i < V * D; i += kWyThreads) dst[i] = state[i / D][(i % D) ^ (i / D)];
    }
}

// Persistent one-layer FP32 state and fixed-size WY coefficient scratch, guarded by a
// trivially-initialized atomic spinlock (Chesterton fence #4: zero std::mutex).
std::atomic<bool> g_fp32_scratch_lock{false};
std::atomic<std::uintptr_t> g_fp32_scratch_owner{0};
float* g_fp32_scratch_buf = nullptr;
std::size_t g_fp32_scratch_bytes = 0;
void* g_fp32_scratch_last_stream = nullptr;
bool g_fp32_scratch_pinned_by_graph = false;

}  // namespace

Config parse_config_from_env() {
    Config cfg{};
    const char* raw = std::getenv("HERD_LEAP");
    if (!raw || raw[0] == '\0' || std::strcmp(raw, "0") == 0 ||
        std::strcmp(raw, "off") == 0 || std::strcmp(raw, "none") == 0) {
        cfg.enabled = false;
    } else if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0) {
        cfg.enabled = true;
    } else {
        std::fprintf(stderr, "leapquant: invalid HERD_LEAP='%s' (expected none|off|0|on|1)\n", raw);
        std::abort();
    }
    parse_int_env("HERD_LEAP_WINDOW", 1, kMaxWindow, cfg.window);
    parse_int_env("HERD_LEAP_RANK", 0, kMaxRank, cfg.rank);
    return cfg;
}

void leap_gdn_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* s,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg,
    void* out_q8) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_step: requires dim == 128");
    require_arg(n_head > 0 && k_heads > 0, "leap_gdn_step: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const unsigned sn = snap ? snaps : 0u;
    const hipStream_t st = as_stream(stream);

    if (rows == 1 && !sn && n_head >= 16) {
        // A valid journal can't reach the maximum configured window on
        // entry, so the common preparation needs no dense repair tile.
        if (window == kMaxWindow)
            leap_gdn_prepare_heads<kHeadDim><<<std::max(n_head, k_heads), kHeadDim, 0, st>>>(
                s, qkv, alpha, beta, dt, a, n_head, k_heads, window, rank, norm_eps);
        else
            leap_gdn_prepare_heads<kStateThreads><<<std::max(n_head, k_heads), kStateThreads, 0, st>>>(
                s, qkv, alpha, beta, dt, a, n_head, k_heads, window, rank, norm_eps);
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_slice_musa_kernel<<<n_head * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, s, out, k_heads, window, rank, out_q8);
        leap_gdn_skinny_finish_musa_kernel<<<n_head, kHeadDim, 0, st>>>(
            qkv, alpha, s, out, k_heads, window, rank, z, o_norm, norm_eps, cfg.output_sigmoid, out_q8);
#else
        leap_gdn_skinny_kernel<<<n_head * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, s, out, k_heads, window, rank, z, o_norm, norm_eps, cfg.output_sigmoid,
            out_q8);
#endif
    } else {
        leap_gdn_norm_kernel<true><<<rows * k_heads, kHeadDim, 0, st>>>(
            qkv, k_heads, row_n, norm_eps, alpha, beta, dt, a, n_head);
        leap_gdn_state_kernel<<<n_head, kStateThreads, 0, st>>>(
            qkv, alpha, beta, s, out, n_head, k_heads, rows, snap, stride, sn, window, rank,
            cfg.output_sigmoid);
        leap_gdn_out_kernel<<<rows * n_head, kHeadDim, 0, st>>>(
            out, z, o_norm, norm_eps, cfg.output_sigmoid, out_q8);
    }
    check_hip(hipGetLastError(), "leap_gdn_step");
}

template <bool InitHead>
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_l2_gates_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w, float* __restrict__ past,
    float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    int k_heads, int v_heads, int rows, float eps,
    float* __restrict__ snap_past, std::size_t stride, unsigned snaps,
    float* __restrict__ state = nullptr, int rank = 0) {
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (b >= conv_heads) return;

    __shared__ float part[4];
    const int conv_dim = conv_heads * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const int c = b * kHeadDim + d;
    const bool is_q = b < k_heads;
    const bool is_qk = b < 2 * k_heads;
    const float q_scale = 1.0f / sqrtf(float(kHeadDim));

    const float* wc = conv_w + std::size_t(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + std::size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[std::size_t(t) * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = leap_snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + std::size_t(c) * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * dev_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[std::size_t(t) * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;

    if (b == 2 * k_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += int(blockDim.x)) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = dev_sigmoid(raw_b);
        }
    }

    if constexpr (InitHead) {
        if (b < v_heads) {
            auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(b) * kPackedHeadFloats);
            if (ph->hdr.magic != kPackMagic && zero_slot(reinterpret_cast<const float*>(ph))) {
                if (d == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
                for (auto& sm : ph->smooth) sm[d] = dev_bits_half(1.0f);
                for (int i = d; i < kHeadDim * kGroupsPerRow; i += kHeadDim)
                    ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
            }
        }
    }
}

__global__ void __launch_bounds__(kStateThreads) leap_q4_repair_heads_kernel(
    float* __restrict__ state, int heads, int window, int rank) {
    const int h = blockIdx.x, tid = threadIdx.x;
    if (h >= heads) return;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic == kPackMagic) {
        if (header.j_count < static_cast<unsigned>(window) || header.j_count >= kMaxWindow ||
            header.rank > kMaxRank) return;
        __shared__ CommitTile tile;
        float c[kTileKeys];
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
        commit_window<false>(ph, c, rank, tile);
        if (tid == 0) ph->hdr.j_count = 0;
        return;
    }
    if (!zero_slot(reinterpret_cast<const float*>(ph))) return;
    if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
    if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
    for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kStateThreads)
        ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
}

__global__ void __launch_bounds__(kStateThreads) leap_q4_repair_seqs_heads_kernel(
    const SeqBatch seqs, int heads, int window, int rank) {
    const int h = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
    if (seq >= seqs.n || h >= heads) return;
    float* state = seqs.state[seq];
    if (!state) return;
    auto* ph = reinterpret_cast<PackedHead*>(state + std::size_t(h) * kPackedHeadFloats);
    const auto header = ph->hdr;
    if (header.magic == kPackMagic) {
        if (header.j_count < static_cast<unsigned>(window) || header.j_count >= kMaxWindow ||
            header.rank > kMaxRank) return;
        __shared__ CommitTile tile;
        float c[kTileKeys];
        load_boundary(ph, c, header.rank, header.j_count, tid / kRowLanes);
        commit_window<false>(ph, c, rank, tile);
        if (tid == 0) ph->hdr.j_count = 0;
        return;
    }
    if (!zero_slot(reinterpret_cast<const float*>(ph))) return;
    if (tid == 0) ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};
    if (tid < kHeadDim) for (auto& sm : ph->smooth) sm[tid] = dev_bits_half(1.0f);
    for (int i = tid; i < kHeadDim * kGroupsPerRow; i += kStateThreads)
        ph->group_scale[i / kGroupsPerRow][i % kGroupsPerRow] = dev_bits_half(1.0f);
}

template <bool QUANT>
__global__ void __launch_bounds__(kHeadDim) leap_q4_out_sigmoid_quant_kernel(
    float* __restrict__ out, const float* __restrict__ qkv_gate,
    const float* __restrict__ o_norm, LeapQ8Block* __restrict__ out_xq,
    int v_heads, int conv_dim, float eps, bool output_sigmoid) {
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);

    const std::size_t at = std::size_t(bh) * kHeadDim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[std::size_t(t) * qg_stride + std::size_t(conv_dim) + std::size_t(h) * kHeadDim + d];
    const float y = o / sqrtf(os / float(kHeadDim) + eps) * o_norm[d] * dev_output_gate(z, output_sigmoid);
    out[at] = y;
    if constexpr (QUANT) {
        LeapQ8Block* q_row = out_xq + std::size_t(t) * (d_inner >> 5);
#if defined(__MUSA_BUILD__)
        leap_q8_put_128_musa(q_row, h * kHeadDim + d, y);
#else
        leap_q8_put(q_row, h * kHeadDim + d, y);
#endif
    }
}

void leap_q4_gdn_decode_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* past,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    float* state,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_past,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg,
    bool need_repair) {
    if (rows <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_decode_fused: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_decode_fused: heads must be positive");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);

    if (rows == 1 && !sn_s && v_heads >= 16 && (window == kMaxWindow || !need_repair)) {
#if defined(__MUSA_BUILD__)
        if (v_heads == 2 * k_heads && musa_gdn_mega_mode() == 2) {
            leap_q4_gdn_mega_musa_kernel<<<static_cast<unsigned>(k_heads), 512, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, past, snap_past, stride, sn_p,
                dt, a, state, o_norm, out, out_xq, k_heads, window, rank, eps, cfg.output_sigmoid);
            check_hip(hipGetLastError(), "leap_q4_gdn_decode_fused");
            return;
        }
        leap_q4_conv_l2_gates_shfl_musa_kernel<true><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, eps, snap_past, stride, sn_p, state, rank);
        if (musa_gdn_head32_enabled()) {
            leap_gdn_skinny_head32_512_musa_kernel<<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank,
                qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
        } else {
            leap_gdn_skinny_slice_musa_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank, out_xq);
            leap_gdn_skinny_finish_shfl_musa_kernel<<<v_heads, kHeadDim, 0, st>>>(
                qkv_tmp, alpha_tmp, state, out, k_heads, window, rank,
                qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
        }
#else
        leap_q4_conv_l2_gates_kernel<true><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p, state, rank);
        leap_gdn_skinny_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank,
            qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
#endif
    } else if (rows == 1 && !sn_s && v_heads >= 16) {
        leap_q4_conv_l2_gates_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
        leap_q4_repair_heads_kernel<<<v_heads, kStateThreads, 0, st>>>(state, v_heads, window, rank);
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_slice_musa_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank, out_xq);
        leap_gdn_skinny_finish_musa_kernel<<<v_heads, kHeadDim, 0, st>>>(
            qkv_tmp, alpha_tmp, state, out, k_heads, window, rank,
            qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
#else
        leap_gdn_skinny_kernel<<<v_heads * kDecodeSlices, kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, window, rank,
            qkv_gate + conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq);
#endif
#if defined(__MUSA_BUILD__)
    } else if (rows >= 2 && rows <= 8 && v_heads >= 16 && (window == kMaxWindow || !need_repair)) {
        leap_q4_conv_l2_gates_shfl_window_musa_kernel<<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p, state, rank);
        leap_q4_gdn_window_head32_512_musa_kernel<<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, k_heads, v_heads, rows, window, rank,
            qkv_gate, conv_dim, o_norm, eps, cfg.output_sigmoid, out_xq, snap_state, stride, sn_s);
#endif
    } else {
        leap_q4_conv_l2_gates_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
        leap_gdn_state_kernel<<<v_heads, kStateThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state, out, v_heads, k_heads, rows,
            snap_state, stride, sn_s, window, rank, cfg.output_sigmoid);
        if (out_xq)
            leap_q4_out_sigmoid_quant_kernel<true><<<rows * v_heads, kHeadDim, 0, st>>>(
                out, qkv_gate, o_norm, static_cast<LeapQ8Block*>(out_xq),
                v_heads, conv_dim, eps, cfg.output_sigmoid);
        else
            leap_q4_out_sigmoid_quant_kernel<false><<<rows * v_heads, kHeadDim, 0, st>>>(
                out, qkv_gate, o_norm, nullptr,
                v_heads, conv_dim, eps, cfg.output_sigmoid);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_decode_fused");
}

void leap_gdn_step_seqs(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg,
    void* out_q8,
    bool need_repair) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_step_seqs: requires dim == 128");
    require_arg(seqs.n >= 1 && seqs.n <= SeqBatch::kMax, "leap_gdn_step_seqs: 1 to 32 sequences");
    require_arg(n_head > 0 && k_heads > 0, "leap_gdn_step_seqs: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const hipStream_t st = as_stream(stream);

    bool skinny_seqs = (n_head >= 16);
    for (int i = 0; i < seqs.n && skinny_seqs; ++i) {
        if (seqs.rows[i] != 1 || seqs.snap[i] != nullptr) skinny_seqs = false;
    }
    if (skinny_seqs) {
        leap_gdn_prepare_seqs_heads<<<
            dim3(static_cast<unsigned>(std::max(n_head, k_heads)), static_cast<unsigned>(seqs.n)),
            kHeadDim, 0, st>>>(
            seqs, qkv, k_heads, row_n, norm_eps, alpha, beta, dt, a, n_head, rank);
        if (window < kMaxWindow && need_repair) {
            leap_q4_repair_seqs_heads_kernel<<<
                dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
                kStateThreads, 0, st>>>(seqs, n_head, window, rank);
        }
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_seqs_slice_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, seqs, out, n_head, k_heads, window, rank, out_q8);
        leap_gdn_skinny_seqs_finish_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
            kHeadDim, 0, st>>>(
            qkv, alpha, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8);
#else
        leap_gdn_skinny_seqs_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv, alpha, beta, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8);
#endif
    } else {
        leap_gdn_norm_kernel<true><<<static_cast<unsigned>(rows * k_heads), kHeadDim, 0, st>>>(
            qkv, k_heads, row_n, norm_eps, alpha, beta, dt, a, n_head);
        const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n));
        leap_gdn_state_seqs_kernel<<<grid, kStateThreads, 0, st>>>(
            qkv, alpha, beta, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8);
    }
    check_hip(hipGetLastError(), "leap_gdn_step_seqs");
}

void leap_q4_gdn_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg,
    void* out_q8,
    bool need_repair) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_q4_gdn_step_seqs_fused: requires dim == 128");
    require_arg(seqs.n >= 1 && seqs.n <= SeqBatch::kMax, "leap_q4_gdn_step_seqs_fused: 1 to 32 sequences");
    require_arg(n_head > 0 && k_heads > 0, "leap_q4_gdn_step_seqs_fused: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const int conv_heads = 2 * k_heads + n_head;
    const std::size_t conv_dim = std::size_t(conv_heads) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(n_head) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);

    SeqConvBatch conv_batch{};
    for (int i = 0; i < seqs.n; ++i) {
        conv_batch.past[i] = past[i];
        conv_batch.snap[i] = past_snap ? past_snap[i] : nullptr;
    }

    bool skinny_seqs = (n_head >= 16);
    for (int i = 0; i < seqs.n && skinny_seqs; ++i) {
        if (seqs.rows[i] != 1 || seqs.snap[i] != nullptr) skinny_seqs = false;
    }
    const dim3 conv_grid(static_cast<unsigned>(conv_heads), static_cast<unsigned>(seqs.n));
    if (skinny_seqs) {
#if defined(__MUSA_BUILD__)
        const int mega_mode = musa_gdn_mega_mode();
        const bool want_mega = (seqs.n >= 2) ? (mega_mode >= 1) : (mega_mode == 2);
        if (want_mega && n_head == 2 * k_heads && (window == kMaxWindow || !need_repair)) {
            leap_q4_gdn_mega_seqs_musa_kernel<<<
                dim3(static_cast<unsigned>(k_heads), static_cast<unsigned>(seqs.n)),
                512, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv_batch, seqs, dt, a, o_norm, out, out_q8,
                k_heads, window, rank, norm_eps, cfg.output_sigmoid);
            check_hip(hipGetLastError(), "leap_q4_gdn_step_seqs_fused");
            return;
        }
        if (seqs.n == 1 && (window == kMaxWindow || !need_repair)) {
            const std::size_t row0 = static_cast<std::size_t>(seqs.first[0]);
            const float* qg0 = qkv_gate + row0 * qg_stride;
            const float* ba0 = beta_alpha + row0 * (2 * std::size_t(n_head));
            const float* z0 = z + row0 * qg_stride;
            float* out0 = out + row0 * d_inner;
            auto* q8_0 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
            const unsigned sn0 = conv_batch.snap[0] ? 1u : 0u;
            leap_q4_conv_l2_gates_shfl_musa_kernel<true><<<conv_heads, kHeadDim, 0, st>>>(
                qg0, ba0, conv_w, conv_batch.past[0], qkv_tmp, alpha_tmp, beta_tmp, dt, a,
                k_heads, n_head, norm_eps, conv_batch.snap[0], 0u, sn0, seqs.state[0], rank);
            if (musa_gdn_head32_enabled()) {
                leap_gdn_skinny_head32_512_musa_kernel<<<n_head, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], out0, k_heads, window, rank,
                    z0, o_norm, norm_eps, cfg.output_sigmoid, q8_0);
            } else {
                leap_gdn_skinny_slice_musa_kernel<<<n_head * kDecodeSlices, kDecodeThreads, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], out0, k_heads, window, rank, q8_0);
                leap_gdn_skinny_finish_shfl_musa_kernel<<<n_head, kHeadDim, 0, st>>>(
                    qkv_tmp, alpha_tmp, seqs.state[0], out0, k_heads, window, rank,
                    z0, o_norm, norm_eps, cfg.output_sigmoid, q8_0);
            }
            check_hip(hipGetLastError(), "leap_q4_gdn_step_seqs_fused");
            return;
        }
#endif
        if (window == kMaxWindow || !need_repair) {
            leap_q4_conv_norm_gates_seqs_kernel<true><<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, n_head, k_heads, norm_eps, rank);
        } else {
            leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, n_head, k_heads, norm_eps, rank);
            leap_q4_repair_seqs_heads_kernel<<<
                dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
                kStateThreads, 0, st>>>(seqs, n_head, window, rank);
        }
#if defined(__MUSA_BUILD__)
        leap_gdn_skinny_seqs_slice_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs, out, n_head, k_heads, window, rank, out_q8);
        leap_gdn_skinny_seqs_finish_musa_kernel<<<
            dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n)),
            kHeadDim, 0, st>>>(
            qkv_tmp, alpha_tmp, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8, qg_stride);
#else
        leap_gdn_skinny_seqs_kernel<<<
            dim3(static_cast<unsigned>(n_head * kDecodeSlices), static_cast<unsigned>(seqs.n)),
            kDecodeThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8, qg_stride);
#endif
    } else {
        leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, n_head, k_heads, norm_eps, rank);
        const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n));
        leap_gdn_state_seqs_kernel<<<grid, kStateThreads, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs, out, n_head, k_heads, window, rank, z, o_norm, norm_eps,
            cfg.output_sigmoid, out_q8, qg_stride);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_step_seqs_fused");
}

std::size_t leap_gdn_verify_bytes(int max_offers, int heads, int channels) {
    require_arg(max_offers >= 0 && max_offers <= VerifyBatch::kMax && heads > 0 && channels > 0 &&
                    channels % 4 == 0, "leap_gdn_verify_bytes: invalid geometry");
    return max_offers * verify_stride(heads, channels) * sizeof(float);
}

template<class Batch>
static void launch_verify_layer(Batch batch, int slots, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    const int channels = (2 * keys + heads) * kHeadDim;
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const auto st = as_stream(stream);
    const bool sliced = window == kMaxWindow;
    const int z_stride = proj_stride;
    leap_verify_prepare_kernel<<<dim3(std::max(heads, keys), slots), kHeadDim, 0, st>>>(
        batch, workspace, proj, conv, qkv, alpha, beta, dt, a, heads, keys, channels, rank, eps, sliced,
        proj_stride, alpha_in, beta_in, gate_stride);
    if (sliced) {
#if defined(__MUSA_BUILD__)
        leap_verify_sliced_slice_musa_kernel<<<dim3(heads * kDecodeSlices, slots), kDecodeThreads, 0, st>>>(
            batch, workspace, qkv, alpha, beta, out, heads, keys, channels, rank, out_q8);
        leap_verify_sliced_finish_musa_kernel<<<dim3(heads, slots), kDecodeThreads, 0, st>>>(
            batch, qkv, alpha, z, o_norm, out, heads, keys, channels, rank, eps,
            cfg.output_sigmoid, out_q8, z_stride);
#else
        leap_verify_sliced_kernel<<<dim3(heads * kDecodeSlices, slots), kDecodeThreads, 0, st>>>(
            batch, workspace, qkv, alpha, beta, z, o_norm, out, heads, keys, channels, rank, eps,
            cfg.output_sigmoid, out_q8, z_stride);
#endif
    } else {
        leap_verify_state_kernel<<<dim3(heads, slots), kStateThreads, 0, st>>>(
            batch, workspace, qkv, alpha, beta, z, o_norm, out, heads, keys, channels, window, rank, eps,
            cfg.output_sigmoid, out_q8, z_stride);
    }
    check_hip(hipGetLastError(), "leap_gdn_verify_layer");
}

void leap_gdn_verify_layer(const VerifyBatch& batch, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    require_arg(batch.n > 0 && batch.n <= VerifyBatch::kMax && !(batch.offers >> batch.n) &&
                    heads > 0 && keys > 0 && (!batch.offers || workspace), "leap_gdn_verify_layer: invalid batch");
    launch_verify_layer(batch, batch.n, workspace, proj, conv, qkv, alpha, beta, dt, a, z,
                        o_norm, out, heads, keys, eps, stream, cfg, out_q8,
                        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_layer_device(const VerifyBatch* batch, int slots, float* workspace,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    launch_verify_layer(batch, slots, workspace, proj, conv, qkv, alpha, beta, dt, a, z,
                        o_norm, out, heads, keys, eps, stream, cfg, out_q8,
                        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_keep(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, void* stream, const Config& cfg) {
    require_arg(!(kept & ~batch.offers), "leap_gdn_verify_keep: kept slot did not offer");
    if (!kept) return;
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const int channels = (2 * keys + heads) * kHeadDim;
    const auto st = as_stream(stream);
    if (window == kMaxWindow) {
#if defined(__MUSA_BUILD__)
        leap_verify_keep_sliced_slice_musa_kernel<<<dim3(heads * kDecodeSlices, batch.n), kDecodeThreads, 0, st>>>(
            batch, workspace, kept, heads, channels, rank, 0, 0);
        leap_verify_keep_sliced_finish_musa_kernel<<<dim3(heads, batch.n), kHeadDim, 0, st>>>(
            batch, workspace, kept, heads, channels, rank, 0, 0);
#else
        leap_verify_keep_sliced_kernel<<<dim3(heads * kDecodeSlices, batch.n), kDecodeThreads, 0, st>>>(
            batch, workspace, kept, heads, channels, rank, 0, 0);
#endif
    } else {
        leap_verify_keep_kernel<<<dim3(heads, batch.n), kStateThreads, 0, st>>>(
            batch, workspace, kept, heads, channels, window, rank);
    }
    check_hip(hipGetLastError(), "leap_gdn_verify_keep");
}

void leap_gdn_verify_keep_layers(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, int layers, std::size_t layer_floats, std::size_t workspace_floats,
    void* stream, const Config& cfg) {
    require_arg(!(kept & ~batch.offers) && layers > 0 && cfg.window == kMaxWindow,
                "leap_gdn_verify_keep_layers: invalid batch or window");
    if (!kept) return;
    const int channels = (2 * keys + heads) * kHeadDim;
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const auto st = as_stream(stream);
#if defined(__MUSA_BUILD__)
    leap_verify_keep_sliced_slice_musa_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
    leap_verify_keep_sliced_finish_musa_kernel<<<dim3(heads, batch.n, layers), kHeadDim, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#else
    leap_verify_keep_sliced_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#endif
    check_hip(hipGetLastError(), "leap_gdn_verify_keep_layers");
}

std::size_t leap_gdn_verify_bytes_v2(int layers, int heads, int channels) {
    return layers * leap_gdn_verify_bytes(VerifyBatch::kMax, heads, channels) +
           (VerifyBatch::kMax / 2) * heads * kPackedHeadBytes;
}

static int chain_steps(const VerifyBatch& batch, unsigned kept) {
    require_arg(batch.n > 0 && batch.n <= VerifyBatch::kMax &&
                !((batch.offers | kept) >> (2 * batch.n)), "leap_gdn_verify_v2: invalid slot mask");
    int total = 0, steps = 0;
    for (int i = 0; i < batch.n; ++i) {
        const int n = (batch.offers >> (2 * i)) & 3u;
        require_arg(int((kept >> (2 * i)) & 3u) <= n, "leap_gdn_verify_v2: kept exceeds offer");
        total += n;
        steps = std::max(steps, n);
    }
    require_arg(total <= VerifyBatch::kMax, "leap_gdn_verify_v2: more than eight drafts");
    return steps;
}

template<class Batch>
static void launch_chain_layer(Batch batch, int slots, float* workspace, PackedHead* virtual_heads,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    require_arg(slots > 0 && slots <= VerifyBatch::kMax && heads > 0 && keys > 0 && cfg.window == kMaxWindow,
        "leap_gdn_verify_v2: invalid geometry or window");
    const int channels = (2 * keys + heads) * kHeadDim;
    const int rank = std::clamp(cfg.rank, 0, kMaxRank);
    const auto st = as_stream(stream);
    const int z_stride = proj_stride;
    const dim3 grid(heads * kDecodeSlices, slots);
    leap_chain_prepare_kernel<<<dim3(std::max(heads, keys), slots), kHeadDim, 0, st>>>(
        batch, workspace, proj, conv, qkv, alpha, beta, dt, a, heads, keys, channels, rank, eps,
        proj_stride, alpha_in, beta_in, gate_stride);
#if defined(__MUSA_BUILD__)
    leap_verify_chain_slice_musa_kernel<<<grid, kDecodeThreads, 0, st>>>(
        batch, workspace, virtual_heads, qkv, alpha, beta, out, heads, keys, channels, rank, out_q8);
    leap_verify_chain_finish_musa_kernel<<<dim3(heads, slots), kDecodeThreads, 0, st>>>(
        batch, qkv, alpha, z, o_norm, out, heads, keys, channels, rank, eps,
        cfg.output_sigmoid, out_q8, z_stride);
#else
    leap_verify_chain_kernel<<<grid, kDecodeThreads, 0, st>>>(
        batch, workspace, virtual_heads, qkv, alpha, beta, z, o_norm, out, heads, keys, channels, rank, eps,
        cfg.output_sigmoid, out_q8, z_stride);
#endif
    check_hip(hipGetLastError(), "leap_gdn_verify_layer_v2");
}

void leap_gdn_verify_layer_v2(const VerifyBatch& batch, float* workspace, PackedHead* virtual_heads,
    const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    const int steps = chain_steps(batch, 0);
    require_arg((!steps || workspace) && (steps < 2 || virtual_heads), "leap_gdn_verify_v2: missing workspace");
    launch_chain_layer(batch, batch.n, workspace, virtual_heads, proj, conv, qkv,
        alpha, beta, dt, a, z, o_norm, out, heads, keys, eps, stream, cfg, out_q8,
        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_layer_device_v2(const VerifyBatch* batch, int slots, float* workspace,
    PackedHead* virtual_heads, const float* proj, const float* conv, float* qkv, float* alpha, float* beta,
    const float* dt, const float* a, const float* z, const float* o_norm,
    float* out, int heads, int keys, float eps, void* stream, const Config& cfg,
    void* out_q8, int proj_stride, const float* alpha_in, const float* beta_in, int gate_stride) {
    launch_chain_layer(batch, slots, workspace, virtual_heads, proj, conv, qkv, alpha, beta,
        dt, a, z, o_norm, out, heads, keys, eps, stream, cfg, out_q8,
        proj_stride, alpha_in, beta_in, gate_stride);
}

void leap_gdn_verify_keep_layers_v2(const VerifyBatch& batch, const float* workspace, unsigned kept,
    int heads, int keys, int layers, std::size_t layer_floats, std::size_t workspace_floats,
    void* stream, const Config& cfg) {
    if (!kept) return;
    chain_steps(batch, kept);
    require_arg(cfg.window == kMaxWindow && layers > 0, "leap_gdn_verify_keep_layers_v2: invalid geometry or window");
    const int channels = (2 * keys + heads) * kHeadDim;
    const int rank = std::clamp(cfg.rank, 0, kMaxRank);
    const auto st = as_stream(stream);
#if defined(__MUSA_BUILD__)
    leap_chain_keep_slice_musa_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
    leap_chain_keep_finish_musa_kernel<<<dim3(heads, batch.n, layers), kHeadDim, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#else
    leap_chain_keep_kernel<<<dim3(heads * kDecodeSlices, batch.n, layers), kDecodeThreads, 0, st>>>(
        batch, workspace, kept, heads, channels, rank, layer_floats, workspace_floats);
#endif
    check_hip(hipGetLastError(), "leap_gdn_verify_keep_layers_v2");
}

namespace {
__device__ const PleVerifyPlan& ple_plan_ref(const PleVerifyPlan& plan) { return plan; }
__device__ const PleVerifyPlan& ple_plan_ref(const PleVerifyPlan* plan) { return *plan; }

template<class Plan>
__global__ void __launch_bounds__(256) leap_q4_ple_conv_verify_kernel(
    Plan source, float* __restrict__ ple_ws,
    const float* __restrict__ conv_in, const float* __restrict__ gated,
    const float* __restrict__ w_conv, float* __restrict__ hidden,
    int channels, int conv_k, int dil, bool v2) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const auto& plan = ple_plan_ref(source);
    const int slot = blockIdx.y;
    if (slot >= plan.n) return;
    const int hlen = (conv_k - 1) * dil;
    const int record = v2 ? chain_position(plan.offers, slot).record
                          : __popc(plan.offers & ((1u << slot) - 1u));
    const int drafts = v2 ? chain_position(plan.offers, slot).count
                          : int((plan.offers >> slot) & 1u);
    const int row0 = slot + record;

    float h[16];
    float* hc_ptr = plan.hist[slot] + std::size_t(c) * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + std::size_t(c) * conv_k;
    for (int t = 0; t <= drafts; ++t) {
        const std::size_t idx = std::size_t(row0 + t) * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * dev_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (t == 0) {
            for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
        } else {
            ple_ws[std::size_t(record + t - 1) * channels + c] = x_cur;
        }
    }
}

__global__ void __launch_bounds__(256) leap_q4_ple_keep_kernel(
    PleVerifyPlan plan, const float* __restrict__ ple_ws, std::uint32_t kept_packed,
    int channels, int hlen, bool v2) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = blockIdx.y;
    if (c >= channels || slot >= plan.n) return;
    const int kept = v2 ? int((kept_packed >> (2 * slot)) & 3u)
                        : int((kept_packed >> slot) & 1u);
    if (kept <= 0) return;
    const int record = v2 ? chain_position(plan.offers, slot).record
                          : __popc(plan.offers & ((1u << slot) - 1u));
    float* hc_ptr = plan.hist[slot] + std::size_t(c) * hlen;
    float h[16];
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t = 0; t < kept; ++t) {
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = ple_ws[std::size_t(record + t) * channels + c];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}
} // namespace

void leap_q4_ple_conv_res_verify(const PleVerifyPlan& plan, float* ple_ws,
    const float* conv_in, const float* gated, const float* w_conv, float* hidden,
    int channels, int conv_k, int dil, void* stream, bool v2) {
    require_arg(plan.n > 0 && plan.n <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_conv_res_verify: invalid plan or hist_len");
    leap_q4_ple_conv_verify_kernel<<<dim3(grid_div(channels, 256), unsigned(plan.n)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, conv_in, gated, w_conv, hidden, channels, conv_k, dil, v2);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_verify");
}

void leap_q4_ple_conv_res_verify_device(const PleVerifyPlan* plan, int slots, float* ple_ws,
    const float* conv_in, const float* gated, const float* w_conv, float* hidden,
    int channels, int conv_k, int dil, void* stream, bool v2) {
    require_arg(slots > 0 && slots <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_conv_res_verify_device: invalid slots or hist_len");
    leap_q4_ple_conv_verify_kernel<<<dim3(grid_div(channels, 256), unsigned(slots)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, conv_in, gated, w_conv, hidden, channels, conv_k, dil, v2);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_verify_device");
}

namespace {
__device__ __forceinline__ float ple_block_sum_256(float v, float* part) {
    v += leap_shfl_xor32(v, 16);
    v += leap_shfl_xor32(v, 8);
    v += leap_shfl_xor32(v, 4);
    v += leap_shfl_xor32(v, 2);
    v += leap_shfl_xor32(v, 1);
    const int tid = int(threadIdx.x);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = part[tid];
    tot += leap_shfl_xor32(tot, 4);
    tot += leap_shfl_xor32(tot, 2);
    tot += leap_shfl_xor32(tot, 1);
    if (tid == 0) part[0] = tot;
    __syncthreads();
    return part[0];
}

// Wave CDM-2 (O-11): 2->1 fused q4_ple_gate_norm + leap_q4_ple_conv_res_verify (v2==false, drafts<=1).
// Eliminates 1 launch + 4 global GDDR6 passes (ple_gated W/R, ple_conv_in W/R), 0 LMEM, <=48 VGPR!
template<class Plan>
__global__ void __launch_bounds__(256, 4) leap_q4_ple_gate_norm_conv_verify_kernel(
    Plan source, float* __restrict__ ple_ws,
    const float* __restrict__ ple_k, const float* __restrict__ ple_v,
    const float* __restrict__ w_nk, const float* __restrict__ w_nq, const float* __restrict__ w_nc,
    const float* __restrict__ w_conv, float* __restrict__ hidden,
    int n_embd, int hc, int conv_k, int dil, float eps) {
    __shared__ float part[8];
    const int hc_i = int(blockIdx.x);
    const int slot = int(blockIdx.y);
    const auto& plan = ple_plan_ref(source);
    if (hc_i >= hc || slot >= plan.n) return;
    const int tid = int(threadIdx.x);
    const int channels = hc * n_embd;
    const int hlen = (conv_k - 1) * dil;
    const int record = __popc(plan.offers & ((1u << slot) - 1u));
    const int drafts = int((plan.offers >> slot) & 1u);
    const int row0 = slot + record;
    const std::size_t w_off = std::size_t(hc_i) * std::size_t(n_embd);

    for (int t = 0; t <= drafts; ++t) {
        const int row = row0 + t;
        const std::size_t row_off = (std::size_t(row) * std::size_t(hc) + std::size_t(hc_i)) * std::size_t(n_embd);
        const float* kr = ple_k + row_off;
        float* hr = hidden + row_off;
        const float* vr = ple_v + std::size_t(row) * std::size_t(n_embd);

        float ssk = 0.0f, ssq = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float kv = kr[d], hv = hr[d];
            ssk = fmaf(kv, kv, ssk);
            ssq = fmaf(hv, hv, ssq);
        }
        const float inv_k = rsqrtf(ple_block_sum_256(ssk, part) / float(n_embd) + eps);
        const float inv_q = rsqrtf(ple_block_sum_256(ssq, part) / float(n_embd) + eps);

        float dot = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float kn = kr[d] * inv_k * w_nk[w_off + d];
            const float qn = hr[d] * inv_q * w_nq[w_off + d];
            dot = fmaf(kn, qn, dot);
        }
        const float s = ple_block_sum_256(dot, part) / sqrtf(float(n_embd));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float g = dev_sigmoid(sgn * mag);

        float ssg = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float gv = vr[d] * g;
            ssg = fmaf(gv, gv, ssg);
        }
        const float inv_g = rsqrtf(ple_block_sum_256(ssg, part) / float(n_embd) + eps);

        for (int d = tid; d < n_embd; d += 256) {
            const int c = hc_i * n_embd + d;
            const float gv = vr[d] * g;
            const float x_cur = gv * inv_g * w_nc[w_off + d];
            float* hc_ptr = plan.hist[slot] + std::size_t(c) * std::size_t(hlen);
            const float* wc = w_conv + std::size_t(c) * std::size_t(conv_k);
            float sum = 0.0f;
            for (int k = 0; k < conv_k - 1; ++k) {
                sum = fmaf(hc_ptr[k * dil], wc[k], sum);
            }
            sum = fmaf(x_cur, wc[conv_k - 1], sum);
            const float act = sum * dev_sigmoid(sum);
            hr[d] += gv + act;
            if (t == 0) {
                for (int r = 0; r < hlen - 1; ++r) hc_ptr[r] = hc_ptr[r + 1];
                hc_ptr[hlen - 1] = x_cur;
            } else {
                ple_ws[std::size_t(record + t - 1) * std::size_t(channels) + std::size_t(c)] = x_cur;
            }
        }
        __syncthreads();
    }
}
} // namespace

void leap_q4_ple_gate_norm_conv_verify(const PleVerifyPlan& plan, float* ple_ws,
    const float* ple_k, const float* ple_v, const float* w_nk, const float* w_nq, const float* w_nc,
    const float* w_conv, float* hidden, int n_embd, int hc, int conv_k, int dil, float eps, void* stream) {
    require_arg(plan.n > 0 && plan.n <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_gate_norm_conv_verify: invalid plan or hist_len");
    leap_q4_ple_gate_norm_conv_verify_kernel<<<dim3(unsigned(hc), unsigned(plan.n)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, ple_k, ple_v, w_nk, w_nq, w_nc, w_conv, hidden, n_embd, hc, conv_k, dil, eps);
    check_hip(hipGetLastError(), "leap_q4_ple_gate_norm_conv_verify");
}

void leap_q4_ple_gate_norm_conv_verify_device(const PleVerifyPlan* plan, int slots, float* ple_ws,
    const float* ple_k, const float* ple_v, const float* w_nk, const float* w_nq, const float* w_nc,
    const float* w_conv, float* hidden, int n_embd, int hc, int conv_k, int dil, float eps, void* stream) {
    require_arg(slots > 0 && slots <= PleVerifyPlan::kMax && (conv_k - 1) * dil <= 16,
        "leap_q4_ple_gate_norm_conv_verify_device: invalid slots or hist_len");
    leap_q4_ple_gate_norm_conv_verify_kernel<<<dim3(unsigned(hc), unsigned(slots)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, ple_k, ple_v, w_nk, w_nq, w_nc, w_conv, hidden, n_embd, hc, conv_k, dil, eps);
    check_hip(hipGetLastError(), "leap_q4_ple_gate_norm_conv_verify_device");
}

void leap_q4_ple_keep(const PleVerifyPlan& plan, const float* ple_ws, std::uint32_t kept_packed,
    int channels, int hist_len, void* stream, bool v2) {
    if (!kept_packed) return;
    require_arg(plan.n > 0 && plan.n <= PleVerifyPlan::kMax && hist_len > 0 && hist_len <= 16,
        "leap_q4_ple_keep: invalid plan or hist_len");
    leap_q4_ple_keep_kernel<<<dim3(grid_div(channels, 256), unsigned(plan.n)), 256, 0, as_stream(stream)>>>(
        plan, ple_ws, kept_packed, channels, hist_len, v2);
    check_hip(hipGetLastError(), "leap_q4_ple_keep");
}

void leap_gdn_materialize(
    const float* src_compact,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_materialize: requires dim == 128");
    require_arg(src_compact != nullptr && dst_fp32 != nullptr && src_compact != dst_fp32,
                "leap_gdn_materialize: requires non-null non-aliasing src_compact and dst_fp32");
    const hipStream_t st = as_stream(stream);
    leap_materialize_kernel<<<static_cast<unsigned>(v_heads), kStateThreads, 0, st>>>(src_compact, dst_fp32);
    check_hip(hipGetLastError(), "leap_gdn_materialize");
}

void leap_gdn_upgrade_from_fp32(
    const float* src_fp32,
    float* dst_compact,
    int v_heads,
    int dim,
    const Config& cfg,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_upgrade_from_fp32: requires dim == 128");
    require_arg(src_fp32 != nullptr && dst_compact != nullptr && src_fp32 != dst_compact,
                "leap_gdn_upgrade_from_fp32: requires non-null non-aliasing src_fp32 and dst_compact");
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const hipStream_t st = as_stream(stream);
    leap_upgrade_from_fp32_kernel<<<static_cast<unsigned>(v_heads), kStateThreads, 0, st>>>(
        src_fp32, dst_compact, rank);
    check_hip(hipGetLastError(), "leap_gdn_upgrade_from_fp32");
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
void leap_gdn_raw_fp16_to_fp32(
    const float* src_fp16,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_raw_fp16_to_fp32: requires dim == 128");
    require_arg(src_fp16 != nullptr && dst_fp32 != nullptr && src_fp16 != dst_fp32,
                "leap_gdn_raw_fp16_to_fp32: requires non-null non-aliasing src_fp16 and dst_fp32");
#if defined(__MUSA_BUILD__)
    if (musa_gdn_mega_fused_enabled()) {
        (void)musa_gdn_pair_barrier(64, stream);
    }
#endif
    const hipStream_t st = as_stream(stream);
    leap_gdn_raw_fp16_to_fp32_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_fp16, dst_fp32);
    check_hip(hipGetLastError(), "leap_gdn_raw_fp16_to_fp32");
}

void leap_gdn_fp32_to_raw_fp16(
    const float* src_fp32,
    float* dst_fp16,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_fp32_to_raw_fp16: requires dim == 128");
    require_arg(src_fp32 != nullptr && dst_fp16 != nullptr && src_fp32 != dst_fp16,
                "leap_gdn_fp32_to_raw_fp16: requires non-null non-aliasing src_fp32 and dst_fp16");
    const hipStream_t st = as_stream(stream);
    leap_gdn_fp32_to_raw_fp16_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_fp32, dst_fp16);
    check_hip(hipGetLastError(), "leap_gdn_fp32_to_raw_fp16");
}

static inline bool musa_gdn_int8_state_env() noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_INT8_STATE");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "leapquant-v3: invalid HERD_MUSA_GDN_INT8_STATE='%s' (expected 0 or 1)\n",
                     v);
        std::abort();
    }();
    return env_on;
}

void leap_gdn_int8_to_fp32(
    const float* src_int8,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_int8_to_fp32: requires dim == 128");
    require_arg(src_int8 != nullptr && dst_fp32 != nullptr && src_int8 != dst_fp32,
                "leap_gdn_int8_to_fp32: requires non-null non-aliasing src_int8 and dst_fp32");
#if defined(__MUSA_BUILD__)
    if (musa_gdn_mega_fused_enabled()) {
        (void)musa_gdn_pair_barrier(64, stream);
    }
#endif
    const hipStream_t st = as_stream(stream);
    leap_gdn_int8_to_fp32_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_int8, dst_fp32);
    check_hip(hipGetLastError(), "leap_gdn_int8_to_fp32");
}

void leap_gdn_fp32_to_int8(
    const float* src_fp32,
    float* dst_int8,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_fp32_to_int8: requires dim == 128");
    require_arg(src_fp32 != nullptr && dst_int8 != nullptr && src_fp32 != dst_int8,
                "leap_gdn_fp32_to_int8: requires non-null non-aliasing src_fp32 and dst_int8");
    const hipStream_t st = as_stream(stream);
    leap_gdn_fp32_to_int8_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_fp32, dst_int8);
    check_hip(hipGetLastError(), "leap_gdn_fp32_to_int8");
}

#if defined(__HIP_PLATFORM_AMD__)
namespace {
__device__ __forceinline__ float leap_subwarp8_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 8));
    v = fmaxf(v, __shfl_xor(v, 2, 8));
    v = fmaxf(v, __shfl_xor(v, 4, 8));
    return v;
}

// Zero-neutral signed 4-bit two's-complement error-feedback nibble in [-7, +7].
// Encoding 0 as 0x0 guarantees zero-initialized err_fb storage decodes to 0 (no -7 bias).
__device__ __forceinline__ uint32_t leap_i4ef_pack_err_nib(float residual) {
    const int ei = max(-7, min(7, __float2int_rn(residual * 14.0f)));
    return static_cast<uint32_t>(ei) & 0xFu;
}

__device__ __forceinline__ int leap_i4ef_unpack_err_nib(uint32_t nib) {
    return static_cast<int>((nib & 0xFu) ^ 8u) - 8;
}

__global__ void leap_gdn_i4ef_wide16_r128_kernel(
    uint4* __restrict__ state_q_i8_w16,
    uint2* __restrict__ err_fb_i4_w8,
    float* __restrict__ row_scales,
    const float4* __restrict__ upd_f4,
    float decay,
    int n_rows) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub_row = lane >> 3;
    const int slane = lane & 7;
    const int rows_per_block = (static_cast<int>(blockDim.x) >> 5) * 4;
    const int row = static_cast<int>(blockIdx.x) * rows_per_block + wave * 4 + sub_row;
    if (row >= n_rows) return;
    const std::size_t widx = std::size_t(row) * 8 + slane;
    const float old_sc = row_scales[row];
    const float old_es = old_sc * (0.5f * decay / 7.0f);
    const uint4 qpack = state_q_i8_w16[widx];
    const uint2 epack = err_fb_i4_w8[widx];
    const float4 u0 = upd_f4[widx * 4 + 0];
    const float4 u1 = upd_f4[widx * 4 + 1];
    const float4 u2 = upd_f4[widx * 4 + 2];
    const float4 u3 = upd_f4[widx * 4 + 3];
    const uint32_t qw[4] = {qpack.x, qpack.y, qpack.z, qpack.w};
    const uint32_t ew[2] = {epack.x, epack.y};
    const float uv[16] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w,
                          u2.x, u2.y, u2.z, u2.w, u3.x, u3.y, u3.z, u3.w};
    float pre[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int8_t qb = static_cast<int8_t>((qw[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
        const int ec = leap_i4ef_unpack_err_nib(ew[i >> 3] >> ((i & 7) * 4));
        const float val = fmaf(float(qb) * old_sc, decay, uv[i] + float(ec) * old_es);
        pre[i] = val;
        amax = fmaxf(amax, fabsf(val));
    }
    amax = leap_subwarp8_max(amax);
    const float denom = fmaxf(amax, 1.0e-12f);
    const float new_sc = denom * (1.0f / 127.0f);
    const float inv_sc = 127.0f / denom;
    uint32_t out_qw[4] = {0u, 0u, 0u, 0u};
    uint32_t out_ew[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int qi = max(-127, min(127, __float2int_rn(pre[i] * inv_sc)));
        const uint32_t ci = leap_i4ef_pack_err_nib(fmaf(pre[i], inv_sc, -float(qi)));
        out_qw[i >> 2] |= ((uint32_t(int8_t(qi)) & 0xFFu) << ((i & 3) * 8));
        out_ew[i >> 3] |= (ci << ((i & 7) * 4));
    }
    state_q_i8_w16[widx] = make_uint4(out_qw[0], out_qw[1], out_qw[2], out_qw[3]);
    err_fb_i4_w8[widx] = make_uint2(out_ew[0], out_ew[1]);
    if (slane == 0) row_scales[row] = new_sc;
}
}  // namespace

void leap_gdn_i4ef_r128_step(
    void* state_q_i8_w16,
    void* err_fb_i4_w8,
    float* row_scales,
    const float* upd_fp32,
    float decay,
    int n_rows,
    void* stream) {
    if (n_rows <= 0) return;
    require_arg(state_q_i8_w16 && err_fb_i4_w8 && row_scales && upd_fp32,
                "leap_gdn_i4ef_r128_step: null buffer");
    const int blocks = (n_rows + 31) / 32;
    const hipStream_t st = as_stream(stream);
    leap_gdn_i4ef_wide16_r128_kernel<<<static_cast<unsigned>(blocks), 256, 0, st>>>(
        static_cast<uint4*>(state_q_i8_w16),
        static_cast<uint2*>(err_fb_i4_w8),
        row_scales,
        reinterpret_cast<const float4*>(upd_fp32),
        decay,
        n_rows);
    check_hip(hipGetLastError(), "leap_gdn_i4ef_r128_step");
}

__global__ void leap_gdn_i4ef_to_fp32_kernel(
    const uint8_t* __restrict__ src_i4ef,
    float* __restrict__ dst_fp32,
    int n_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int i = static_cast<int>(threadIdx.x);
    const uint8_t* rp = src_i4ef + std::size_t(row) * GdnI4EfRowLayout::kRowBytes;
    const float scale = *reinterpret_cast<const float*>(rp + GdnI4EfRowLayout::kStateQBytes +
                                                        GdnI4EfRowLayout::kErrFbBytes);
    const int8_t q = static_cast<int8_t>(rp[i]);
    const uint8_t eb = rp[GdnI4EfRowLayout::kStateQBytes + (i >> 1)];
    const int ec = leap_i4ef_unpack_err_nib(static_cast<uint32_t>(eb >> ((i & 1) * 4)));
    dst_fp32[std::size_t(row) * kHeadDim + i] =
        fmaf(static_cast<float>(ec), scale * (1.0f / 14.0f), static_cast<float>(q) * scale);
}

__global__ void leap_gdn_fp32_to_i4ef_kernel(
    const float* __restrict__ src_fp32,
    uint8_t* __restrict__ dst_i4ef,
    int n_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int i = static_cast<int>(threadIdx.x);
    __shared__ float s_abs[kHeadDim];
    __shared__ uint8_t s_nib[kHeadDim];
    const float v = src_fp32[std::size_t(row) * kHeadDim + i];
    s_abs[i] = fabsf(v);
    __syncthreads();
    for (int s = kHeadDim / 2; s > 0; s >>= 1) {
        if (i < s) s_abs[i] = fmaxf(s_abs[i], s_abs[i + s]);
        __syncthreads();
    }
    const float denom = fmaxf(s_abs[0], 1.0e-12f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv = 127.0f / denom;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    uint8_t* rp = dst_i4ef + std::size_t(row) * GdnI4EfRowLayout::kRowBytes;
    rp[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    const float residual = fmaf(v, inv, -static_cast<float>(q));
    s_nib[i] = static_cast<uint8_t>(leap_i4ef_pack_err_nib(residual));
    __syncthreads();
    if (i < kHeadDim / 2) {
        rp[GdnI4EfRowLayout::kStateQBytes + i] =
            static_cast<uint8_t>((s_nib[2 * i] & 0x0Fu) | ((s_nib[2 * i + 1] & 0x0Fu) << 4));
    }
    if (i == 0) {
        float* sp = reinterpret_cast<float*>(rp + GdnI4EfRowLayout::kStateQBytes + GdnI4EfRowLayout::kErrFbBytes);
        *sp = scale;
    }
}

void leap_gdn_i4ef_to_fp32(
    const void* src_i4ef,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim && src_i4ef != nullptr && dst_fp32 != nullptr,
                "leap_gdn_i4ef_to_fp32: requires dim == 128 and non-null buffers");
    const int n_rows = v_heads * dim;
    const hipStream_t st = as_stream(stream);
    leap_gdn_i4ef_to_fp32_kernel<<<static_cast<unsigned>(n_rows), kHeadDim, 0, st>>>(
        static_cast<const uint8_t*>(src_i4ef), dst_fp32, n_rows);
    check_hip(hipGetLastError(), "leap_gdn_i4ef_to_fp32");
}

void leap_gdn_fp32_to_i4ef(
    const float* src_fp32,
    void* dst_i4ef,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim && src_fp32 != nullptr && dst_i4ef != nullptr,
                "leap_gdn_fp32_to_i4ef: requires dim == 128 and non-null buffers");
    const int n_rows = v_heads * dim;
    const hipStream_t st = as_stream(stream);
    leap_gdn_fp32_to_i4ef_kernel<<<static_cast<unsigned>(n_rows), kHeadDim, 0, st>>>(
        src_fp32, static_cast<uint8_t*>(dst_i4ef), n_rows);
    check_hip(hipGetLastError(), "leap_gdn_fp32_to_i4ef");
}
#endif

#if defined(__MUSA_BUILD__)
void leap_gdn_raw_fp16_prewarm_barrier(int k_heads, void* stream) {
    (void)musa_gdn_pair_barrier(k_heads, stream);
    (void)musa_gdn_split_ws(kMaxSplitVHeads, k_heads, stream);
    (void)musa_gdn_rs4_ws(kMaxSplitVHeads, kMaxSplitRows, stream);
}
#endif

void leap_q4_gdn_raw_fp16_decode_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* past,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_past,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    if (rows <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_decode_fused: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_raw_fp16_decode_fused: heads must be positive");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const bool int8_state = musa_gdn_int8_state_env();

#if defined(__MUSA_BUILD__)
    if (!int8_state && musa_gdn_mega_fused_enabled() &&
        rows >= 1 && rows <= 8 &&
        v_heads >= 16 && (v_heads % k_heads) == 0 && k_heads <= 64) {
        if (std::uint32_t* pair_bar = musa_gdn_pair_barrier(k_heads, stream)) {
            if (rows == 1) {
                leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel<false><<<v_heads, 512, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_xq,
                    k_heads, v_heads, 1, eps, output_sigmoid,
                    snap_past, snap_state, stride, sn_p, sn_s, pair_bar);
            } else {
                leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel<true><<<v_heads, 512, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_xq,
                    k_heads, v_heads, rows, eps, output_sigmoid,
                    snap_past, snap_state, stride, sn_p, sn_s, pair_bar);
            }
            check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_decode_fused");
            return;
        }
    }

    const int split_mode = musa_gdn_split_v_mode();
    if (!int8_state && split_mode > 0 && musa_gdn_split_mega_enabled() &&
        (rows == 1 || rows == 2) &&
        v_heads >= 16 && v_heads <= kMaxSplitVHeads &&
        (v_heads % k_heads) == 0 && k_heads <= kMaxSplitKHeads) {
        if (const GdnSplitWs* ws = musa_gdn_split_ws(v_heads, k_heads, stream)) {
            launch_musa_gdn_splitv_mega(
                split_mode, qkv_gate, beta_alpha, conv_w, past, dt, a, state_fp16, o_norm, out, out_xq,
                k_heads, v_heads, rows, eps, output_sigmoid, snap_past, snap_state, stride, sn_p, sn_s,
                ws, st);
            check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_decode_fused");
            return;
        }
    }
#endif

    if (rows == 1) {
        leap_q4_conv_l2_gates_shfl_musa_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, eps, snap_past, stride, sn_p, nullptr, 0);
    } else {
        leap_q4_conv_l2_gates_shfl_window_musa_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p, nullptr, 0);
    }
    const SeqBatch empty_seqs{};
#if defined(__MUSA_BUILD__)
    if (!int8_state && split_mode > 0 && v_heads <= kMaxSplitVHeads) {
        const GdnSplitWs* ws = (split_mode >= 2 && rows <= kMaxSplitRows)
            ? musa_gdn_split_ws(v_heads, k_heads, stream) : nullptr;
        launch_musa_gdn_splitv(
            split_mode, qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs,
            out, qkv_gate + conv_dim, qg_stride, o_norm, out_xq,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s, ws, st);
    } else
#endif
    if (int8_state) {
        if (out_xq != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true, 0, false, true><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false, 0, false, true><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, nullptr, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        }
    } else {
        if (out_xq != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, nullptr, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_decode_fused");
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept {
#if defined(__MUSA_BUILD__)
    return !musa_gdn_mega_fused_enabled() && musa_gdn_split_v_mode() == 0;
#else
    return true;
#endif
}

static inline bool musa_gdn_fp16_fixed_rows_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("HERD_MUSA_GDN_FP16_FIXED");
        if (!value || (value[0] == '1' && value[1] == '\0')) return true;
        if (value[0] == '0' && value[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_FP16_FIXED='%s' "
                     "(expected 1|0); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}

static inline bool musa_gdn_fp16_fixed_rows_r8_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* value = std::getenv("HERD_MUSA_GDN_FP16_FIXED_R8");
        if (!value || !*value || (value[0] == '1' && value[1] == '\0')) return true;
        if (value[0] == '0' && value[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_FP16_FIXED_R8='%s' "
                     "(expected 0|1); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}

void leap_q4_gdn_raw_fp16_state_only_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    bool write_ph128) {
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_rN: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_raw_fp16_state_only_rN: heads must be positive");
    require_arg(rows >= 1, "leap_q4_gdn_raw_fp16_state_only_rN: rows must be positive");
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const SeqBatch empty_seqs{};
    const bool do_ph128 = write_ph128 && (out_xq != nullptr);
    if (musa_gdn_int8_state_env()) {
        if (!do_ph128 && out_xq != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true, 0, false, true><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        } else if (do_ph128) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, 0, true, true><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, 0, false, true><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, nullptr, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
        return;
    }
    if (!do_ph128 && out_xq != nullptr) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
            o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
    } else {
#if defined(__MUSA_BUILD__)
        const int lowreg_mode = musa_gdn_head32_lowreg_mode();
        if (lowreg_mode == 1 && rows == 2 && !do_ph128 && out_xq == nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_lowreg_r2_musa_kernel<<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
                o_norm, k_heads, v_heads, eps, output_sigmoid, snap_state, stride, sn_s);
            check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
            return;
        }
        if (lowreg_mode == 2 && rows == 2 && !do_ph128 && out_xq == nullptr &&
            v_heads <= kMaxSplitVHeads && rows <= kMaxSplitRows) {
            if (const GdnRs4Ws* ws = musa_gdn_rs4_ws(v_heads, rows, stream)) {
                const dim3 st_grid(static_cast<unsigned>(v_heads), 4u);
                const dim3 tl_grid(static_cast<unsigned>(v_heads), 2u);
                leap_q4_gdn_raw_fp16_head32_rs4_lowreg_r2_state_kernel<<<st_grid, 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, ws->o_raw, ws->o_sq_part,
                    k_heads, v_heads, eps, snap_state, stride, sn_s);
                leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<false><<<tl_grid, 128, 0, st>>>(
                    ws->o_raw, ws->o_sq_part, out, qkv_gate + conv_dim, qg_stride,
                    o_norm, nullptr, v_heads, rows, eps, output_sigmoid);
                check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
                return;
            }
        }
        if (musa_gdn_head32_rs4_enabled() && rows >= 1 && rows <= 4 &&
            v_heads <= kMaxSplitVHeads && rows <= kMaxSplitRows) {
            if (const GdnRs4Ws* ws = musa_gdn_rs4_ws(v_heads, rows, stream)) {
                const dim3 st_grid(static_cast<unsigned>(v_heads), 4u);
                const dim3 tl_grid(static_cast<unsigned>(v_heads), static_cast<unsigned>(rows));
                leap_q4_gdn_raw_fp16_head32_rs4_state_kernel<<<st_grid, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, ws->o_raw, ws->o_sq_part,
                    k_heads, v_heads, rows, eps, snap_state, stride, sn_s);
                if (do_ph128) {
                    leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<true><<<tl_grid, 128, 0, st>>>(
                        ws->o_raw, ws->o_sq_part, out, qkv_gate + conv_dim, qg_stride,
                        o_norm, out_xq, v_heads, rows, eps, output_sigmoid);
                } else {
                    leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<false><<<tl_grid, 128, 0, st>>>(
                        ws->o_raw, ws->o_sq_part, out, qkv_gate + conv_dim, qg_stride,
                        o_norm, nullptr, v_heads, rows, eps, output_sigmoid);
                }
                check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
                return;
            }
        }
#endif
#if defined(__MUSA_BUILD__)
        const bool park_args = musa_gdn_head32_park_args_enabled();
        const bool tid_fence = musa_gdn_head32_tid_fence_enabled();
#else
        const bool park_args = false;
        const bool tid_fence = false;
#endif
        auto launch_head32 = [&](auto count, auto ph128_tag) {
            constexpr int fixed_rows = decltype(count)::value;
            constexpr bool ph128 = decltype(ph128_tag)::value;
            void* xq = ph128 ? out_xq : nullptr;
            if (!park_args && !tid_fence) {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, fixed_rows, ph128, false, false, false><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                    o_norm, xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (park_args && !tid_fence) {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, fixed_rows, ph128, false, true, false><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                    o_norm, xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (!park_args && tid_fence) {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, fixed_rows, ph128, false, false, true><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                    o_norm, xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, fixed_rows, ph128, false, true, true><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                    o_norm, xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            }
        };
        auto launch_with_ph = [&](auto count) {
            if (do_ph128) launch_head32(count, std::true_type{});
            else launch_head32(count, std::false_type{});
        };
        if (rows >= 1 && rows <= 4 && musa_gdn_fp16_fixed_rows_enabled()) {
            if (rows == 1) launch_with_ph(std::integral_constant<int, 1>{});
            else if (rows == 2) launch_with_ph(std::integral_constant<int, 2>{});
            else if (rows == 3) launch_with_ph(std::integral_constant<int, 3>{});
            else launch_with_ph(std::integral_constant<int, 4>{});
        } else if (rows >= 5 && rows <= 8 && musa_gdn_fp16_fixed_rows_enabled() &&
                   musa_gdn_fp16_fixed_rows_r8_enabled()) {
            if (rows == 5) launch_with_ph(std::integral_constant<int, 5>{});
            else if (rows == 6) launch_with_ph(std::integral_constant<int, 6>{});
            else if (rows == 7) launch_with_ph(std::integral_constant<int, 7>{});
            else launch_with_ph(std::integral_constant<int, 8>{});
        } else {
            launch_with_ph(std::integral_constant<int, 0>{});
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
}

void leap_q4_gdn_raw_fp16_state_only_r1(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    bool write_ph128) {
    leap_q4_gdn_raw_fp16_state_only_rN(
        qkv_gate, qkv_tmp, alpha_tmp, beta_tmp, state_fp16, o_norm, out, out_xq,
        s_dim, v_heads, k_heads, 1, eps, stream, snap_state, stride, snaps, output_sigmoid, write_ph128);
}

void leap_q4_gdn_raw_fp16_state_only_hamax_r2(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* head_amax_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    if (s_dim != kHeadDim || rows != 2 || v_heads != 32 || !out || !head_amax_out) {
        throw std::invalid_argument("leap_q4_gdn_raw_fp16_state_only_hamax_r2: requires s_dim=128, v_heads=32, rows=2");
    }
    auto st = static_cast<hipStream_t>(stream);
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + v_heads * kHeadDim);
    const unsigned sn_s = snap_state ? snaps : 0u;
#if defined(__MUSA_BUILD__)
    const bool park_args = musa_gdn_head32_park_args_enabled();
    const bool tid_fence = musa_gdn_head32_tid_fence_enabled();
#else
    const bool park_args = false;
    const bool tid_fence = false;
#endif
    if (!park_args && !tid_fence) {
        leap_q4_gdn_raw_fp16_head32_512_hamax_r2_musa_kernel<false, false><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, head_amax_out, k_heads, v_heads, eps, output_sigmoid, snap_state, stride, sn_s);
    } else if (park_args && !tid_fence) {
        leap_q4_gdn_raw_fp16_head32_512_hamax_r2_musa_kernel<true, false><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, head_amax_out, k_heads, v_heads, eps, output_sigmoid, snap_state, stride, sn_s);
    } else if (!park_args && tid_fence) {
        leap_q4_gdn_raw_fp16_head32_512_hamax_r2_musa_kernel<false, true><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, head_amax_out, k_heads, v_heads, eps, output_sigmoid, snap_state, stride, sn_s);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_hamax_r2_musa_kernel<true, true><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, head_amax_out, k_heads, v_heads, eps, output_sigmoid, snap_state, stride, sn_s);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_hamax_r2");
}
#endif

#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_sibling_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    const unsigned req_mask = (rows == 3) ? 0x3u : ((rows == 4) ? 0x7u : 0u);
    if (s_dim != kHeadDim || req_mask == 0u || v_heads <= 0 || k_heads <= 0 ||
        !qkv_gate || !qkv_tmp || !alpha_tmp || !beta_tmp || !state_fp16 || !o_norm || !out ||
        !snap_state || (snaps & req_mask) != req_mask) {
        throw std::invalid_argument(
            "leap_q4_gdn_raw_fp16_state_only_sibling_rN: requires s_dim=128, rows in {3,4}, non-null snap_state with snaps covering bits 0..rows-2");
    }
    auto st = static_cast<hipStream_t>(stream);
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + v_heads * kHeadDim);
    if (rows == 3) {
        leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel<3><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, k_heads, v_heads, eps, output_sigmoid, snap_state, stride);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel<4><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, k_heads, v_heads, eps, output_sigmoid, snap_state, stride);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_sibling_rN");
}

void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* ss_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    int v_splits) {
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: heads must be positive");
    require_arg(rows >= 1 && rows <= 4, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: rows must be in 1..4");
    require_arg(ss_out != nullptr, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: ss_out must be non-null");
    require_arg(v_splits == 2 || v_splits == 4,
                "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: v_splits must be 2 or 4");
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const float* const z_ptr = qkv_gate ? (qkv_gate + conv_dim) : nullptr;
    const bool apply_gate = (z_ptr != nullptr && o_norm != nullptr);
    if (v_splits == 4) {
        if (apply_gate) {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 2><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 3><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 4><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 0><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            }
        } else {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 2><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 3><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 4><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 0><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            }
        }
    } else {
        if (apply_gate) {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 2><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 3><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 4><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 0><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            }
        } else {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 2><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 3><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 4><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 0><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            }
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN");
}
#if defined(__MUSA_BUILD__)

bool leap_q4_gdn_raw_fp16_state_only_vsplit2_256_r2(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* ss_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    (void)qkv_gate;
    (void)o_norm;
    (void)output_sigmoid;
    if (!musa_gdn_head32_vsplit2_256_enabled()) return false;
    if (s_dim != kHeadDim || rows != 2 || v_heads != 32 || k_heads <= 0 || (k_heads & (k_heads - 1)) != 0) return false;
    if (!qkv_tmp || !alpha_tmp || !beta_tmp || !state_fp16 || !out || !ss_out || !stream) return false;
    const std::uintptr_t ptr_mask = reinterpret_cast<std::uintptr_t>(qkv_tmp) |
                                    reinterpret_cast<std::uintptr_t>(alpha_tmp) |
                                    reinterpret_cast<std::uintptr_t>(beta_tmp) |
                                    reinterpret_cast<std::uintptr_t>(state_fp16) |
                                    reinterpret_cast<std::uintptr_t>(out) |
                                    reinterpret_cast<std::uintptr_t>(ss_out);
    if ((ptr_mask & 15u) != 0u) return false;
    if (snap_state && ((reinterpret_cast<std::uintptr_t>(snap_state) & 15u) != 0u ||
                       (stride % (sizeof(float4) / sizeof(float))) != 0u)) return false;

    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    leap_q4_gdn_raw_fp16_head32_vsplit2_256_r2_kernel<<<unsigned(v_heads * 2), 256, 0, st>>>(
        qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, k_heads, v_heads,
        eps, snap_state, stride, sn_s);
    return hipGetLastError() == hipSuccess;
}

void leap_q4_gdn_raw_fp16_state_only_staged_r2(
    const float* qkv, const float* decay, const float* share, float* state,
    float* raw, float* squares, int k_heads, float eps, void* stream,
    float* snap_state, std::size_t snap_stride, unsigned snaps) {
    // Eligibility is checked before dispatch. Never replay a state update
    // on a second path if the launch reports an error.
    leap_q4_gdn_raw_fp16_head32_staged_r2_kernel<<<64, 256, 0, as_stream(stream)>>>(
        qkv, decay, share, state, raw, squares, k_heads, eps, snap_state, snap_stride, snaps);
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_staged_r2");
}
#endif
#endif

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    bool output_sigmoid,
    void* out_q8,
    bool write_ph128,
    const std::uint8_t* d_parity) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_q4_gdn_raw_fp16_step_seqs_fused: requires dim == 128");
    require_arg(seqs.n >= 1 && seqs.n <= SeqBatch::kMax,
                "leap_q4_gdn_raw_fp16_step_seqs_fused: 1 to 32 sequences");
    require_arg(n_head > 0 && k_heads > 0,
                "leap_q4_gdn_raw_fp16_step_seqs_fused: n_head and k_heads must be positive");
    const int v_heads = n_head;
    const int conv_heads = 2 * k_heads + v_heads;
    const std::size_t conv_dim = std::size_t(conv_heads) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
#if defined(__MUSA_BUILD__)
    const int split_mode = musa_gdn_split_v_mode();
    require_arg(!write_ph128 || (out_q8 != nullptr && split_mode == 0 && seqs.n <= 8 &&
                                 !(seqs.n == 1 && seqs.rows[0] == 1)),
                "leap_q4_gdn_raw_fp16_step_seqs_fused: write_ph128 requires non-null out_q8, "
                "split_mode == 0, seqs.n <= 8, and multi-row/seq batch");
    require_arg(d_parity == nullptr || (split_mode == 0 && seqs.n <= 8 &&
                                        !(seqs.n == 1 && seqs.rows[0] == 1)),
                "leap_q4_gdn_raw_fp16_step_seqs_fused: d_parity requires split_mode == 0, "
                "seqs.n <= 8, and multi-row/seq batch");
#else
    require_arg(!write_ph128 && d_parity == nullptr,
                "leap_q4_gdn_raw_fp16_step_seqs_fused: write_ph128/d_parity are MUSA-only");
#endif

    SeqConvBatch conv_batch{};
    for (int i = 0; i < seqs.n; ++i) {
        conv_batch.past[i] = past[i];
        conv_batch.snap[i] = past_snap ? past_snap[i] : nullptr;
    }

    if (seqs.n == 1 && seqs.rows[0] == 1) {
        const std::size_t row0 = static_cast<std::size_t>(seqs.first[0]);
        const float* qg0 = qkv_gate + row0 * qg_stride;
        const float* ba0 = beta_alpha + row0 * (2 * std::size_t(v_heads));
        const float* z0 = z + row0 * qg_stride;
        float* out0 = out + row0 * d_inner;
        auto* q8_0 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
        const unsigned sn_p = conv_batch.snap[0] ? 1u : 0u;
        const unsigned sn_s = seqs.snap[0] ? 1u : 0u;
        const bool int8_state = musa_gdn_int8_state_env();
#if defined(__MUSA_BUILD__)
        if (!int8_state && musa_gdn_mega_fused_enabled() &&
            v_heads >= 16 && (v_heads % k_heads) == 0 && k_heads <= 64) {
            if (std::uint32_t* pair_bar = musa_gdn_pair_barrier(k_heads, stream)) {
                leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel<false><<<v_heads, 512, 0, st>>>(
                    qg0, ba0, conv_w, conv_batch.past[0], dt, a, seqs.state[0], o_norm, out0, q8_0,
                    k_heads, v_heads, 1, norm_eps, output_sigmoid,
                    conv_batch.snap[0], seqs.snap[0], 0u, sn_p, sn_s, pair_bar);
                check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_step_seqs_fused");
                return;
            }
        }
        if (!int8_state && split_mode > 0 && musa_gdn_split_mega_enabled() &&
            v_heads >= 16 && v_heads <= kMaxSplitVHeads &&
            (v_heads % k_heads) == 0 && k_heads <= kMaxSplitKHeads) {
            if (const GdnSplitWs* ws = musa_gdn_split_ws(v_heads, k_heads, stream)) {
                launch_musa_gdn_splitv_mega(
                    split_mode, qg0, ba0, conv_w, conv_batch.past[0], dt, a, seqs.state[0], o_norm, out0, q8_0,
                    k_heads, v_heads, 1, norm_eps, output_sigmoid,
                    conv_batch.snap[0], seqs.snap[0], 0u, sn_p, sn_s, ws, st);
                check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_step_seqs_fused");
                return;
            }
        }
#endif
        const SeqBatch empty_seqs{};
        leap_q4_conv_l2_gates_shfl_musa_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qg0, ba0, conv_w, conv_batch.past[0], qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, norm_eps, conv_batch.snap[0], 0u, sn_p, nullptr, 0);
#if defined(__MUSA_BUILD__)
        if (!int8_state && split_mode > 0 && v_heads <= kMaxSplitVHeads) {
            const GdnSplitWs* ws = (split_mode >= 2) ? musa_gdn_split_ws(v_heads, k_heads, stream) : nullptr;
            launch_musa_gdn_splitv(
                split_mode, qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], empty_seqs,
                out0, z0, qg_stride, o_norm, q8_0,
                k_heads, v_heads, 1, norm_eps, output_sigmoid, seqs.snap[0], 0u, sn_s, ws, st);
        } else
#endif
        if (int8_state) {
            if (q8_0 != nullptr) {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true, 0, false, true><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], empty_seqs, out0, z0, qg_stride,
                    o_norm, q8_0, k_heads, v_heads, 1, norm_eps, output_sigmoid, seqs.snap[0], 0u, sn_s);
            } else {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false, 0, false, true><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], empty_seqs, out0, z0, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, 1, norm_eps, output_sigmoid, seqs.snap[0], 0u, sn_s);
            }
        } else {
            if (q8_0 != nullptr) {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], empty_seqs, out0, z0, qg_stride,
                    o_norm, q8_0, k_heads, v_heads, 1, norm_eps, output_sigmoid, seqs.snap[0], 0u, sn_s);
            } else {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], empty_seqs, out0, z0, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, 1, norm_eps, output_sigmoid, seqs.snap[0], 0u, sn_s);
            }
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_step_seqs_fused");
        return;
    }

    const dim3 conv_grid(static_cast<unsigned>(conv_heads), static_cast<unsigned>(seqs.n));
    const bool use_seqs4 = (seqs.n <= 4);
    const bool use_seqs8 = (!use_seqs4 && seqs.n <= 8);
#if defined(__MUSA_BUILD__)
    const bool seqs8_inline_l2 = (split_mode == 0) && musa_gdn_seqs8_inline_l2_enabled();
    const bool seqs8_zero_shfl = musa_gdn_seqs8_zero_shfl_enabled();
#else
    const bool seqs8_inline_l2 = false;
    const bool seqs8_zero_shfl = false;
#endif
    const SeqBatch4 seqs4 = use_seqs4 ? pack_seq_batch4(seqs) : SeqBatch4{};
    const SeqBatch8 seqs8 = use_seqs8 ? pack_seq_batch8(seqs) : SeqBatch8{};
    static const bool prof_step = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_PROFILE_GDN_STEP");
        return v && v[0] == '1';
    }();
    static int prof_step_cnt = 0;
    bool do_pstep = false;
    cudaEvent_t pev0 = nullptr, pev1 = nullptr, pev2 = nullptr;
    if (prof_step) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone &&
            prof_step_cnt++ < 34) {
            do_pstep = true;
            (void)cudaEventCreate(&pev0);
            (void)cudaEventCreate(&pev1);
            (void)cudaEventCreate(&pev2);
            (void)cudaEventRecord(pev0, st);
        }
    }
    if (use_seqs4) {
        const SeqConvBatch4 conv4 = pack_seq_conv_batch4(conv_batch, seqs.n);
        if (d_parity != nullptr) {
            leap_q4_conv_norm_gates_seqs4_dparity_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv4, seqs4, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        } else {
            leap_q4_conv_norm_gates_seqs4_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv4, seqs4, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        }
    } else if (use_seqs8) {
        const SeqConvBatch8 conv8 = pack_seq_conv_batch8(conv_batch, seqs.n);
        if (d_parity != nullptr) {
            if (seqs8_inline_l2) {
                leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, v_heads, k_heads, norm_eps);
            } else {
                leap_q4_conv_norm_gates_seqs8_dparity_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, v_heads, k_heads, norm_eps);
            }
        } else {
            if (seqs8_inline_l2) {
                leap_q4_conv_norm_gates_seqs8_nol2_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, v_heads, k_heads, norm_eps);
            } else {
                leap_q4_conv_norm_gates_seqs8_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                    qkv_gate, beta_alpha, conv_w, conv8, seqs8, qkv_tmp, alpha_tmp, beta_tmp,
                    dt, a, v_heads, k_heads, norm_eps);
            }
        }
    } else {
        leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, v_heads, k_heads, norm_eps, 0);
    }
    if (do_pstep) cudaEventRecord(pev1, st);
    const bool int8_state_seqs = musa_gdn_int8_state_env();
#if defined(__MUSA_BUILD__)
    if (!int8_state_seqs && split_mode > 0) {
        bool has_snap = false;
        for (int i = 0; i < seqs.n; ++i) {
            if (seqs.snap[i] != nullptr) {
                has_snap = true;
                break;
            }
        }
        const dim3 seq_grid(static_cast<unsigned>(v_heads), static_cast<unsigned>(seqs.n));
        if (out_q8 != nullptr) {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, true, true><<<seq_grid, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                    k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, true, false><<<seq_grid, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                    k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
            }
        } else {
            if (has_snap) {
                leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, true><<<seq_grid, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                    k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
            } else {
                leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, false><<<seq_grid, 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                    k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
            }
        }
    } else
#endif
    if (int8_state_seqs) {
        if (use_seqs4) {
#if defined(__MUSA_BUILD__)
            if (d_parity != nullptr) {
                if (write_ph128) {
                    leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, true, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else if (out_q8 != nullptr) {
                    leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, false, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            } else if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, false, true, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
#else
            if (out_q8 != nullptr) {
#endif
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, false, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, false, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        } else {
            for (int base = 0; base < seqs.n; base += 8) {
                const int cnt = (seqs.n - base < 8) ? (seqs.n - base) : 8;
                const SeqBatch8 chunk = pack_seq_batch8_range(seqs, base, cnt);
                if (out_q8 != nullptr) {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, false, false, true><<<dim3(v_heads, cnt), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, chunk, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, false, false, true><<<dim3(v_heads, cnt), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, chunk, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            }
        }
    } else if (use_seqs4) {
#if defined(__MUSA_BUILD__)
        if (d_parity != nullptr) {
            if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        } else if (write_ph128) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
        } else if (out_q8 != nullptr) {
#else
        if (out_q8 != nullptr) {
#endif
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
        }
    } else if (use_seqs8) {
        if (d_parity != nullptr) {
            if (write_ph128) {
                if (seqs8_inline_l2) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else if (!seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
                }
            } else if (out_q8 != nullptr) {
                if (seqs8_inline_l2) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else if (!seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            } else {
                if (seqs8_inline_l2) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                } else if (!seqs8_zero_shfl) {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                        qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                        o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
                }
            }
        } else if (write_ph128) {
            if (seqs8_inline_l2) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (!seqs8_zero_shfl) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            }
        } else if (out_q8 != nullptr) {
            if (seqs8_inline_l2) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else if (!seqs8_zero_shfl) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        } else {
            if (seqs8_inline_l2) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            } else if (!seqs8_zero_shfl) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
    } else {
#if defined(__MUSA_BUILD__)
        // Wave X44: seqs.n > 8 chunked via the zero-dynamic-index seqs8 kernel (<=8/chunk,
        // same <true,false> body params as the retired 32-slot fallback). Each chunk keeps
        // its own ph128_first/total_rows semantics: per-seq blocks index by their absolute
        // `first` inside the body, only the out_q8 header totals stay per-launch (rows here
        // is the fused-step total, identical across chunks).
        for (int base = 0; base < seqs.n; base += 8) {
            const int cnt = (seqs.n - base < 8) ? (seqs.n - base) : 8;
            const SeqBatch8 chunk = pack_seq_batch8_range(seqs, base, cnt);
            if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, cnt), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, chunk, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(v_heads, cnt), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, chunk, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
#else
        if (out_q8 != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        }
#endif
    }
    if (do_pstep) {
        cudaEventRecord(pev2, st);
        cudaEventSynchronize(pev2);
        float t_tot = 0.0f, t_conv = 0.0f, t_state = 0.0f;
        (void)cudaEventElapsedTime(&t_tot, pev0, pev2);
        (void)cudaEventElapsedTime(&t_conv, pev0, pev1);
        (void)cudaEventElapsedTime(&t_state, pev1, pev2);
        std::fprintf(stderr,
                     "[herd-prof-gdn-step] seqs=%d rows=%d dparity=%d inline_l2=%d zero_shfl=%d: "
                     "tot=%.3fms (conv=%.3fms state=%.3fms)\n",
                     seqs.n, rows, d_parity != nullptr ? 1 : 0,
                     seqs8_inline_l2 ? 1 : 0, seqs8_zero_shfl ? 1 : 0,
                     t_tot, t_conv, t_state);
        (void)cudaEventDestroy(pev0);
        (void)cudaEventDestroy(pev1);
        (void)cudaEventDestroy(pev2);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_step_seqs_fused");
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave X65 D2: Fail-closed opt-in toggle enabling rows in {2, 3, 4} d_parity ping-pong snaps.
// Default OFF (0). Invalid values abort immediately instead of silently guessing.
static inline bool musa_gdn_r34_snaps_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* value = std::getenv("HERD_MUSA_GDN_R34_SNAPS");
        if (!value || !*value || (value[0] == '0' && value[1] == '\0')) return false;
        if (value[0] == '1' && value[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_R34_SNAPS='%s' "
                     "(expected 0|1); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}

static inline bool musa_gdn_seqs4_fixed2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* value = std::getenv("HERD_MUSA_GDN_SEQS4_FIXED2");
        if (!value || !*value || (value[0] == '0' && value[1] == '\0')) return false;
        if (value[0] == '1' && value[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_SEQS4_FIXED2='%s' "
                     "(expected 0|1); refusing to guess\n",
                     value);
        std::abort();
    }();
    return enabled;
}

static inline bool musa_gdn_seqs4_all_rows2(const SeqBatch& seqs) noexcept {
    if (seqs.n <= 0) return false;
    for (int s = 0; s < seqs.n; ++s) {
        if (seqs.rows[s] != 2) return false;
    }
    return true;
}

static inline int musa_gdn_seqs4_all_same_rows_234(const SeqBatch& seqs) noexcept {
    if (seqs.n <= 0) return 0;
    const int r = seqs.rows[0];
    if (r != 2 && r != 3 && r != 4) return 0;
    for (int s = 1; s < seqs.n; ++s) {
        if (seqs.rows[s] != r) return 0;
    }
    return r;
}

void leap_q4_gdn_raw_fp16_state_only_seqs4(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128) {
    if (rows <= 0 || seqs.n <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_seqs4: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0 && seqs.n <= 4,
                "leap_q4_gdn_raw_fp16_state_only_seqs4: requires 1 <= seqs.n <= 4");
    const std::size_t conv_dim = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
    const SeqBatch4 seqs4 = pack_seq_batch4(seqs);
    const int seqs4_fixed_r = musa_gdn_seqs4_fixed2_enabled() ? musa_gdn_seqs4_all_same_rows_234(seqs) : 0;
    if (musa_gdn_int8_state_env()) {
        if (write_ph128) {
            require_arg(out_xq != nullptr,
                        "leap_q4_gdn_raw_fp16_state_only_seqs4: write_ph128 requires non-null out_xq");
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (out_xq != nullptr) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4");
        return;
    }
    if (write_ph128) {
        require_arg(out_xq != nullptr,
                    "leap_q4_gdn_raw_fp16_state_only_seqs4: write_ph128 requires non-null out_xq");
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    } else if (out_xq != nullptr) {
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        }
    } else {
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4");
}

void leap_q4_gdn_raw_fp16_state_only_seqs8(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128) {
    if (rows <= 0 || seqs.n <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_seqs8: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0 && seqs.n <= 8,
                "leap_q4_gdn_raw_fp16_state_only_seqs8: requires 1 <= seqs.n <= 8");
    const std::size_t conv_dim = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
    const SeqBatch8 seqs8 = pack_seq_batch8(seqs);
    if (musa_gdn_int8_state_env()) {
        if (write_ph128) {
            require_arg(out_xq != nullptr,
                        "leap_q4_gdn_raw_fp16_state_only_seqs8: write_ph128 requires non-null out_xq");
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (out_xq != nullptr) {
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs8");
        return;
    }
    if (write_ph128) {
        require_arg(out_xq != nullptr,
                    "leap_q4_gdn_raw_fp16_state_only_seqs8: write_ph128 requires non-null out_xq");
        leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
            o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
    } else if (out_xq != nullptr) {
        leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
            o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
    } else {
        leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
            o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs8");
}
#endif

#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128) {
    if (rows <= 0 || seqs.n <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0 && seqs.n <= 4,
                "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: requires 1 <= seqs.n <= 4");
    const std::size_t conv_dim = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
    const SeqBatch4 seqs4 = pack_seq_batch4(seqs);
    const int seqs4_fixed_r = musa_gdn_seqs4_fixed2_enabled() ? musa_gdn_seqs4_all_same_rows_234(seqs) : 0;
    const bool r34_snaps = musa_gdn_r34_snaps_enabled();
    const int split_v_2k = musa_gdn_split_v_2k_mode();
    if ((split_v_2k == 2 || split_v_2k == 4) && !musa_gdn_int8_state_env() &&
        rows <= kMaxSplitRows && v_heads <= kMaxSplitVHeads && k_heads <= kMaxSplitKHeads) {
        const GdnSplitWs* ws = musa_gdn_split_ws(v_heads, k_heads, stream);
        if (ws != nullptr && ws->head_red != nullptr && ws->o_scratch != nullptr) {
            if (split_v_2k == 2) {
                leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel<2><<<dim3(v_heads * 2, seqs.n), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity,
                    ws->head_red, ws->o_scratch, k_heads, v_heads, eps);
                if (write_ph128) {
                    require_arg(out_xq != nullptr,
                                "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, false, true><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        nullptr, out_xq, v_heads, rows, eps, output_sigmoid);
                } else if (out_xq != nullptr) {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, true, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, out_xq, v_heads, rows, eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, false, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, nullptr, v_heads, rows, eps, output_sigmoid);
                }
            } else {
                leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel<4><<<dim3(v_heads * 4, seqs.n), 128, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity,
                    ws->head_red, ws->o_scratch, k_heads, v_heads, eps);
                if (write_ph128) {
                    require_arg(out_xq != nullptr,
                                "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, false, true><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        nullptr, out_xq, v_heads, rows, eps, output_sigmoid);
                } else if (out_xq != nullptr) {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, true, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, out_xq, v_heads, rows, eps, output_sigmoid);
                } else {
                    leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, false, false><<<dim3(v_heads, rows), 128, 0, st>>>(
                        ws->head_red, ws->o_scratch, z, qg_stride, o_norm,
                        out, nullptr, v_heads, rows, eps, output_sigmoid);
                }
            }
            check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(splitv_2k)");
            return;
        }
    }
    if (musa_gdn_int8_state_env()) {
        if (write_ph128) {
            require_arg(out_xq != nullptr,
                        "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (out_xq != nullptr) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 0, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity");
        return;
    }
    if (r34_snaps) {
        if (write_ph128) {
            require_arg(out_xq != nullptr,
                        "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
            if (seqs4_fixed_r == 2) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 2, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 3) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 3, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 4) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 4, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 0, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            }
        } else if (out_xq != nullptr) {
            if (seqs4_fixed_r == 2) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 2, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 3) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 3, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 4) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 4, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 0, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            }
        } else {
            if (seqs4_fixed_r == 2) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 2, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 3) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 3, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else if (seqs4_fixed_r == 4) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 4, true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 0, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows, 0u);
            }
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(r34_snaps)");
        return;
    }
    if (write_ph128) {
        require_arg(out_xq != nullptr,
                    "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    } else if (out_xq != nullptr) {
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    } else {
        if (seqs4_fixed_r == 2) {
            if (musa_gdn_head32_pred_o_0shfl_enabled()) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 2, true, false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
            }
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity");
}

void leap_q4_ple_conv_res_seqs4_dparity(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    void* stream) {
    if (seqs.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    require_arg(seqs.n >= 1 && seqs.n <= 4 && hlen > 0 && hlen <= 16,
                "leap_q4_ple_conv_res_seqs4_dparity: requires 1 <= seqs.n <= 4 and hist_len in 1..16");
    const SeqBatch4 seqs4 = pack_seq_batch4(seqs);
    leap_q4_ple_conv_res_seqs4_dparity_musa_kernel<<<dim3(grid_div(channels, 256), unsigned(seqs.n)), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, seqs4, d_parity, hidden, channels, conv_k, dil);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_seqs4_dparity");
}

void leap_q4_ple_conv_res_seqs8_dparity(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    void* stream) {
    if (seqs.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    require_arg(seqs.n >= 1 && seqs.n <= 8 && hlen > 0 && hlen <= 16,
                "leap_q4_ple_conv_res_seqs8_dparity: requires 1 <= seqs.n <= 8 and hist_len in 1..16");
    const SeqBatch8 seqs8 = pack_seq_batch8(seqs);
    leap_q4_ple_conv_res_seqs8_dparity_musa_kernel<<<dim3(grid_div(channels, 256), unsigned(seqs.n)), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, seqs8, d_parity, hidden, channels, conv_k, dil);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_seqs8_dparity");
}

void leap_q4_ple_conv_res_bar_safe(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    float* hist,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    int rows,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps) {
    if (rows <= 0 || channels <= 0) return;
    require_arg(conv_k == 4 && dil == 3,
                "leap_q4_ple_conv_res_bar_safe: requires conv_k == 4 and dil == 3");
    leap_q4_ple_conv_res_bar_safe_kernel<<<grid_div(channels, 256), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, hist, hidden, channels, rows, snap, stride, snaps);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_bar_safe");
}

void leap_q4_ple_conv_res_sibling_bar_safe(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    float* hist,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    int rows,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps) {
    if (rows <= 0 || channels <= 0) return;
    const unsigned req_mask = (rows == 3) ? 0x3u : ((rows == 4) ? 0x7u : 0u);
    require_arg(conv_k == 4 && dil == 3 && req_mask != 0u &&
                snap != nullptr && (snaps & req_mask) == req_mask,
                "leap_q4_ple_conv_res_sibling_bar_safe: requires conv_k == 4, dil == 3, rows in {3, 4}, non-null snap with snaps covering bits 0..rows-2");
    leap_q4_ple_conv_res_sibling_bar_safe_kernel<<<grid_div(channels, 256), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, hist, hidden, channels, rows, snap, stride);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_sibling_bar_safe");
}
#endif

void leap_gdn_raw_fp16_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* state_fp16,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    void* out_q8) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_raw_fp16_step: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_gdn_raw_fp16_step: heads must be positive");
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const unsigned sn = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const SeqBatch empty_seqs{};
#if defined(__MUSA_BUILD__)
    if (musa_gdn_mega_fused_enabled()) {
        (void)musa_gdn_pair_barrier(k_heads, stream);
    }
#endif

    leap_gdn_norm_kernel<true><<<static_cast<unsigned>(rows * k_heads), kHeadDim, 0, st>>>(
        qkv, k_heads, row_n, eps, alpha, beta, dt, a, v_heads);
    const bool int8_state = musa_gdn_int8_state_env();
#if defined(__MUSA_BUILD__)
    const int split_mode = musa_gdn_split_v_mode();
    if (!int8_state && split_mode > 0 && v_heads <= kMaxSplitVHeads) {
        const GdnSplitWs* ws = (split_mode >= 2 && rows <= kMaxSplitRows)
            ? musa_gdn_split_ws(v_heads, k_heads, stream) : nullptr;
        launch_musa_gdn_splitv(
            split_mode, qkv, alpha, beta, state_fp16, empty_seqs,
            out, z, d_inner, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn, ws, st);
    } else
#endif
    if (int8_state) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true, 0, false, true><<<v_heads, 512, 0, st>>>(
            qkv, alpha, beta, state_fp16, empty_seqs, out, z, d_inner, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false><<<v_heads, 512, 0, st>>>(
            qkv, alpha, beta, state_fp16, empty_seqs, out, z, d_inner, o_norm, out_q8,
            k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn);
    }
    check_hip(hipGetLastError(), "leap_gdn_raw_fp16_step");
}
#endif

bool leap_gdn_stream_is_capturing(void* stream) {
    if (!stream) return false;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(as_stream(stream), &cap), "leap_gdn capture query");
    return cap != hipStreamCaptureStatusNone;
}

float* leap_gdn_fp32_scratch_acquire(int v_heads, int dim, void* stream) {
    require_arg(v_heads > 0 && dim == kHeadDim, "leap_gdn_fp32_scratch_acquire: invalid geometry");
    const std::uintptr_t self = reinterpret_cast<std::uintptr_t>(pthread_self());
    // An atomic spinlock that cannot tell a recursive acquire from a concurrent one
    // self-deadlocks; record the owner so a re-entrant acquire fails closed instead.
    if (g_fp32_scratch_owner.load(std::memory_order_relaxed) == self) {
        std::fprintf(stderr, "leapquant: recursive fp32 scratch acquire on one thread (bug)\n");
        std::abort();
    }
    while (g_fp32_scratch_lock.exchange(true, std::memory_order_acquire)) {
        if (g_fp32_scratch_owner.load(std::memory_order_relaxed) == self) {
            std::fprintf(stderr, "leapquant: recursive fp32 scratch acquire would self-deadlock\n");
            std::abort();
        }
    }
    g_fp32_scratch_owner.store(self, std::memory_order_release);
    // Reserve the fixed WY tail up front: a later graph may pin the base
    // address while using only the FP32 matrix for gdn_block_pass.
    const std::size_t bytes = static_cast<std::size_t>(v_heads) * (kFp32HeadBytes + kWyChunks * sizeof(WyChunk));
    const bool capturing = leap_gdn_stream_is_capturing(stream);
    if ((capturing && (!g_fp32_scratch_buf || bytes > g_fp32_scratch_bytes ||
                       stream != g_fp32_scratch_last_stream)) ||
        (g_fp32_scratch_pinned_by_graph &&
         (bytes > g_fp32_scratch_bytes || stream != g_fp32_scratch_last_stream))) {
        std::fprintf(stderr, "leapquant: graph-pinned fp32 scratch cannot be reallocated or moved to another stream\n");
        std::abort();
    }
    if (capturing) g_fp32_scratch_pinned_by_graph = true;
    if (g_fp32_scratch_last_stream &&
        (g_fp32_scratch_last_stream != stream || bytes > g_fp32_scratch_bytes)) {
        check_hip(hipStreamSynchronize(as_stream(g_fp32_scratch_last_stream)),
                  "leap_gdn_fp32_scratch handoff sync");
        g_fp32_scratch_last_stream = nullptr;
    }
    if (g_fp32_scratch_bytes < bytes) {
        if (g_fp32_scratch_buf != nullptr) {
            check_hip(hipFree(g_fp32_scratch_buf), "leap_gdn_fp32_scratch free");
            g_fp32_scratch_buf = nullptr;
            g_fp32_scratch_bytes = 0;
        }
        check_hip(hipMalloc(&g_fp32_scratch_buf, bytes), "leap_gdn_fp32_scratch alloc");
        g_fp32_scratch_bytes = bytes;
    }
    return g_fp32_scratch_buf;
}

void leap_gdn_fp32_scratch_release(void* stream) {
    const std::uintptr_t self = reinterpret_cast<std::uintptr_t>(pthread_self());
    if (g_fp32_scratch_owner.load(std::memory_order_relaxed) != self) {
        std::fprintf(stderr, "leapquant: fp32 scratch release without a matching acquire\n");
        std::abort();
    }
    if (stream == nullptr) {
        check_hip(hipStreamSynchronize(nullptr), "leap_gdn_fp32_scratch default stream sync");
    }
    g_fp32_scratch_last_stream = stream;
    g_fp32_scratch_owner.store(0, std::memory_order_release);
    g_fp32_scratch_lock.store(false, std::memory_order_release);
}

void leap_gdn_prefill_fp32(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                           float* state, const float* z, const float* o_norm, float* out,
                          int heads, int keys, int rows, float eps, void* stream, void* workspace,
                          bool output_sigmoid) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_kernel<<<grid_div(gates, 256), 256, 0, st>>>(alpha, beta, dt, a, heads, gates);
    auto* coeff = static_cast<WyChunk*>(workspace);
    for (int first = 0; first < rows;) {
        const int count = std::min(rows - first, kWyRows * kWyChunks);
        const float* x = qkv + first * row_n;
        const float* dc = alpha + std::size_t(first) * heads;
        const float* sh = beta + std::size_t(first) * heads;
        float* o = out + std::size_t(first) * heads * kHeadDim;
        leap_wy_coefficients<<<dim3(keys, grid_div(count, kWyRows), 3), kWyGramThreads, 0, st>>>(
            x, dc, sh, coeff, count, heads, keys);
        const dim3 grid(heads, kHeadDim / kWyValues);
        if (count % kWyRows == 0)
            leap_wy_state<true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        else
            leap_wy_state<false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        first += count;
    }
    leap_gdn_out_kernel<<<rows * heads, kHeadDim, 0, st>>>(out, z, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_prefill_fp32");
}

void leap_gdn_prefill_raw_fp16(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                               float* raw_fp16_state, float* fp32_state_scratch,
                               const float* z, const float* o_norm, float* out,
                               int heads, int keys, int rows, float eps, void* stream, void* workspace,
                               bool output_sigmoid) {
    if (rows <= 0) return;
    static_assert(kRawFp16HeadFloats * sizeof(float) == std::size_t(kHeadDim) * kHeadDim * sizeof(__half),
                  "raw_fp16 state layout must match [D][D] half per head");
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_kernel<<<grid_div(gates, 256), 256, 0, st>>>(alpha, beta, dt, a, heads, gates);
    auto* coeff = static_cast<WyChunk*>(workspace);
    for (int first = 0; first < rows;) {
        const int count = std::min(rows - first, kWyRows * kWyChunks);
        const float* x = qkv + first * row_n;
        const float* dc = alpha + std::size_t(first) * heads;
        const float* sh = beta + std::size_t(first) * heads;
        float* o = out + std::size_t(first) * heads * kHeadDim;
        leap_wy_coefficients<<<dim3(keys, grid_div(count, kWyRows), 3), kWyGramThreads, 0, st>>>(
            x, dc, sh, coeff, count, heads, keys);
        const dim3 grid(heads, kHeadDim / kWyValues);
        const bool is_full = (count % kWyRows == 0);
        const bool is_first = (first == 0);
        const bool is_last = (first + count >= rows);
        if (is_first && is_last) {
            if (is_full)
                leap_wy_state<true, true, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, true, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        } else if (is_first) {
            if (is_full)
                leap_wy_state<true, true, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, true, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        } else if (is_last) {
            if (is_full)
                leap_wy_state<true, false, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, false, true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        } else {
            if (is_full)
                leap_wy_state<true, false, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
            else
                leap_wy_state<false, false, false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, fp32_state_scratch, o, count, heads, keys, raw_fp16_state);
        }
        first += count;
    }
    leap_gdn_out_kernel<<<rows * heads, kHeadDim, 0, st>>>(out, z, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_prefill_raw_fp16");
}

std::size_t leap_gdn_prefill_workspace_bytes(int heads) {
    return std::size_t(heads) * kWyChunks * sizeof(WyChunk);
}

std::size_t leap_gdn_prefill_state_workspace_bytes(int heads) {
    return static_cast<std::size_t>(heads) * (kFp32HeadBytes + kWyChunks * sizeof(WyChunk));
}

void* leap_gdn_alloc_prefill_workspace(int heads) {
    require_arg(heads > 0, "leap_gdn_alloc_prefill_workspace: heads must be positive");
    void* ptr = nullptr;
    check_hip(hipMalloc(&ptr, leap_gdn_prefill_state_workspace_bytes(heads)), "leap_gdn_alloc_prefill_workspace");
    return ptr;
}

void leap_gdn_free_prefill_workspace(void* ptr) noexcept {
    if (ptr) (void)hipFree(ptr);
}

void leap_gdn_prefill_with_workspace(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                                     float* compact, const float* z, const float* o_norm, float* out,
                                     int heads, int keys, int rows, float eps, void* stream, const Config& cfg,
                                     void* state_and_workspace, std::size_t bytes) {
    if (rows <= 0) return;
    require_arg(state_and_workspace && bytes >= leap_gdn_prefill_state_workspace_bytes(heads),
                "leap_gdn_prefill_with_workspace: insufficient workspace");
    auto* state = static_cast<float*>(state_and_workspace);
    leap_gdn_materialize(compact, state, heads, kHeadDim, stream);
    leap_gdn_prefill_fp32(qkv, alpha, beta, dt, a, state, z, o_norm, out, heads, keys, rows, eps,
                         stream, state + std::size_t(heads) * kFp32HeadFloats, cfg.output_sigmoid);
    leap_gdn_upgrade_from_fp32(state, compact, heads, kHeadDim, cfg, stream);
}

void leap_gdn_prefill(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                      float* compact, const float* z, const float* o_norm, float* out,
                      int heads, int keys, int rows, float eps, void* stream, const Config& cfg) {
    if (rows <= 0) return;
    float* state = leap_gdn_fp32_scratch_acquire(heads, kHeadDim, stream);
    leap_gdn_prefill_with_workspace(qkv, alpha, beta, dt, a, compact, z, o_norm, out,
                                    heads, keys, rows, eps, stream, cfg,
                                    state, leap_gdn_prefill_state_workspace_bytes(heads));
    leap_gdn_fp32_scratch_release(stream);
}

void leap_gdn_d2h_async(void* dst_host, const void* src_dev, std::size_t bytes, void* stream) {
    if (bytes == 0) return;
    check_hip(hipMemcpyAsync(dst_host, src_dev, bytes, hipMemcpyDeviceToHost, as_stream(stream)),
              "leap_gdn_d2h_async");
}

void leap_gdn_stream_sync(void* stream) {
    const hipStream_t st = as_stream(stream);
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (st != nullptr) {
        check_hip(hipStreamIsCapturing(st, &cap), "leap_gdn_stream_sync capture query");
    }
    if (st != nullptr && cap != hipStreamCaptureStatusNone) {
        std::fprintf(stderr, "leapquant: save-layer sync requested while capturing a stream\n");
        std::abort();
    }
    check_hip(hipStreamSynchronize(st), "leap_gdn_stream_sync");
}


__global__ void leap_gdn_conv4_silu_strided_rows_kernel(const float* __restrict__ x, int x_stride,
                                                        const float* __restrict__ state,
                                                        const float* __restrict__ w,
                                                        float* __restrict__ out,
                                                        int channels, int row0) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int row = row0 + blockIdx.y;
    const float* wc = w + 4 * std::size_t(c);
    const float* st = state + std::size_t(c) * 3;
    auto in = [&](int r) { return r >= 0 ? x[std::size_t(r) * x_stride + c] : st[3 + r]; };
    const float s0 = in(row - 3), s1 = in(row - 2), s2 = in(row - 1), v = x[std::size_t(row) * x_stride + c];
    const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
    out[std::size_t(row) * channels + c] = y * dev_sigmoid(y);
}

__global__ void leap_gdn_conv4_silu_strided_state_kernel(const float* __restrict__ x, int x_stride,
                                                         float* __restrict__ state,
                                                         int channels, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = state + std::size_t(c) * 3;
    float old0 = st[0], old1 = st[1], old2 = st[2];
    auto in = [&](int r) {
        if (r >= 0) return x[std::size_t(r) * x_stride + c];
        if (r == -3) return old0;
        if (r == -2) return old1;
        return old2;
    };
    st[0] = in(rows - 3);
    st[1] = in(rows - 2);
    st[2] = in(rows - 1);
}

__global__ void leap_gdn_gates_strided_kernel(float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                              const float* __restrict__ beta_alpha_in, int gate_stride,
                                              const float* __restrict__ dt, const float* __restrict__ a,
                                              int heads, int total) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= total) return;
    const int row = at / heads;
    const int h = at - row * heads;
    const std::size_t src_at = std::size_t(row) * gate_stride + h;
    leap_gdn_gate_from(alpha_out, beta_out, beta_alpha_in + heads, beta_alpha_in, dt, a, h, at, src_at);
}

__global__ void leap_gdn_out_strided_kernel(float* __restrict__ out, const float* __restrict__ z,
                                            int z_stride, int heads,
                                            const float* __restrict__ o_norm, float norm_eps, bool output_sigmoid) {
    __shared__ float part[4];
    const int idx = blockIdx.x;
    const int row = idx / heads;
    const int h = idx - row * heads;
    const std::size_t at = std::size_t(idx) * kHeadDim + threadIdx.x;
    const std::size_t zat = std::size_t(row) * z_stride + std::size_t(h) * kHeadDim + threadIdx.x;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float gate = z[zat];
    out[at] = o / sqrtf(os / float(kHeadDim) + norm_eps) * o_norm[threadIdx.x] * dev_output_gate(gate, output_sigmoid);
}

__global__ void leap_gdn_step_fp32_state_kernel(const float* __restrict__ qkv,
                                                const float* __restrict__ alpha,
                                                const float* __restrict__ beta,
                                                float* __restrict__ state,
                                                float* __restrict__ out,
                                                int heads, int keys, int rows) {
    const int h = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int hk = h % keys;
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const std::size_t inner = std::size_t(heads) * kHeadDim;
    float* s_row = state + (std::size_t(h) * kHeadDim + j) * kHeadDim;
    float sv = s_row[tid];
    __shared__ float part[4];
    for (int r = 0; r < rows; ++r) {
        const float* x = qkv + std::size_t(r) * row_n;
        const float q = x[std::size_t(hk) * kHeadDim + tid];
        const float k = x[std::size_t(keys + hk) * kHeadDim + tid];
        const float v = x[2 * std::size_t(keys) * kHeadDim + std::size_t(h) * kHeadDim + j];
        const float dc = alpha[std::size_t(r) * heads + h];
        const float bt = beta[std::size_t(r) * heads + h];
        sv *= dc;
        const float kv = block_sum_128(sv * k, part);
        const float delta = (v - kv) * bt;
        sv += delta * k;
        const float ov = block_sum_128(sv * q, part);
        if (tid == 0) out[std::size_t(r) * inner + std::size_t(h) * kHeadDim + j] = ov;
    }
    s_row[tid] = sv;
}

void leap_gdn_conv4_silu_strided(const float* x, int x_stride, float* state, const float* w,
                                 float* out, int channels, int rows, void* stream) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const int gx = grid_div(channels, 256);
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const int chunk = std::min(rows - r0, 65535);
        leap_gdn_conv4_silu_strided_rows_kernel<<<dim3(gx, chunk), 256, 0, st>>>(
            x, x_stride, state, w, out, channels, r0);
    }
    leap_gdn_conv4_silu_strided_state_kernel<<<gx, 256, 0, st>>>(x, x_stride, state, channels, rows);
    check_hip(hipGetLastError(), "leap_gdn_conv4_silu_strided");
}

void leap_gdn_prefill_fp32_strided(float* qkv, const float* beta_alpha, int gate_stride,
                                   float* alpha_out, float* beta_out,
                                   const float* dt, const float* a, float* state,
                                   const float* z, int z_stride, const float* o_norm, float* out,
                                   int heads, int keys, int rows, float eps, void* stream,
                                   void* workspace, bool output_sigmoid) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_strided_kernel<<<grid_div(gates, 256), 256, 0, st>>>(
        alpha_out, beta_out, beta_alpha, gate_stride, dt, a, heads, gates);
    auto* coeff = static_cast<WyChunk*>(workspace);
    for (int first = 0; first < rows;) {
        const int count = std::min(rows - first, kWyRows * kWyChunks);
        const float* x = qkv + first * row_n;
        const float* dc = alpha_out + std::size_t(first) * heads;
        const float* sh = beta_out + std::size_t(first) * heads;
        float* o = out + std::size_t(first) * heads * kHeadDim;
        leap_wy_coefficients<<<dim3(keys, grid_div(count, kWyRows), 3), kWyGramThreads, 0, st>>>(
            x, dc, sh, coeff, count, heads, keys);
        const dim3 grid(heads, kHeadDim / kWyValues);
        if (count % kWyRows == 0)
            leap_wy_state<true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        else
            leap_wy_state<false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        first += count;
    }
    leap_gdn_out_strided_kernel<<<rows * heads, kHeadDim, 0, st>>>(
        out, z, z_stride, heads, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_prefill_fp32_strided");
}

void leap_gdn_step_fp32_strided(float* qkv, const float* beta_alpha, int gate_stride,
                                float* alpha_out, float* beta_out,
                                const float* dt, const float* a, float* state,
                                const float* z, int z_stride, const float* o_norm, float* out,
                                int heads, int keys, int rows, float eps, void* stream,
                                bool output_sigmoid) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_strided_kernel<<<grid_div(gates, 256), 256, 0, st>>>(
        alpha_out, beta_out, beta_alpha, gate_stride, dt, a, heads, gates);
    leap_gdn_step_fp32_state_kernel<<<dim3(heads, kHeadDim), kHeadDim, 0, st>>>(
        qkv, alpha_out, beta_out, state, out, heads, keys, rows);
    leap_gdn_out_strided_kernel<<<rows * heads, kHeadDim, 0, st>>>(
        out, z, z_stride, heads, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_step_fp32_strided");
}

}  // namespace herd::leapquant
