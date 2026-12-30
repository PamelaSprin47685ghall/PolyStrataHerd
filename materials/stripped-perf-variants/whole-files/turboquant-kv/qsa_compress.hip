#include "qsa_compress_gpu.hpp"

#include <herd/env.hpp>
#include <herd_gpu/runtime.hpp>

#if defined(__CUDACC__) && !defined(__HIPCC__)
#if defined(__MUSA_BUILD__)
#include <musa_fp16.h>
#else
#include <cuda_fp16.h>
#endif
#ifndef hipSetDevice
#define hipSetDevice cudaSetDevice
#endif
#ifndef hipGetDevice
#define hipGetDevice cudaGetDevice
#endif
#elif defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace herd::qsa_compress {

namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxRopeDim = 64;
constexpr int kIdxNopeDim = 64;
constexpr int kKvHeadDim = 256;
constexpr int kKvRopeDim = 64;
constexpr int kKvNopeDim = 192;
constexpr int kSealChunkTokens = 4096;
constexpr size_t kVmmMinSlabBytes = size_t(2) << 20;  // 2 MiB

constexpr float kInvSqrt128 = 0.08838834764831845f;

// Exact 128-element Rademacher WHT signs matching features/turboquant-kv/src/saw4.hip:
//   Forward (analysis):  T_fwd = (1/sqrt(128)) * D_s2 * H_128 * D_s1
//   Inverse (synthesis): T_inv = (1/sqrt(128)) * D_s1 * H_128 * D_s2
__device__ __constant__ int8_t kSign1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};

__device__ __constant__ int8_t kSign2[128] = {
  1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
  1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};

struct DeviceGuard {
    int prev = -1;
    bool switched = false;

    explicit DeviceGuard(int device) {
        if (device >= 0) {
            if (hipGetDevice(&prev) == hipSuccess && prev != device) {
                if (hipSetDevice(device) == hipSuccess) {
                    switched = true;
                }
            }
        }
    }

    ~DeviceGuard() {
        if (switched && prev >= 0) {
            (void)hipSetDevice(prev);
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

size_t align_up(size_t n, size_t align = 256) {
    return (n + align - 1) & ~(align - 1);
}

void* allocate_slab(
    size_t bytes,
    int device,
    std::unique_ptr<herd::vmm::VmmBlock>& vmm_out,
    void*& raw_out) {
    vmm_out.reset();
    raw_out = nullptr;
    const size_t alloc_bytes = std::max<size_t>(256, align_up(bytes, 256));
    if (alloc_bytes >= kVmmMinSlabBytes) {
        auto blk = std::make_unique<herd::vmm::VmmBlock>();
        if (blk->allocate(alloc_bytes, device)) {
            void* ptr = blk->data();
            vmm_out = std::move(blk);
            return ptr;
        }
    }
    DeviceGuard dg(device);
    if (hipMalloc(&raw_out, alloc_bytes) != hipSuccess) {
        raw_out = nullptr;
        return nullptr;
    }
    return raw_out;
}

bool check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "[qsa_compress] GPU error in %s: %d\n", what, static_cast<int>(err));
        return false;
    }
    return true;
}

void require_multiple_of_16(const char* name, int value) {
    if ((value % 16) != 0) {
        std::fprintf(stderr, "FATAL: %s=%d must be a multiple of 16\n", name, value);
        std::abort();
    }
}

// Deterministic symmetric Jacobi eigensolver on host (double precision, d <= 256).
// Returns row-major orthonormal top-`rank` eigenvectors U[rank, d] in float.
std::vector<float> compute_top_eigenvectors_jacobi(
    int d,
    int rank,
    std::vector<double> a) {
    std::vector<double> v(size_t(d) * size_t(d), 0.0);
    for (int i = 0; i < d; ++i) {
        v[size_t(i) * size_t(d) + size_t(i)] = 1.0;
    }

    double max_diag = 0.0;
    for (int i = 0; i < d; ++i) {
        max_diag = std::max(max_diag, std::abs(a[size_t(i) * size_t(d) + size_t(i)]));
    }

    if (max_diag > 0.0) {
        constexpr int kMaxSweeps = 25;
        const double abs_tol = 1e-13 * max_diag;
        for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
            double max_off = 0.0;
            for (int p = 0; p < d - 1; ++p) {
                for (int q = p + 1; q < d; ++q) {
                    const double apq = a[size_t(p) * size_t(d) + size_t(q)];
                    const double abs_apq = std::abs(apq);
                    if (abs_apq > max_off) max_off = abs_apq;
                    if (abs_apq <= abs_tol) continue;

                    const double app = a[size_t(p) * size_t(d) + size_t(p)];
                    const double aqq = a[size_t(q) * size_t(d) + size_t(q)];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = t * c;

                    a[size_t(p) * size_t(d) + size_t(p)] = app - t * apq;
                    a[size_t(q) * size_t(d) + size_t(q)] = aqq + t * apq;
                    a[size_t(p) * size_t(d) + size_t(q)] = 0.0;
                    a[size_t(q) * size_t(d) + size_t(p)] = 0.0;

                    for (int k = 0; k < d; ++k) {
                        if (k == p || k == q) continue;
                        const double akp = a[size_t(k) * size_t(d) + size_t(p)];
                        const double akq = a[size_t(k) * size_t(d) + size_t(q)];
                        const double nkp = c * akp - s * akq;
                        const double nkq = s * akp + c * akq;
                        a[size_t(k) * size_t(d) + size_t(p)] = nkp;
                        a[size_t(p) * size_t(d) + size_t(k)] = nkp;
                        a[size_t(k) * size_t(d) + size_t(q)] = nkq;
                        a[size_t(q) * size_t(d) + size_t(k)] = nkq;
                    }

                    for (int k = 0; k < d; ++k) {
                        const double vkp = v[size_t(k) * size_t(d) + size_t(p)];
                        const double vkq = v[size_t(k) * size_t(d) + size_t(q)];
                        v[size_t(k) * size_t(d) + size_t(p)] = c * vkp - s * vkq;
                        v[size_t(k) * size_t(d) + size_t(q)] = s * vkp + c * vkq;
                    }
                }
            }
            if (max_off <= abs_tol) break;
        }
    }

    std::vector<int> order(static_cast<size_t>(d));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
        return a[size_t(i) * size_t(d) + size_t(i)] > a[size_t(j) * size_t(d) + size_t(j)];
    });

    // Extract top-`rank` eigenvectors and re-orthonormalize via 2-pass Modified Gram-Schmidt.
    std::vector<double> u_d(size_t(rank) * size_t(d), 0.0);
    for (int r = 0; r < rank; ++r) {
        const int col = order[size_t(r)];
        double* row = u_d.data() + size_t(r) * size_t(d);
        for (int k = 0; k < d; ++k) {
            row[k] = v[size_t(k) * size_t(d) + size_t(col)];
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int prev = 0; prev < r; ++prev) {
                const double* prow = u_d.data() + size_t(prev) * size_t(d);
                double dot = 0.0;
                for (int k = 0; k < d; ++k) dot += row[k] * prow[k];
                for (int k = 0; k < d; ++k) row[k] -= dot * prow[k];
            }
        }
        double norm2 = 0.0;
        for (int k = 0; k < d; ++k) norm2 += row[k] * row[k];
        if (norm2 < 1e-18) {
            // Deterministic fallback to standard basis vector orthogonal to prior rows.
            for (int cand = 0; cand < d; ++cand) {
                std::fill(row, row + d, 0.0);
                row[cand] = 1.0;
                for (int prev = 0; prev < r; ++prev) {
                    const double* prow = u_d.data() + size_t(prev) * size_t(d);
                    double dot = 0.0;
                    for (int k = 0; k < d; ++k) dot += row[k] * prow[k];
                    for (int k = 0; k < d; ++k) row[k] -= dot * prow[k];
                }
                norm2 = 0.0;
                for (int k = 0; k < d; ++k) norm2 += row[k] * row[k];
                if (norm2 > 1e-12) break;
            }
        }
        const double inv_norm = 1.0 / std::sqrt(std::max(norm2, 1e-30));
        for (int k = 0; k < d; ++k) row[k] *= inv_norm;
    }

    std::vector<float> u_f(size_t(rank) * size_t(d));
    for (size_t i = 0; i < u_d.size(); ++i) {
        u_f[i] = static_cast<float>(u_d[i]);
    }
    return u_f;
}

// ============================================================================
// Device primitives (0-shfl, 0-ballot, 0-atomic, priv=0)
// ============================================================================

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float v) {
    const float clamped = fminf(fmaxf(v, -65504.0f), 65504.0f);
    return __half_as_ushort(__float2half(clamped));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ int8_t quant_i8_sym(float v, float scale) {
    if (scale <= 0.0f) return int8_t(0);
    int q = __float2int_rn(v / scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ int8_t quant_i4_sym(float v, float scale) {
    if (scale <= 0.0f) return int8_t(0);
    int q = __float2int_rn(v / scale);
    if (q > 7) q = 7;
    if (q < -7) q = -7;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint8_t pack_s4_pair(int8_t lo, int8_t hi) {
    return static_cast<uint8_t>((static_cast<uint8_t>(lo) & 0x0Fu) |
                                ((static_cast<uint8_t>(hi) & 0x0Fu) << 4));
}

__device__ __forceinline__ int unpack_s4_nibble(uint8_t byte, int odd) {
    const uint32_t nib = (static_cast<uint32_t>(byte) >> (odd ? 4 : 0)) & 0x0Fu;
    return static_cast<int>(nib << 28) >> 28;
}

__device__ __forceinline__ uint8_t quant_u4_asym(float v, float mn, float scale) {
    if (scale <= 0.0f) return uint8_t(0);
    int q = __float2int_rn((v - mn) / scale);
    if (q > 15) q = 15;
    if (q < 0) q = 0;
    return static_cast<uint8_t>(q);
}

__device__ __forceinline__ uint8_t pack_u4_pair(uint8_t lo, uint8_t hi) {
    return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

__device__ __forceinline__ int unpack_u4_nibble(uint8_t byte, int odd) {
    return static_cast<int>((static_cast<uint32_t>(byte) >> (odd ? 4 : 0)) & 0x0Fu);
}

__device__ __forceinline__ void smem_group16_max(float* s, int tid) {
    const int g = tid >> 4;
    const int l = tid & 15;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        if (l < off) {
            s[g * 16 + l] = fmaxf(s[g * 16 + l], s[g * 16 + l + off]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void smem_group16_min(float* s, int tid) {
    const int g = tid >> 4;
    const int l = tid & 15;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        if (l < off) {
            s[g * 16 + l] = fminf(s[g * 16 + l], s[g * 16 + l + off]);
        }
        __syncthreads();
    }
}

template <int N>
__device__ __forceinline__ void smem_reduce_sum(float* s, int tid) {
#pragma unroll
    for (int off = N >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            s[tid] += s[tid + off];
        }
        __syncthreads();
    }
}

template <int N>
__device__ __forceinline__ void smem_reduce_max(float* s, int tid) {
#pragma unroll
    for (int off = N >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            s[tid] = fmaxf(s[tid], s[tid + off]);
        }
        __syncthreads();
    }
}

// 4 independent 32-element max reductions in a 128-thread block (or 2 in 64-thread).
__device__ __forceinline__ void smem_group32_max(float* s, int tid) {
    const int g = tid >> 5;
    const int l = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        if (l < off) {
            s[g * 32 + l] = fmaxf(s[g * 32 + l], s[g * 32 + l + off]);
        }
        __syncthreads();
    }
}

// In-place 128-pt Walsh-Hadamard transform (0-shfl, SMEM-based).
// Caller must ensure all threads in the block participate in every __syncthreads().
__device__ __forceinline__ void wht128_butterfly_smem(float* buf, int lane) {
#pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
        const int partner = lane ^ step;
        const float a = buf[lane];
        const float b = buf[partner];
        __syncthreads();
        buf[lane] = (lane < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
}

__device__ __forceinline__ void wht128_fwd_smem(float* buf, int lane) {
    buf[lane] *= static_cast<float>(kSign1[lane]);
    __syncthreads();
    wht128_butterfly_smem(buf, lane);
    buf[lane] *= static_cast<float>(kSign2[lane]) * kInvSqrt128;
    __syncthreads();
}

__device__ __forceinline__ void wht128_inv_smem(float* buf, int lane) {
    buf[lane] *= static_cast<float>(kSign2[lane]);
    __syncthreads();
    wht128_butterfly_smem(buf, lane);
    buf[lane] *= static_cast<float>(kSign1[lane]) * kInvSqrt128;
    __syncthreads();
}

// ============================================================================
// Shared Mean + Centered Gram Kernels (0-shfl, 0-atomic, SMEM <= 2048 B)
// ============================================================================

// Partial sum over rows [0, n_rows) of x[row * row_stride + col_offset + col] for col in [0, dim).
// Grid: (num_blocks), Block: (256).
__global__ __launch_bounds__(256) void partial_mean_kernel(
    const float* __restrict__ x,
    int n_rows,
    int row_stride,
    int col_offset,
    int dim,
    double* __restrict__ d_partial_sum) {
    const int tid = threadIdx.x;
    if (tid >= dim) return;
    const int nb = gridDim.x;
    const int b = blockIdx.x;
    const int rows_per_blk = (n_rows + nb - 1) / nb;
    const int r0 = b * rows_per_blk;
    const int r1 = min(n_rows, r0 + rows_per_blk);
    double acc = 0.0;
#pragma unroll 1
    for (int r = r0; r < r1; ++r) {
        acc += static_cast<double>(x[size_t(r) * size_t(row_stride) + size_t(col_offset + tid)]);
    }
    d_partial_sum[size_t(b) * size_t(dim) + size_t(tid)] = acc;
}

// Centered Gram matrix G[i, j] = sum_r (x[r, i] - mu[i]) * (x[r, j] - mu[j]).
// dim must be a multiple of 16 (64, 128, 192, or 256).
// Grid: (dim/16, dim/16), Block: (256) = 16x16 threads.
// SMEM: 2 * 16 * 16 * 4 = 2048 B.
__global__ __launch_bounds__(256) void centered_gram_tile16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ mu,
    int n_rows,
    int row_stride,
    int col_offset,
    int dim,
    double* __restrict__ d_gram) {
    const int tile_i = blockIdx.y;
    const int tile_j = blockIdx.x;
    if (tile_j < tile_i) return;

    __shared__ float sa[16][16];
    __shared__ float sb[16][16];

    const int tid = threadIdx.x;
    const int ti = tid >> 4;
    const int tj = tid & 15;
    const int col_i = tile_i * 16 + ti;
    const int col_j = tile_j * 16 + tj;
    const float mu_ti = mu[tile_i * 16 + tj];
    const float mu_tj = mu[tile_j * 16 + tj];

    double total = 0.0;
#pragma unroll 1
    for (int r0 = 0; r0 < n_rows; r0 += 16) {
        const int r = r0 + ti;
        if (r < n_rows) {
            const size_t base = size_t(r) * size_t(row_stride) + size_t(col_offset);
            sa[ti][tj] = x[base + size_t(tile_i * 16 + tj)] - mu_ti;
            sb[ti][tj] = x[base + size_t(tile_j * 16 + tj)] - mu_tj;
        } else {
            sa[ti][tj] = 0.0f;
            sb[ti][tj] = 0.0f;
        }
        __syncthreads();

        float chunk = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            chunk = fmaf(sa[k][ti], sb[k][tj], chunk);
        }
        total += static_cast<double>(chunk);
        __syncthreads();
    }

    d_gram[size_t(col_i) * size_t(dim) + size_t(col_j)] = total;
    if (tile_i != tile_j) {
        d_gram[size_t(col_j) * size_t(dim) + size_t(col_i)] = total;
    }
}

bool compute_mean_and_basis_device(
    const float* d_x,
    int n_rows,
    int row_stride,
    int col_offset,
    int dim,
    int rank,
    float* d_mu_out,
    float* d_u_out,
    hipStream_t stream) {
    const int num_mean_blocks = std::min(64, std::max(1, (n_rows + 63) / 64));
    double* d_partial = nullptr;
    double* d_gram = nullptr;
    if (!check_hip(hipMalloc(&d_partial, size_t(num_mean_blocks) * size_t(dim) * sizeof(double)),
                   "malloc partial_mean")) {
        return false;
    }
    if (!check_hip(hipMalloc(&d_gram, size_t(dim) * size_t(dim) * sizeof(double)),
                   "malloc gram")) {
        (void)hipFree(d_partial);
        return false;
    }

    partial_mean_kernel<<<num_mean_blocks, 256, 0, stream>>>(
        d_x, n_rows, row_stride, col_offset, dim, d_partial);
    if (!check_hip(hipGetLastError(), "partial_mean_kernel")) {
        (void)hipFree(d_gram);
        (void)hipFree(d_partial);
        return false;
    }

    std::vector<double> h_partial(size_t(num_mean_blocks) * size_t(dim));
    if (!check_hip(hipMemcpyAsync(h_partial.data(), d_partial,
                                  h_partial.size() * sizeof(double),
                                  hipMemcpyDeviceToHost, stream),
                   "memcpy partial_mean") ||
        !check_hip(hipStreamSynchronize(stream), "sync partial_mean")) {
        (void)hipFree(d_gram);
        (void)hipFree(d_partial);
        return false;
    }

    std::vector<float> h_mu(size_t(dim), 0.0f);
    const double inv_n = (n_rows > 0) ? (1.0 / static_cast<double>(n_rows)) : 0.0;
    for (int c = 0; c < dim; ++c) {
        double s = 0.0;
        for (int b = 0; b < num_mean_blocks; ++b) {
            s += h_partial[size_t(b) * size_t(dim) + size_t(c)];
        }
        h_mu[size_t(c)] = static_cast<float>(s * inv_n);
    }

    if (!check_hip(hipMemcpyAsync(d_mu_out, h_mu.data(), size_t(dim) * sizeof(float),
                                  hipMemcpyHostToDevice, stream),
                   "memcpy mu")) {
        (void)hipFree(d_gram);
        (void)hipFree(d_partial);
        return false;
    }

    const int tiles = dim / 16;
    dim3 gram_grid(tiles, tiles);
    centered_gram_tile16_kernel<<<gram_grid, 256, 0, stream>>>(
        d_x, d_mu_out, n_rows, row_stride, col_offset, dim, d_gram);
    if (!check_hip(hipGetLastError(), "centered_gram_tile16_kernel")) {
        (void)hipFree(d_gram);
        (void)hipFree(d_partial);
        return false;
    }

    std::vector<double> h_gram(size_t(dim) * size_t(dim));
    if (!check_hip(hipMemcpyAsync(h_gram.data(), d_gram,
                                  h_gram.size() * sizeof(double),
                                  hipMemcpyDeviceToHost, stream),
                   "memcpy gram") ||
        !check_hip(hipStreamSynchronize(stream), "sync gram")) {
        (void)hipFree(d_gram);
        (void)hipFree(d_partial);
        return false;
    }

    (void)hipFree(d_gram);
    (void)hipFree(d_partial);

    // Symmetrize explicitly against any tiny FP asymmetry.
    for (int i = 0; i < dim; ++i) {
        for (int j = i + 1; j < dim; ++j) {
            const double avg = 0.5 * (h_gram[size_t(i) * size_t(dim) + size_t(j)] +
                                      h_gram[size_t(j) * size_t(dim) + size_t(i)]);
            h_gram[size_t(i) * size_t(dim) + size_t(j)] = avg;
            h_gram[size_t(j) * size_t(dim) + size_t(i)] = avg;
        }
    }

    std::vector<float> h_u = compute_top_eigenvectors_jacobi(dim, rank, std::move(h_gram));
    if (!check_hip(hipMemcpyAsync(d_u_out, h_u.data(), h_u.size() * sizeof(float),
                                  hipMemcpyHostToDevice, stream),
                   "memcpy u") ||
        !check_hip(hipStreamSynchronize(stream), "sync u")) {
        return false;
    }
    return true;
}

// ============================================================================
// Part A: IdxBank Kernels (0-shfl, 0-ballot, 0-atomic, priv=0, SMEM <= 2048 B)
// ============================================================================

// Group-32 INT8 quantization of [n_blocks, 128]. Grid: (n_blocks), Block: (128).
// SMEM: 1024 B.
__global__ __launch_bounds__(128) void idx_quant_q8_kernel(
    const float* __restrict__ d_src,
    int n_blocks,
    int8_t* __restrict__ d_codes,
    uint16_t* __restrict__ d_scales) {
    const int b = blockIdx.x;
    if (b >= n_blocks) return;
    const int tid = threadIdx.x;
    const int g = tid >> 5;
    const int l = tid & 31;

    __shared__ float s_val[128];
    __shared__ float s_red[128];

    const float v = d_src[size_t(b) * kIdxDim + size_t(tid)];
    s_val[tid] = v;
    s_red[tid] = fabsf(v);
    __syncthreads();

    smem_group32_max(s_red, tid);
    const float max_abs = s_red[g * 32];
    const uint16_t s_bits = f32_to_fp16_bits(max_abs / 127.0f);
    const float scale = fp16_bits_to_f32(s_bits);
    if (l == 0) {
        d_scales[size_t(b) * 4 + size_t(g)] = s_bits;
    }
    d_codes[size_t(b) * kIdxDim + size_t(tid)] = quant_i8_sym(s_val[tid], scale);
}

// Group-16 asymmetric UINT4 [0, 15] quantization of [n_blocks, dim] (dim in {64, 128}).
// Grid: (n_blocks), Block: (128). SMEM: 1664 B.
__global__ __launch_bounds__(128) void idx_quant_q4_kernel(
    const float* __restrict__ d_src,
    int n_blocks,
    int src_stride,
    int dim,
    uint8_t* __restrict__ d_codes,
    uint16_t* __restrict__ d_scales,
    uint16_t* __restrict__ d_mins) {
    const int b = blockIdx.x;
    if (b >= n_blocks) return;
    const int tid = threadIdx.x;
    const int g = tid >> 4;
    const int l = tid & 15;
    const int n_groups = dim >> 4;

    __shared__ float s_val[128];
    __shared__ float s_min[128];
    __shared__ float s_max[128];
    __shared__ uint8_t s_q4[128];

    const float v = (tid < dim) ? d_src[size_t(b) * size_t(src_stride) + size_t(tid)] : 0.0f;
    s_val[tid] = v;
    s_min[tid] = v;
    s_max[tid] = v;
    __syncthreads();

    smem_group16_min(s_min, tid);
    smem_group16_max(s_max, tid);
    const uint16_t mn_bits = f32_to_fp16_bits(s_min[g * 16]);
    const float mn = fp16_bits_to_f32(mn_bits);
    const float span = fmaxf(0.0f, s_max[g * 16] - mn);
    const uint16_t s_bits = f32_to_fp16_bits(span / 15.0f);
    const float scale = fp16_bits_to_f32(s_bits);
    if (tid < dim && l == 0) {
        d_scales[size_t(b) * size_t(n_groups) + size_t(g)] = s_bits;
        d_mins[size_t(b) * size_t(n_groups) + size_t(g)] = mn_bits;
    }
    s_q4[tid] = (tid < dim) ? quant_u4_asym(s_val[tid], mn, scale) : uint8_t(0);
    __syncthreads();

    if (tid < (dim >> 1)) {
        d_codes[size_t(b) * size_t(dim >> 1) + size_t(tid)] =
            pack_u4_pair(s_q4[2 * tid], s_q4[2 * tid + 1]);
    }
}

// Project (x - mu) onto U[rank, dim] and INT8-quantize per block row.
// Works for scb (col_offset=0, dim=128, rank<=96) and hybrid NoPE (col_offset=64, dim=64, rank<=64).
// Grid: (n_blocks), Block: (128). SMEM: 1536 B.
__global__ __launch_bounds__(128) void idx_project_scb_i8_kernel(
    const float* __restrict__ d_src,
    const float* __restrict__ d_mu,
    const float* __restrict__ d_u,
    int n_blocks,
    int src_stride,
    int col_offset,
    int dim,
    int rank,
    int8_t* __restrict__ d_codes,
    uint16_t* __restrict__ d_scales) {
    const int b = blockIdx.x;
    if (b >= n_blocks) return;
    const int tid = threadIdx.x;

    __shared__ float s_x[128];
    __shared__ float s_c[128];
    __shared__ float s_red[128];

    if (tid < dim) {
        s_x[tid] = d_src[size_t(b) * size_t(src_stride) + size_t(col_offset + tid)] - d_mu[tid];
    } else {
        s_x[tid] = 0.0f;
    }
    __syncthreads();

    float coeff = 0.0f;
    if (tid < rank) {
        const float* u_row = d_u + size_t(tid) * size_t(dim);
#pragma unroll 1
        for (int k = 0; k < dim; ++k) {
            coeff = fmaf(s_x[k], u_row[k], coeff);
        }
    }
    s_c[tid] = coeff;
    s_red[tid] = (tid < rank) ? fabsf(coeff) : 0.0f;
    __syncthreads();

    smem_group16_max(s_red, tid);
    const int g = tid >> 4;
    const int l = tid & 15;
    const int n_groups = rank >> 4;
    const float max_abs = s_red[g * 16];
    const uint16_t s_bits = f32_to_fp16_bits(max_abs / 127.0f);
    const float scale = fp16_bits_to_f32(s_bits);
    if (tid < rank && l == 0) {
        d_scales[size_t(b) * size_t(n_groups) + size_t(g)] = s_bits;
    }
    if (tid < rank) {
        d_codes[size_t(b) * size_t(rank) + size_t(tid)] = quant_i8_sym(s_c[tid], scale);
    }
}

// Pre-project idx queries q[rows, idx_heads, idx_dim] onto segment basis U[rank, dim] and mu[dim].
// Grid: (rows * idx_heads), Block: (128). SMEM: 1024 B.
__global__ __launch_bounds__(128) void idx_project_query_kernel(
    const float* __restrict__ d_idx_q,
    const float* __restrict__ d_mu,
    const float* __restrict__ d_u,
    int total_qh,
    int idx_dim,
    int col_offset,
    int dim,
    int rank,
    float* __restrict__ d_q_proj,
    float* __restrict__ d_q_bias) {
    const int qh = blockIdx.x;
    if (qh >= total_qh) return;
    const int tid = threadIdx.x;

    __shared__ float s_q[128];
    __shared__ float s_red[128];

    const float qv = (tid < dim)
        ? d_idx_q[size_t(qh) * size_t(idx_dim) + size_t(col_offset + tid)]
        : 0.0f;
    s_q[tid] = qv;
    s_red[tid] = (tid < dim) ? (qv * d_mu[tid]) : 0.0f;
    __syncthreads();

    smem_reduce_sum<128>(s_red, tid);
    if (tid == 0) {
        d_q_bias[qh] = s_red[0];
    }

    if (tid < rank) {
        const float* u_row = d_u + size_t(tid) * size_t(dim);
        float acc = 0.0f;
#pragma unroll 1
        for (int k = 0; k < dim; ++k) {
            acc = fmaf(s_q[k], u_row[k], acc);
        }
        d_q_proj[size_t(qh) * size_t(rank) + size_t(tid)] = acc;
    }
}

__device__ __forceinline__ int compute_valid_blocks(
    int qi, int idx_block, int64_t pos, const int* __restrict__ d_at) {
    const int64_t p = d_at ? static_cast<int64_t>(d_at[qi]) : (pos + static_cast<int64_t>(qi));
    return (p >= 0) ? static_cast<int>((p + 1) / static_cast<int64_t>(idx_block)) : 0;
}

// Score a sealed IdxSegment (scb mode). Grid: (ceil(n_blocks/128), rows), Block: (128).
// SMEM: 388 B.
__global__ __launch_bounds__(128) void idx_score_scb_kernel(
    const float* __restrict__ d_q_proj,
    const float* __restrict__ d_q_bias,
    const int8_t* __restrict__ d_codes,
    const uint16_t* __restrict__ d_scales,
    int block_start,
    int n_seg_blocks,
    int rank,
    int rows,
    int idx_heads,
    int idx_dim,
    int idx_block,
    int score_stride,
    int64_t pos,
    const int* __restrict__ d_at,
    float* __restrict__ d_scores) {
    const int qi = blockIdx.y;
    const int local_b = blockIdx.x * 128 + threadIdx.x;
    const int tid = threadIdx.x;
    if (qi >= rows) return;

    const int b = block_start + local_b;
    const int valid_blocks = compute_valid_blocks(qi, idx_block, pos, d_at);
    const bool in_seg = (local_b < n_seg_blocks) && (b < score_stride);
    const bool active = in_seg && (b < valid_blocks);

    __shared__ float s_qp[96];
    __shared__ float s_qb;

    const int n_groups = rank >> 4;
    const uint16_t* scale_row = active ? (d_scales + size_t(local_b) * size_t(n_groups)) : nullptr;
    const int8_t* code_row = active ? (d_codes + size_t(local_b) * size_t(rank)) : nullptr;

    float sum = 0.0f;
#pragma unroll 1
    for (int h = 0; h < idx_heads; ++h) {
        const int qh = qi * idx_heads + h;
        if (tid < rank) {
            s_qp[tid] = d_q_proj[size_t(qh) * size_t(rank) + size_t(tid)];
        }
        if (tid == 0) {
            s_qb = d_q_bias[qh];
        }
        __syncthreads();

        if (active) {
            float val = s_qb;
#pragma unroll 1
            for (int g = 0; g < n_groups; ++g) {
                const float gs = fp16_bits_to_f32(scale_row[g]);
                float gdot = 0.0f;
#pragma unroll 1
                for (int k = 0; k < 16; ++k) {
                    const int r = g * 16 + k;
                    gdot = fmaf(s_qp[r], static_cast<float>(code_row[r]), gdot);
                }
                val = fmaf(gs, gdot, val);
            }
            sum += fmaxf(0.0f, val);
        }
        __syncthreads();
    }

    if (in_seg) {
        d_scores[size_t(qi) * size_t(score_stride) + size_t(b)] =
            active ? (rsqrtf(static_cast<float>(idx_dim)) * sum) : -INFINITY;
    }
}

// Score a sealed IdxSegment (hybrid mode: RoPE q4 + NoPE scb i8).
// Grid: (ceil(n_blocks/128), rows), Block: (128). SMEM: 516 B.
__global__ __launch_bounds__(128) void idx_score_hybrid_kernel(
    const float* __restrict__ d_idx_q,
    const float* __restrict__ d_q_proj,
    const float* __restrict__ d_q_bias,
    const uint8_t* __restrict__ d_rope_codes,
    const uint16_t* __restrict__ d_rope_scales,
    const uint16_t* __restrict__ d_rope_mins,
    const int8_t* __restrict__ d_nope_codes,
    const uint16_t* __restrict__ d_nope_scales,
    int block_start,
    int n_seg_blocks,
    int rank,
    int rows,
    int idx_heads,
    int idx_dim,
    int idx_block,
    int score_stride,
    int64_t pos,
    const int* __restrict__ d_at,
    float* __restrict__ d_scores) {
    const int qi = blockIdx.y;
    const int local_b = blockIdx.x * 128 + threadIdx.x;
    const int tid = threadIdx.x;
    if (qi >= rows) return;

    const int b = block_start + local_b;
    const int valid_blocks = compute_valid_blocks(qi, idx_block, pos, d_at);
    const bool in_seg = (local_b < n_seg_blocks) && (b < score_stride);
    const bool active = in_seg && (b < valid_blocks);

    __shared__ float s_q_rope[64];
    __shared__ float s_qp[64];
    __shared__ float s_qb;

    const int n_nope_groups = rank >> 4;
    const uint8_t* rc_row = active ? (d_rope_codes + size_t(local_b) * 32) : nullptr;
    const uint16_t* rs_row = active ? (d_rope_scales + size_t(local_b) * 4) : nullptr;
    const uint16_t* rm_row = active ? (d_rope_mins + size_t(local_b) * 4) : nullptr;
    const int8_t* nc_row = active ? (d_nope_codes + size_t(local_b) * size_t(rank)) : nullptr;
    const uint16_t* ns_row = active ? (d_nope_scales + size_t(local_b) * size_t(n_nope_groups)) : nullptr;

    float sum = 0.0f;
#pragma unroll 1
    for (int h = 0; h < idx_heads; ++h) {
        const int qh = qi * idx_heads + h;
        if (tid < 64) {
            s_q_rope[tid] = d_idx_q[size_t(qh) * size_t(idx_dim) + size_t(tid)];
        }
        if (tid < rank) {
            s_qp[tid] = d_q_proj[size_t(qh) * size_t(rank) + size_t(tid)];
        }
        if (tid == 0) {
            s_qb = d_q_bias[qh];
        }
        __syncthreads();

        if (active) {
            float val = s_qb;
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const float rs = fp16_bits_to_f32(rs_row[g]);
                const float rm = fp16_bits_to_f32(rm_row[g]);
                float dq = 0.0f;
                float qsum = 0.0f;
#pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    const uint8_t byte = rc_row[g * 8 + i];
                    const float q0 = s_q_rope[g * 16 + 2 * i];
                    const float q1 = s_q_rope[g * 16 + 2 * i + 1];
                    dq = fmaf(q0, static_cast<float>(unpack_u4_nibble(byte, 0)), dq);
                    dq = fmaf(q1, static_cast<float>(unpack_u4_nibble(byte, 1)), dq);
                    qsum += q0 + q1;
                }
                val = fmaf(rs, dq, fmaf(rm, qsum, val));
            }
#pragma unroll 1
            for (int g = 0; g < n_nope_groups; ++g) {
                const float ns = fp16_bits_to_f32(ns_row[g]);
                float dn = 0.0f;
#pragma unroll 1
                for (int k = 0; k < 16; ++k) {
                    const int r = g * 16 + k;
                    dn = fmaf(s_qp[r], static_cast<float>(nc_row[r]), dn);
                }
                val = fmaf(ns, dn, val);
            }
            sum += fmaxf(0.0f, val);
        }
        __syncthreads();
    }

    if (in_seg) {
        d_scores[size_t(qi) * size_t(score_stride) + size_t(b)] =
            active ? (rsqrtf(static_cast<float>(idx_dim)) * sum) : -INFINITY;
    }
}

// Score a sealed IdxSegment (q8 mode). Grid: (ceil(n_blocks/128), rows), Block: (128).
// SMEM: 512 B.
__global__ __launch_bounds__(128) void idx_score_q8_kernel(
    const float* __restrict__ d_idx_q,
    const int8_t* __restrict__ d_codes,
    const uint16_t* __restrict__ d_scales,
    int block_start,
    int n_seg_blocks,
    int rows,
    int idx_heads,
    int idx_dim,
    int idx_block,
    int score_stride,
    int64_t pos,
    const int* __restrict__ d_at,
    float* __restrict__ d_scores) {
    const int qi = blockIdx.y;
    const int local_b = blockIdx.x * 128 + threadIdx.x;
    const int tid = threadIdx.x;
    if (qi >= rows) return;

    const int b = block_start + local_b;
    const int valid_blocks = compute_valid_blocks(qi, idx_block, pos, d_at);
    const bool in_seg = (local_b < n_seg_blocks) && (b < score_stride);
    const bool active = in_seg && (b < valid_blocks);

    __shared__ float s_q[128];

    const float s0 = active ? fp16_bits_to_f32(d_scales[size_t(local_b) * 4 + 0]) : 0.0f;
    const float s1 = active ? fp16_bits_to_f32(d_scales[size_t(local_b) * 4 + 1]) : 0.0f;
    const float s2 = active ? fp16_bits_to_f32(d_scales[size_t(local_b) * 4 + 2]) : 0.0f;
    const float s3 = active ? fp16_bits_to_f32(d_scales[size_t(local_b) * 4 + 3]) : 0.0f;
    const int8_t* c_row = active ? (d_codes + size_t(local_b) * kIdxDim) : nullptr;

    float sum = 0.0f;
#pragma unroll 1
    for (int h = 0; h < idx_heads; ++h) {
        const int qh = qi * idx_heads + h;
        s_q[tid] = d_idx_q[size_t(qh) * size_t(idx_dim) + size_t(tid)];
        __syncthreads();

        if (active) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 1
            for (int i = 0; i < 32; ++i) {
                d0 = fmaf(s_q[i], static_cast<float>(c_row[i]), d0);
                d1 = fmaf(s_q[32 + i], static_cast<float>(c_row[32 + i]), d1);
                d2 = fmaf(s_q[64 + i], static_cast<float>(c_row[64 + i]), d2);
                d3 = fmaf(s_q[96 + i], static_cast<float>(c_row[96 + i]), d3);
            }
            const float val = s0 * d0 + s1 * d1 + s2 * d2 + s3 * d3;
            sum += fmaxf(0.0f, val);
        }
        __syncthreads();
    }

    if (in_seg) {
        d_scores[size_t(qi) * size_t(score_stride) + size_t(b)] =
            active ? (rsqrtf(static_cast<float>(idx_dim)) * sum) : -INFINITY;
    }
}

// Score a sealed IdxSegment (q4 mode). Grid: (ceil(n_blocks/128), rows), Block: (128).
// SMEM: 512 B.
__global__ __launch_bounds__(128) void idx_score_q4_kernel(
    const float* __restrict__ d_idx_q,
    const uint8_t* __restrict__ d_codes,
    const uint16_t* __restrict__ d_scales,
    const uint16_t* __restrict__ d_mins,
    int block_start,
    int n_seg_blocks,
    int rows,
    int idx_heads,
    int idx_dim,
    int idx_block,
    int score_stride,
    int64_t pos,
    const int* __restrict__ d_at,
    float* __restrict__ d_scores) {
    const int qi = blockIdx.y;
    const int local_b = blockIdx.x * 128 + threadIdx.x;
    const int tid = threadIdx.x;
    if (qi >= rows) return;

    const int b = block_start + local_b;
    const int valid_blocks = compute_valid_blocks(qi, idx_block, pos, d_at);
    const bool in_seg = (local_b < n_seg_blocks) && (b < score_stride);
    const bool active = in_seg && (b < valid_blocks);

    __shared__ float s_q[128];

    const uint8_t* c_row = active ? (d_codes + size_t(local_b) * 64) : nullptr;
    const uint16_t* s_row = active ? (d_scales + size_t(local_b) * 8) : nullptr;
    const uint16_t* m_row = active ? (d_mins + size_t(local_b) * 8) : nullptr;

    float sum = 0.0f;
#pragma unroll 1
    for (int h = 0; h < idx_heads; ++h) {
        const int qh = qi * idx_heads + h;
        s_q[tid] = d_idx_q[size_t(qh) * size_t(idx_dim) + size_t(tid)];
        __syncthreads();

        if (active) {
            float val = 0.0f;
#pragma unroll 1
            for (int g = 0; g < 8; ++g) {
                const float gs = fp16_bits_to_f32(s_row[g]);
                const float gm = fp16_bits_to_f32(m_row[g]);
                float dq = 0.0f;
                float qsum = 0.0f;
#pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    const uint8_t byte = c_row[g * 8 + i];
                    const float q0 = s_q[g * 16 + 2 * i];
                    const float q1 = s_q[g * 16 + 2 * i + 1];
                    dq = fmaf(q0, static_cast<float>(unpack_u4_nibble(byte, 0)), dq);
                    dq = fmaf(q1, static_cast<float>(unpack_u4_nibble(byte, 1)), dq);
                    qsum += q0 + q1;
                }
                val = fmaf(gs, dq, fmaf(gm, qsum, val));
            }
            sum += fmaxf(0.0f, val);
        }
        __syncthreads();
    }

    if (in_seg) {
        d_scores[size_t(qi) * size_t(score_stride) + size_t(b)] =
            active ? (rsqrtf(static_cast<float>(idx_dim)) * sum) : -INFINITY;
    }
}

// Score unsealed tail [sealed_blocks, score_stride) from raw d_idx_pool.
// Never touches d_idx_pool when b >= valid_blocks (or b < sealed_blocks).
// Grid: (ceil((score_stride - sealed_blocks)/128), rows), Block: (128). SMEM: 512 B.
__global__ __launch_bounds__(128) void idx_score_raw_tail_kernel(
    const float* __restrict__ d_idx_q,
    const float* __restrict__ d_idx_pool,
    int sealed_blocks,
    int rows,
    int idx_heads,
    int idx_dim,
    int idx_block,
    int score_stride,
    int64_t pos,
    const int* __restrict__ d_at,
    float* __restrict__ d_scores) {
    const int qi = blockIdx.y;
    const int b = sealed_blocks + blockIdx.x * 128 + threadIdx.x;
    const int tid = threadIdx.x;
    if (qi >= rows) return;

    const int valid_blocks = compute_valid_blocks(qi, idx_block, pos, d_at);
    const bool in_range = (b < score_stride);
    const bool active = in_range && (b < valid_blocks) && (d_idx_pool != nullptr);

    __shared__ float s_q[128];

    const float* x_row = active ? (d_idx_pool + size_t(b) * size_t(idx_dim)) : nullptr;
    float sum = 0.0f;
#pragma unroll 1
    for (int h = 0; h < idx_heads; ++h) {
        const int qh = qi * idx_heads + h;
        s_q[tid] = d_idx_q[size_t(qh) * size_t(idx_dim) + size_t(tid)];
        __syncthreads();

        if (active) {
            float dot = 0.0f;
#pragma unroll 1
            for (int k = 0; k < kIdxDim; ++k) {
                dot = fmaf(s_q[k], x_row[k], dot);
            }
            sum += fmaxf(0.0f, dot);
        }
        __syncthreads();
    }

    if (in_range) {
        d_scores[size_t(qi) * size_t(score_stride) + size_t(b)] =
            active ? (rsqrtf(static_cast<float>(idx_dim)) * sum) : -INFINITY;
    }
}

// Reconstruct [lo, hi) from a sealed IdxSegment into d_out_idx_pool[(b - block_start) * 128].
// Grid: (hi - lo), Block: (128). SMEM: 0 B.
__global__ __launch_bounds__(128) void idx_reconstruct_scb_kernel(
    const float* __restrict__ d_mu,
    const float* __restrict__ d_u,
    const int8_t* __restrict__ d_codes,
    const uint16_t* __restrict__ d_scales,
    int local_start,
    int out_start,
    int count,
    int rank,
    float* __restrict__ d_out) {
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int tid = threadIdx.x;
    const int local_b = local_start + idx;
    const int n_groups = rank >> 4;
    const uint16_t* s_row = d_scales + size_t(local_b) * size_t(n_groups);
    const int8_t* c_row = d_codes + size_t(local_b) * size_t(rank);
    float val = d_mu[tid];
#pragma unroll 1
    for (int g = 0; g < n_groups; ++g) {
        const float gs = fp16_bits_to_f32(s_row[g]);
        float gacc = 0.0f;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            const int r = g * 16 + k;
            gacc = fmaf(static_cast<float>(c_row[r]), d_u[size_t(r) * kIdxDim + size_t(tid)], gacc);
        }
        val = fmaf(gs, gacc, val);
    }
    d_out[size_t(out_start + idx) * kIdxDim + size_t(tid)] = val;
}

__global__ __launch_bounds__(128) void idx_reconstruct_q8_kernel(
    const int8_t* __restrict__ d_codes,
    const uint16_t* __restrict__ d_scales,
    int local_start,
    int out_start,
    int count,
    float* __restrict__ d_out) {
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int tid = threadIdx.x;
    const int local_b = local_start + idx;
    const float scale = fp16_bits_to_f32(d_scales[size_t(local_b) * 4 + size_t(tid >> 5)]);
    d_out[size_t(out_start + idx) * kIdxDim + size_t(tid)] =
        static_cast<float>(d_codes[size_t(local_b) * kIdxDim + size_t(tid)]) * scale;
}

__global__ __launch_bounds__(128) void idx_reconstruct_q4_kernel(
    const uint8_t* __restrict__ d_codes,
    const uint16_t* __restrict__ d_scales,
    const uint16_t* __restrict__ d_mins,
    int local_start,
    int out_start,
    int count,
    float* __restrict__ d_out) {
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int tid = threadIdx.x;
    const int local_b = local_start + idx;
    const int g = tid >> 4;
    const float scale = fp16_bits_to_f32(d_scales[size_t(local_b) * 8 + size_t(g)]);
    const float mn = fp16_bits_to_f32(d_mins[size_t(local_b) * 8 + size_t(g)]);
    const uint8_t byte = d_codes[size_t(local_b) * 64 + size_t(tid >> 1)];
    d_out[size_t(out_start + idx) * kIdxDim + size_t(tid)] =
        fmaf(static_cast<float>(unpack_u4_nibble(byte, tid & 1)), scale, mn);
}

__global__ __launch_bounds__(128) void idx_reconstruct_hybrid_kernel(
    const uint8_t* __restrict__ d_rope_codes,
    const uint16_t* __restrict__ d_rope_scales,
    const uint16_t* __restrict__ d_rope_mins,
    const float* __restrict__ d_mu,
    const float* __restrict__ d_u,
    const int8_t* __restrict__ d_nope_codes,
    const uint16_t* __restrict__ d_nope_scales,
    int local_start,
    int out_start,
    int count,
    int rank,
    float* __restrict__ d_out) {
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int tid = threadIdx.x;
    const int local_b = local_start + idx;
    float out_v = 0.0f;
    if (tid < kIdxRopeDim) {
        const int g = tid >> 4;
        const float rs = fp16_bits_to_f32(d_rope_scales[size_t(local_b) * 4 + size_t(g)]);
        const float rm = fp16_bits_to_f32(d_rope_mins[size_t(local_b) * 4 + size_t(g)]);
        const uint8_t byte = d_rope_codes[size_t(local_b) * 32 + size_t(tid >> 1)];
        out_v = fmaf(static_cast<float>(unpack_u4_nibble(byte, tid & 1)), rs, rm);
    } else {
        const int nd = tid - kIdxRopeDim;
        const int n_groups = rank >> 4;
        const uint16_t* ns_row = d_nope_scales + size_t(local_b) * size_t(n_groups);
        const int8_t* c_row = d_nope_codes + size_t(local_b) * size_t(rank);
        out_v = d_mu[nd];
#pragma unroll 1
        for (int g = 0; g < n_groups; ++g) {
            const float ns = fp16_bits_to_f32(ns_row[g]);
            float gacc = 0.0f;
#pragma unroll 1
            for (int k = 0; k < 16; ++k) {
                const int r = g * 16 + k;
                gacc = fmaf(static_cast<float>(c_row[r]), d_u[size_t(r) * kIdxNopeDim + size_t(nd)], gacc);
            }
            out_v = fmaf(ns, gacc, out_v);
        }
    }
    d_out[size_t(out_start + idx) * kIdxDim + size_t(tid)] = out_v;
}

// ============================================================================
// Part B: KvBank Kernels (0-shfl, 0-ballot, 0-atomic, priv=0, SMEM <= 5120 B)
// ============================================================================

// Unpack SAW4 K and V for tokens [tok_start, tok_start + n_tokens) into FP32 unrotated arrays
// d_out_k[n_tokens, n_kv, 256] and d_out_v[n_tokens, n_kv, 256] via exact inverse 128-pt WHT.
// Grid: (n_tokens, n_kv), Block: (256). SMEM: 1024 B.
__global__ __launch_bounds__(256) void kv_unpack_saw4_chunk_kernel(
    const uint8_t* __restrict__ d_k_codes,
    const uint16_t* __restrict__ d_k_scales,
    const uint8_t* __restrict__ d_v_codes,
    const uint16_t* __restrict__ d_v_scales,
    int tok_start,
    int n_tokens,
    int n_kv,
    float* __restrict__ d_out_k,
    float* __restrict__ d_out_v) {
    const int lt = blockIdx.x;
    const int kh = blockIdx.y;
    if (lt >= n_tokens || kh >= n_kv) return;
    const int tid = threadIdx.x;
    const int half = tid >> 7;
    const int lane = tid & 127;
    const size_t src_row = size_t(tok_start + lt) * size_t(n_kv) + size_t(kh);
    const size_t dst_row = size_t(lt) * size_t(n_kv) + size_t(kh);

    __shared__ float s_buf[256];

    // Unpack K
    {
        const float ks = fp16_bits_to_f32(d_k_scales[src_row * 2 + size_t(half)]);
        const uint8_t byte = d_k_codes[src_row * 128 + size_t(tid >> 1)];
        s_buf[tid] = static_cast<float>(unpack_s4_nibble(byte, tid & 1)) * ks;
        __syncthreads();
        wht128_inv_smem(s_buf + half * 128, lane);
        d_out_k[dst_row * kKvHeadDim + size_t(tid)] = s_buf[tid];
        __syncthreads();
    }

    // Unpack V
    {
        const float vs = fp16_bits_to_f32(d_v_scales[src_row * 2 + size_t(half)]);
        const uint8_t byte = d_v_codes[src_row * 128 + size_t(tid >> 1)];
        s_buf[tid] = static_cast<float>(unpack_s4_nibble(byte, tid & 1)) * vs;
        __syncthreads();
        wht128_inv_smem(s_buf + half * 128, lane);
        d_out_v[dst_row * kKvHeadDim + size_t(tid)] = s_buf[tid];
    }
}

// Quantize & pack a chunk of unpacked FP32 K/V into KvSegment buffers.
// Grid: (chunk_tokens, n_kv), Block: (256). SMEM: 2560 B.
__global__ __launch_bounds__(256) void kv_quant_pack_chunk_kernel(
    const float* __restrict__ d_tmp_k,
    const float* __restrict__ d_tmp_v,
    const float* __restrict__ d_mu_k,
    const float* __restrict__ d_u_k,
    const float* __restrict__ d_mu_v,
    const float* __restrict__ d_u_v,
    int chunk_offset,
    int chunk_tokens,
    int n_kv,
    int rank_k,
    int rank_v,
    int is_q4,
    uint8_t* __restrict__ d_k_rope_codes,
    uint16_t* __restrict__ d_k_rope_scales,
    uint8_t* __restrict__ d_k_nope_codes,
    uint16_t* __restrict__ d_k_nope_scales,
    uint8_t* __restrict__ d_v_codes,
    uint16_t* __restrict__ d_v_scales) {
    const int lt = blockIdx.x;
    const int kh = blockIdx.y;
    if (lt >= chunk_tokens || kh >= n_kv) return;
    const int tid = threadIdx.x;

    const size_t src_row = size_t(lt) * size_t(n_kv) + size_t(kh);
    const size_t dst_row = size_t(chunk_offset + lt) * size_t(n_kv) + size_t(kh);

    __shared__ float s_x[256];
    __shared__ float s_c[128];
    __shared__ float s_red[256];
    __shared__ int8_t s_q[128];

    // 1) Load K row
    const float kv = d_tmp_k[src_row * kKvHeadDim + size_t(tid)];
    s_x[tid] = kv;
    __syncthreads();

    // 1a) RoPE K [0, 64): group-32 symmetric INT4 [-7, 7]
    s_red[tid] = (tid < kKvRopeDim) ? fabsf(kv) : 0.0f;
    __syncthreads();
    // Uniform barrier group-32 max over all 256 threads (groups 0 and 1 are RoPE K):
    {
        const int g = tid >> 5;
        const int l = tid & 31;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            if (l < off) {
                s_red[g * 32 + l] = fmaxf(s_red[g * 32 + l], s_red[g * 32 + l + off]);
            }
            __syncthreads();
        }
        if (tid < kKvRopeDim) {
            const float max_abs = s_red[g * 32];
            const uint16_t s_bits = f32_to_fp16_bits(max_abs / 7.0f);
            const float scale = fp16_bits_to_f32(s_bits);
            if (l == 0) {
                d_k_rope_scales[dst_row * 2 + size_t(g)] = s_bits;
            }
            s_q[tid] = quant_i4_sym(s_x[tid], scale);
        }
        __syncthreads();
        if (tid < 32) {
            d_k_rope_codes[dst_row * 32 + size_t(tid)] =
                pack_s4_pair(s_q[2 * tid], s_q[2 * tid + 1]);
        }
        __syncthreads();
    }

    // 1b) NoPE K [64, 256): center by mu_k[kh], project onto U_k[kh, rank_k, 192], quantize
    if (tid >= kKvRopeDim) {
        s_x[tid] -= d_mu_k[size_t(kh) * kKvNopeDim + size_t(tid - kKvRopeDim)];
    }
    __syncthreads();

    float ck = 0.0f;
    if (tid < rank_k) {
        const float* uk_row = d_u_k + (size_t(kh) * size_t(rank_k) + size_t(tid)) * kKvNopeDim;
#pragma unroll 1
        for (int d = 0; d < kKvNopeDim; ++d) {
            ck = fmaf(s_x[kKvRopeDim + d], uk_row[d], ck);
        }
    }
    if (tid < 128) s_c[tid] = ck;
    s_red[tid] = (tid < rank_k) ? fabsf(ck) : 0.0f;
    __syncthreads();

    smem_reduce_max<256>(s_red, tid);
    {
        const float max_abs = s_red[0];
        const float qmax = is_q4 ? 7.0f : 127.0f;
        const uint16_t s_bits = f32_to_fp16_bits(max_abs / qmax);
        const float scale = fp16_bits_to_f32(s_bits);
        if (tid == 0) {
            d_k_nope_scales[dst_row] = s_bits;
        }
        if (is_q4) {
            if (tid < 128) {
                s_q[tid] = (tid < rank_k) ? quant_i4_sym(s_c[tid], scale) : int8_t(0);
            }
            __syncthreads();
            const int code_bytes = rank_k >> 1;
            if (tid < code_bytes) {
                d_k_nope_codes[dst_row * size_t(code_bytes) + size_t(tid)] =
                    pack_s4_pair(s_q[2 * tid], s_q[2 * tid + 1]);
            }
        } else {
            if (tid < rank_k) {
                d_k_nope_codes[dst_row * size_t(rank_k) + size_t(tid)] =
                    static_cast<uint8_t>(quant_i8_sym(s_c[tid], scale));
            }
        }
    }
    __syncthreads();

    // 2) Load V row, center by mu_v[kh], project onto U_v[kh, rank_v, 256], quantize
    s_x[tid] = d_tmp_v[src_row * kKvHeadDim + size_t(tid)] -
               d_mu_v[size_t(kh) * kKvHeadDim + size_t(tid)];
    __syncthreads();

    float cv = 0.0f;
    if (tid < rank_v) {
        const float* uv_row = d_u_v + (size_t(kh) * size_t(rank_v) + size_t(tid)) * kKvHeadDim;
#pragma unroll 1
        for (int d = 0; d < kKvHeadDim; ++d) {
            cv = fmaf(s_x[d], uv_row[d], cv);
        }
    }
    if (tid < 128) s_c[tid] = cv;
    s_red[tid] = (tid < rank_v) ? fabsf(cv) : 0.0f;
    __syncthreads();

    smem_reduce_max<256>(s_red, tid);
    {
        const float max_abs = s_red[0];
        const float qmax = is_q4 ? 7.0f : 127.0f;
        const uint16_t s_bits = f32_to_fp16_bits(max_abs / qmax);
        const float scale = fp16_bits_to_f32(s_bits);
        if (tid == 0) {
            d_v_scales[dst_row] = s_bits;
        }
        if (is_q4) {
            if (tid < 128) {
                s_q[tid] = (tid < rank_v) ? quant_i4_sym(s_c[tid], scale) : int8_t(0);
            }
            __syncthreads();
            const int code_bytes = rank_v >> 1;
            if (tid < code_bytes) {
                d_v_codes[dst_row * size_t(code_bytes) + size_t(tid)] =
                    pack_s4_pair(s_q[2 * tid], s_q[2 * tid + 1]);
            }
        } else {
            if (tid < rank_v) {
                d_v_codes[dst_row * size_t(rank_v) + size_t(tid)] =
                    static_cast<uint8_t>(quant_i8_sym(s_c[tid], scale));
            }
        }
    }
}

struct KvSegDesc {
    int token_start;
    int token_end;
    int rank_k;
    int rank_v;
    int is_q4;
    const float* d_mu_k;
    const float* d_u_k;
    const float* d_mu_v;
    const float* d_u_v;
    const uint8_t* d_k_rope_codes;
    const uint16_t* d_k_rope_scales;
    const uint8_t* d_k_nope_codes;
    const uint16_t* d_k_nope_scales;
    const uint8_t* d_v_codes;
    const uint16_t* d_v_scales;
};

// Selected-row attention over sealed KvBank segments + unsealed SAW4 / FP16 hot-tail ring.
// Grid: (n_head, rows), Block: (256).
// SMEM: 4868 B (strictly <= 8192 B), 0-shfl, 0-ballot, 0-atomic, priv=0.
__global__ __launch_bounds__(256) void kv_attend_selected_kernel(
    const KvSegDesc* __restrict__ d_segs,
    int num_segs,
    int sealed_tokens,
    const float* __restrict__ d_q,
    const uint8_t* __restrict__ d_k_codes,
    const uint16_t* __restrict__ d_k_scales,
    const uint8_t* __restrict__ d_v_codes,
    const uint16_t* __restrict__ d_v_scales,
    const uint16_t* __restrict__ d_hot_k,
    const uint16_t* __restrict__ d_hot_v,
    const int* __restrict__ d_sel_ids,
    const int* __restrict__ d_sel_count,
    int sel_cap,
    float* __restrict__ d_out,
    int rows,
    int n_head,
    int n_kv,
    float attn_scale,
    int64_t hot_cold_end) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= n_head || qi >= rows) return;
    const int tid = threadIdx.x;
    const int gqa_group = n_head / n_kv;
    const int kh = h / gqa_group;
    const size_t q_offset = (size_t(qi) * size_t(n_head) + size_t(h)) * kKvHeadDim;

    const int raw_cnt = d_sel_count ? d_sel_count[qi] : 0;
    const int cnt = (raw_cnt > sel_cap) ? sel_cap : raw_cnt;
    if (cnt <= 0) {
        d_out[q_offset + size_t(tid)] = 0.0f;
        return;
    }

    __shared__ float s_q[256];
    __shared__ float s_q_proj[96];
    __shared__ float s_o_global[256];
    __shared__ float s_a_v[96];
    __shared__ float s_red[256];
    __shared__ float s_wht[256];
    __shared__ float s_q_bias;

    s_q[tid] = d_q[q_offset + size_t(tid)];
    s_o_global[tid] = 0.0f;
    __syncthreads();

    float m_glob = -INFINITY;
    float l_glob = 0.0f;

    const int* sel_row = d_sel_ids + size_t(qi) * size_t(sel_cap);

    // 1) Process sealed segments (works for both sorted and unsorted sel_ids).
#pragma unroll 1
    for (int s = 0; s < num_segs; ++s) {
        const KvSegDesc seg = d_segs[s];
        bool has_seg_tok = false;
#pragma unroll 1
        for (int k = 0; k < cnt; ++k) {
            const int p = sel_row[k];
            if (p >= seg.token_start && p < seg.token_end) {
                has_seg_tok = true;
                break;
            }
        }
        if (!has_seg_tok) continue;

        // Project q_nope onto seg.d_mu_k and seg.d_u_k ONCE for this segment.
        s_red[tid] = (tid >= kKvRopeDim)
            ? (s_q[tid] * seg.d_mu_k[size_t(kh) * kKvNopeDim + size_t(tid - kKvRopeDim)])
            : 0.0f;
        __syncthreads();
        smem_reduce_sum<256>(s_red, tid);
        if (tid == 0) {
            s_q_bias = s_red[0];
        }

        if (tid < seg.rank_k) {
            const float* uk_row = seg.d_u_k + (size_t(kh) * size_t(seg.rank_k) + size_t(tid)) * kKvNopeDim;
            float acc = 0.0f;
#pragma unroll 1
            for (int d = 0; d < kKvNopeDim; ++d) {
                acc = fmaf(s_q[kKvRopeDim + d], uk_row[d], acc);
            }
            s_q_proj[tid] = acc;
        }
        if (tid < seg.rank_v) {
            s_a_v[tid] = 0.0f;
        }
        __syncthreads();

        float m_seg = -INFINITY;
        float l_seg = 0.0f;
        const int code_bytes_k = seg.is_q4 ? (seg.rank_k >> 1) : seg.rank_k;
        const int code_bytes_v = seg.is_q4 ? (seg.rank_v >> 1) : seg.rank_v;

#pragma unroll 1
        for (int k = 0; k < cnt; ++k) {
            const int p = sel_row[k];
            if (p < seg.token_start || p >= seg.token_end) continue;
            const int local_t = p - seg.token_start;
            const size_t row = size_t(local_t) * size_t(n_kv) + size_t(kh);

            float contrib = 0.0f;
            if (tid < kKvRopeDim) {
                const float rs = fp16_bits_to_f32(seg.d_k_rope_scales[row * 2 + size_t(tid >> 5)]);
                const uint8_t byte = seg.d_k_rope_codes[row * 32 + size_t(tid >> 1)];
                contrib = s_q[tid] * (static_cast<float>(unpack_s4_nibble(byte, tid & 1)) * rs);
            } else if (tid < kKvRopeDim + seg.rank_k) {
                const int r = tid - kKvRopeDim;
                const float sk = fp16_bits_to_f32(seg.d_k_nope_scales[row]);
                float ck = 0.0f;
                if (seg.is_q4) {
                    const uint8_t byte = seg.d_k_nope_codes[row * size_t(code_bytes_k) + size_t(r >> 1)];
                    ck = static_cast<float>(unpack_s4_nibble(byte, r & 1));
                } else {
                    ck = static_cast<float>(static_cast<int8_t>(
                        seg.d_k_nope_codes[row * size_t(code_bytes_k) + size_t(r)]));
                }
                contrib = (s_q_proj[r] * sk) * ck;
            }
            s_red[tid] = contrib;
            __syncthreads();

            smem_reduce_sum<256>(s_red, tid);
            const float score = (s_red[0] + s_q_bias) * attn_scale;
            const float m_new = fmaxf(m_seg, score);
            const float alpha = (m_seg == -INFINITY) ? 0.0f : expf(m_seg - m_new);
            const float w = expf(score - m_new);
            l_seg = l_seg * alpha + w;
            m_seg = m_new;

            if (tid < seg.rank_v) {
                const float sv = fp16_bits_to_f32(seg.d_v_scales[row]);
                float cv = 0.0f;
                if (seg.is_q4) {
                    const uint8_t byte = seg.d_v_codes[row * size_t(code_bytes_v) + size_t(tid >> 1)];
                    cv = static_cast<float>(unpack_s4_nibble(byte, tid & 1));
                } else {
                    cv = static_cast<float>(static_cast<int8_t>(
                        seg.d_v_codes[row * size_t(code_bytes_v) + size_t(tid)]));
                }
                s_a_v[tid] = fmaf(s_a_v[tid], alpha, (w * sv) * cv);
            }
            __syncthreads();
        }

        // Reconstruct segment output ONCE per segment and online-softmax merge into global.
        float o_seg = l_seg * seg.d_mu_v[size_t(kh) * kKvHeadDim + size_t(tid)];
#pragma unroll 1
        for (int r = 0; r < seg.rank_v; ++r) {
            o_seg = fmaf(s_a_v[r],
                         seg.d_u_v[(size_t(kh) * size_t(seg.rank_v) + size_t(r)) * kKvHeadDim + size_t(tid)],
                         o_seg);
        }

        const float m_new = fmaxf(m_glob, m_seg);
        const float a_glob = (m_glob == -INFINITY) ? 0.0f : expf(m_glob - m_new);
        const float a_seg = (m_seg == -INFINITY) ? 0.0f : expf(m_seg - m_new);
        s_o_global[tid] = s_o_global[tid] * a_glob + o_seg * a_seg;
        l_glob = l_glob * a_glob + l_seg * a_seg;
        m_glob = m_new;
        __syncthreads();

    }

    // 2) Process unsealed tail tokens (p >= sealed_tokens):
    //    Both raw SAW4 and FP16 hot_k/hot_v ring live in the H128 WHT-rotated domain.
    bool has_tail_tok = false;
#pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        if (sel_row[k] >= sealed_tokens) {
            has_tail_tok = true;
            break;
        }
    }
    if (has_tail_tok) {
        const int half = tid >> 7;
        const int lane = tid & 127;
        // Forward-WHT s_q once for all unsealed tail tokens.
        wht128_fwd_smem(s_q + half * 128, lane);

        float m_tail = -INFINITY;
        float l_tail = 0.0f;
        float o_tail_rot = 0.0f;

#pragma unroll 1
        for (int k = 0; k < cnt; ++k) {
            const int p = sel_row[k];
            if (p < sealed_tokens) continue;  // Never dereference VMM-punched raw SAW4!

            const bool is_hot = (d_hot_k != nullptr && d_hot_v != nullptr &&
                                 static_cast<int64_t>(p) >= hot_cold_end);
            float k_val = 0.0f;
            if (is_hot) {
                const size_t hrow = size_t(p & 127) * size_t(n_kv) + size_t(kh);
                k_val = fp16_bits_to_f32(d_hot_k[hrow * kKvHeadDim + size_t(tid)]);
            } else if (d_k_codes != nullptr && d_k_scales != nullptr) {
                const size_t row = size_t(p) * size_t(n_kv) + size_t(kh);
                const float ks = fp16_bits_to_f32(d_k_scales[row * 2 + size_t(half)]);
                const uint8_t byte = d_k_codes[row * 128 + size_t(tid >> 1)];
                k_val = static_cast<float>(unpack_s4_nibble(byte, tid & 1)) * ks;
            }

            s_red[tid] = s_q[tid] * k_val;
            __syncthreads();
            smem_reduce_sum<256>(s_red, tid);

            const float score = s_red[0] * attn_scale;
            const float m_new = fmaxf(m_tail, score);
            const float alpha = (m_tail == -INFINITY) ? 0.0f : expf(m_tail - m_new);
            const float w = expf(score - m_new);
            l_tail = l_tail * alpha + w;
            m_tail = m_new;

            float v_val = 0.0f;
            if (is_hot) {
                const size_t hrow = size_t(p & 127) * size_t(n_kv) + size_t(kh);
                v_val = fp16_bits_to_f32(d_hot_v[hrow * kKvHeadDim + size_t(tid)]);
            } else if (d_v_codes != nullptr && d_v_scales != nullptr) {
                const size_t row = size_t(p) * size_t(n_kv) + size_t(kh);
                const float vs = fp16_bits_to_f32(d_v_scales[row * 2 + size_t(half)]);
                const uint8_t byte = d_v_codes[row * 128 + size_t(tid >> 1)];
                v_val = static_cast<float>(unpack_s4_nibble(byte, tid & 1)) * vs;
            }
            o_tail_rot = fmaf(o_tail_rot, alpha, w * v_val);
            __syncthreads();
        }

        if (l_tail > 0.0f) {
            s_wht[tid] = o_tail_rot;
            __syncthreads();
            wht128_inv_smem(s_wht + half * 128, lane);
            const float o_tail = s_wht[tid];

            const float m_new = fmaxf(m_glob, m_tail);
            const float a_glob = (m_glob == -INFINITY) ? 0.0f : expf(m_glob - m_new);
            const float a_tail = expf(m_tail - m_new);
            s_o_global[tid] = s_o_global[tid] * a_glob + o_tail * a_tail;
            l_glob = l_glob * a_glob + l_tail * a_tail;
            m_glob = m_new;
            __syncthreads();
        }
    }

    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    d_out[q_offset + size_t(tid)] = s_o_global[tid] * inv_l;
}

// Reconstruct tokens [local_start, local_start + count) from a KvSegment, apply exact forward
// 128-pt Rademacher WHT, and repack into saw_h128_g128_k4v4_f16_v2 with q in [-7, 7].
// Grid: (count, n_kv), Block: (256). SMEM: 2304 B.
__global__ __launch_bounds__(256) void kv_reconstruct_saw4_kernel(
    KvSegDesc seg,
    int local_start,
    int out_start,
    int count,
    int n_kv,
    uint8_t* __restrict__ d_out_k_codes,
    uint16_t* __restrict__ d_out_k_scales,
    uint8_t* __restrict__ d_out_v_codes,
    uint16_t* __restrict__ d_out_v_scales) {
    const int idx = blockIdx.x;
    const int kh = blockIdx.y;
    if (idx >= count || kh >= n_kv) return;
    const int tid = threadIdx.x;
    const int half = tid >> 7;
    const int lane = tid & 127;

    const size_t src_row = size_t(local_start + idx) * size_t(n_kv) + size_t(kh);
    const size_t dst_row = size_t(out_start + idx) * size_t(n_kv) + size_t(kh);
    const int code_bytes_k = seg.is_q4 ? (seg.rank_k >> 1) : seg.rank_k;
    const int code_bytes_v = seg.is_q4 ? (seg.rank_v >> 1) : seg.rank_v;

    __shared__ float s_buf[256];
    __shared__ float s_red[256];
    __shared__ int8_t s_q4[256];

    // 1) Reconstruct K -> forward WHT -> pack SAW4 [-7, 7]
    {
        float val = 0.0f;
        if (tid < kKvRopeDim) {
            const float rs = fp16_bits_to_f32(seg.d_k_rope_scales[src_row * 2 + size_t(tid >> 5)]);
            const uint8_t byte = seg.d_k_rope_codes[src_row * 32 + size_t(tid >> 1)];
            val = static_cast<float>(unpack_s4_nibble(byte, tid & 1)) * rs;
        } else {
            const int nd = tid - kKvRopeDim;
            const float sk = fp16_bits_to_f32(seg.d_k_nope_scales[src_row]);
            float acc = 0.0f;
#pragma unroll 1
            for (int r = 0; r < seg.rank_k; ++r) {
                float ck = 0.0f;
                if (seg.is_q4) {
                    const uint8_t byte = seg.d_k_nope_codes[src_row * size_t(code_bytes_k) + size_t(r >> 1)];
                    ck = static_cast<float>(unpack_s4_nibble(byte, r & 1));
                } else {
                    ck = static_cast<float>(static_cast<int8_t>(
                        seg.d_k_nope_codes[src_row * size_t(code_bytes_k) + size_t(r)]));
                }
                acc = fmaf(ck,
                           seg.d_u_k[(size_t(kh) * size_t(seg.rank_k) + size_t(r)) * kKvNopeDim + size_t(nd)],
                           acc);
            }
            val = fmaf(sk, acc, seg.d_mu_k[size_t(kh) * kKvNopeDim + size_t(nd)]);
        }
        s_buf[tid] = val;
        __syncthreads();
        wht128_fwd_smem(s_buf + half * 128, lane);

        s_red[tid] = fabsf(s_buf[tid]);
        __syncthreads();
        // Two independent 128-element max reductions (half 0 and half 1).
#pragma unroll
        for (int off = 64; off > 0; off >>= 1) {
            if (lane < off) {
                s_red[half * 128 + lane] = fmaxf(s_red[half * 128 + lane],
                                                 s_red[half * 128 + lane + off]);
            }
            __syncthreads();
        }
        const float max_abs = s_red[half * 128];
        uint16_t s_bits = 0x3c00u;
        if (max_abs > 0.0f) {
            const float step = fmaxf(max_abs / 7.0f, 1e-6f);
            s_bits = f32_to_fp16_bits(step);
            if (s_bits == 0u) s_bits = 0x0001u;
            if (s_bits >= 0x7c00u) s_bits = 0x7bffu;
        }
        const float scale = fp16_bits_to_f32(s_bits);
        if (lane == 0) {
            d_out_k_scales[dst_row * 2 + size_t(half)] = s_bits;
        }
        s_q4[tid] = quant_i4_sym(s_buf[tid], scale);
        __syncthreads();
        if (tid < 128) {
            d_out_k_codes[dst_row * 128 + size_t(tid)] =
                pack_s4_pair(s_q4[2 * tid], s_q4[2 * tid + 1]);
        }
        __syncthreads();
    }

    // 2) Reconstruct V -> forward WHT -> pack SAW4 [-7, 7]
    {
        const float sv = fp16_bits_to_f32(seg.d_v_scales[src_row]);
        float acc = 0.0f;
#pragma unroll 1
        for (int r = 0; r < seg.rank_v; ++r) {
            float cv = 0.0f;
            if (seg.is_q4) {
                const uint8_t byte = seg.d_v_codes[src_row * size_t(code_bytes_v) + size_t(r >> 1)];
                cv = static_cast<float>(unpack_s4_nibble(byte, r & 1));
            } else {
                cv = static_cast<float>(static_cast<int8_t>(
                    seg.d_v_codes[src_row * size_t(code_bytes_v) + size_t(r)]));
            }
            acc = fmaf(cv,
                       seg.d_u_v[(size_t(kh) * size_t(seg.rank_v) + size_t(r)) * kKvHeadDim + size_t(tid)],
                       acc);
        }
        s_buf[tid] = fmaf(sv, acc, seg.d_mu_v[size_t(kh) * kKvHeadDim + size_t(tid)]);
        __syncthreads();
        wht128_fwd_smem(s_buf + half * 128, lane);

        s_red[tid] = fabsf(s_buf[tid]);
        __syncthreads();
#pragma unroll
        for (int off = 64; off > 0; off >>= 1) {
            if (lane < off) {
                s_red[half * 128 + lane] = fmaxf(s_red[half * 128 + lane],
                                                 s_red[half * 128 + lane + off]);
            }
            __syncthreads();
        }
        const float max_abs = s_red[half * 128];
        uint16_t s_bits = 0x3c00u;
        if (max_abs > 0.0f) {
            const float step = fmaxf(max_abs / 7.0f, 1e-6f);
            s_bits = f32_to_fp16_bits(step);
            if (s_bits == 0u) s_bits = 0x0001u;
            if (s_bits >= 0x7c00u) s_bits = 0x7bffu;
        }
        const float scale = fp16_bits_to_f32(s_bits);
        if (lane == 0) {
            d_out_v_scales[dst_row * 2 + size_t(half)] = s_bits;
        }
        s_q4[tid] = quant_i4_sym(s_buf[tid], scale);
        __syncthreads();
        if (tid < 128) {
            d_out_v_codes[dst_row * 128 + size_t(tid)] =
                pack_s4_pair(s_q4[2 * tid], s_q4[2 * tid + 1]);
        }
    }
}

KvSegDesc make_kv_seg_desc(const KvSegment& seg) {
    KvSegDesc d{};
    d.token_start = seg.token_start;
    d.token_end = seg.token_end;
    d.rank_k = seg.rank_k;
    d.rank_v = seg.rank_v;
    d.is_q4 = (seg.mode == KvMode::scb_q4) ? 1 : 0;
    d.d_mu_k = seg.d_mu_k;
    d.d_u_k = seg.d_u_k;
    d.d_mu_v = seg.d_mu_v;
    d.d_u_v = seg.d_u_v;
    d.d_k_rope_codes = seg.d_k_rope_codes;
    d.d_k_rope_scales = seg.d_k_rope_scales;
    d.d_k_nope_codes = seg.d_k_nope_codes;
    d.d_k_nope_scales = seg.d_k_nope_scales;
    d.d_v_codes = seg.d_v_codes;
    d.d_v_scales = seg.d_v_scales;
    return d;
}

}  // namespace

// ============================================================================
// Public Config + RAII Struct Methods
// ============================================================================

Config parse_config_from_env() {
    Config cfg{};
    cfg.idx_mode = static_cast<IdxMode>(
        herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_COMPRESS_IDX", 0, 0, 4));
    cfg.idx_rank = herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_IDX_RANK", 48, 16, 96);
    require_multiple_of_16("HERD_QSA_IDX_RANK", cfg.idx_rank);

    cfg.idx_nope_rank = herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_IDX_NOPE_RANK", 32, 16, 64);
    require_multiple_of_16("HERD_QSA_IDX_NOPE_RANK", cfg.idx_nope_rank);

    cfg.kv_mode = static_cast<KvMode>(
        herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_COMPRESS_KV", 0, 0, 2));
    cfg.kv_rank_k = herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_KV_RANK_K", 32, 16, 96);
    require_multiple_of_16("HERD_QSA_KV_RANK_K", cfg.kv_rank_k);

    cfg.kv_rank_v = herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_KV_RANK_V", 32, 16, 96);
    require_multiple_of_16("HERD_QSA_KV_RANK_V", cfg.kv_rank_v);

    cfg.segment_tokens = herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_COMPRESS_SEGMENT", 16384, 1024, 1048576);
    cfg.keep_tail_tokens = herd::parse_strict_int_getenv("qsa_compress", "HERD_QSA_COMPRESS_TAIL", 512, 64, 65536);
    return cfg;
}

IdxSegment::~IdxSegment() {
    release();
}

IdxSegment::IdxSegment(IdxSegment&& other) noexcept
    : mode(other.mode),
      block_start(other.block_start),
      block_end(other.block_end),
      idx_dim(other.idx_dim),
      rope_dim(other.rope_dim),
      rank(other.rank),
      device(other.device),
      slab_bytes(other.slab_bytes),
      vmm_slab(std::move(other.vmm_slab)),
      raw_slab(other.raw_slab),
      d_mu(other.d_mu),
      d_u(other.d_u),
      d_codes(other.d_codes),
      d_scales(other.d_scales),
      d_q4_codes(other.d_q4_codes),
      d_mins(other.d_mins),
      d_rope_codes(other.d_rope_codes),
      d_rope_scales(other.d_rope_scales),
      d_rope_mins(other.d_rope_mins) {
    other.raw_slab = nullptr;
    other.slab_bytes = 0;
    other.d_mu = nullptr;
    other.d_u = nullptr;
    other.d_codes = nullptr;
    other.d_scales = nullptr;
    other.d_q4_codes = nullptr;
    other.d_mins = nullptr;
    other.d_rope_codes = nullptr;
    other.d_rope_scales = nullptr;
    other.d_rope_mins = nullptr;
}

IdxSegment& IdxSegment::operator=(IdxSegment&& other) noexcept {
    if (this != &other) {
        release();
        mode = other.mode;
        block_start = other.block_start;
        block_end = other.block_end;
        idx_dim = other.idx_dim;
        rope_dim = other.rope_dim;
        rank = other.rank;
        device = other.device;
        slab_bytes = other.slab_bytes;
        vmm_slab = std::move(other.vmm_slab);
        raw_slab = other.raw_slab;
        d_mu = other.d_mu;
        d_u = other.d_u;
        d_codes = other.d_codes;
        d_scales = other.d_scales;
        d_q4_codes = other.d_q4_codes;
        d_mins = other.d_mins;
        d_rope_codes = other.d_rope_codes;
        d_rope_scales = other.d_rope_scales;
        d_rope_mins = other.d_rope_mins;
        other.raw_slab = nullptr;
        other.slab_bytes = 0;
        other.d_mu = nullptr;
        other.d_u = nullptr;
        other.d_codes = nullptr;
        other.d_scales = nullptr;
        other.d_q4_codes = nullptr;
        other.d_rope_codes = nullptr;
        other.d_rope_scales = nullptr;
    }
    return *this;
}

void IdxSegment::release() noexcept {
    if (vmm_slab) {
        vmm_slab.reset();
    }
    if (raw_slab) {
        DeviceGuard dg(device);
        (void)hipFree(raw_slab);
        raw_slab = nullptr;
    }
    slab_bytes = 0;
    d_mu = nullptr;
    d_u = nullptr;
    d_codes = nullptr;
    d_scales = nullptr;
    d_q4_codes = nullptr;
    d_mins = nullptr;
    d_rope_codes = nullptr;
    d_rope_scales = nullptr;
    d_rope_mins = nullptr;
}

size_t IdxBank::allocated_bytes() const {
    size_t total = 0;
    for (const auto& seg : segments) {
        total += seg.slab_bytes;
    }
    return total;
}

void IdxBank::reset() {
    for (auto& seg : segments) {
        seg.release();
    }
    segments.clear();
    sealed_blocks = 0;
}

KvSegment::~KvSegment() {
    release();
}

KvSegment::KvSegment(KvSegment&& other) noexcept
    : mode(other.mode),
      token_start(other.token_start),
      token_end(other.token_end),
      n_kv(other.n_kv),
      head_dim(other.head_dim),
      rope_dim(other.rope_dim),
      rank_k(other.rank_k),
      rank_v(other.rank_v),
      device(other.device),
      slab_bytes(other.slab_bytes),
      vmm_slab(std::move(other.vmm_slab)),
      raw_slab(other.raw_slab),
      d_mu_k(other.d_mu_k),
      d_u_k(other.d_u_k),
      d_mu_v(other.d_mu_v),
      d_u_v(other.d_u_v),
      d_k_rope_codes(other.d_k_rope_codes),
      d_k_rope_scales(other.d_k_rope_scales),
      d_k_nope_codes(other.d_k_nope_codes),
      d_k_nope_scales(other.d_k_nope_scales),
      d_v_codes(other.d_v_codes),
      d_v_scales(other.d_v_scales) {
    other.raw_slab = nullptr;
    other.slab_bytes = 0;
    other.d_mu_k = nullptr;
    other.d_u_k = nullptr;
    other.d_mu_v = nullptr;
    other.d_u_v = nullptr;
    other.d_k_rope_codes = nullptr;
    other.d_k_rope_scales = nullptr;
    other.d_k_nope_codes = nullptr;
    other.d_k_nope_scales = nullptr;
    other.d_v_codes = nullptr;
    other.d_v_scales = nullptr;
}

KvSegment& KvSegment::operator=(KvSegment&& other) noexcept {
    if (this != &other) {
        release();
        mode = other.mode;
        token_start = other.token_start;
        token_end = other.token_end;
        n_kv = other.n_kv;
        head_dim = other.head_dim;
        rope_dim = other.rope_dim;
        rank_k = other.rank_k;
        rank_v = other.rank_v;
        device = other.device;
        slab_bytes = other.slab_bytes;
        vmm_slab = std::move(other.vmm_slab);
        raw_slab = other.raw_slab;
        d_mu_k = other.d_mu_k;
        d_u_k = other.d_u_k;
        d_mu_v = other.d_mu_v;
        d_u_v = other.d_u_v;
        d_k_rope_codes = other.d_k_rope_codes;
        d_k_rope_scales = other.d_k_rope_scales;
        d_k_nope_codes = other.d_k_nope_codes;
        d_k_nope_scales = other.d_k_nope_scales;
        d_v_codes = other.d_v_codes;
        d_v_scales = other.d_v_scales;
        other.raw_slab = nullptr;
        other.slab_bytes = 0;
        other.d_mu_k = nullptr;
        other.d_u_k = nullptr;
        other.d_mu_v = nullptr;
        other.d_u_v = nullptr;
        other.d_k_rope_codes = nullptr;
        other.d_k_rope_scales = nullptr;
        other.d_k_nope_codes = nullptr;
        other.d_k_nope_scales = nullptr;
        other.d_v_codes = nullptr;
        other.d_v_scales = nullptr;
    }
    return *this;
}

void KvSegment::release() noexcept {
    if (vmm_slab) {
        vmm_slab.reset();
    }
    if (raw_slab) {
        DeviceGuard dg(device);
        (void)hipFree(raw_slab);
        raw_slab = nullptr;
    }
    slab_bytes = 0;
    d_mu_k = nullptr;
    d_u_k = nullptr;
    d_mu_v = nullptr;
    d_u_v = nullptr;
    d_k_rope_codes = nullptr;
    d_k_rope_scales = nullptr;
    d_k_nope_codes = nullptr;
    d_k_nope_scales = nullptr;
    d_v_codes = nullptr;
    d_v_scales = nullptr;
}

size_t KvBank::allocated_bytes() const {
    size_t total = 0;
    for (const auto& seg : segments) {
        total += seg.slab_bytes;
    }
    return total;
}

void KvBank::reset() {
    for (auto& seg : segments) {
        seg.release();
    }
    segments.clear();
    sealed_tokens = 0;
}

// ============================================================================
// Public Part A: IdxBank Operations
// ============================================================================

bool seal_idx_segment(
    IdxBank& bank,
    const Config& cfg,
    const float* d_idx_pool,
    int block_start,
    int block_end,
    int idx_dim,
    int idx_block,
    int device,
    void* stream) {
    if (cfg.idx_mode == IdxMode::off || d_idx_pool == nullptr) return false;
    if (block_start < 0 || block_end <= block_start) return false;
    if (idx_dim != kIdxDim || idx_block <= 0) return false;

    const int n_blocks = block_end - block_start;
    DeviceGuard dg(device);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    IdxSegment seg{};
    seg.mode = cfg.idx_mode;
    seg.block_start = block_start;
    seg.block_end = block_end;
    seg.idx_dim = idx_dim;
    seg.rope_dim = kIdxRopeDim;
    seg.device = device;

    const float* d_src = d_idx_pool + size_t(block_start) * size_t(idx_dim);
    size_t offset = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        const size_t off = align_up(offset, 64);
        offset = off + bytes;
        return off;
    };

    size_t off_mu = 0, off_u = 0, off_codes = 0, off_scales = 0;
    size_t off_q4 = 0, off_mins = 0, off_rope_codes = 0, off_rope_scales = 0, off_rope_mins = 0;

    if (cfg.idx_mode == IdxMode::scb) {
        if (cfg.idx_rank < 16 || cfg.idx_rank > 96 || (cfg.idx_rank % 16) != 0) return false;
        seg.rank = cfg.idx_rank;
        off_mu = reserve(size_t(kIdxDim) * sizeof(float));
        off_u = reserve(size_t(seg.rank) * size_t(kIdxDim) * sizeof(float));
        off_codes = reserve(size_t(n_blocks) * size_t(seg.rank) * sizeof(int8_t));
        off_scales = reserve(size_t(n_blocks) * size_t(seg.rank >> 4) * sizeof(uint16_t));
    } else if (cfg.idx_mode == IdxMode::q8) {
        off_codes = reserve(size_t(n_blocks) * size_t(kIdxDim) * sizeof(int8_t));
        off_scales = reserve(size_t(n_blocks) * 4 * sizeof(uint16_t));
    } else if (cfg.idx_mode == IdxMode::q4) {
        off_q4 = reserve(size_t(n_blocks) * 64 * sizeof(uint8_t));
        off_scales = reserve(size_t(n_blocks) * 8 * sizeof(uint16_t));
        off_mins = reserve(size_t(n_blocks) * 8 * sizeof(uint16_t));
    } else if (cfg.idx_mode == IdxMode::hybrid) {
        if (cfg.idx_nope_rank < 16 || cfg.idx_nope_rank > 64 || (cfg.idx_nope_rank % 16) != 0) {
            return false;
        }
        seg.rank = cfg.idx_nope_rank;
        off_rope_codes = reserve(size_t(n_blocks) * 32 * sizeof(uint8_t));
        off_rope_scales = reserve(size_t(n_blocks) * 4 * sizeof(uint16_t));
        off_rope_mins = reserve(size_t(n_blocks) * 4 * sizeof(uint16_t));
        off_mu = reserve(size_t(kIdxNopeDim) * sizeof(float));
        off_u = reserve(size_t(seg.rank) * size_t(kIdxNopeDim) * sizeof(float));
        off_codes = reserve(size_t(n_blocks) * size_t(seg.rank) * sizeof(int8_t));
        off_scales = reserve(size_t(n_blocks) * size_t(seg.rank >> 4) * sizeof(uint16_t));
    } else {
        return false;
    }

    seg.slab_bytes = offset;
    void* base = allocate_slab(offset, device, seg.vmm_slab, seg.raw_slab);
    if (!base) return false;
    uint8_t* p = static_cast<uint8_t*>(base);

    if (cfg.idx_mode == IdxMode::scb) {
        seg.d_mu = reinterpret_cast<float*>(p + off_mu);
        seg.d_u = reinterpret_cast<float*>(p + off_u);
        seg.d_codes = reinterpret_cast<int8_t*>(p + off_codes);
        seg.d_scales = reinterpret_cast<uint16_t*>(p + off_scales);

        if (!compute_mean_and_basis_device(d_src, n_blocks, kIdxDim, 0, kIdxDim, seg.rank,
                                           seg.d_mu, seg.d_u, st)) {
            return false;
        }
        idx_project_scb_i8_kernel<<<n_blocks, 128, 0, st>>>(
            d_src, seg.d_mu, seg.d_u, n_blocks, kIdxDim, 0, kIdxDim, seg.rank,
            seg.d_codes, seg.d_scales);
    } else if (cfg.idx_mode == IdxMode::q8) {
        seg.d_codes = reinterpret_cast<int8_t*>(p + off_codes);
        seg.d_scales = reinterpret_cast<uint16_t*>(p + off_scales);
        idx_quant_q8_kernel<<<n_blocks, 128, 0, st>>>(d_src, n_blocks, seg.d_codes, seg.d_scales);
    } else if (cfg.idx_mode == IdxMode::q4) {
        seg.d_q4_codes = reinterpret_cast<uint8_t*>(p + off_q4);
        seg.d_scales = reinterpret_cast<uint16_t*>(p + off_scales);
        seg.d_mins = reinterpret_cast<uint16_t*>(p + off_mins);
        idx_quant_q4_kernel<<<n_blocks, 128, 0, st>>>(
            d_src, n_blocks, kIdxDim, kIdxDim, seg.d_q4_codes, seg.d_scales, seg.d_mins);
    } else if (cfg.idx_mode == IdxMode::hybrid) {
        seg.d_rope_codes = reinterpret_cast<uint8_t*>(p + off_rope_codes);
        seg.d_rope_scales = reinterpret_cast<uint16_t*>(p + off_rope_scales);
        seg.d_rope_mins = reinterpret_cast<uint16_t*>(p + off_rope_mins);
        seg.d_mu = reinterpret_cast<float*>(p + off_mu);
        seg.d_u = reinterpret_cast<float*>(p + off_u);
        seg.d_codes = reinterpret_cast<int8_t*>(p + off_codes);
        seg.d_scales = reinterpret_cast<uint16_t*>(p + off_scales);

        idx_quant_q4_kernel<<<n_blocks, 128, 0, st>>>(
            d_src, n_blocks, kIdxDim, kIdxRopeDim, seg.d_rope_codes, seg.d_rope_scales, seg.d_rope_mins);
        if (!check_hip(hipGetLastError(), "idx_quant_q4_kernel(hybrid rope)")) {
            return false;
        }
        if (!compute_mean_and_basis_device(d_src, n_blocks, kIdxDim, kIdxRopeDim, kIdxNopeDim,
                                           seg.rank, seg.d_mu, seg.d_u, st)) {
            return false;
        }
        idx_project_scb_i8_kernel<<<n_blocks, 128, 0, st>>>(
            d_src, seg.d_mu, seg.d_u, n_blocks, kIdxDim, kIdxRopeDim, kIdxNopeDim, seg.rank,
            seg.d_codes, seg.d_scales);
    }

    if (!check_hip(hipGetLastError(), "seal_idx_segment kernel")) {
        return false;
    }

    bank.idx_dim = idx_dim;
    bank.idx_block = idx_block;
    bank.device = device;
    bank.sealed_blocks = std::max(bank.sealed_blocks, block_end);
    bank.segments.push_back(std::move(seg));
    return true;
}

bool score_idx_bank(
    const IdxBank& bank,
    const float* d_idx_q,
    const float* d_idx_pool,
    float* d_scores,
    int rows,
    int idx_heads,
    int idx_dim,
    int idx_block,
    int score_stride,
    int64_t pos,
    const int* d_at,
    void* stream) {
    if (rows <= 0 || score_stride <= 0) return true;
    if (!d_idx_q || !d_scores || idx_heads <= 0 || idx_dim != kIdxDim || idx_block <= 0) {
        return false;
    }

    DeviceGuard dg(bank.device);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    // Allocate scratch once for max rank across segments if any scb/hybrid segment exists.
    int max_rank = 0;
    for (const auto& seg : bank.segments) {
        if (seg.mode == IdxMode::scb || seg.mode == IdxMode::hybrid) {
            max_rank = std::max(max_rank, seg.rank);
        }
    }

    float* d_q_proj = nullptr;
    float* d_q_bias = nullptr;
    const int total_qh = rows * idx_heads;
    if (max_rank > 0) {
        if (!check_hip(hipMalloc(&d_q_proj, size_t(total_qh) * size_t(max_rank) * sizeof(float)),
                       "malloc d_q_proj") ||
            !check_hip(hipMalloc(&d_q_bias, size_t(total_qh) * sizeof(float)),
                       "malloc d_q_bias")) {
            if (d_q_proj) (void)hipFree(d_q_proj);
            if (d_q_bias) (void)hipFree(d_q_bias);
            return false;
        }
    }

    bool ok = true;
    for (const auto& seg : bank.segments) {
        if (seg.block_start >= score_stride) continue;
        const int seg_end = std::min(seg.block_end, score_stride);
        const int n_seg_blocks = seg_end - seg.block_start;
        if (n_seg_blocks <= 0) continue;

        dim3 grid((n_seg_blocks + 127) / 128, rows);
        if (seg.mode == IdxMode::scb) {
            idx_project_query_kernel<<<total_qh, 128, 0, st>>>(
                d_idx_q, seg.d_mu, seg.d_u, total_qh, idx_dim, 0, kIdxDim, seg.rank,
                d_q_proj, d_q_bias);
            idx_score_scb_kernel<<<grid, 128, 0, st>>>(
                d_q_proj, d_q_bias, seg.d_codes, seg.d_scales,
                seg.block_start, n_seg_blocks, seg.rank,
                rows, idx_heads, idx_dim, idx_block, score_stride, pos, d_at, d_scores);
        } else if (seg.mode == IdxMode::hybrid) {
            idx_project_query_kernel<<<total_qh, 128, 0, st>>>(
                d_idx_q, seg.d_mu, seg.d_u, total_qh, idx_dim, kIdxRopeDim, kIdxNopeDim, seg.rank,
                d_q_proj, d_q_bias);
            idx_score_hybrid_kernel<<<grid, 128, 0, st>>>(
                d_idx_q, d_q_proj, d_q_bias,
                seg.d_rope_codes, seg.d_rope_scales, seg.d_rope_mins, seg.d_codes, seg.d_scales,
                seg.block_start, n_seg_blocks, seg.rank,
                rows, idx_heads, idx_dim, idx_block, score_stride, pos, d_at, d_scores);
        } else if (seg.mode == IdxMode::q8) {
            idx_score_q8_kernel<<<grid, 128, 0, st>>>(
                d_idx_q, seg.d_codes, seg.d_scales,
                seg.block_start, n_seg_blocks,
                rows, idx_heads, idx_dim, idx_block, score_stride, pos, d_at, d_scores);
        } else if (seg.mode == IdxMode::q4) {
            idx_score_q4_kernel<<<grid, 128, 0, st>>>(
                d_idx_q, seg.d_q4_codes, seg.d_scales, seg.d_mins,
                seg.block_start, n_seg_blocks,
                rows, idx_heads, idx_dim, idx_block, score_stride, pos, d_at, d_scores);
        }
        if (!check_hip(hipGetLastError(), "idx_score segment kernel")) {
            ok = false;
            break;
        }
    }

    if (ok && bank.sealed_blocks < score_stride) {
        const int tail_blocks = score_stride - bank.sealed_blocks;
        dim3 grid((tail_blocks + 127) / 128, rows);
        idx_score_raw_tail_kernel<<<grid, 128, 0, st>>>(
            d_idx_q, d_idx_pool, bank.sealed_blocks,
            rows, idx_heads, idx_dim, idx_block, score_stride, pos, d_at, d_scores);
        if (!check_hip(hipGetLastError(), "idx_score_raw_tail_kernel")) {
            ok = false;
        }
    }

    if (d_q_proj || d_q_bias) {
        (void)hipStreamSynchronize(st);
        if (d_q_proj) (void)hipFree(d_q_proj);
        if (d_q_bias) (void)hipFree(d_q_bias);
    }
    return ok;
}

bool reconstruct_idx_range(
    const IdxBank& bank,
    int block_start,
    int block_end,
    float* d_out_idx_pool,
    void* stream) {
    if (block_start < 0 || block_end < block_start) return false;
    if (block_end == block_start) return true;
    if (!d_out_idx_pool) return false;

    DeviceGuard dg(bank.device);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    int covered = 0;
    for (const auto& seg : bank.segments) {
        const int lo = std::max(block_start, seg.block_start);
        const int hi = std::min(block_end, seg.block_end);
        if (hi <= lo) continue;
        const int count = hi - lo;
        const int local_start = lo - seg.block_start;
        const int out_start = lo - block_start;
        if (seg.mode == IdxMode::scb) {
            idx_reconstruct_scb_kernel<<<count, 128, 0, st>>>(
                seg.d_mu, seg.d_u, seg.d_codes, seg.d_scales,
                local_start, out_start, count, seg.rank, d_out_idx_pool);
        } else if (seg.mode == IdxMode::q8) {
            idx_reconstruct_q8_kernel<<<count, 128, 0, st>>>(
                seg.d_codes, seg.d_scales, local_start, out_start, count, d_out_idx_pool);
        } else if (seg.mode == IdxMode::q4) {
            idx_reconstruct_q4_kernel<<<count, 128, 0, st>>>(
                seg.d_q4_codes, seg.d_scales, seg.d_mins, local_start, out_start, count, d_out_idx_pool);
        } else if (seg.mode == IdxMode::hybrid) {
            idx_reconstruct_hybrid_kernel<<<count, 128, 0, st>>>(
                seg.d_rope_codes, seg.d_rope_scales, seg.d_rope_mins, seg.d_mu, seg.d_u,
                seg.d_codes, seg.d_scales, local_start, out_start, count, seg.rank, d_out_idx_pool);
        }
        if (!check_hip(hipGetLastError(), "idx_reconstruct kernel")) {
            return false;
        }
        covered += count;
    }
    return covered == (block_end - block_start);
}

// ============================================================================
// Public Part B: KvBank Operations
// ============================================================================

bool seal_kv_segment(
    KvBank& bank,
    const Config& cfg,
    const uint8_t* d_k_codes,
    const uint16_t* d_k_scales,
    const uint8_t* d_v_codes,
    const uint16_t* d_v_scales,
    int token_start,
    int token_end,
    int n_kv,
    int head_dim,
    int rope_dim,
    int device,
    void* stream) {
    if (cfg.kv_mode == KvMode::off) return false;
    if (!d_k_codes || !d_k_scales || !d_v_codes || !d_v_scales) return false;
    if (token_start < 0 || token_end <= token_start) return false;
    if (n_kv <= 0 || head_dim != kKvHeadDim || rope_dim != kKvRopeDim) return false;
    if (cfg.kv_rank_k < 16 || cfg.kv_rank_k > 96 || (cfg.kv_rank_k % 16) != 0) return false;
    if (cfg.kv_rank_v < 16 || cfg.kv_rank_v > 96 || (cfg.kv_rank_v % 16) != 0) return false;

    const int n_tokens = token_end - token_start;
    const bool is_q4 = (cfg.kv_mode == KvMode::scb_q4);
    const int code_bytes_k = is_q4 ? (cfg.kv_rank_k >> 1) : cfg.kv_rank_k;
    const int code_bytes_v = is_q4 ? (cfg.kv_rank_v >> 1) : cfg.kv_rank_v;

    DeviceGuard dg(device);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    KvSegment seg{};
    seg.mode = cfg.kv_mode;
    seg.token_start = token_start;
    seg.token_end = token_end;
    seg.n_kv = n_kv;
    seg.head_dim = head_dim;
    seg.rope_dim = rope_dim;
    seg.rank_k = cfg.kv_rank_k;
    seg.rank_v = cfg.kv_rank_v;
    seg.device = device;

    size_t offset = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        const size_t off = align_up(offset, 64);
        offset = off + bytes;
        return off;
    };

    const size_t off_mu_k = reserve(size_t(n_kv) * kKvNopeDim * sizeof(float));
    const size_t off_u_k = reserve(size_t(n_kv) * size_t(seg.rank_k) * kKvNopeDim * sizeof(float));
    const size_t off_mu_v = reserve(size_t(n_kv) * kKvHeadDim * sizeof(float));
    const size_t off_u_v = reserve(size_t(n_kv) * size_t(seg.rank_v) * kKvHeadDim * sizeof(float));

    const size_t n_rows_all = size_t(n_tokens) * size_t(n_kv);
    const size_t off_k_rope_codes = reserve(n_rows_all * 32 * sizeof(uint8_t));
    const size_t off_k_rope_scales = reserve(n_rows_all * 2 * sizeof(uint16_t));
    const size_t off_k_nope_codes = reserve(n_rows_all * size_t(code_bytes_k) * sizeof(uint8_t));
    const size_t off_k_nope_scales = reserve(n_rows_all * sizeof(uint16_t));
    const size_t off_v_codes = reserve(n_rows_all * size_t(code_bytes_v) * sizeof(uint8_t));
    const size_t off_v_scales = reserve(n_rows_all * sizeof(uint16_t));

    seg.slab_bytes = offset;
    void* base = allocate_slab(offset, device, seg.vmm_slab, seg.raw_slab);
    if (!base) return false;
    uint8_t* p = static_cast<uint8_t*>(base);

    seg.d_mu_k = reinterpret_cast<float*>(p + off_mu_k);
    seg.d_u_k = reinterpret_cast<float*>(p + off_u_k);
    seg.d_mu_v = reinterpret_cast<float*>(p + off_mu_v);
    seg.d_u_v = reinterpret_cast<float*>(p + off_u_v);
    seg.d_k_rope_codes = reinterpret_cast<uint8_t*>(p + off_k_rope_codes);
    seg.d_k_rope_scales = reinterpret_cast<uint16_t*>(p + off_k_rope_scales);
    seg.d_k_nope_codes = reinterpret_cast<uint8_t*>(p + off_k_nope_codes);
    seg.d_k_nope_scales = reinterpret_cast<uint16_t*>(p + off_k_nope_scales);
    seg.d_v_codes = reinterpret_cast<uint8_t*>(p + off_v_codes);
    seg.d_v_scales = reinterpret_cast<uint16_t*>(p + off_v_scales);

    const int chunk_cap = std::min(n_tokens, kSealChunkTokens);
    const bool single_chunk = (n_tokens <= chunk_cap);
    const size_t tmp_elems = size_t(chunk_cap) * size_t(n_kv) * kKvHeadDim;

    float* d_tmp_k = nullptr;
    float* d_tmp_v = nullptr;
    double* d_partial = nullptr;
    double* d_gram = nullptr;

    auto cleanup_temps = [&]() {
        if (d_gram) (void)hipFree(d_gram);
        if (d_partial) (void)hipFree(d_partial);
        if (d_tmp_v) (void)hipFree(d_tmp_v);
        if (d_tmp_k) (void)hipFree(d_tmp_k);
    };

    const int max_mean_blocks = 64;
    if (!check_hip(hipMalloc(&d_tmp_k, tmp_elems * sizeof(float)), "malloc d_tmp_k") ||
        !check_hip(hipMalloc(&d_tmp_v, tmp_elems * sizeof(float)), "malloc d_tmp_v") ||
        !check_hip(hipMalloc(&d_partial, size_t(max_mean_blocks) * kKvHeadDim * sizeof(double)),
                   "malloc d_partial") ||
        !check_hip(hipMalloc(&d_gram, size_t(kKvHeadDim) * kKvHeadDim * sizeof(double)),
                   "malloc d_gram")) {
        cleanup_temps();
        return false;
    }

    const int row_stride = n_kv * kKvHeadDim;
    std::vector<double> sum_k(size_t(n_kv) * kKvNopeDim, 0.0);
    std::vector<double> sum_v(size_t(n_kv) * kKvHeadDim, 0.0);
    std::vector<double> h_partial(size_t(max_mean_blocks) * kKvHeadDim);

    // Pass 1: Mean accumulation across chunks.
    for (int c0 = 0; c0 < n_tokens; c0 += chunk_cap) {
        const int cnt = std::min(chunk_cap, n_tokens - c0);
        dim3 ugrid(cnt, n_kv);
        kv_unpack_saw4_chunk_kernel<<<ugrid, 256, 0, st>>>(
            d_k_codes, d_k_scales, d_v_codes, d_v_scales,
            token_start + c0, cnt, n_kv, d_tmp_k, d_tmp_v);
        if (!check_hip(hipGetLastError(), "kv_unpack_saw4_chunk_kernel(pass1)")) {
            cleanup_temps();
            return false;
        }
        const int nb = std::min(max_mean_blocks, std::max(1, (cnt + 63) / 64));
        for (int kh = 0; kh < n_kv; ++kh) {
            // NoPE K mean
            partial_mean_kernel<<<nb, 256, 0, st>>>(
                d_tmp_k, cnt, row_stride, kh * kKvHeadDim + kKvRopeDim, kKvNopeDim, d_partial);
            if (!check_hip(hipMemcpyAsync(h_partial.data(), d_partial,
                                          size_t(nb) * kKvNopeDim * sizeof(double),
                                          hipMemcpyDeviceToHost, st),
                           "memcpy mean_k") ||
                !check_hip(hipStreamSynchronize(st), "sync mean_k")) {
                cleanup_temps();
                return false;
            }
            for (int d = 0; d < kKvNopeDim; ++d) {
                double s = 0.0;
                for (int b = 0; b < nb; ++b) s += h_partial[size_t(b) * kKvNopeDim + size_t(d)];
                sum_k[size_t(kh) * kKvNopeDim + size_t(d)] += s;
            }

            // V mean
            partial_mean_kernel<<<nb, 256, 0, st>>>(
                d_tmp_v, cnt, row_stride, kh * kKvHeadDim, kKvHeadDim, d_partial);
            if (!check_hip(hipMemcpyAsync(h_partial.data(), d_partial,
                                          size_t(nb) * kKvHeadDim * sizeof(double),
                                          hipMemcpyDeviceToHost, st),
                           "memcpy mean_v") ||
                !check_hip(hipStreamSynchronize(st), "sync mean_v")) {
                cleanup_temps();
                return false;
            }
            for (int d = 0; d < kKvHeadDim; ++d) {
                double s = 0.0;
                for (int b = 0; b < nb; ++b) s += h_partial[size_t(b) * kKvHeadDim + size_t(d)];
                sum_v[size_t(kh) * kKvHeadDim + size_t(d)] += s;
            }
        }
    }

    std::vector<float> h_mu_k(size_t(n_kv) * kKvNopeDim);
    std::vector<float> h_mu_v(size_t(n_kv) * kKvHeadDim);
    const double inv_n = 1.0 / static_cast<double>(n_tokens);
    for (size_t i = 0; i < h_mu_k.size(); ++i) h_mu_k[i] = static_cast<float>(sum_k[i] * inv_n);
    for (size_t i = 0; i < h_mu_v.size(); ++i) h_mu_v[i] = static_cast<float>(sum_v[i] * inv_n);

    if (!check_hip(hipMemcpyAsync(seg.d_mu_k, h_mu_k.data(), h_mu_k.size() * sizeof(float),
                                  hipMemcpyHostToDevice, st),
                   "upload mu_k") ||
        !check_hip(hipMemcpyAsync(seg.d_mu_v, h_mu_v.data(), h_mu_v.size() * sizeof(float),
                                  hipMemcpyHostToDevice, st),
                   "upload mu_v")) {
        cleanup_temps();
        return false;
    }

    // Pass 2: Centered Gram accumulation across chunks.
    std::vector<std::vector<double>> gram_k(size_t(n_kv), std::vector<double>(size_t(kKvNopeDim) * kKvNopeDim, 0.0));
    std::vector<std::vector<double>> gram_v(size_t(n_kv), std::vector<double>(size_t(kKvHeadDim) * kKvHeadDim, 0.0));
    std::vector<double> h_gram_buf(size_t(kKvHeadDim) * kKvHeadDim);

    for (int c0 = 0; c0 < n_tokens; c0 += chunk_cap) {
        const int cnt = std::min(chunk_cap, n_tokens - c0);
        if (!single_chunk) {
            dim3 ugrid(cnt, n_kv);
            kv_unpack_saw4_chunk_kernel<<<ugrid, 256, 0, st>>>(
                d_k_codes, d_k_scales, d_v_codes, d_v_scales,
                token_start + c0, cnt, n_kv, d_tmp_k, d_tmp_v);
            if (!check_hip(hipGetLastError(), "kv_unpack_saw4_chunk_kernel(pass2)")) {
                cleanup_temps();
                return false;
            }
        }
        for (int kh = 0; kh < n_kv; ++kh) {
            // NoPE K Gram (192 x 192)
            {
                const int tiles = kKvNopeDim / 16;
                dim3 ggrid(tiles, tiles);
                centered_gram_tile16_kernel<<<ggrid, 256, 0, st>>>(
                    d_tmp_k, seg.d_mu_k + size_t(kh) * kKvNopeDim,
                    cnt, row_stride, kh * kKvHeadDim + kKvRopeDim, kKvNopeDim, d_gram);
                const size_t n_el = size_t(kKvNopeDim) * kKvNopeDim;
                if (!check_hip(hipMemcpyAsync(h_gram_buf.data(), d_gram, n_el * sizeof(double),
                                              hipMemcpyDeviceToHost, st),
                               "memcpy gram_k") ||
                    !check_hip(hipStreamSynchronize(st), "sync gram_k")) {
                    cleanup_temps();
                    return false;
                }
                for (size_t i = 0; i < n_el; ++i) gram_k[size_t(kh)][i] += h_gram_buf[i];
            }
            // Full V Gram (256 x 256)
            {
                const int tiles = kKvHeadDim / 16;
                dim3 ggrid(tiles, tiles);
                centered_gram_tile16_kernel<<<ggrid, 256, 0, st>>>(
                    d_tmp_v, seg.d_mu_v + size_t(kh) * kKvHeadDim,
                    cnt, row_stride, kh * kKvHeadDim, kKvHeadDim, d_gram);
                const size_t n_el = size_t(kKvHeadDim) * kKvHeadDim;
                if (!check_hip(hipMemcpyAsync(h_gram_buf.data(), d_gram, n_el * sizeof(double),
                                              hipMemcpyDeviceToHost, st),
                               "memcpy gram_v") ||
                    !check_hip(hipStreamSynchronize(st), "sync gram_v")) {
                    cleanup_temps();
                    return false;
                }
                for (size_t i = 0; i < n_el; ++i) gram_v[size_t(kh)][i] += h_gram_buf[i];
            }
        }
    }

    // Solve deterministic Jacobi eigendecomposition per KV head and upload U_k, U_v.
    for (int kh = 0; kh < n_kv; ++kh) {
        auto& gk = gram_k[size_t(kh)];
        for (int i = 0; i < kKvNopeDim; ++i) {
            for (int j = i + 1; j < kKvNopeDim; ++j) {
                const double avg = 0.5 * (gk[size_t(i) * kKvNopeDim + size_t(j)] +
                                          gk[size_t(j) * kKvNopeDim + size_t(i)]);
                gk[size_t(i) * kKvNopeDim + size_t(j)] = avg;
                gk[size_t(j) * kKvNopeDim + size_t(i)] = avg;
            }
        }
        std::vector<float> uk = compute_top_eigenvectors_jacobi(kKvNopeDim, seg.rank_k, std::move(gk));
        if (!check_hip(hipMemcpyAsync(seg.d_u_k + size_t(kh) * size_t(seg.rank_k) * kKvNopeDim,
                                      uk.data(), uk.size() * sizeof(float),
                                      hipMemcpyHostToDevice, st),
                       "upload u_k") ||
            !check_hip(hipStreamSynchronize(st), "sync u_k")) {
            cleanup_temps();
            return false;
        }

        auto& gv = gram_v[size_t(kh)];
        for (int i = 0; i < kKvHeadDim; ++i) {
            for (int j = i + 1; j < kKvHeadDim; ++j) {
                const double avg = 0.5 * (gv[size_t(i) * kKvHeadDim + size_t(j)] +
                                          gv[size_t(j) * kKvHeadDim + size_t(i)]);
                gv[size_t(i) * kKvHeadDim + size_t(j)] = avg;
                gv[size_t(j) * kKvHeadDim + size_t(i)] = avg;
            }
        }
        std::vector<float> uv = compute_top_eigenvectors_jacobi(kKvHeadDim, seg.rank_v, std::move(gv));
        if (!check_hip(hipMemcpyAsync(seg.d_u_v + size_t(kh) * size_t(seg.rank_v) * kKvHeadDim,
                                      uv.data(), uv.size() * sizeof(float),
                                      hipMemcpyHostToDevice, st),
                       "upload u_v") ||
            !check_hip(hipStreamSynchronize(st), "sync u_v")) {
            cleanup_temps();
            return false;
        }
    }

    // Pass 3: Project, quantize, and pack all tokens.
    for (int c0 = 0; c0 < n_tokens; c0 += chunk_cap) {
        const int cnt = std::min(chunk_cap, n_tokens - c0);
        dim3 qgrid(cnt, n_kv);
        if (!single_chunk) {
            kv_unpack_saw4_chunk_kernel<<<qgrid, 256, 0, st>>>(
                d_k_codes, d_k_scales, d_v_codes, d_v_scales,
                token_start + c0, cnt, n_kv, d_tmp_k, d_tmp_v);
            if (!check_hip(hipGetLastError(), "kv_unpack_saw4_chunk_kernel(pass3)")) {
                cleanup_temps();
                return false;
            }
        }
        kv_quant_pack_chunk_kernel<<<qgrid, 256, 0, st>>>(
            d_tmp_k, d_tmp_v,
            seg.d_mu_k, seg.d_u_k, seg.d_mu_v, seg.d_u_v,
            c0, cnt, n_kv, seg.rank_k, seg.rank_v, is_q4 ? 1 : 0,
            seg.d_k_rope_codes, seg.d_k_rope_scales,
            seg.d_k_nope_codes, seg.d_k_nope_scales,
            seg.d_v_codes, seg.d_v_scales);
        if (!check_hip(hipGetLastError(), "kv_quant_pack_chunk_kernel")) {
            cleanup_temps();
            return false;
        }
    }

    (void)hipStreamSynchronize(st);
    cleanup_temps();

    bank.n_kv = n_kv;
    bank.head_dim = head_dim;
    bank.rope_dim = rope_dim;
    bank.device = device;
    bank.sealed_tokens = std::max(bank.sealed_tokens, token_end);
    bank.segments.push_back(std::move(seg));
    return true;
}

bool attend_selected_kv_bank(
    const KvBank& bank,
    const float* d_q,
    const uint8_t* d_k_codes,
    const uint16_t* d_k_scales,
    const uint8_t* d_v_codes,
    const uint16_t* d_v_scales,
    const uint16_t* d_hot_k,
    const uint16_t* d_hot_v,
    const int* d_sel_ids,
    const int* d_sel_count,
    int sel_cap,
    float* d_out,
    int rows,
    int n_head,
    int n_kv,
    int head_dim,
    float attn_scale,
    int64_t hot_cold_end,
    void* stream) {
    if (rows <= 0) return true;
    if (!d_q || !d_out || !d_sel_ids || !d_sel_count) return false;
    if (n_head <= 0 || n_kv <= 0 || (n_head % n_kv) != 0 || head_dim != kKvHeadDim || sel_cap < 0) {
        return false;
    }

    DeviceGuard dg(bank.device);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    std::vector<KvSegDesc> h_segs;
    h_segs.reserve(bank.segments.size());
    for (const auto& seg : bank.segments) {
        h_segs.push_back(make_kv_seg_desc(seg));
    }
    std::sort(h_segs.begin(), h_segs.end(),
              [](const KvSegDesc& a, const KvSegDesc& b) { return a.token_start < b.token_start; });

    KvSegDesc* d_segs = nullptr;
    if (!h_segs.empty()) {
        if (!check_hip(hipMalloc(&d_segs, h_segs.size() * sizeof(KvSegDesc)), "malloc d_segs") ||
            !check_hip(hipMemcpyAsync(d_segs, h_segs.data(), h_segs.size() * sizeof(KvSegDesc),
                                      hipMemcpyHostToDevice, st),
                       "upload d_segs")) {
            if (d_segs) (void)hipFree(d_segs);
            return false;
        }
    }

    dim3 grid(n_head, rows);
    kv_attend_selected_kernel<<<grid, 256, 0, st>>>(
        d_segs, static_cast<int>(h_segs.size()), bank.sealed_tokens,
        d_q, d_k_codes, d_k_scales, d_v_codes, d_v_scales,
        d_hot_k, d_hot_v, d_sel_ids, d_sel_count, sel_cap,
        d_out, rows, n_head, n_kv, attn_scale, hot_cold_end);
    const bool ok = check_hip(hipGetLastError(), "kv_attend_selected_kernel");

    if (d_segs) {
        (void)hipStreamSynchronize(st);
        (void)hipFree(d_segs);
    }
    return ok;
}

bool reconstruct_kv_range(
    const KvBank& bank,
    int token_start,
    int token_end,
    uint8_t* d_out_k_codes,
    uint16_t* d_out_k_scales,
    uint8_t* d_out_v_codes,
    uint16_t* d_out_v_scales,
    void* stream) {
    if (token_start < 0 || token_end < token_start) return false;
    if (token_end == token_start) return true;
    if (!d_out_k_codes || !d_out_k_scales || !d_out_v_codes || !d_out_v_scales) return false;

    DeviceGuard dg(bank.device);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

    int covered = 0;
    for (const auto& seg : bank.segments) {
        const int lo = std::max(token_start, seg.token_start);
        const int hi = std::min(token_end, seg.token_end);
        if (hi <= lo) continue;
        const int count = hi - lo;
        const int local_start = lo - seg.token_start;
        const int out_start = lo - token_start;
        const KvSegDesc desc = make_kv_seg_desc(seg);
        dim3 grid(count, seg.n_kv);
        kv_reconstruct_saw4_kernel<<<grid, 256, 0, st>>>(
            desc, local_start, out_start, count, seg.n_kv,
            d_out_k_codes, d_out_k_scales, d_out_v_codes, d_out_v_scales);
        if (!check_hip(hipGetLastError(), "kv_reconstruct_saw4_kernel")) {
            return false;
        }
        covered += count;
    }
    return covered == (token_end - token_start);
}

}  // namespace herd::qsa_compress
