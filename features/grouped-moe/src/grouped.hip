#include "grouped.hpp"
#include "decode.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
using hipStream_t = cudaStream_t;
#define hipGetLastError cudaGetLastError
#define hipSuccess cudaSuccess
#define hipGetErrorString cudaGetErrorString
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include <strata/quant/strata-quant-common.h>
#include "s26_tsum.cuh"

#include <cstdio>
#include <cstdlib>

namespace herd::grouped_moe {
namespace {
using strata::kernels::MmvqIds;

void check_launch(const char* operation) {
    if (const auto error = hipGetLastError(); error != hipSuccess) {
        std::fprintf(stderr, "grouped-moe: %s: %s\n", operation, hipGetErrorString(error));
        std::abort();
    }
}

__device__ __forceinline__ int dot4(int q, int x, int acc) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    return __dp4a(q, x, acc);
#else
    return __builtin_amdgcn_sdot4(q, x, acc, false);
#endif
}

__device__ __forceinline__ int dot4(int q, int x) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    return dot4(q, x, 0);
#else
    int sum;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(sum) : "v"(q), "v"(x));
    return sum;
#endif
}

__device__ __forceinline__ unsigned word2(const void* ptr, int i) {
#if defined(__CUDA_ARCH__)
    const auto* halves = static_cast<const uint16_t*>(ptr) + 2 * i;
    return unsigned(halves[0]) | (unsigned(halves[1]) << 16);
#else
    using UnalignedWord = unsigned __attribute__((aligned(2)));
    return static_cast<const UnalignedWord*>(ptr)[i];
#endif
}

__device__ __forceinline__ int word4(const void* ptr, int i) {
    return static_cast<const int*>(ptr)[i];
}

namespace ts = strata::kernels::s26ts;

// Hash assignments in LDS, then prefix-sum occupancy and row counts in
// parallel. The slot list is rebuilt from the current IDs on graph replay.
__global__ void group_assignments(const int32_t* ids, int count, Groups* groups) {
    constexpr int buckets = 2 * max_assignments, lanes = 32;
    __shared__ int keys[buckets];
    __shared__ unsigned lengths[buckets], starts[buckets], totals[buckets / lanes];
    const int t = int(threadIdx.x), lane = t % lanes, wave = t / lanes;
    keys[t] = -1;
    lengths[t] = 0;
    __syncthreads();
    int bucket = 0;
    unsigned rank = 0;
    if (t < count) {
        const int e = ids[t];
        bucket = e & (buckets - 1);
        while (true) {
            const int old = atomicCAS(keys + bucket, -1, e);
            if (old == -1 || old == e) break;
            bucket = (bucket + 1) & (buckets - 1);
        }
        rank = atomicAdd(lengths + bucket, 1u);
    }
    __syncthreads();
    // Both prefix sums are <= 128, so the low half cannot carry into
    // the occupied-bucket count in the high half.
    const unsigned len = lengths[t], value = len ? (1u << 16) | len : 0;
    unsigned inclusive = value;
#pragma unroll
    for (int step = 1; step < lanes; step *= 2) {
#if defined(__CUDA_ARCH__)
        const unsigned prev = __shfl_up_sync(0xffffffffu, inclusive, step, lanes);
#else
        const unsigned prev = __shfl_up(inclusive, step, lanes);
#endif
        if (lane >= step) inclusive += prev;
    }
    if (lane == lanes - 1) totals[wave] = inclusive;
    __syncthreads();
    unsigned start = inclusive - value;
#pragma unroll
    for (int i = 0; i < buckets / lanes - 1; ++i)
        if (i < wave) start += totals[i];
    if (t == buckets - 1) groups->count = (start + value) >> 16;
    if (len) {
        starts[t] = start & 0xffffu;
        const unsigned g = start >> 16;
        groups->expert[g] = keys[t];
        groups->size[g] = len;
        groups->start[g] = start & 0xffffu;
    }
    __syncthreads();
    if (t < count) groups->slots[starts[bucket] + rank] = t;
}

// Both IQ3 tables and both IQ2 tables have positive odd bytes. Apply a
// nibble's signs to four bytes without a cross-byte borrow or carry.
__device__ __forceinline__ int signed_grid(unsigned grid, unsigned nibble) {
    const unsigned ones = (nibble * 0x00204081u) & 0x01010101u;
    return int((grid ^ (ones * 255u)) + ones);
}

__device__ __forceinline__ unsigned parity_signs(unsigned code) {
    code &= 127u;
    return code | ((__popc(code) & 1u) << 7);
}

template<int Type> struct Weight;

template<int Type, typename BlockType> struct IqWeight {
    using Block = BlockType;
    static constexpr int lanes_per_block = 8, k = 256, waves = 1;
    int q[8], scale;
    float d;

    __device__ static IqWeight load(const Block& w, int part, const uint32_t* grid) {
        IqWeight a;
        a.d = __half2float(w.d);
        if constexpr (Type == 18 || Type == 21) {
            unsigned signs;
            int high = 0;
            if constexpr (Type == 18) {
                signs = word2(w.qs, 16 + part);
                a.scale = signs >> 28;
            } else {
                signs = word2(w.signs, part);
                high = w.qh[part];
                a.scale = 1 + 2 * ((w.scales[part / 2] >> (4 * (part & 1))) & 15);
            }
            const unsigned lo = word2(w.qs, 2 * part), hi = word2(w.qs, 2 * part + 1);
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const unsigned code = (j < 4 ? lo : hi) >> (8 * (j & 3));
                const unsigned s = Type == 18 ? parity_signs(signs >> (7 * (j / 2))) : (signs >> (4 * j));
                a.q[j] = signed_grid(grid[(code & 255u) | (((high >> j) & 1) << 8)], s & 15u);
                a.q[j + 1] = signed_grid(grid[((code >> 8) & 255u) | (((high >> (j + 1)) & 1) << 8)], (s >> 4) & 15u);
            }
        } else {
            a.scale = w.scales[part];
            unsigned indices = 0, signs = 0, high = 0;
            if constexpr (Type == 22) {
                indices = word2(w.qs, part);
                signs = word2(w.qs, 8 + part);
                high = w.qh[part];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint64_t codes;
                unsigned s;
                if constexpr (Type == 17) {
                    const unsigned code = w.qs[4 * part + j];
                    codes = iq2xs_grid[code & 511u];
                    s = parity_signs(code >> 9);
                } else {
                    codes = iq2s_grid[((indices >> (8 * j)) & 255u) | (((high >> (2 * j)) & 3u) << 8)];
                    s = signs >> (8 * j);
                }
                a.q[2 * j] = signed_grid(unsigned(codes), s & 15u);
                a.q[2 * j + 1] = signed_grid(unsigned(codes >> 32), (s >> 4) & 15u);
            }
        }
        return a;
    }

    __device__ float apply(const block_q8_1* x, int part) const {
        const auto& b = x[part];
        int sum = 0;
        if constexpr (Type == 17 || Type == 22) {
            int hi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sum = dot4(q[j], word4(b.qs, j), sum);
                hi = dot4(q[j + 4], word4(b.qs, j + 4), hi);
            }
            sum = (sum * (scale & 15) + hi * (scale >> 4) + (sum + hi) / 2) / 4;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = dot4(q[j], word4(b.qs, j), sum);
            if constexpr (Type == 18) sum = (scale * sum + sum / 2) / 2;
            else sum *= scale;
        }
        return (d * __low2float(b.ds)) * float(sum);
    }
};

template<> struct Weight<17> : IqWeight<17, block_iq2_xs> {};
template<> struct Weight<18> : IqWeight<18, block_iq3_xxs> {};
template<> struct Weight<21> : IqWeight<21, block_iq3_s> {};
template<> struct Weight<22> : IqWeight<22, block_iq2_s> {};

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "inkling_weights.cuh"
#endif

// Preserve the native Q2_K 16-part block and four-wave K partition.
template<> struct Weight<10> {
    using Block = block_q2_K;
    static constexpr int lanes_per_block = 16, k = 256, waves = 4;
    int q, scales;
    float2 dm;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        // Four scales in alternating bytes, with the half-block offset.
        const int s = (part & 8) + ((part & 7) >> 2);
        const unsigned packed = unsigned(w.scales[s]) | (unsigned(w.scales[s + 2]) << 8) |
                                (unsigned(w.scales[s + 4]) << 16) | (unsigned(w.scales[s + 6]) << 24);
        return {word4(w.qs, part), int(packed), __half22float2(w.dm)};
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        x += 4 * (part / 8);
        float d = 0.0f, m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int a = word4(x[j].qs, part & 7);
            const float dx = __low2float(x[j].ds);
            const unsigned sc = (unsigned(scales) >> (8 * j)) & 255u;
            d += dx * (dot4((q >> (2 * j)) & 0x03030303, a) * int(sc & 15u));
            m += dx * dot4(int((sc >> 4) * 0x01010101u), a);
        }
        return dm.x * d - dm.y * m;
    }
};

template<> struct Weight<8> {
    using Block = block_q8_0;
    int q0, q1;
    float d;
    template<bool Fast = false>
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        if constexpr (Fast) return {int(word2(w.qs, 2 * part)), int(word2(w.qs, 2 * part + 1)), __half2float(w.d)};
        const auto* p = reinterpret_cast<const uint16_t*>(w.qs) + 4 * part;
        return {int(unsigned(p[0]) | (unsigned(p[1]) << 16)), int(unsigned(p[2]) | (unsigned(p[3]) << 16)), __half2float(w.d)};
    }

    // Using the first dot as a three-operand instruction helps the short
    // projection; the wide schedule uses the compiler's accumulating form.
    template<bool Fast = false>
    __device__ float apply(int x0, int x1, float dx) const {
        if constexpr (Fast) return (d * dx) * float(dot4(q1, x1, dot4(q0, x0)));
        else return (d * dx) * float(dot4(q1, x1, dot4(q0, x0, 0)));
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        return apply<true>(word4(x->qs, 2 * part), word4(x->qs, 2 * part + 1), __low2float(x->ds));
    }
};

struct Matrix {
    const block_q8_0* w;
    float* y;
    int n;
};

// Adjacent outputs reuse each activation load. Chunk the activation rows
// so the working set of accumulators fits alongside the preloaded weights.
template<int R, int N, int NB = 0, bool Head = false>
__global__ void __launch_bounds__(128, 4) batched_q8(Matrix a, Matrix b, const block_q8_1* x, int blocks) {
    int output = int(blockIdx.x);
    if constexpr (!Head) {
        const int tiles_a = (a.n - 1) / N + 1;
        if (output >= tiles_a) { output -= tiles_a; a = b; }
    }
    output *= N;
    const int tid = int(threadIdx.x), lane = tid % 32, part = tid % 4, k0 = tid / 4;
    const int nb = NB ? NB : blocks;
    const auto* w = a.w + size_t(output) * nb;
    const int tail = Head ? N - 1 : a.n - output - 1;
    constexpr int chunk = Head && R > 8 ? 4 : N == 1 || R <= 8 ? R : (R + 1) / 2;
    constexpr int per_wave = (chunk + 3) / 4, P = ts::pow2_ceil(per_wave * N);
    __shared__ float partial[chunk][N][128];
    Weight<8> early[N], late[N];
    if constexpr (NB == 64) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            early[j] = Weight<8>::load(w[min(j, tail) * nb + k0], part, nullptr);
            late[j] = Weight<8>::load(w[min(j, tail) * nb + k0 + 32], part, nullptr);
        }
    }
    constexpr int row_unroll = R >= 12 && R <= 14 ? 4 : 2;
    for (int begin = 0; begin < R; begin += chunk) {
        if constexpr (NB == 64) {
#pragma clang loop unroll_count(row_unroll)
            for (int i = 0; i < chunk; ++i) {
                if (R % chunk == 0 || begin + i < R) {
                    const auto* q = x + (begin + i) * nb + k0;
                    const auto* z = q + 32;
                    const int x0 = word4(q->qs, 2 * part), x1 = word4(q->qs, 2 * part + 1);
                    const int z0 = word4(z->qs, 2 * part), z1 = word4(z->qs, 2 * part + 1);
                    const float dx = __low2float(q->ds), dz = __low2float(z->ds);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        float acc = 0;
                        acc += early[j].apply(x0, x1, dx);
                        acc += late[j].apply(z0, z1, dz);
                        partial[i][j][tid] = acc;
                    }
                }
            }
        } else {
            float acc[chunk][N] = {};
            for (int k = k0; k < nb; k += 32) {
                Weight<8> ws[N];
#pragma unroll
                for (int j = 0; j < N; ++j) ws[j] = Weight<8>::load(w[min(j, tail) * nb + k], part, nullptr);
#pragma unroll
                for (int i = 0; i < chunk; ++i) {
                    if (begin + i < R) {
                        const auto& q = x[(begin + i) * nb + k];
                        const int x0 = word4(q.qs, 2 * part), x1 = word4(q.qs, 2 * part + 1);
                        const float dx = __low2float(q.ds);
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[i][j] += ws[j].apply(x0, x1, dx);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < chunk; ++i)
#pragma unroll
                for (int j = 0; j < N; ++j) partial[i][j][tid] = acc[i][j];
        }
        __syncthreads();
        const int first = tid / 32 * per_wave;
        if (first < chunk && begin + first < R) {
            float values[P] = {};
#pragma unroll
            for (int i = 0; i < per_wave; ++i)
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    if (first + i < chunk && begin + first + i < R) {
                        const float* p = &partial[first + i][j][lane];
                        values[i * N + j] = ((p[0] + p[32]) + p[64]) + p[96];
                    }
                }
            const float result = ts::tsum<P>(values, lane);
            const int pos = ts::tsum_token<P>(lane), row = first + pos / N, col = pos % N;
            if (pos < per_wave * N && row < chunk && begin + row < R && output + col < a.n && lane == ts::tsum_lane<P>(pos))
                a.y[size_t(begin + row) * a.n + output + col] = result;
        }
        if (begin + chunk < R) __syncthreads();
    }
}

// IQ rows use one logical K wave. The short product has just 16 K lanes;
// pack two independent rows in a wave, dropping the all-zero upper half.
// A two-assignment tile keeps the singleton path small, while heavier
// groups reuse every decoded weight and consume as many tiles as needed.
template<int Type, int Lanes, int Outputs, int Blocks = 0>
__global__ void __launch_bounds__(128, 4) tiled_experts(MmvqIds ids, int nb, int n, int x_shift) {
    using W = Weight<Type>;
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    // Half-size grid; the device-side group count bounds the grid stride.
    // This avoids empty expert CTAs at the target low-locality cohorts.
    const int group_count = groups->count;
    if (int(blockIdx.y) >= group_count) return;
    const int tid = int(threadIdx.x), lane = tid % Lanes, part = lane % W::lanes_per_block;
    if constexpr (Blocks) nb = Blocks;
    constexpr int groups_per_block = 128 / Lanes, tile = groups_per_block * Outputs;
    const int out = int(blockIdx.x) * tile + (tid / Lanes) * Outputs;

    const int x_stride = int(ids.x_stride / sizeof(block_q8_1));
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    constexpr int grid_words = Type == 18 ? 256 : Type == 21 || Type == 16 ? 512 :
                               Type == 19 || Type == 29 ? 2048 : 1;
    __shared__ uint32_t grid[grid_words];
    if constexpr (Type == 18 || Type == 21) {
        for (int i = tid; i < grid_words; i += 128) grid[i] = Type == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
        __syncthreads();
    }
#if defined(__CUDA_ARCH__)
    if constexpr (Type == 16 || Type == 19 || Type == 29) {
        for (int i = tid; i < grid_words; i += 128) {
            if constexpr (Type == 16) grid[i] = unsigned(iq2xxs_grid[i / 2] >> (32 * (i & 1)));
            else grid[i] = iq1s_grid_gpu[i];
        }
        __syncthreads();
    }
#endif
    for (int g = int(blockIdx.y); g < group_count; g += int(gridDim.y)) {
        const auto* weights = reinterpret_cast<const typename W::Block*>(
            static_cast<const unsigned char*>(ids.table[groups->expert[g]]) + ids.offset);
        const int rows = groups->size[g];
        const auto* slots = groups->slots + groups->start[g];
        for (int row = 0; row < rows; row += 2) {
            const int slot0 = slots[row], slot1 = row + 1 < rows ? slots[row + 1] : slot0;
            const auto* x0 = x + (x_shift >= 0 ? slot0 >> x_shift : slot0 / ids.x_every) * x_stride;
            const auto* x1 = x + (x_shift >= 0 ? slot1 >> x_shift : slot1 / ids.x_every) * x_stride;
#pragma unroll
            for (int j = 0; j < Outputs; ++j) {
#if defined(__CUDA_ARCH__)
                // A 16-lane tile shares the warp shuffle mask with its neighbor.
                const bool valid = out + j < n;
                const auto* w = weights + size_t(valid ? out + j : n - 1) * nb;
#else
                if (out + j >= n) break;
                constexpr bool valid = true;
                const auto* w = weights + size_t(out + j) * nb;
#endif
                float a = 0, b = 0;
                constexpr int logical_waves = Blocks && Blocks * W::lanes_per_block <= Lanes ? 1 : W::waves;
#pragma unroll
                for (int wave = 0; wave < logical_waves; ++wave) {
                    float wa = 0, wb = 0;
                    const int start = (wave * Lanes + lane) / W::lanes_per_block;
                    constexpr int stride = W::waves * 32 / W::lanes_per_block;
                    for (int k = start; k < nb; k += stride) {
                        const auto weight = W::load(w[k], part, grid);
                        wa += weight.apply(x0 + k * (W::k / 32), part);
                        if (row + 1 < rows) wb += weight.apply(x1 + k * (W::k / 32), part);
                    }
                    if (wave == 0) { a = wa; b = wb; }
                    else { a += wa; b += wb; }
                }
                if (row + 1 < rows) {
                    float pair[] = {a, b};
                    const float v = ts::tsum<2, Lanes / 2>(pair, lane);
                    if (valid && lane == 0) ids.y[size_t(slot0) * ids.y_stride + out + j] = v;
                    else if (valid && lane == Lanes / 2) ids.y[size_t(slot1) * ids.y_stride + out + j] = v;
                } else {
                    a = ts::tplain<Lanes / 2>(a);
                    if (valid && lane == 0) ids.y[size_t(slot0) * ids.y_stride + out + j] = a;
                }
            }
        }
    }
}

template<int Type>
void launch_experts(const MmvqIds& ids, int count, int k, int n, hipStream_t stream) {
    const int nb = k / Weight<Type>::k;
    const int tiles_y = (count + 1) / 2;
    const unsigned every = ids.x_every;
    const int x_shift = every && !(every & (every - 1)) ? __builtin_ctz(every) : -1;
    if constexpr (Type != 10) {
        if (nb == 2) {
            if constexpr (Type == 17)
                tiled_experts<Type, 16, 2, 2><<<dim3((n - 1) / 16 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
            else
                tiled_experts<Type, 16, 2><<<dim3((n - 1) / 16 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
            return;
        }
        if (nb == 8) {
            tiled_experts<Type, 32, 2, 8><<<dim3((n - 1) / 8 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
            return;
        }
    }
    tiled_experts<Type, 32, 2><<<dim3((n - 1) / 8 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
template<int T>
__global__ void direct_experts(strata::kernels::MmvqSlots args, int nb) {
    using W = Weight<T>;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % 32, col = blockIdx.x * 4 + threadIdx.x / 32;
    const int part = lane % W::lanes_per_block;
    constexpr int size = T == 16 ? 512 : T == 19 || T == 29 ? 2048 : 1;
    __shared__ uint32_t grid[size];
    if constexpr (size > 1) {
        for (int i = threadIdx.x; i < size; i += blockDim.x) {
            if constexpr (T == 16) grid[i] = unsigned(iq2xxs_grid[i / 2] >> (32 * (i & 1)));
            else grid[i] = iq1s_grid_gpu[i];
        }
        __syncthreads();
    }
    const auto* w = static_cast<const typename W::Block*>(args.w[slot]) + size_t(col) * nb;
    const auto* x = static_cast<const block_q8_1*>(args.x[slot]);
    float sum = 0.f;
    if constexpr (T == 20 || T == 42) {
        // Stock assigns the down product's K fragments to separate logical
        // warps before adding their partials. Keep that order in one warp.
        for (int k = lane / 2; k < nb; k += 16) {
            float partial = 0.f;
            partial += W::load(w[k], part, grid).apply(x + k * (W::k / 32), part);
            sum += partial;
        }
    } else {
        for (int k = lane / W::lanes_per_block; k < nb; k += 32 / W::lanes_per_block)
            sum += W::load(w[k], part, grid).apply(x + k * (W::k / 32), part);
    }
    sum = ts::tplain<16>(sum);
    if (lane == 0) args.y[slot][col] = sum;
}
#endif

// K=512 only uses logical waves 0 and 1. Compute their partials in
// one hardware wave and keep the reduction independent of the row count.
template<int R, bool Gated = false>
__global__ void __launch_bounds__(128, 4) dense_short_q8(Matrix a, Matrix b, const block_q8_1* x,
                                                         const float* gate = nullptr) {
    constexpr int N = 4, nb = 16, P = ts::pow2_ceil(R);
    int output = int(blockIdx.x);
    const int tiles_a = (a.n - 1) / N + 1;
    if (output >= tiles_a) { output -= tiles_a; a = b; }
    const int tid = int(threadIdx.x), lane = tid % 32, part = lane % 4, k = lane / 4;
    output = output * N + tid / 32;
    if (output >= a.n) return;
    const auto* w = a.w + size_t(output) * nb;
    const auto w0 = Weight<8>::load<true>(w[k], part, nullptr), w1 = Weight<8>::load<true>(w[k + 8], part, nullptr);
    float acc[P] = {};
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const auto* q = x + r * nb + k;
        float c0 = 0, c1 = 0;
        c0 += w0.apply(q, part);
        c1 += w1.apply(q + 8, part);
        acc[r] = c0 + c1;
    }
    const float sum = ts::tsum<P>(acc, lane);
    const int r = ts::tsum_token<P>(lane);
    if (r < R && lane == ts::tsum_lane<P>(r)) {
        if constexpr (Gated) a.y[size_t(r) * a.n + output] = sum * gate[r];
        else a.y[size_t(r) * a.n + output] = sum;
    }
}

template<int R>
void launch_dense(Matrix a, Matrix b, const block_q8_1* x, int nb, hipStream_t s) {
    constexpr int N = 2;
    const unsigned grid = (a.n + N - 1) / N + (b.n + N - 1) / N;
    if (nb == 16) {
        const unsigned short_grid = (a.n + 3) / 4 + (b.n + 3) / 4;
        dense_short_q8<R><<<short_grid, 128, 0, s>>>(a, b, x);
    } else if (nb == 64) {
        // Narrow projections need more CTAs, not more columns per CTA.
        if (a.n <= 32 && b.n <= 32) {
            batched_q8<R, 1><<<a.n + b.n, 128, 0, s>>>(a, b, x, nb);
            return;
        }
        if constexpr (R >= 8) {
            if (a.n == 248320 && b.n == 0) {
                batched_q8<R, 4, 64, true><<<a.n / 4, 128, 0, s>>>(a, b, x, nb);
                return;
            }
        }
        constexpr int tile = R >= 8 ? 4 : 2;
        const unsigned large = (a.n + tile - 1) / tile + (b.n + tile - 1) / tile;
        batched_q8<R, tile, 64><<<large, 128, 0, s>>>(a, b, x, nb);
    } else {
        batched_q8<R, N><<<grid, 128, 0, s>>>(a, b, x, nb);
    }
}

} // namespace

void group(const int32_t* ids, int count, void* scratch, void* stream) {
    group_assignments<<<1, 2 * max_assignments, 0, static_cast<hipStream_t>(stream)>>>(ids, count, static_cast<Groups*>(scratch));
    check_launch("group assignments");
}

bool routed_supported(int type, int k) {
    // On cold VRAM the short native Q2_K and both Q5_K / routed Q8_0
    // shapes did not beat stock. Do not incur grouping for these calls.
    switch (type) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    case 20: return k % 32 == 0;
    case 42: return k % 64 == 0;
    case 16: case 19: case 29: return k % 256 == 0;
#endif
    case 17: case 18: case 21: case 22: return true;
    case 10: return k > 512;
    default: return false;
    }
}

bool routed(int type, const MmvqIds& ids, int count, int k, int n, void* stream) {
    if (!routed_supported(type, k)) return false;
    switch (type) {
#define HERD_ROUTED(T) case T: launch_experts<T>(ids, count, k, n, static_cast<hipStream_t>(stream)); break
#if defined(__CUDACC__) && !defined(__HIPCC__)
    HERD_ROUTED(16);
    HERD_ROUTED(19);
    HERD_ROUTED(20);
    HERD_ROUTED(29);
    HERD_ROUTED(42);
#endif
    HERD_ROUTED(10);
    HERD_ROUTED(17);
    HERD_ROUTED(18);
    HERD_ROUTED(21);
    HERD_ROUTED(22);
#undef HERD_ROUTED
    default: return false;
    }
    check_launch("grouped routed MMVQ");
    return true;
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
bool cuda_direct(int type, const strata::kernels::MmvqSlots& args, int count, int k, int n, void* stream) {
    const bool down = (type == 20 || type == 42) && k == 1152;
    const bool gate = (type == 16 || type == 17 || type == 19 || type == 22 || type == 29) && k == 2304;
    if ((!down && !gate) || n != 2304) return false;
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(n / 4, count);
#define DIRECT(T) case T: direct_experts<T><<<grid, 128, 0, s>>>(args, k / Weight<T>::k); break
    switch (type) {
    DIRECT(16); DIRECT(17); DIRECT(19); DIRECT(20); DIRECT(22); DIRECT(29); DIRECT(42);
    default: return false;
    }
#undef DIRECT
    check_launch("Inkling2 resident expert MMVQ");
    return true;
}
#endif

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
           const void* w2, float* y2, int n2) {
    const Matrix a{static_cast<const block_q8_0*>(w), y, n}, b{static_cast<const block_q8_0*>(w2), y2, n2};
    const auto* xq = static_cast<const block_q8_1*>(x);
    auto s = static_cast<hipStream_t>(stream);
    switch (rows) {
#define HERD_DENSE(R) case R: launch_dense<R>(a, b, xq, k / 32, s); break
    HERD_DENSE(1);  HERD_DENSE(2);  HERD_DENSE(3);  HERD_DENSE(4);
    HERD_DENSE(5);  HERD_DENSE(6);  HERD_DENSE(7);  HERD_DENSE(8);
    HERD_DENSE(9);  HERD_DENSE(10); HERD_DENSE(11); HERD_DENSE(12);
    HERD_DENSE(13); HERD_DENSE(14); HERD_DENSE(15); HERD_DENSE(16);
#undef HERD_DENSE
    default: std::abort();
    }
    check_launch("batched Q8_0");
}

void gated_down(const void* w, const void* x, float* y, int n, int rows, const float* gate, void* stream) {
    const Matrix a{static_cast<const block_q8_0*>(w), y, n};
    const auto* xq = static_cast<const block_q8_1*>(x);
    const auto s = static_cast<hipStream_t>(stream);
    const unsigned grid = (n + 3) / 4;
    switch (rows) {
#define HERD_GATED(R) case R: dense_short_q8<R, true><<<grid, 128, 0, s>>>(a, {}, xq, gate); break
    HERD_GATED(1);  HERD_GATED(2);  HERD_GATED(3);  HERD_GATED(4);
    HERD_GATED(5);  HERD_GATED(6);  HERD_GATED(7);  HERD_GATED(8);
    HERD_GATED(9);  HERD_GATED(10); HERD_GATED(11); HERD_GATED(12);
    HERD_GATED(13); HERD_GATED(14); HERD_GATED(15); HERD_GATED(16);
#undef HERD_GATED
    default: std::abort();
    }
    check_launch("gated Q8_0 down");
}

} // namespace herd::grouped_moe
