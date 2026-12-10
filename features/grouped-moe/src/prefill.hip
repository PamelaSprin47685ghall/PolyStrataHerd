#include "prefill.hpp"

#if defined(__MUSA_BUILD__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <mublas.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include <strata/quant/strata-quant-common.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace herd::grouped_moe {
namespace {

constexpr int threads = 128, cols = 64, stage = 2;
using U32x4 = unsigned __attribute__((ext_vector_type(4)));
using Unaligned = unsigned __attribute__((aligned(2)));

__device__ __forceinline__ unsigned word(const void* ptr, int i) {
#if defined(__MUSA_BUILD__) || defined(__CUDA_ARCH__)
    const auto* halves = static_cast<const uint16_t*>(ptr) + 2 * i;
    return unsigned(halves[0]) | (unsigned(halves[1]) << 16);
#else
    return static_cast<const Unaligned*>(ptr)[i];
#endif
}

__device__ __forceinline__ unsigned signed_grid(unsigned grid, unsigned nibble) {
    const unsigned ones = (nibble * 0x00204081u) & 0x01010101u;
    return (grid ^ (ones * 255u)) + ones;
}

template<class Scale = float> struct Fragment {
    U32x4 lo, hi;
    Scale d;
};
using SplitScale = float __attribute__((ext_vector_type(2)));

template<int Type> struct Weight;

template<> struct Weight<8> {
    using Block = block_q8_0;
    static constexpr int parts = 1, grid_words = 1;
    __device__ static Fragment<> load(const Block& w, int, const unsigned*) {
        using Packed = U32x4 __attribute__((aligned(2)));
        const auto* q = reinterpret_cast<const Packed*>(w.qs);
        return {q[0], q[1], __half2float(w.d)};
    }
};

template<> struct Weight<18> {
    using Block = block_iq3_xxs;
    static constexpr int parts = 8, grid_words = 256;
    __device__ static Fragment<> load(const Block& w, int part, const unsigned* grid) {
        const unsigned sign = word(w.qs, 16 + part);
        const unsigned lo = word(w.qs, 2 * part), hi = word(w.qs, 2 * part + 1);
        Fragment<> f;
        f.d = (__half2float(w.d) * 0.25f) * float(2 * (sign >> 28) + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned code = (sign >> (7 * j)) & 127u;
            const unsigned s = code | ((__popc(code) & 1u) << 7);
            auto& out = j < 2 ? f.lo : f.hi;
            const unsigned ix = (j < 2 ? lo : hi) >> (16 * (j & 1));
            out[2 * (j & 1)] = signed_grid(grid[ix & 255u], s & 15u);
            out[2 * (j & 1) + 1] = signed_grid(grid[(ix >> 8) & 255u], s >> 4);
        }
        return f;
    }
};

template<> struct Weight<21> {
    using Block = block_iq3_s;
    static constexpr int parts = 8, grid_words = 512;
    __device__ static Fragment<> load(const Block& w, int part, const unsigned* grid) {
        Fragment<> f;
        const unsigned scale = (w.scales[part / 2] >> (4 * (part & 1))) & 15u;
        f.d = __half2float(w.d) * float(1 + 2 * scale);
        const unsigned hi = w.qh[part];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned signs = w.signs[4 * part + j];
            auto& out = j < 2 ? f.lo : f.hi;
            const int a = 2 * j;
            out[2 * (j & 1)] = signed_grid(grid[w.qs[8 * part + a] | (((hi >> a) & 1u) << 8)], signs & 15u);
            out[2 * (j & 1) + 1] = signed_grid(grid[w.qs[8 * part + a + 1] | (((hi >> (a + 1)) & 1u) << 8)], signs >> 4);
        }
        return f;
    }
};

template<int Type> struct Iq2Weight {
    using Block = std::conditional_t<Type == 17, block_iq2_xs, block_iq2_s>;
    static constexpr int parts = 8, grid_words = Type == 17 ? 1024 : 2048;
    __device__ static Fragment<SplitScale> load(const Block& w, int part, const unsigned* grid) {
        Fragment<SplitScale> f;
        const unsigned sc = w.scales[part];
        const float base = __half2float(w.d) * 0.125f;
        f.d = {base * float(2 * (sc & 15u) + 1), base * float(2 * (sc >> 4) + 1)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned ix, signs;
            if constexpr (Type == 17) {
                const unsigned code = w.qs[4 * part + j];
                ix = code & 511u;
                const unsigned mask = code >> 9;
                signs = mask | ((__popc(mask) & 1u) << 7);
            } else {
                ix = w.qs[4 * part + j] | (((w.qh[part] >> (2 * j)) & 3u) << 8);
                signs = w.qs[32 + 4 * part + j];
            }
            auto& out = j < 2 ? f.lo : f.hi;
            out[2 * (j & 1)] = signed_grid(grid[2 * ix], signs & 15u);
            out[2 * (j & 1) + 1] = signed_grid(grid[2 * ix + 1], signs >> 4);
        }
        return f;
    }
};

template<> struct Weight<17> : Iq2Weight<17> {};
template<> struct Weight<22> : Iq2Weight<22> {};

template<> struct Weight<12> {
    using Block = block_q4_K;
    static constexpr int parts = 8, grid_words = 1;
    __device__ static Fragment<SplitScale> load(const Block& w, int part, const unsigned*) {
        unsigned sc, m;
        if (part < 4) {
            sc = w.scales[part] & 63u;
            m = w.scales[part + 4] & 63u;
        } else {
            sc = (w.scales[part + 4] & 15u) | ((w.scales[part - 4] >> 6) << 4);
            m = (w.scales[part + 4] >> 4) | ((w.scales[part] >> 6) << 4);
        }
        const float2 dm = __half22float2(w.dm);
        Fragment<SplitScale> f;
        f.d = {dm.x * float(sc), -dm.y * float(m)};
        const uint8_t* qs = w.qs + 32 * (part >> 1);
        const unsigned shift = 4u * unsigned(part & 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            f.lo[k] = (word(qs, k) >> shift) & 0x0F0F0F0Fu;
            f.hi[k] = (word(qs, 4 + k) >> shift) & 0x0F0F0F0Fu;
        }
        return f;
    }
};

template<> struct Weight<13> {
    using Block = block_q5_K;
    static constexpr int parts = 8, grid_words = 1;
    __device__ static Fragment<SplitScale> load(const Block& w, int part, const unsigned*) {
        unsigned sc, m;
        if (part < 4) {
            sc = w.scales[part] & 63u;
            m = w.scales[part + 4] & 63u;
        } else {
            sc = (w.scales[part + 4] & 15u) | ((w.scales[part - 4] >> 6) << 4);
            m = (w.scales[part + 4] >> 4) | ((w.scales[part] >> 6) << 4);
        }
        const float2 dm = __half22float2(w.dm);
        Fragment<SplitScale> f;
        f.d = {dm.x * float(sc), -dm.y * float(m)};
        const uint8_t* qs = w.qs + 32 * (part >> 1);
        const unsigned shift = 4u * unsigned(part & 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned h0 = ((word(w.qh, k) >> part) & 0x01010101u) << 4;
            const unsigned h1 = ((word(w.qh, 4 + k) >> part) & 0x01010101u) << 4;
            f.lo[k] = ((word(qs, k) >> shift) & 0x0F0F0F0Fu) | h0;
            f.hi[k] = ((word(qs, 4 + k) >> shift) & 0x0F0F0F0Fu) | h1;
        }
        return f;
    }
};

template<> struct Weight<14> {
    using Block = block_q6_K;
    static constexpr int parts = 8, grid_words = 1;
    __device__ static Fragment<SplitScale> load(const Block& w, int part, const unsigned*) {
        const int h = part >> 2, k4 = part & 3;
        const uint8_t* ql = w.ql + 64 * h + 32 * (k4 & 1);
        const uint8_t* qh = w.qh + 32 * h;
        const unsigned lshift = 4u * unsigned(k4 >> 1);
        const unsigned hshift = 2u * unsigned(k4);
        const float dw = __half2float(w.d);
        Fragment<SplitScale> f;
        f.d = {dw * float(w.scales[2 * part]), dw * float(w.scales[2 * part + 1])};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned lo0 = (word(ql, k) >> lshift) & 0x0F0F0F0Fu;
            const unsigned hi0 = ((word(qh, k) >> hshift) & 0x03030303u) << 4;
            f.lo[k] = (((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const unsigned lo1 = (word(ql, 4 + k) >> lshift) & 0x0F0F0F0Fu;
            const unsigned hi1 = ((word(qh, 4 + k) >> hshift) & 0x03030303u) << 4;
            f.hi[k] = (((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        return f;
    }
};

__device__ __forceinline__ int dot16(U32x4 w, U32x4 x) {
#if defined(__MUSA_BUILD__)
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum = __dp4a(static_cast<int>(w[i]), static_cast<int>(x[i]), sum);
    return sum;
#else
    int sum;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(sum) : "v"(w[0]), "v"(x[0]));
#pragma unroll
    for (int i = 1; i < 4; ++i) sum = __builtin_amdgcn_sdot4(w[i], x[i], sum, false);
    return sum;
#endif
}

template<class WS, class AS>
__device__ __forceinline__ int dot(Fragment<WS> w, Fragment<AS> x) {
#if defined(__MUSA_BUILD__)
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum = __dp4a(static_cast<int>(w.lo[i]), static_cast<int>(x.lo[i]), sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) sum = __dp4a(static_cast<int>(w.hi[i]), static_cast<int>(x.hi[i]), sum);
    return sum;
#else
    int sum;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(sum) : "v"(w.lo[0]), "v"(x.lo[0]));
#pragma unroll
    for (int i = 1; i < 4; ++i) sum = __builtin_amdgcn_sdot4(w.lo[i], x.lo[i], sum, false);
#pragma unroll
    for (int i = 0; i < 4; ++i) sum = __builtin_amdgcn_sdot4(w.hi[i], x.hi[i], sum, false);
    return sum;
#endif
}

// Split the two 16-byte halves into separate LDS planes. Eight consecutive
// columns then fill all 32 banks once, rather than striding by eight words.
template<int N, class Scale = float> struct Tile {
    U32x4 codes[stage][2][N];
    Scale scales[stage][N];
    __device__ void put(int k, int row, Fragment<Scale> f) {
        codes[k][0][row] = f.lo;
        codes[k][1][row] = f.hi;
        scales[k][row] = f.d;
    }
    __device__ Fragment<Scale> get(int k, int row) const {
        return {codes[k][0][row], codes[k][1][row], scales[k][row]};
    }
    __device__ U32x4 get_half(int k, int half, int row) const { return codes[k][half][row]; }
    __device__ Scale get_scale(int k, int row) const { return scales[k][row]; }
};

template<int Type, int Rows>
__global__ void __launch_bounds__(threads, 2) tiled_prefill(
        const char* __restrict__ w, size_t stride, int n, int k,
        const U32x4* __restrict__ x, const float* __restrict__ xd, const float* __restrict__ xs, int64_t rows,
        const int32_t* __restrict__ bounds, int chunks, const int32_t* __restrict__ ids,
        float* __restrict__ y, int64_t ld, const int32_t* __restrict__ from, const int64_t* __restrict__ offsets) {
    using W = Weight<Type>;
    constexpr bool split = Type == 14 || Type == 17 || Type == 22;
    constexpr bool has_min = Type == 12 || Type == 13;
    using Scale = std::conditional_t<split || has_min, SplitScale, float>;
    using ActScale = std::conditional_t<has_min, SplitScale, float>;
    __shared__ Tile<cols, Scale> weights;
    __shared__ Tile<Rows, ActScale> activations;
    __shared__ unsigned grid[W::grid_words];
    const int e = int(blockIdx.y) / chunks, chunk = int(blockIdx.y) % chunks;
    const int first = (bounds ? bounds[e] : 0) + chunk * Rows;
    const int count = min(Rows, (bounds ? bounds[e + 1] : int(rows)) - first);
    if (count <= 0) return;

    const int n0 = int(blockIdx.x) * cols, tid = int(threadIdx.x), nb = k / 32;
    const int nr = min(cols, n - n0);
    const auto* mat = reinterpret_cast<const typename W::Block*>(w + (offsets ? size_t(offsets[e]) : stride * e));
    if constexpr (W::grid_words > 1) {
        for (int i = tid; i < W::grid_words; i += threads) {
            if constexpr (Type == 18) grid[i] = iq3xxs_grid[i];
            else if constexpr (Type == 21) grid[i] = iq3s_grid[i];
            else {
                const uint64_t value = Type == 17 ? iq2xs_grid[i / 2] : iq2s_grid[i / 2];
                grid[i] = unsigned(value >> (32 * (i & 1)));
            }
        }
        __syncthreads();
    }

    constexpr int row_lanes = 16, row_step = threads / row_lanes;
    constexpr int out_w = cols / row_lanes, out_x = (Rows + row_step - 1) / row_step;
    const int c = tid % row_lanes, r = tid / row_lanes;
    float acc[out_x][out_w]{};
    // Parallel loaders read adjacent K fragments of the same matrix or token row.
    for (int kb = 0; kb < nb; kb += stage) {
        for (int t = tid; t < cols * stage; t += threads) {
            const int cw = t / stage, b = t % stage;
            Fragment<Scale> f{};
            if (cw < nr && kb + b < nb) f = W::load(mat[size_t(n0 + cw) * (nb / W::parts) + (kb + b) / W::parts],
                                                     (kb + b) % W::parts, grid);
            weights.put(b, cw, f);
        }
        for (int t = tid; t < Rows * stage; t += threads) {
            const int load_row = t / stage, b = t % stage;
            Fragment<ActScale> f{};
            if (load_row < count && kb + b < nb) {
                const int input_row = from ? from[first + load_row] : first + load_row;
                const size_t i = size_t(input_row) * nb + kb + b;
                if constexpr (has_min) f = {x[2 * i], x[2 * i + 1], SplitScale{xd[i], xs[i]}};
                else f = {x[2 * i], x[2 * i + 1], xd[i]};
            }
            activations.put(b, load_row, f);
        }
        __syncthreads();
#pragma unroll 1
        for (int b = 0; b < stage && kb + b < nb; ++b) {
            if constexpr (split) {
                // Match native FMA order without keeping both weight halves live.
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    U32x4 ws[out_w];
                    float scales[out_w];
#pragma unroll
                    for (int i = 0; i < out_w; ++i) {
                        const int col = c + i * row_lanes;
                        ws[i] = weights.get_half(b, half, col);
                        scales[i] = weights.get_scale(b, col)[half];
                    }
#pragma unroll
                    for (int j = 0; j < out_x; ++j) {
                        const int rx = r + j * row_step;
                        if (rx >= count) break;
                        const auto a = activations.get_half(b, half, rx);
                        const float d = activations.get_scale(b, rx);
#pragma unroll
                        for (int i = 0; i < out_w; ++i)
                            acc[j][i] = fmaf(float(dot16(ws[i], a)), scales[i] * d, acc[j][i]);
                    }
                }
            } else if constexpr (has_min) {
                Fragment<SplitScale> ws[out_w];
#pragma unroll
                for (int i = 0; i < out_w; ++i) ws[i] = weights.get(b, c + i * row_lanes);
#pragma unroll
                for (int j = 0; j < out_x; ++j) {
                    const int rx = r + j * row_step;
                    if (rx >= count) break;
                    const auto a = activations.get(b, rx);
#pragma unroll
                    for (int i = 0; i < out_w; ++i)
                        acc[j][i] = fmaf(ws[i].d[1], a.d[1], fmaf(float(dot(ws[i], a)), ws[i].d[0] * a.d[0], acc[j][i]));
                }
            } else {
                Fragment<> ws[out_w];
#pragma unroll
                for (int i = 0; i < out_w; ++i) ws[i] = weights.get(b, c + i * row_lanes);
#pragma unroll
                for (int j = 0; j < out_x; ++j) {
                    const int rx = r + j * row_step;
                    if (rx >= count) break;
                    const auto a = activations.get(b, rx);
#pragma unroll
                    for (int i = 0; i < out_w; ++i) acc[j][i] = fmaf(float(dot(ws[i], a)), ws[i].d * a.d, acc[j][i]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < out_x; ++j) {
        const int rx = r + j * row_step;
        if (rx >= count) break;
        const int id = ids ? ids[first + rx] : first + rx;
        if (id < 0) continue;
#pragma unroll
        for (int i = 0; i < out_w; ++i) {
            const int cx = c + i * row_lanes;
            if (cx < nr) y[size_t(id) * ld + n0 + cx] = acc[j][i];
        }
    }
}

template<int Type, int Rows>
bool launch(const void* w, size_t stride, int n, int k, const void* x, int64_t rows, const int32_t* bounds,
            int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld, void* stream,
            const int32_t* from, const int64_t* offsets) {
    const int chunks = (max_rows - 1) / Rows + 1;
    if (matrices > 65535 / chunks) return false;
    const auto* codes = static_cast<const U32x4*>(x);
    const auto* scale = reinterpret_cast<const float*>(codes + size_t(rows) * (k / 16));
    const auto* sums = scale + size_t(rows) * (k / 32);
#if defined(__MUSA_BUILD__)
    tiled_prefill<Type, Rows><<<dim3((n - 1) / cols + 1, matrices * chunks), threads, 0,
                               static_cast<cudaStream_t>(stream)>>>(static_cast<const char*>(w), stride, n, k, codes,
                                                                  scale, sums, rows, bounds, chunks, ids, y, ld, from, offsets);
    if (const auto error = cudaGetLastError(); error != cudaSuccess) {
        std::fprintf(stderr, "grouped-moe: prefill int8: %s\n", cudaGetErrorString(error));
        std::abort();
    }
#else
    tiled_prefill<Type, Rows><<<dim3((n - 1) / cols + 1, matrices * chunks), threads, 0,
                               static_cast<hipStream_t>(stream)>>>(static_cast<const char*>(w), stride, n, k, codes,
                                                                 scale, sums, rows, bounds, chunks, ids, y, ld, from, offsets);
    if (const auto error = hipGetLastError(); error != hipSuccess) {
        std::fprintf(stderr, "grouped-moe: prefill int8: %s\n", hipGetErrorString(error));
        std::abort();
    }
#endif
    return true;
}

#if defined(__MUSA_BUILD__)
// On MTT S80 (mp_21), single dense matrices (Q8_0/Q4_K/Q5_K/Q6_K, rows >= 32) run ~5-15x faster via
// direct 1-pass F32 dequant + mublasSgemm (3.32 TFLOPS) than scalar-emulated __dp4a tiled_prefill (0.39 TOPS),
// while avoiding mmq_own's FP16 intermediate + pack_f16_to_f32 double DRAM round-trip.
__global__ void dequant_q8_0_f32_kernel(const block_q8_0* __restrict__ w, float* __restrict__ out, size_t n_blocks) {
    const size_t blk_idx = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (blk_idx >= n_blocks) return;
    const int j = threadIdx.x & 31;
    const block_q8_0& b = w[blk_idx];
    out[blk_idx * 32 + j] = __half2float(b.d) * float(b.qs[j]);
}

__global__ void dequant_q4_k_f32_kernel(const block_q4_K* __restrict__ w, float* __restrict__ out, size_t n_blocks) {
    const size_t blk_idx = size_t(blockIdx.x);
    if (blk_idx >= n_blocks) return;
    const block_q4_K& b = w[blk_idx];
    const int tid = int(threadIdx.x);
    const int part = tid >> 4;   // 0..7
    const int j = tid & 15;      // 0..15
    unsigned sc, m;
    if (part < 4) {
        sc = b.scales[part] & 63u;
        m = b.scales[part + 4] & 63u;
    } else {
        sc = (b.scales[part + 4] & 15u) | ((b.scales[part - 4] >> 6) << 4);
        m = (b.scales[part + 4] >> 4) | ((b.scales[part] >> 6) << 4);
    }
    const float2 dm = __half22float2(b.dm);
    const float d = dm.x * float(sc);
    const float mn = -dm.y * float(m);
    const uint8_t* qs = b.qs + 32 * (part >> 1);
    const unsigned shift = 4u * unsigned(part & 1);
    float* dst = out + blk_idx * 256 + part * 32;
    dst[j] = fmaf(d, float((qs[j] >> shift) & 0x0fu), mn);
    dst[j + 16] = fmaf(d, float((qs[j + 16] >> shift) & 0x0fu), mn);
}

__global__ void dequant_q5_k_f32_kernel(const block_q5_K* __restrict__ w, float* __restrict__ out, size_t n_blocks) {
    const size_t blk_idx = size_t(blockIdx.x);
    if (blk_idx >= n_blocks) return;
    const block_q5_K& b = w[blk_idx];
    const int tid = int(threadIdx.x);
    const int part = tid >> 4;
    const int j = tid & 15;
    unsigned sc, m;
    if (part < 4) {
        sc = b.scales[part] & 63u;
        m = b.scales[part + 4] & 63u;
    } else {
        sc = (b.scales[part + 4] & 15u) | ((b.scales[part - 4] >> 6) << 4);
        m = (b.scales[part + 4] >> 4) | ((b.scales[part] >> 6) << 4);
    }
    const float2 dm = __half22float2(b.dm);
    const float d = dm.x * float(sc);
    const float mn = -dm.y * float(m);
    const uint8_t* qs = b.qs + 32 * (part >> 1);
    const unsigned shift = 4u * unsigned(part & 1);
    const unsigned q0 = ((qs[j] >> shift) & 0x0fu) | (((b.qh[j] >> part) & 1u) << 4);
    const unsigned q1 = ((qs[j + 16] >> shift) & 0x0fu) | (((b.qh[j + 16] >> part) & 1u) << 4);
    float* dst = out + blk_idx * 256 + part * 32;
    dst[j] = fmaf(d, float(q0), mn);
    dst[j + 16] = fmaf(d, float(q1), mn);
}

__global__ void dequant_q6_k_f32_kernel(const block_q6_K* __restrict__ w, float* __restrict__ out, size_t n_blocks) {
    const size_t blk_idx = size_t(blockIdx.x);
    if (blk_idx >= n_blocks) return;
    const block_q6_K& b = w[blk_idx];
    const int tid = int(threadIdx.x);
    const int part = tid >> 4;
    const int j = tid & 15;
    const int h = part >> 2, k4 = part & 3;
    const uint8_t* ql = b.ql + 64 * h + 32 * (k4 & 1);
    const uint8_t* qh = b.qh + 32 * h;
    const unsigned lshift = 4u * unsigned(k4 >> 1);
    const unsigned hshift = 2u * unsigned(k4);
    const float dw = __half2float(b.d);
    const float s0 = dw * float(b.scales[2 * part]);
    const float s1 = dw * float(b.scales[2 * part + 1]);
    const int q0 = int(((ql[j] >> lshift) & 0x0fu) | (((qh[j] >> hshift) & 0x03u) << 4)) - 32;
    const int q1 = int(((ql[j + 16] >> lshift) & 0x0fu) | (((qh[j + 16] >> hshift) & 0x03u) << 4)) - 32;
    float* dst = out + blk_idx * 256 + part * 32;
    dst[j] = s0 * float(q0);
    dst[j + 16] = s1 * float(q1);
}

__global__ void unpack_i8_act_f32_kernel(const int8_t* __restrict__ codes, const float* __restrict__ xd,
                                         float* __restrict__ out, size_t n_blocks) {
    const size_t blk_idx = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (blk_idx >= n_blocks) return;
    const int j = threadIdx.x & 31;
    out[blk_idx * 32 + j] = xd[blk_idx] * float(codes[blk_idx * 32 + j]);
}

__global__ void reduce_splitk_kernel(const float* __restrict__ partial, float* __restrict__ y,
                                     int n, int rows, int64_t ld, int split_k) {
    const size_t elems = size_t(n) * size_t(rows);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elems) return;
    float sum = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) sum += partial[size_t(sp) * elems + idx];
    const size_t row = idx / size_t(n);
    const size_t col = idx - row * size_t(n);
    y[row * size_t(ld) + col] = sum;
}

// On cacheless MTT S80 (l2CacheSize = 0), routed MoE prefill averages 4-8 rows/expert.
// Loading full 256-elem superblocks (W::parts == 8) with 8 adjacent threads coalesces DRAM reads,
// keeps unpacked weights in registers (zero weight SMEM), keeps all 128 threads active even for
// count == 1, and halves IQ2_S SMEM to 12.8 KiB (2 CTAs/MP within the 28 KiB cap).
template<int Type, int Rows>
__global__ void __launch_bounds__(threads, Type == 22 ? 2 : 4) routed_superblock_prefill(
        const char* __restrict__ w, size_t stride, int n, int k,
        const U32x4* __restrict__ x, const float* __restrict__ xd, int64_t rows,
        const int32_t* __restrict__ bounds, int chunks, const int32_t* __restrict__ ids,
        float* __restrict__ y, int64_t ld, const int32_t* __restrict__ from, const int64_t* __restrict__ offsets) {
    using W = Weight<Type>;
    static_assert(W::parts == 8, "routed_superblock_prefill requires 8-part superblocks");
    constexpr bool split = Type == 17 || Type == 22;
    using Scale = std::conditional_t<split, SplitScale, float>;
    __shared__ U32x4 sx[8][2][Rows];
    __shared__ float sxd[8][Rows];
    __shared__ unsigned grid[W::grid_words];

    const int e = int(blockIdx.y) / chunks, chunk = int(blockIdx.y) % chunks;
    const int first = (bounds ? bounds[e] : 0) + chunk * Rows;
    const int count = min(Rows, (bounds ? bounds[e + 1] : int(rows)) - first);
    if (count <= 0) return;

    const int n0 = int(blockIdx.x) * 32, tid = int(threadIdx.x), nb = k / 32;
    const auto* mat = reinterpret_cast<const typename W::Block*>(w + (offsets ? size_t(offsets[e]) : stride * e));
    if constexpr (W::grid_words > 1) {
        for (int i = tid; i < W::grid_words; i += threads) {
            if constexpr (Type == 18) grid[i] = iq3xxs_grid[i];
            else if constexpr (Type == 21) grid[i] = iq3s_grid[i];
            else {
                const uint64_t value = Type == 17 ? iq2xs_grid[i / 2] : iq2s_grid[i / 2];
                grid[i] = unsigned(value >> (32 * (i & 1)));
            }
        }
        __syncthreads();
    }

    const int cw = tid >> 3, part = tid & 7;
    const bool valid0 = n0 + cw < n;
    const bool valid1 = n0 + cw + 16 < n;
    float acc0[Rows]{}, acc1[Rows]{};

    for (int kb = 0; kb < nb; kb += 8) {
        for (int t = tid; t < count * 8; t += threads) {
            const int lr = t >> 3, p = t & 7;
            const int input_row = from ? from[first + lr] : first + lr;
            const size_t xi = size_t(input_row) * nb + kb + p;
            sx[p][0][lr] = x[2 * xi];
            sx[p][1][lr] = x[2 * xi + 1];
            sxd[p][lr] = xd[xi];
        }
        const int super = kb >> 3;
        const size_t nsuper = size_t(nb >> 3);
        Fragment<Scale> wf0{}, wf1{};
        if (valid0) wf0 = W::load(mat[size_t(n0 + cw) * nsuper + super], part, grid);
        if (valid1) wf1 = W::load(mat[size_t(n0 + cw + 16) * nsuper + super], part, grid);
        __syncthreads();
#pragma unroll 4
        for (int rx = 0; rx < count; ++rx) {
            const U32x4 xlo = sx[part][0][rx], xhi = sx[part][1][rx];
            const float dx = sxd[part][rx];
            if constexpr (split) {
                if (valid0) {
                    const float s0 = fmaf(float(dot16(wf0.lo, xlo)), wf0.d[0] * dx, acc0[rx]);
                    acc0[rx] = fmaf(float(dot16(wf0.hi, xhi)), wf0.d[1] * dx, s0);
                }
                if (valid1) {
                    const float s1 = fmaf(float(dot16(wf1.lo, xlo)), wf1.d[0] * dx, acc1[rx]);
                    acc1[rx] = fmaf(float(dot16(wf1.hi, xhi)), wf1.d[1] * dx, s1);
                }
            } else {
                const Fragment<> a{xlo, xhi, dx};
                if (valid0) acc0[rx] = fmaf(float(dot(wf0, a)), wf0.d * dx, acc0[rx]);
                if (valid1) acc1[rx] = fmaf(float(dot(wf1, a)), wf1.d * dx, acc1[rx]);
            }
        }
        __syncthreads();
    }

    for (int rx = 0; rx < count; ++rx) {
        const int id = ids ? ids[first + rx] : first + rx;
        if (id < 0) continue;
        float v0 = acc0[rx], v1 = acc1[rx];
#pragma unroll
        for (int off = 4; off; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off, 8);
        }
        if (part == 0) {
            if (valid0) y[size_t(id) * ld + n0 + cw] = v0;
            if (valid1) y[size_t(id) * ld + n0 + cw + 16] = v1;
        }
    }
}

template<int Type, int Rows>
bool launch_superblock(const void* w, size_t stride, int n, int k, const void* x, int64_t rows, const int32_t* bounds,
                       int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld, void* stream,
                       const int32_t* from, const int64_t* offsets) {
    const int chunks = (max_rows - 1) / Rows + 1;
    if (matrices > 65535 / chunks) return false;
    const auto* codes = static_cast<const U32x4*>(x);
    const auto* scale = reinterpret_cast<const float*>(codes + size_t(rows) * (k / 16));
    routed_superblock_prefill<Type, Rows><<<dim3((n - 1) / 32 + 1, matrices * chunks), threads, 0,
                                            static_cast<cudaStream_t>(stream)>>>(
        static_cast<const char*>(w), stride, n, k, codes, scale, rows, bounds, chunks, ids, y, ld, from, offsets);
    if (const auto error = cudaGetLastError(); error != cudaSuccess) {
        std::fprintf(stderr, "grouped-moe: prefill superblock int8: %s\n", cudaGetErrorString(error));
        std::abort();
    }
    return true;
}

struct MusaSgemmCtx {
    volatile bool lock = false;
    mublasHandle_t handle = nullptr;
    float* scratch = nullptr;
    size_t cap_bytes = 0;
    bool has_last = false;
    cudaStream_t last_stream = nullptr;
    cudaEvent_t done_ev = nullptr;

    void acquire() noexcept {
        while (__atomic_test_and_set(&lock, __ATOMIC_ACQUIRE)) {
            while (__atomic_load_n(&lock, __ATOMIC_RELAXED)) {}
        }
    }
    void release() noexcept { __atomic_clear(&lock, __ATOMIC_RELEASE); }
};

MusaSgemmCtx& musa_sgemm_ctx(int dev) noexcept {
    static MusaSgemmCtx ctxs[16]{};
    return ctxs[(dev >= 0 && dev < 16) ? dev : 0];
}

bool musa_dense_sgemm(int type, const void* w, int n, int k, const void* x, int64_t rows,
                      float* y, int64_t ld, void* stream) {
    if (ld < n || ld > INT32_MAX || rows < 32 || rows > INT32_MAX) return false;
    const size_t w_elems = size_t(n) * size_t(k);
    const size_t x_elems = size_t(rows) * size_t(k);
    constexpr size_t kMaxScratchBytes = 192ULL << 20;

    // Tall-K small-output GEMMs (e.g. Qwen4 hc_down_inject: n=260, rows=128, k=8192) launch
    // only ~3 CTAs in plain mublasSgemm (leaving 29/32 S80 MPs idle); Split-K saturates all MPs (~5x faster).
    int split_k = 1;
    if (k >= 4096 && size_t(n) * size_t(rows) <= 65536) {
        if (k % (32 * 32) == 0) split_k = 32;
        else if (k % (16 * 32) == 0) split_k = 16;
    }
    size_t partial_elems = split_k > 1 ? size_t(split_k) * size_t(n) * size_t(rows) : 0;
    size_t need_bytes = ((w_elems + x_elems + partial_elems + 63) & ~size_t(63)) * sizeof(float);
    if (split_k > 1 && need_bytes > kMaxScratchBytes) {
        split_k = 1;
        partial_elems = 0;
        need_bytes = ((w_elems + x_elems + 63) & ~size_t(63)) * sizeof(float);
    }
    if (need_bytes > kMaxScratchBytes) return false;

    auto s = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    auto& ctx = musa_sgemm_ctx(dev);
    ctx.acquire();

    if (!ctx.handle) {
        if (capturing || mublasCreate(&ctx.handle) != MUBLAS_STATUS_SUCCESS) {
            ctx.release();
            return false;
        }
    }
    if (!ctx.done_ev && !capturing) {
        (void)cudaEventCreateWithFlags(&ctx.done_ev, cudaEventDisableTiming);
    }
    if (ctx.cap_bytes < need_bytes) {
        if (capturing) {
            ctx.release();
            return false;
        }
        if (ctx.scratch) {
            (void)cudaStreamSynchronize(ctx.has_last ? ctx.last_stream : s);
            (void)cudaFree(ctx.scratch);
            ctx.scratch = nullptr;
            ctx.cap_bytes = 0;
            ctx.has_last = false;
        }
        if (cudaMalloc(&ctx.scratch, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            ctx.release();
            return false;
        }
        ctx.cap_bytes = need_bytes;
    } else if (ctx.has_last && ctx.last_stream != s) {
        if (!capturing && ctx.done_ev) (void)cudaStreamWaitEvent(s, ctx.done_ev, 0);
        else (void)cudaStreamSynchronize(ctx.last_stream);
    }

    float* dW = ctx.scratch;
    float* dX = dW + w_elems;
    float* dPart = dX + x_elems;
    if (type == 8) {
        const size_t nb = w_elems / 32;
        dequant_q8_0_f32_kernel<<<unsigned((nb + 3) / 4), 128, 0, s>>>(
            static_cast<const block_q8_0*>(w), dW, nb);
    } else if (type == 12) {
        const size_t nb = w_elems / 256;
        dequant_q4_k_f32_kernel<<<unsigned(nb), 128, 0, s>>>(
            static_cast<const block_q4_K*>(w), dW, nb);
    } else if (type == 13) {
        const size_t nb = w_elems / 256;
        dequant_q5_k_f32_kernel<<<unsigned(nb), 128, 0, s>>>(
            static_cast<const block_q5_K*>(w), dW, nb);
    } else if (type == 14) {
        const size_t nb = w_elems / 256;
        dequant_q6_k_f32_kernel<<<unsigned(nb), 128, 0, s>>>(
            static_cast<const block_q6_K*>(w), dW, nb);
    } else {
        ctx.release();
        return false;
    }

    const auto* codes = static_cast<const int8_t*>(x);
    const auto* xd = reinterpret_cast<const float*>(codes + x_elems);
    const size_t x_nb = x_elems / 32;
    unpack_i8_act_f32_kernel<<<unsigned((x_nb + 3) / 4), 128, 0, s>>>(codes, xd, dX, x_nb);

    const float alpha = 1.0f, beta = 0.0f;
    mublasStatus_t st = mublasSetStream(ctx.handle, reinterpret_cast<MUstream>(s));
    if (st == MUBLAS_STATUS_SUCCESS) {
        if (split_k > 1 && k % (split_k * 32) == 0) {
            const int k_part = k / split_k;
            const long long stride_c = static_cast<long long>(n) * static_cast<long long>(rows);
            st = mublasSgemmStridedBatched(
                ctx.handle, MUBLAS_OP_T, MUBLAS_OP_N, n, int(rows), k_part, &alpha,
                dW, k, static_cast<long long>(k_part),
                dX, k, static_cast<long long>(k_part),
                &beta, dPart, n, stride_c, split_k);
            if (st == MUBLAS_STATUS_SUCCESS) {
                const size_t elems = size_t(n) * size_t(rows);
                reduce_splitk_kernel<<<unsigned((elems + 255) / 256), 256, 0, s>>>(
                    dPart, y, n, int(rows), ld, split_k);
            }
        } else {
            st = mublasSgemm(ctx.handle, MUBLAS_OP_T, MUBLAS_OP_N,
                             n, int(rows), k, &alpha, dW, k, dX, k, &beta, y, int(ld));
        }
    }
    if (st == MUBLAS_STATUS_SUCCESS && !capturing && ctx.done_ev) {
        (void)cudaEventRecord(ctx.done_ev, s);
    }
    ctx.last_stream = s;
    ctx.has_last = true;
    ctx.release();
    return st == MUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess;
}

// Wave 8: MTT S80 (mp_21 / QY1) hardware IMMA UINT8 Tensor Core (49.09 TOPS, 36.9x faster than __dp4a).
// Lossless signed/asymmetric INT8 GEMM via XOR 0x80 bias cancellation + exact QY1 32x8x16 register epilogue
// (ZERO C SMEM, ZERO __shfl_xor_sync, 2-thread-per-row zero-idle unpack, 64-bit sGrid64 for IQ2_XS/IQ2_S).
template<int Type> struct ImmaWeight {
    using W = Weight<Type>;
    using Block = typename W::Block;
    static constexpr int parts = W::parts;
    static constexpr bool is_split = (Type == 14 || Type == 17 || Type == 22);
    static constexpr bool is_q6 = (Type == 14);
    static constexpr bool has_min = (Type == 12 || Type == 13);
    static constexpr int grid32_words = (Type == 18) ? 256 : (Type == 21 ? 512 : 1);
    static constexpr int grid64_words = (Type == 17) ? 512 : (Type == 22 ? 1024 : 1);

    __device__ __forceinline__ static void load_half(
            const Block& b, int part, int half,
            const unsigned* sGrid32, const uint64_t* sGrid64,
            unsigned out[4], float (&sWd)[2]) {
        if constexpr (Type == 8) {
            if (half == 0) sWd[0] = __half2float(b.d);
            using Packed = U32x4 __attribute__((aligned(2)));
            const U32x4 q = reinterpret_cast<const Packed*>(b.qs)[half];
#pragma unroll
            for (int i = 0; i < 4; ++i) out[i] = q[i] ^ 0x80808080u;
        } else if constexpr (Type == 12 || Type == 13) {
            if (half == 0) {
                unsigned sc, m;
                if (part < 4) {
                    sc = b.scales[part] & 63u;
                    m = b.scales[part + 4] & 63u;
                } else {
                    sc = (b.scales[part + 4] & 15u) | ((b.scales[part - 4] >> 6) << 4);
                    m = (b.scales[part + 4] >> 4) | ((b.scales[part] >> 6) << 4);
                }
                const float2 dm = __half22float2(b.dm);
                sWd[0] = dm.x * float(sc);
                sWd[1] = -dm.y * float(m);
            }
            const uint8_t* qs = b.qs + 32 * (part >> 1);
            const unsigned shift = 4u * unsigned(part & 1);
            // block_q4_K (144B, qs@+16) and block_q5_K (176B, qh@+16, qs@+48) are 16B-aligned:
            // fetch all 16 bytes per half in ONE 128-bit LDG instead of 8x 16-bit word() loads.
            const uint4 ql4 = reinterpret_cast<const uint4*>(qs)[half];
            const unsigned ql_w[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
            unsigned qh_w[4];
            if constexpr (Type == 13) {
                const uint4 qh4 = reinterpret_cast<const uint4*>(b.qh)[half];
                qh_w[0] = qh4.x; qh_w[1] = qh4.y; qh_w[2] = qh4.z; qh_w[3] = qh4.w;
            }
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                unsigned v = (ql_w[k4] >> shift) & 0x0F0F0F0Fu;
                if constexpr (Type == 13) {
                    v |= ((qh_w[k4] >> part) & 0x01010101u) << 4;
                }
                out[k4] = v;
            }
        } else if constexpr (Type == 14) {
            const int h = part >> 2, k4 = part & 3;
            const uint8_t* ql = b.ql + 64 * h + 32 * (k4 & 1);
            const uint8_t* qh = b.qh + 32 * h;
            const unsigned lshift = 4u * unsigned(k4 >> 1);
            const unsigned hshift = 2u * unsigned(k4);
            sWd[half] = __half2float(b.d) * float(b.scales[2 * part + half]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned lo = (word(ql, half * 4 + k) >> lshift) & 0x0F0F0F0Fu;
                const unsigned hi = ((word(qh, half * 4 + k) >> hshift) & 0x03030303u) << 4;
                out[k] = lo | hi;
            }
        } else if constexpr (Type == 17 || Type == 22) {
            const unsigned sc = (b.scales[part] >> (4 * half)) & 15u;
            sWd[half] = (__half2float(b.d) * 0.125f) * float(2 * sc + 1);
            unsigned qs2 = 0, sg2 = 0, hi2 = 0;
            if constexpr (Type == 22) {
                qs2 = reinterpret_cast<const uint16_t*>(b.qs + 4 * part)[half];
                sg2 = reinterpret_cast<const uint16_t*>(b.qs + 32 + 4 * part)[half];
                hi2 = b.qh[part];
            }
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = half * 2 + jj;
                unsigned ix, signs;
                if constexpr (Type == 17) {
                    const unsigned code = b.qs[4 * part + j];
                    ix = code & 511u;
                    const unsigned mask = code >> 9;
                    signs = mask | ((__popc(mask) & 1u) << 7);
                } else {
                    ix = ((qs2 >> (8 * jj)) & 255u) | (((hi2 >> (2 * j)) & 3u) << 8);
                    signs = (sg2 >> (8 * jj)) & 255u;
                }
                const uint64_t g64 = sGrid64[ix];
                out[2 * jj]     = signed_grid(unsigned(g64), signs & 15u) ^ 0x80808080u;
                out[2 * jj + 1] = signed_grid(unsigned(g64 >> 32), signs >> 4) ^ 0x80808080u;
            }
        } else if constexpr (Type == 18) {
            const unsigned sign = word(b.qs, 16 + part);
            const unsigned lohi = word(b.qs, 2 * part + half);
            if (half == 0) sWd[0] = (__half2float(b.d) * 0.25f) * float(2 * (sign >> 28) + 1);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = half * 2 + jj;
                const unsigned code = (sign >> (7 * j)) & 127u;
                const unsigned s = code | ((__popc(code) & 1u) << 7);
                const unsigned ix = lohi >> (16 * jj);
                out[2 * jj]     = signed_grid(sGrid32[ix & 255u], s & 15u) ^ 0x80808080u;
                out[2 * jj + 1] = signed_grid(sGrid32[(ix >> 8) & 255u], s >> 4) ^ 0x80808080u;
            }
        } else if constexpr (Type == 21) {
            if (half == 0) {
                const unsigned scale = (b.scales[part / 2] >> (4 * (part & 1))) & 15u;
                sWd[0] = __half2float(b.d) * float(1 + 2 * scale);
            }
            const unsigned hi = b.qh[part];
            const unsigned q4 = word(b.qs, 2 * part + half);
            const unsigned sg2 = reinterpret_cast<const uint16_t*>(b.signs + 4 * part)[half];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = half * 2 + jj;
                const unsigned signs = (sg2 >> (8 * jj)) & 255u;
                const int a = 2 * j;
                const unsigned ix0 = (q4 >> (16 * jj)) & 255u;
                const unsigned ix1 = (q4 >> (16 * jj + 8)) & 255u;
                out[2 * jj]     = signed_grid(sGrid32[ix0 | (((hi >> a) & 1u) << 8)], signs & 15u) ^ 0x80808080u;
                out[2 * jj + 1] = signed_grid(sGrid32[ix1 | (((hi >> (a + 1)) & 1u) << 8)], signs >> 4) ^ 0x80808080u;
            }
        }
    }
};

constexpr int kMaxCompactChunks = 65536;

__global__ void compact_imma_chunks_kernel(const int32_t* __restrict__ bounds, int matrices, int rows_tile,
                                           uint32_t* __restrict__ chunks_out, uint32_t* __restrict__ total_out,
                                           int cap) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_base;
    const int tid = int(threadIdx.x);
    if (tid == 0) s_base = 0;
    __syncthreads();
    for (int e0 = 0; e0 < matrices; e0 += 256) {
        const int e = e0 + tid;
        uint32_t c = 0;
        if (e < matrices) {
            const int rows_e = bounds[e + 1] - bounds[e];
            if (rows_e > 0) c = uint32_t((rows_e + rows_tile - 1) / rows_tile);
        }
        s_cnt[tid] = c;
        __syncthreads();
        uint32_t val = c;
        for (int off = 1; off < 256; off <<= 1) {
            const uint32_t add = (tid >= off) ? s_cnt[tid - off] : 0u;
            __syncthreads();
            val += add;
            s_cnt[tid] = val;
            __syncthreads();
        }
        const uint32_t off_e = s_base + (tid > 0 ? s_cnt[tid - 1] : 0u);
        if (e < matrices && c > 0) {
            for (uint32_t ch = 0; ch < c; ++ch) {
                const uint32_t idx = off_e + ch;
                if (int(idx) < cap) chunks_out[idx] = (uint32_t(e) << 16) | (ch & 0xFFFFu);
            }
        }
        __syncthreads();
        if (tid == 0) s_base += s_cnt[255];
        __syncthreads();
    }
    if (tid == 0) total_out[0] = (s_base < uint32_t(cap)) ? s_base : uint32_t(cap);
}

struct MusaCompactCtx {
    volatile bool lock = false;
    uint32_t* buf = nullptr; // [0..kMaxCompactChunks-1]: packed chunks, [kMaxCompactChunks]: total
    bool has_last = false;
    cudaStream_t last_stream = nullptr;
    cudaEvent_t done_ev = nullptr;

    void acquire() noexcept {
        while (__atomic_test_and_set(&lock, __ATOMIC_ACQUIRE)) {
            while (__atomic_load_n(&lock, __ATOMIC_RELAXED)) {}
        }
    }
    void release() noexcept { __atomic_clear(&lock, __ATOMIC_RELEASE); }
};

MusaCompactCtx& musa_compact_ctx(int dev) noexcept {
    static MusaCompactCtx ctxs[16]{};
    return ctxs[(dev >= 0 && dev < 16) ? dev : 0];
}

template<int Type, int Rows, int WavesM, int WavesN>
__global__ void __launch_bounds__(256, 2) imma_prefill(
        const char* __restrict__ w, size_t stride, int n, int k,
        const U32x4* __restrict__ x, const float* __restrict__ xd, const float* __restrict__ xs, int64_t rows,
        const int32_t* __restrict__ bounds, int chunks, const int32_t* __restrict__ ids,
        float* __restrict__ y, int64_t ld, const int32_t* __restrict__ from, const int64_t* __restrict__ offsets,
        const uint32_t* __restrict__ compact_chunks, const uint32_t* __restrict__ compact_total) {
    namespace wmma = mtmusa::wmma;
    using IW = ImmaWeight<Type>;
    static_assert(WavesM * WavesN == 2, "imma_prefill expects 2 native wave128s (256 threads)");
    constexpr int BM = 64;
    constexpr int M_PER_WAVE = 2 / WavesM;
    constexpr int NTILES = (Rows / WavesN) / 8;
    constexpr bool is_split = IW::is_split;
    constexpr bool is_q6 = IW::is_q6;
    constexpr bool has_min = IW::has_min;
    constexpr bool need_xsum = !has_min;

    __shared__ unsigned sGrid32[IW::grid32_words];
    __shared__ uint64_t sGrid64[IW::grid64_words];
    __shared__ uint8_t sW[BM][32];
    __shared__ uint8_t sX[Rows][32];
    __shared__ float sWd[BM][2];
    __shared__ float sXd[Rows];
    __shared__ float sXmin[has_min ? Rows : 1];
    __shared__ uint16_t sWsum[BM][2];
    __shared__ uint16_t sXsum[need_xsum ? Rows : 1][2];

    const uint32_t total_work = compact_chunks ? compact_total[0] : (uint32_t(blockIdx.y) + 1u);
    if (compact_chunks && uint32_t(blockIdx.y) >= total_work) return;

    const int tid = int(threadIdx.x);
    if constexpr (IW::grid32_words > 1) {
        for (int i = tid; i < IW::grid32_words; i += 256) {
            if constexpr (Type == 18) sGrid32[i] = iq3xxs_grid[i];
            else sGrid32[i] = iq3s_grid[i];
        }
        __syncthreads();
    }
    if constexpr (IW::grid64_words > 1) {
        for (int i = tid; i < IW::grid64_words; i += 256) {
            if constexpr (Type == 17) sGrid64[i] = iq2xs_grid[i];
            else sGrid64[i] = iq2s_grid[i];
        }
        __syncthreads();
    }

    const int n0 = int(blockIdx.x) * BM;
    const int nb = k / 32;
    const size_t nsuper = size_t(nb / IW::parts);
    const int wid = tid >> 7;
    const int lane = tid & 127;
    const int wave_m = wid / WavesN;
    const int wave_n = wid % WavesN;
    const int base_m = wave_m * (M_PER_WAVE * 32);
    const int base_n = wave_n * (NTILES * 8);
    const int r0 = lane >> 3;
    const int r1 = r0 + 16;
    const int c0 = lane & 7;

    const uint32_t ci_begin = uint32_t(blockIdx.y);
    const uint32_t ci_step = compact_chunks ? uint32_t(gridDim.y) : total_work;
    for (uint32_t ci = ci_begin; ci < total_work; ci += ci_step) {
        int e, chunk;
        if (compact_chunks) {
            const uint32_t packed = compact_chunks[ci];
            e = int(packed >> 16);
            chunk = int(packed & 0xFFFFu);
        } else {
            e = int(ci) / chunks;
            chunk = int(ci) % chunks;
        }
        const int first = (bounds ? bounds[e] : 0) + chunk * Rows;
        const int count = min(Rows, (bounds ? bounds[e + 1] : int(rows)) - first);
        if (count <= 0) continue;

        const auto* mat = reinterpret_cast<const typename IW::Block*>(w + (offsets ? size_t(offsets[e]) : stride * e));
        const int active_n = count - base_n;
        float acc[M_PER_WAVE][NTILES][2] = {};

        const int pad_rows = (count + 7) & ~7;
        for (int kb = 0; kb < nb; ++kb) {
            if (tid < 128) {
                const int cw = tid >> 1;
                const int half = tid & 1;
                const int gm = n0 + cw;
                auto* dst4 = reinterpret_cast<uint4*>(sW[cw]) + half;
                if (gm < n) {
                    unsigned v[4];
                    const size_t blk_idx = size_t(gm) * nsuper + size_t(kb / IW::parts);
                    IW::load_half(mat[blk_idx], kb % IW::parts, half, sGrid32, sGrid64, v, sWd[cw]);
                    *dst4 = make_uint4(v[0], v[1], v[2], v[3]);
                    unsigned acc_u = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc_u += (v[i] & 0x00FF00FFu) + ((v[i] >> 8) & 0x00FF00FFu);
                    }
                    sWsum[cw][half] = uint16_t((acc_u & 0xFFFFu) + (acc_u >> 16));
                } else {
                    sWd[cw][half] = 0.0f;
                    sWsum[cw][half] = 0;
                    const unsigned z = has_min ? 0u : 0x80808080u;
                    *dst4 = make_uint4(z, z, z, z);
                }
            } else {
                const int ltid = tid - 128;
                if (ltid < count * 2) {
                    const int lr = ltid >> 1;
                    const int half = ltid & 1;
                    const int input_row = from ? from[first + lr] : first + lr;
                    const size_t xi = size_t(input_row) * size_t(nb) + size_t(kb);
                    if (half == 0) {
                        sXd[lr] = xd[xi];
                        if constexpr (has_min) sXmin[lr] = xs[xi];
                    }
                    const U32x4 xq = x[2 * xi + half];
                    const unsigned v0 = xq[0] ^ 0x80808080u;
                    const unsigned v1 = xq[1] ^ 0x80808080u;
                    const unsigned v2 = xq[2] ^ 0x80808080u;
                    const unsigned v3 = xq[3] ^ 0x80808080u;
                    reinterpret_cast<uint4*>(sX[lr])[half] = make_uint4(v0, v1, v2, v3);
                    if constexpr (need_xsum) {
                        unsigned acc_u = (v0 & 0x00FF00FFu) + ((v0 >> 8) & 0x00FF00FFu)
                                       + (v1 & 0x00FF00FFu) + ((v1 >> 8) & 0x00FF00FFu)
                                       + (v2 & 0x00FF00FFu) + ((v2 >> 8) & 0x00FF00FFu)
                                       + (v3 & 0x00FF00FFu) + ((v3 >> 8) & 0x00FF00FFu);
                        sXsum[lr][half] = uint16_t((acc_u & 0xFFFFu) + (acc_u >> 16));
                    }
                } else if (ltid < pad_rows * 2) {
                    const int lr = ltid >> 1;
                    const int half = ltid & 1;
                    if (half == 0) {
                        sXd[lr] = 0.0f;
                        if constexpr (has_min) sXmin[lr] = 0.0f;
                    }
                    if constexpr (need_xsum) sXsum[lr][half] = 0;
                    reinterpret_cast<uint4*>(sX[lr])[half] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                }
            }
            __syncthreads();

            if (active_n > 0) {
                wmma::fragment<wmma::matrix_a, 32, 8, 16, unsigned char, wmma::row_major> fa0[M_PER_WAVE], fa1[M_PER_WAVE];
#pragma unroll
                for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                    wmma::load_matrix_sync(fa0[wh], &sW[base_m + wh * 32][0], 32);
                    wmma::load_matrix_sync(fa1[wh], &sW[base_m + wh * 32][16], 32);
                }

                if constexpr (is_split) {
                    constexpr int kBias = is_q6 ? (32 * 128 * 16) : (128 * 128 * 16);
                    float wd0[M_PER_WAVE][2], wd1[M_PER_WAVE][2];
                    int ws0[M_PER_WAVE][2], ws1[M_PER_WAVE][2];
#pragma unroll
                    for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                        const int i0 = base_m + wh * 32 + r0, i1 = base_m + wh * 32 + r1;
                        wd0[wh][0] = sWd[i0][0]; wd0[wh][1] = sWd[i1][0];
                        wd1[wh][0] = sWd[i0][1]; wd1[wh][1] = sWd[i1][1];
                        ws0[wh][0] = int(sWsum[i0][0]); ws0[wh][1] = int(sWsum[i1][0]);
                        ws1[wh][0] = int(sWsum[i0][1]); ws1[wh][1] = int(sWsum[i1][1]);
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (nt * 8 >= active_n) break;
                        wmma::fragment<wmma::matrix_b, 32, 8, 16, unsigned char, wmma::col_major> fb0, fb1;
                        wmma::load_matrix_sync(fb0, &sX[base_n + nt * 8][0], 32);
                        wmma::load_matrix_sync(fb1, &sX[base_n + nt * 8][16], 32);
                        const int lr = base_n + nt * 8 + c0;
                        const float xdv = sXd[lr];
                        const int xs0 = int(sXsum[lr][0]);
                        const int xs1 = int(sXsum[lr][1]);
#pragma unroll
                        for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                            wmma::fragment<wmma::accumulator, 32, 8, 16, int> fc0, fc1;
                            wmma::fill_fragment(fc0, kBias);
                            wmma::fill_fragment(fc1, kBias);
                            wmma::mma_sync(fc0, fa0[wh], fb0, fc0);
                            wmma::mma_sync(fc1, fa1[wh], fb1, fc1);
                            int d00, d01, d10, d11;
                            if constexpr (is_q6) {
                                const int x0s = xs0 << 5, x1s = xs1 << 5;
                                d00 = fc0.x[0] - (ws0[wh][0] << 7) - x0s;
                                d01 = fc0.x[1] - (ws0[wh][1] << 7) - x0s;
                                d10 = fc1.x[0] - (ws1[wh][0] << 7) - x1s;
                                d11 = fc1.x[1] - (ws1[wh][1] << 7) - x1s;
                            } else {
                                d00 = fc0.x[0] - ((ws0[wh][0] + xs0) << 7);
                                d01 = fc0.x[1] - ((ws0[wh][1] + xs0) << 7);
                                d10 = fc1.x[0] - ((ws1[wh][0] + xs1) << 7);
                                d11 = fc1.x[1] - ((ws1[wh][1] + xs1) << 7);
                            }
                            const float a0 = fmaf(float(d00), wd0[wh][0] * xdv, acc[wh][nt][0]);
                            const float a1 = fmaf(float(d01), wd0[wh][1] * xdv, acc[wh][nt][1]);
                            acc[wh][nt][0] = fmaf(float(d10), wd1[wh][0] * xdv, a0);
                            acc[wh][nt][1] = fmaf(float(d11), wd1[wh][1] * xdv, a1);
                        }
                    }
                } else if constexpr (has_min) {
                    float wd0[M_PER_WAVE][2], wd1[M_PER_WAVE][2];
                    int wsu[M_PER_WAVE][2];
#pragma unroll
                    for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                        const int i0 = base_m + wh * 32 + r0, i1 = base_m + wh * 32 + r1;
                        wd0[wh][0] = sWd[i0][0]; wd0[wh][1] = sWd[i1][0];
                        wd1[wh][0] = sWd[i0][1]; wd1[wh][1] = sWd[i1][1];
                        wsu[wh][0] = int(sWsum[i0][0]) + int(sWsum[i0][1]);
                        wsu[wh][1] = int(sWsum[i1][0]) + int(sWsum[i1][1]);
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (nt * 8 >= active_n) break;
                        wmma::fragment<wmma::matrix_b, 32, 8, 16, unsigned char, wmma::col_major> fb0, fb1;
                        wmma::load_matrix_sync(fb0, &sX[base_n + nt * 8][0], 32);
                        wmma::load_matrix_sync(fb1, &sX[base_n + nt * 8][16], 32);
                        const int lr = base_n + nt * 8 + c0;
                        const float xdv = sXd[lr];
                        const float xmv = sXmin[lr];
#pragma unroll
                        for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                            wmma::fragment<wmma::accumulator, 32, 8, 16, int> fc;
                            wmma::fill_fragment(fc, 0);
                            wmma::mma_sync(fc, fa0[wh], fb0, fc);
                            wmma::mma_sync(fc, fa1[wh], fb1, fc);
                            const int d0 = fc.x[0] - (wsu[wh][0] << 7);
                            const int d1 = fc.x[1] - (wsu[wh][1] << 7);
                            acc[wh][nt][0] = fmaf(wd1[wh][0], xmv, fmaf(float(d0), wd0[wh][0] * xdv, acc[wh][nt][0]));
                            acc[wh][nt][1] = fmaf(wd1[wh][1], xmv, fmaf(float(d1), wd0[wh][1] * xdv, acc[wh][nt][1]));
                        }
                    }
                } else {
                    constexpr int kBias = 128 * 128 * 32;
                    float wd[M_PER_WAVE][2];
                    int wsu[M_PER_WAVE][2];
#pragma unroll
                    for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                        const int i0 = base_m + wh * 32 + r0, i1 = base_m + wh * 32 + r1;
                        wd[wh][0] = sWd[i0][0]; wd[wh][1] = sWd[i1][0];
                        wsu[wh][0] = int(sWsum[i0][0]) + int(sWsum[i0][1]);
                        wsu[wh][1] = int(sWsum[i1][0]) + int(sWsum[i1][1]);
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (nt * 8 >= active_n) break;
                        wmma::fragment<wmma::matrix_b, 32, 8, 16, unsigned char, wmma::col_major> fb0, fb1;
                        wmma::load_matrix_sync(fb0, &sX[base_n + nt * 8][0], 32);
                        wmma::load_matrix_sync(fb1, &sX[base_n + nt * 8][16], 32);
                        const int lr = base_n + nt * 8 + c0;
                        const float xdv = sXd[lr];
                        const int xsu = int(sXsum[lr][0]) + int(sXsum[lr][1]);
#pragma unroll
                        for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                            wmma::fragment<wmma::accumulator, 32, 8, 16, int> fc;
                            wmma::fill_fragment(fc, kBias);
                            wmma::mma_sync(fc, fa0[wh], fb0, fc);
                            wmma::mma_sync(fc, fa1[wh], fb1, fc);
                            const int d0 = fc.x[0] - ((wsu[wh][0] + xsu) << 7);
                            const int d1 = fc.x[1] - ((wsu[wh][1] + xsu) << 7);
                            acc[wh][nt][0] = fmaf(float(d0), wd[wh][0] * xdv, acc[wh][nt][0]);
                            acc[wh][nt][1] = fmaf(float(d1), wd[wh][1] * xdv, acc[wh][nt][1]);
                        }
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int lr = base_n + nt * 8 + c0;
            if (lr >= count) break;
            const int id = ids ? ids[first + lr] : first + lr;
            if (id < 0) continue;
#pragma unroll
            for (int wh = 0; wh < M_PER_WAVE; ++wh) {
                const int mr0 = n0 + base_m + wh * 32 + r0;
                const int mr1 = n0 + base_m + wh * 32 + r1;
                if (mr0 < n) y[size_t(id) * ld + mr0] = acc[wh][nt][0];
                if (mr1 < n) y[size_t(id) * ld + mr1] = acc[wh][nt][1];
            }
        }
    }
}

template<int Type, int Rows, int WavesM, int WavesN>
bool launch_imma(const void* w, size_t stride, int n, int k, const void* x, int64_t rows, const int32_t* bounds,
                 int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld, void* stream,
                 const int32_t* from, const int64_t* offsets) {
    const int chunks = (max_rows - 1) / Rows + 1;
    const auto* codes = static_cast<const U32x4*>(x);
    const auto* scale = reinterpret_cast<const float*>(codes + size_t(rows) * (k / 16));
    const auto* sums = scale + size_t(rows) * (k / 32);
    auto s = static_cast<cudaStream_t>(stream);

    // Zero-D2H sparse chunk compaction: when routed MoE has skewed expert load (e.g. 256 experts x 24 chunks = 6144
    // where >90% are empty), prefix-sum non-empty chunks on GPU and launch a tight grid.y with grid-stride safety.
    const int64_t grid_raw = int64_t(matrices) * int64_t(chunks);
    const int64_t est_nonempty = int64_t(matrices) + (from ? (rows * 8) : rows) / Rows + 64;
    if (bounds && matrices > 1 && matrices <= 65535 && chunks <= 65535 &&
        grid_raw > est_nonempty + 32 && grid_raw <= kMaxCompactChunks) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
            auto& ctx = musa_compact_ctx(dev);
            ctx.acquire();
            if (!ctx.buf && !capturing) {
                if (cudaMalloc(&ctx.buf, (size_t(kMaxCompactChunks) + 1) * sizeof(uint32_t)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ctx.buf = nullptr;
                }
            }
            if (!ctx.done_ev && !capturing) {
                (void)cudaEventCreateWithFlags(&ctx.done_ev, cudaEventDisableTiming);
            }
            if (ctx.buf) {
                if (ctx.has_last && ctx.last_stream != s) {
                    if (!capturing && ctx.done_ev) (void)cudaStreamWaitEvent(s, ctx.done_ev, 0);
                    else (void)cudaStreamSynchronize(ctx.last_stream);
                }
                uint32_t* d_chunks = ctx.buf;
                uint32_t* d_total = ctx.buf + kMaxCompactChunks;
                compact_imma_chunks_kernel<<<1, 256, 0, s>>>(bounds, matrices, Rows, d_chunks, d_total, kMaxCompactChunks);
                const int gy = int(est_nonempty < 65535 ? est_nonempty : 65535);
                imma_prefill<Type, Rows, WavesM, WavesN><<<dim3((n - 1) / 64 + 1, gy), 256, 0, s>>>(
                    static_cast<const char*>(w), stride, n, k, codes, scale, sums, rows, bounds, chunks,
                    ids, y, ld, from, offsets, d_chunks, d_total);
                if (!capturing && ctx.done_ev) (void)cudaEventRecord(ctx.done_ev, s);
                ctx.last_stream = s;
                ctx.has_last = true;
                ctx.release();
                if (const auto error = cudaGetLastError(); error != cudaSuccess) {
                    std::fprintf(stderr, "grouped-moe: prefill imma compact int8: %s\n", cudaGetErrorString(error));
                    std::abort();
                }
                return true;
            }
            ctx.release();
        }
    }

    if (matrices > 65535 / chunks) return false;
#if defined(__MUSA_BUILD__)
    // Clear any stale non-fatal sticky error (e.g. from an earlier upstream graph instantiation OOM fallback)
    // so cudaGetLastError() below attributes errors strictly to this imma_prefill launch.
    (void)cudaGetLastError();
#endif
    imma_prefill<Type, Rows, WavesM, WavesN><<<dim3((n - 1) / 64 + 1, matrices * chunks), 256, 0, s>>>(
        static_cast<const char*>(w), stride, n, k, codes, scale, sums, rows, bounds, chunks,
        ids, y, ld, from, offsets, nullptr, nullptr);
    if (const auto error = cudaGetLastError(); error != cudaSuccess) {
        std::fprintf(stderr, "grouped-moe: prefill imma int8: %s\n", cudaGetErrorString(error));
        std::abort();
    }
    return true;
}
#endif

} // namespace

bool prefill_i8(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                void* stream, const int32_t* from, const int64_t* offsets) {
    if (k <= 0 || k % (type == 8 ? 32 : 256) || n <= 0 || max_rows <= 0 || rows <= 0 || rows > INT32_MAX ||
        matrices <= 0 || (!bounds && (matrices != 1 || rows != max_rows))) return false;
#if defined(__MUSA_BUILD__)
    // mmq_own.cu always populates non-null bounds=[0, total_rows] even for single dense matrices;
    // matrices==1 && rows==max_rows mathematically guarantees bounds covers the full [0, rows) range.
    const bool single_dense = (matrices == 1 && !ids && !from && !offsets && rows == max_rows);
    const bool tall_k_splitk = k >= 4096 && size_t(n) * size_t(rows) <= 65536;
    if (single_dense && rows >= 32 && tall_k_splitk && (type == 8 || type == 12 || type == 13 || type == 14)) {
        if (musa_dense_sgemm(type, w, n, k, x, rows, y, ld, stream)) return true;
    }
    if (single_dense && rows >= 32) {
        if (type == 8 && launch_imma<8, 64, 1, 2>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
        if (type == 12 && launch_imma<12, 64, 1, 2>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
        if (type == 13 && launch_imma<13, 64, 1, 2>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
        if (type == 14 && launch_imma<14, 64, 1, 2>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    }
    if (bounds && max_rows <= 2) {
        if (type == 17) return launch_superblock<17, 16>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
        if (type == 18) return launch_superblock<18, 16>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
        if (type == 21) return launch_superblock<21, 16>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
        if (type == 22) return launch_superblock<22, 16>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
    }
    if (type == 8 && launch_imma<8, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    if (type == 12 && launch_imma<12, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    if (type == 13 && launch_imma<13, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    if (type == 14 && launch_imma<14, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    if (type == 17 && launch_imma<17, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    if (type == 18 && launch_imma<18, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    if (type == 21 && launch_imma<21, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
    if (type == 22 && launch_imma<22, 32, 2, 1>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) return true;
#endif
#define LAUNCH(T, R) launch<T, R>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)
    if (type == 8) return LAUNCH(8, 64);
    if (type == 12) return max_rows <= 32 ? LAUNCH(12, 32) : LAUNCH(12, 64);
    if (type == 13) return max_rows <= 32 ? LAUNCH(13, 32) : LAUNCH(13, 64);
    if (type == 14) return max_rows <= 32 ? LAUNCH(14, 32) : LAUNCH(14, 64);
#if defined(__MUSA_BUILD__)
    // MUSA mp_21 caps SMEM at 28,672 B per MP; keep IQ2 (8 KiB grid) at Rows=32 (15.6 KiB total).
    if (type == 17) return LAUNCH(17, 32);
    if (type == 22) return LAUNCH(22, 32);
#else
    if (type == 17) return max_rows <= 32 ? LAUNCH(17, 32) : LAUNCH(17, 64);
    if (type == 22) return max_rows <= 32 ? LAUNCH(22, 32) : LAUNCH(22, 64);
#endif
    if (type == 18) return max_rows <= 32 ? LAUNCH(18, 32) : LAUNCH(18, 64);
    if (type == 21) return max_rows <= 32 ? LAUNCH(21, 32) : LAUNCH(21, 64);
#undef LAUNCH
    return false;
}

#if defined(__MUSA_BUILD__)
bool musa_gemm_f32(void* blas, const float* w, const float* x, float* y,
                   int n_in, int n_out, int rows_per_x, int rows) {
    if (!blas || !w || !x || !y) return false;
    if (rows_per_x <= 0 || n_out <= 0 || n_in <= 0 || rows <= 0) return false;
    if (rows_per_x != n_out) return false;
    if (n_out > 256 || n_in < 256 || rows < 32) return false;
    const float one = 1.0f, zero = 0.0f;
    return mublasSgemm(static_cast<mublasHandle_t>(blas), MUBLAS_OP_T, MUBLAS_OP_N,
                       n_out, rows, n_in, &one, w, n_in, x, n_in, &zero, y, n_out) == MUBLAS_STATUS_SUCCESS;
}
#endif

} // namespace herd::grouped_moe

#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) void herd_musa_free_prefill_scratches(int dev) noexcept {
    if (dev < 0 || dev >= 16) return;
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (got && prev_dev != dev) (void)cudaSetDevice(dev);

    // Strictly cudaFree only (NEVER cudaEventDestroy or mublasDestroy on mtgpu 5.2.0 teardown!).
    {
        auto& ctx = herd::grouped_moe::musa_sgemm_ctx(dev);
        ctx.acquire();
        if (ctx.scratch) {
            if (ctx.has_last && ctx.last_stream) (void)cudaStreamSynchronize(ctx.last_stream);
            (void)cudaFree(ctx.scratch);
            ctx.scratch = nullptr;
            ctx.cap_bytes = 0;
            ctx.has_last = false;
            ctx.last_stream = nullptr;
        }
        ctx.release();
    }
    {
        auto& ctx = herd::grouped_moe::musa_compact_ctx(dev);
        ctx.acquire();
        if (ctx.buf) {
            if (ctx.has_last && ctx.last_stream) (void)cudaStreamSynchronize(ctx.last_stream);
            (void)cudaFree(ctx.buf);
            ctx.buf = nullptr;
            ctx.has_last = false;
            ctx.last_stream = nullptr;
        }
        ctx.release();
    }
    (void)cudaGetLastError();
    if (got && prev_dev != dev) (void)cudaSetDevice(prev_dev);
}
#endif
