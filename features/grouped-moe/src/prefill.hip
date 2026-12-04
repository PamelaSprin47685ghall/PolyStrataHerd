#include "prefill.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include <strata/quant/strata-quant-common.h>

#include <cstdio>
#include <cstdlib>

namespace herd::grouped_moe {
namespace {

constexpr int threads = 128, cols = 64, stage = 2;
using U32x4 = unsigned __attribute__((ext_vector_type(4)));
using Unaligned = unsigned __attribute__((aligned(2)));

__device__ __forceinline__ unsigned word(const void* ptr, int i) {
    return static_cast<const Unaligned*>(ptr)[i];
}

__device__ __forceinline__ unsigned signed_grid(unsigned grid, unsigned nibble) {
    const unsigned ones = (nibble * 0x00204081u) & 0x01010101u;
    return (grid ^ (ones * 255u)) + ones;
}

struct Fragment {
    U32x4 lo, hi;
    float d;
};

template<int Type> struct Weight;

template<> struct Weight<8> {
    using Block = block_q8_0;
    static constexpr int parts = 1;
    __device__ static Fragment load(const Block& w, int, const unsigned*) {
        using Packed = U32x4 __attribute__((aligned(2)));
        const auto* q = reinterpret_cast<const Packed*>(w.qs);
        return {q[0], q[1], __half2float(w.d)};
    }
};

template<> struct Weight<18> {
    using Block = block_iq3_xxs;
    static constexpr int parts = 8;
    __device__ static Fragment load(const Block& w, int part, const unsigned* grid) {
        const unsigned sign = word(w.qs, 16 + part);
        const unsigned lo = word(w.qs, 2 * part), hi = word(w.qs, 2 * part + 1);
        Fragment f;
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

__device__ __forceinline__ int dot(Fragment w, Fragment x) {
    int sum;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(sum) : "v"(w.lo[0]), "v"(x.lo[0]));
#pragma unroll
    for (int i = 1; i < 4; ++i) sum = __builtin_amdgcn_sdot4(w.lo[i], x.lo[i], sum, false);
#pragma unroll
    for (int i = 0; i < 4; ++i) sum = __builtin_amdgcn_sdot4(w.hi[i], x.hi[i], sum, false);
    return sum;
}

// Split the two 16-byte halves into separate LDS planes. Eight consecutive
// columns then fill all 32 banks once, rather than striding by eight words.
template<int N> struct Tile {
    U32x4 codes[stage][2][N];
    float scales[stage][N];
    __device__ void put(int k, int row, Fragment f) {
        codes[k][0][row] = f.lo;
        codes[k][1][row] = f.hi;
        scales[k][row] = f.d;
    }
    __device__ Fragment get(int k, int row) const {
        return {codes[k][0][row], codes[k][1][row], scales[k][row]};
    }
};

template<int Type, int Rows>
__global__ void __launch_bounds__(threads, 2) tiled_prefill(
        const char* __restrict__ w, size_t stride, int n, int k,
        const U32x4* __restrict__ x, const float* __restrict__ xd, int64_t rows,
        const int32_t* __restrict__ bounds, int chunks, const int32_t* __restrict__ ids,
        float* __restrict__ y, int64_t ld, const int32_t* __restrict__ from, const int64_t* __restrict__ offsets) {
    using W = Weight<Type>;
    __shared__ Tile<cols> weights;
    __shared__ Tile<Rows> activations;
    __shared__ unsigned grid[Type == 18 ? 256 : 1];
    const int e = int(blockIdx.y) / chunks, chunk = int(blockIdx.y) % chunks;
    const int first = (bounds ? bounds[e] : 0) + chunk * Rows;
    const int count = min(Rows, (bounds ? bounds[e + 1] : int(rows)) - first);
    if (count <= 0) return;

    const int n0 = int(blockIdx.x) * cols, tid = int(threadIdx.x), nb = k / 32;
    const int nr = min(cols, n - n0);
    const auto* mat = reinterpret_cast<const typename W::Block*>(w + (offsets ? size_t(offsets[e]) : stride * e));
    if constexpr (Type == 18) {
        for (int i = tid; i < 256; i += threads) grid[i] = iq3xxs_grid[i];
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
            Fragment f{};
            if (cw < nr && kb + b < nb) f = W::load(mat[size_t(n0 + cw) * (nb / W::parts) + (kb + b) / W::parts],
                                                     (kb + b) % W::parts, grid);
            weights.put(b, cw, f);
        }
        for (int t = tid; t < Rows * stage; t += threads) {
            const int load_row = t / stage, b = t % stage;
            Fragment f{};
            if (load_row < count && kb + b < nb) {
                const int input_row = from ? from[first + load_row] : first + load_row;
                const size_t i = size_t(input_row) * nb + kb + b;
                f = {x[2 * i], x[2 * i + 1], xd[i]};
            }
            activations.put(b, load_row, f);
        }
        __syncthreads();
#pragma unroll 1
        for (int b = 0; b < stage && kb + b < nb; ++b) {
            Fragment ws[out_w];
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
    tiled_prefill<Type, Rows><<<dim3((n - 1) / cols + 1, matrices * chunks), threads, 0,
                               static_cast<hipStream_t>(stream)>>>(static_cast<const char*>(w), stride, n, k, codes,
                                                                 scale, rows, bounds, chunks, ids, y, ld, from, offsets);
    if (const auto error = hipGetLastError(); error != hipSuccess) {
        std::fprintf(stderr, "grouped-moe: prefill int8: %s\n", hipGetErrorString(error));
        std::abort();
    }
    return true;
}

} // namespace

bool prefill_i8(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                void* stream, const int32_t* from, const int64_t* offsets) {
    if (k <= 0 || k % (type == 18 ? 256 : 32) || n <= 0 || max_rows <= 0 || rows <= 0 || rows > INT32_MAX ||
        matrices <= 0 || (!bounds && (matrices != 1 || rows != max_rows))) return false;
#define LAUNCH(T, R) launch<T, R>(w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)
    if (type == 8) return LAUNCH(8, 64);
    if (type == 18) return LAUNCH(18, 64);
#undef LAUNCH
    return false;
}

} // namespace herd::grouped_moe
