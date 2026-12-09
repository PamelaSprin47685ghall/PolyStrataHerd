#include "decode.hpp"
#include "grouped.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
using hipStream_t = cudaStream_t;
#define hipGetLastError cudaGetLastError
#define hipSuccess cudaSuccess
#define hipGetErrorString cudaGetErrorString
#define __shfl_xor(v, d, w) __shfl_xor_sync(0xffffffffu, v, d, w)
#define __shfl_up(v, d, w) __shfl_up_sync(0xffffffffu, v, d, w)
#define __shfl(v, d, w) __shfl_sync(0xffffffffu, v, d, w)
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GGML_COMMON_DECL_HIP
#endif
#include <strata/quant/strata-quant-common.h>
#include "epilogue.cuh"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace herd::grouped_moe {
namespace {
using strata::poly::ExpertScales;
namespace ts = strata::kernels::s26ts;
using device::fp32_column;
using device::lanes;
using device::swiglu;
using device::warp_sum;
constexpr int threads = 256;

void checked(const char* operation) {
    if (const auto error = hipGetLastError(); error != hipSuccess) {
        std::fprintf(stderr, "grouped-moe: %s: %s\n", operation, hipGetErrorString(error));
        std::abort();
    }
}

template<int P, int Limit = P>
__global__ void fp32_batched(const float* w1, const float* w2, const float* x, float* y1,
                             float* y2, int n1, int n2, int rows) {
    __shared__ float partial[16][P];
    const bool second = int(blockIdx.x) >= n1;
    const int col = second ? int(blockIdx.x) - n1 : int(blockIdx.x);
    fp32_column<P, false, Limit>((second ? w2 : w1) + size_t(col) * fp32_k, x,
                          (second ? y2 : y1) + col, second ? n2 : n1, rows, partial);
}

template<int P>
__global__ void shared_swiglu_quant(const float* gate, const float* up, block_q8_1* q, int count,
                                   float limit, const float* gate_weights, const float* x, float* sigmoid_gate,
                                   int rows) {
    __shared__ float partial[16][P];
    // Independent inputs: one workgroup computes the gate, the others
    // produce Q8_1. The next launch sees both results on the same stream.
    if (blockIdx.x == 0) {
        fp32_column<P, true>(gate_weights, x, sigmoid_gate, 1, rows, partial);
        return;
    }
    const int i = (int(blockIdx.x) - 1) * threads + int(threadIdx.x);
#if defined(__MUSA_BUILD__)
    __shared__ float s_abs[threads];
    __shared__ float s_val[threads];
    const bool active = i < count;
    const float v = active ? swiglu(gate[i], up[i], limit) : 0.0f;
    block_q8_1* dst = active ? (q + (i / lanes)) : nullptr;
    device::musa_smem_quantize32(s_abs, s_val, int(threadIdx.x), v, active, dst);
#else
    if (i < count) device::quantize(swiglu(gate[i], up[i], limit), i, q);
#endif
}

__global__ void routed_swiglu_quant(const float* gate_up, float* activation, block_q8_1* q,
                                   int width, int count, float limit, ExpertScales scales) {
    const int i = int(blockIdx.x) * threads + int(threadIdx.x);
#if defined(__MUSA_BUILD__)
    __shared__ float s_abs[threads];
    __shared__ float s_val[threads];
    const bool active = i < width * count;
    float v = 0.0f;
    block_q8_1* dst = nullptr;
    if (active) {
        const int row = i / width, col = i % width;
        const float* gu = gate_up + size_t(row) * 2 * width;
        float gs = 1.0f, us = 1.0f;
        if (scales.gate || scales.up) {
            const int e = scales.ids ? scales.ids[row] : scales.e[row];
            if (scales.gate) gs = scales.gate[e];
            if (scales.up) us = scales.up[e];
        }
        v = swiglu(gu[col] * gs, gu[width + col] * us, limit);
        activation[i] = v;
        dst = q + (i / lanes);
    }
    device::musa_smem_quantize32(s_abs, s_val, int(threadIdx.x), v, active, dst);
#else
    if (i >= width * count) return;
    const int row = i / width, col = i % width;
    const float* gu = gate_up + size_t(row) * 2 * width;
    float gs = 1.0f, us = 1.0f;
    if (scales.gate || scales.up) {
        const int e = scales.ids ? scales.ids[row] : scales.e[row];
        if (scales.gate) gs = scales.gate[e];
        if (scales.up) us = scales.up[e];
    }
    const float v = swiglu(gu[col] * gs, gu[width + col] * us, limit);
    activation[i] = v;
    device::quantize(v, i, q);
#endif
}

// One wave per token, then compact the selected slots within the same CTA.
// Inkling ranks by biased sigmoid while both Qwen routes use softmax.
template<int Threads, bool Sigmoid = false>
__global__ void route_and_group(const float* logits, int experts, int rows, int32_t* ids, float* weights,
                                Groups* groups, const float* bias, float scale) {
    constexpr int top = 8, buckets = 2 * max_assignments;
    __shared__ int picked[max_assignments];
    __shared__ unsigned lengths[buckets + 1], starts[buckets + 1], totals[buckets / lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_v[Threads];
    __shared__ int s_id[Threads];
    __shared__ unsigned s_u[Threads];
#endif
    const int t = int(threadIdx.x), lane = t % lanes, wave = t / lanes;
    if (t < buckets) lengths[t] = 0;
    if (t == 0) lengths[buckets] = 0;
#if defined(__MUSA_BUILD__)
    const int rbase = t - lane;
    const bool active_wave = wave < rows;
    float p[8];
    float pick[8];
    float mx = -INFINITY;
    if (active_wave) {
        const float* lg = logits + size_t(wave) * experts;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = lane + k * lanes;
            p[k] = e < experts ? lg[e] : -INFINITY;
            mx = fmaxf(mx, p[k]);
        }
    }
    if constexpr (Sigmoid) {
        if (active_wave) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int expert = lane + k * lanes;
                p[k] = 1.0f / (1.0f + expf(-p[k]));
                pick[k] = p[k] + (bias ? bias[expert] : 0.0f);
            }
        }
    } else {
        s_v[t] = mx;
        __syncthreads();
        if (lane < 8) {
            s_v[rbase + lane] = fmaxf(fmaxf(s_v[rbase + lane], s_v[rbase + lane + 8]),
                                      fmaxf(s_v[rbase + lane + 16], s_v[rbase + lane + 24]));
        }
        __syncthreads();
        if (lane == 0) s_v[rbase] = device::musa_smem_max8(s_v + rbase);
        __syncthreads();
        mx = s_v[rbase];
        float total = 0.0f;
        if (active_wave) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                p[k] = lane + k * lanes < experts ? expf(p[k] - mx) : 0.0f;
                total += p[k];
            }
        }
        __syncthreads();
        const float sum_tot = device::musa_smem_sum_subwarp<32>(s_v, t, total);
        if (active_wave) {
            const float inv = 1.0f / sum_tot;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                p[k] *= inv;
                pick[k] = lane + k * lanes < experts ? p[k] + 0.0f : -INFINITY;
            }
        }
    }
    constexpr int per = Sigmoid ? 4 : 8;
    float sum = 0.0f;
    float mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < top; ++j) {
        float best = -INFINITY;
        int at = experts;
        if (active_wave) {
#pragma unroll
            for (int k = 0; k < per; ++k)
                if (pick[k] > best) { best = pick[k]; at = lane + k * lanes; }
        }
        s_v[t] = best;
        s_id[t] = at;
        __syncthreads();
        // Wave 18.5: 4-way/8-way folded argmax preserves strict total order
        // (larger value wins; lower expert id breaks ties), cutting 6 -> 3 barriers per top-k pick.
        if (lane < 8) {
            float bv = s_v[rbase + lane];
            int bi = s_id[rbase + lane];
#pragma unroll
            for (int off = 8; off < 32; off += 8) {
                const float nv = s_v[rbase + lane + off];
                const int ni = s_id[rbase + lane + off];
                if (nv > bv || (nv == bv && ni < bi)) { bv = nv; bi = ni; }
            }
            s_v[rbase + lane] = bv;
            s_id[rbase + lane] = bi;
        }
        __syncthreads();
        if (lane == 0) {
            float bv = s_v[rbase];
            int bi = s_id[rbase];
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                const float nv = s_v[rbase + k];
                const int ni = s_id[rbase + k];
                if (nv > bv || (nv == bv && ni < bi)) { bv = nv; bi = ni; }
            }
            s_v[rbase] = bv;
            s_id[rbase] = bi;
        }
        __syncthreads();
        at = s_id[rbase];
        float pw = 0.0f;
        if (active_wave) {
#pragma unroll
            for (int k = 0; k < per; ++k)
                if (lane + k * lanes == at) { pw = p[k]; pick[k] = -INFINITY; }
        }
        s_v[t] = pw;
        __syncthreads();
        if (active_wave) {
            pw = s_v[rbase + (at % lanes)];
            sum += pw;
            if (lane == j) { mine = pw; my_id = at; }
        }
        __syncthreads();
    }
    if (active_wave && lane < top) {
        const int slot = wave * top + lane;
        ids[slot] = picked[slot] = my_id;
        float w = mine / fmaxf(sum, 6.103515625e-5f);
        if constexpr (Sigmoid) if (scale != 0.0f) w *= scale;
        weights[slot] = w;
    }
#else
    if (wave < rows) {
        const float* lg = logits + size_t(wave) * experts;
        float p[8];
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = lane + k * lanes;
            p[k] = e < experts ? lg[e] : -INFINITY;
            mx = fmaxf(mx, p[k]);
        }
        float pick[8];
        if constexpr (Sigmoid) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int expert = lane + k * lanes;
                p[k] = 1.0f / (1.0f + expf(-p[k]));
                pick[k] = p[k] + (bias ? bias[expert] : 0.0f);
            }
        } else {
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) mx = fmaxf(mx, __shfl_xor(mx, step, lanes));
            float total = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                p[k] = lane + k * lanes < experts ? expf(p[k] - mx) : 0.0f;
                total += p[k];
            }
            const float inv = 1.0f / warp_sum(total);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                p[k] *= inv;
                pick[k] = lane + k * lanes < experts ? p[k] + 0.0f : -INFINITY;
            }
        }
        constexpr int per = Sigmoid ? 4 : 8;
        float sum = 0.0f;
        float mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < top; ++j) {
            float best = -INFINITY;
            int at = experts;
#pragma unroll
            for (int k = 0; k < per; ++k)
                if (pick[k] > best) { best = pick[k]; at = lane + k * lanes; }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                const float val = __shfl_xor(best, step, lanes);
                const int id = __shfl_xor(at, step, lanes);
                if (val > best || (val == best && id < at)) { best = val; at = id; }
            }
            float pw = 0.0f;
#pragma unroll
            for (int k = 0; k < per; ++k)
                if (lane + k * lanes == at) { pw = p[k]; pick[k] = -INFINITY; }
            pw = __shfl(pw, at % lanes, lanes);
            sum += pw;
            if (lane == j) { mine = pw; my_id = at; }
        }
        if (lane < top) {
            const int slot = wave * top + lane;
            ids[slot] = picked[slot] = my_id;
            float w = mine / fmaxf(sum, 6.103515625e-5f);
            if constexpr (Sigmoid) if (scale != 0.0f) w *= scale;
            weights[slot] = w;
        }
    }
#endif
    __syncthreads();
    // Only the first 256 lanes own expert buckets (up to 16 routing waves).
    const int count = rows * top;
    const int e = t < count ? picked[t] : -1;
    // The pinned shape has <=256 expert IDs, so the hash is injective.
    const unsigned rank = t < count ? atomicAdd(lengths + e, 1u) : 0;
    __syncthreads();
    unsigned start = 0, len = 0;
#if defined(__MUSA_BUILD__)
    const bool in_b = (Threads == buckets || t < buckets);
    len = in_b ? lengths[t] : 0u;
    const unsigned value = len ? (1u << 16) | len : 0u;
    unsigned inclusive = value;
    s_u[t] = inclusive;
    __syncthreads();
#pragma unroll
    for (int step = 1; step < lanes; step *= 2) {
        const unsigned prev = lane >= step ? s_u[rbase + lane - step] : 0u;
        __syncthreads();
        if (lane >= step) inclusive += prev;
        s_u[t] = inclusive;
        __syncthreads();
    }
    if (in_b) {
        if (lane == lanes - 1) totals[wave] = inclusive;
        start = inclusive - value;
    }
#else
    if (Threads == buckets || t < buckets) {
        len = lengths[t];
        const unsigned value = len ? (1u << 16) | len : 0;
        unsigned inclusive = value;
#pragma unroll
        for (int step = 1; step < lanes; step *= 2) {
            const unsigned prev = __shfl_up(inclusive, step, lanes);
            if (lane >= step) inclusive += prev;
        }
        if (lane == lanes - 1) totals[wave] = inclusive;
        start = inclusive - value;
    }
#endif
    __syncthreads();
    if (Threads == buckets || t < buckets) {
#pragma unroll
        for (int i = 0; i < buckets / lanes - 1; ++i)
            if (i < wave) start += totals[i];
        if (len) {
            starts[t] = start & 0xffffu;
            const unsigned g = start >> 16;
            groups->expert[g] = t;
            groups->size[g] = len;
            groups->start[g] = start & 0xffffu;
        }
        if (t == buckets - 1) {
            // route_rows returns n_expert when there are no finite picks.
            // Keep the 256-expert sentinel addressable as a distinct bucket.
            const unsigned end = start + (len ? (1u << 16) | len : 0);
            const unsigned last = lengths[buckets], g = end >> 16;
            if (last) {
                starts[buckets] = end & 0xffffu;
                groups->expert[g] = buckets;
                groups->size[g] = last;
                groups->start[g] = end & 0xffffu;
            }
            groups->count = g + (last != 0);
        }
    }
    __syncthreads();
    if (t < count) groups->slots[starts[e] + rank] = t;
}

} // namespace

void fp32(const float* w, const float* x, float* y, int n, int rows, void* stream,
          const float* w2, float* y2, int n2) {
    auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(n + n2);
    if (rows <= 2) fp32_batched<2><<<grid, threads, 0, s>>>(w, w2, x, y, y2, n, n2, rows);
    else if (rows <= 4) fp32_batched<4><<<grid, threads, 0, s>>>(w, w2, x, y, y2, n, n2, rows);
    else if (rows <= 8) fp32_batched<8><<<grid, threads, 0, s>>>(w, w2, x, y, y2, n, n2, rows);
    else if (rows <= 12) fp32_batched<16, 12><<<grid, threads, 0, s>>>(w, w2, x, y, y2, n, n2, rows);
    else fp32_batched<16><<<grid, threads, 0, s>>>(w, w2, x, y, y2, n, n2, rows);
    checked("batched FP32 GEMV");
}

void shared_swiglu_q8(const float* gate, const float* up, void* q, int width, int rows,
                      float limit, void* stream, const float* gate_weights, const float* x, float* sigmoid_gate) {
    auto s = static_cast<hipStream_t>(stream);
    const int count = width * rows, blocks = (count + threads - 1) / threads + 1;
    auto* out = static_cast<block_q8_1*>(q);
    if (rows <= 4)
        shared_swiglu_quant<4><<<blocks, threads, 0, s>>>(gate, up, out, count, limit, gate_weights, x, sigmoid_gate, rows);
    else if (rows <= 8)
        shared_swiglu_quant<8><<<blocks, threads, 0, s>>>(gate, up, out, count, limit, gate_weights, x, sigmoid_gate, rows);
    else
        shared_swiglu_quant<16><<<blocks, threads, 0, s>>>(gate, up, out, count, limit, gate_weights, x, sigmoid_gate, rows);
    checked("shared SwiGLU Q8_1");
}

void routed_swiglu_q8(const float* gate_up, float* activation, void* q, int width, int count,
                      float limit, const ExpertScales& scales, void* stream) {
    const unsigned blocks = (width * count + threads - 1) / threads;
    routed_swiglu_quant<<<blocks, threads, 0, static_cast<hipStream_t>(stream)>>>(
        gate_up, activation, static_cast<block_q8_1*>(q), width, count, limit, scales);
    checked("routed SwiGLU Q8_1");
}

void route_groups(const float* logits, int experts, int rows, int32_t* ids, float* weights,
                  void* groups, void* stream) {
    const auto s = static_cast<hipStream_t>(stream);
    auto* out = static_cast<Groups*>(groups);
    if (rows <= 8) route_and_group<256><<<1, 256, 0, s>>>(logits, experts, rows, ids, weights, out, nullptr, 0.f);
    else route_and_group<512><<<1, 512, 0, s>>>(logits, experts, rows, ids, weights, out, nullptr, 0.f);
    checked("route and group");
}

void route_sigmoid_groups(const float* logits, const float* bias, float scale, int rows,
                          int32_t* ids, float* weights, void* groups, void* stream) {
    const auto s = static_cast<hipStream_t>(stream);
    auto* out = static_cast<Groups*>(groups);
    if (rows <= 8) route_and_group<256, true><<<1, 256, 0, s>>>(logits, 128, rows, ids, weights, out, bias, scale);
    else route_and_group<512, true><<<1, 512, 0, s>>>(logits, 128, rows, ids, weights, out, bias, scale);
    checked("sigmoid route and group");
}

} // namespace herd::grouped_moe
