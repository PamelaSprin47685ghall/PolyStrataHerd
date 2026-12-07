#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

static __device__ float decode(const uint8_t* b, int i, int type) {
    if (type == 14) {
        const int half = i / 128, j = i % 128, group = j / 32, lane = j % 32;
        const uint8_t lo = b[half * 64 + lane + (group % 2) * 32];
        const uint8_t hi = b[128 + half * 32 + lane];
        const int q = ((lo >> (group >= 2 ? 4 : 0)) & 15) | (((hi >> (group * 2)) & 3) << 4);
        const auto scale = reinterpret_cast<const int8_t*>(b + 192)[half * 8 + group * 2 + lane / 16];
        return __half2float(*reinterpret_cast<const __half*>(b + 208)) * scale * (q - 32);
    }
    const int g = i / 32;
    const uint8_t* s = b + 4;
    const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    const uint8_t q = b[16 + (i / 64) * 32 + i % 32];
    const int v = (q >> ((g & 1) * 4)) & 15;
    return __half2float(*reinterpret_cast<const __half*>(b)) * scale * v -
           __half2float(*reinterpret_cast<const __half*>(b + 2)) * minimum;
}
__global__ void markov_input(const float* state, const uint8_t* weights, const int32_t* prev,
                             float* out, int type) {
    const int i = threadIdx.x;
    out[i] = state[i];
    out[256 + i] = decode(weights + size_t(*prev) * (type == 12 ? 144 : 210), i, type);
}
__global__ void transpose_k(const uint8_t* src, float* dst, int rows, int columns, int type) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * columns) return;
    const int r = i / columns, c = i % columns;
    const int blocks = columns / 256, bytes = type == 12 ? 144 : 210;
    dst[c * rows + r] = decode(src + (size_t(r) * blocks + c / 256) * bytes, c % 256, type);
}
// The recurring state projection is tiny compared to the full vocabulary
// table. Keep its BF16 rows for the fused dot products, and only unpack the
// selected row of the previous token's table in shared memory.
template<int Type>
__global__ void markov_fused(const float* state, const uint8_t* w1, const int32_t* prev,
                             const __nv_bfloat16* wsp, const float* ctx_h, const float* ctx_f,
                             const float* bias, float* next, float* latent) {
    constexpr int rank = 256, stride = Type == 12 ? 144 : 210;
    __shared__ float input[2 * rank], proj[3][32];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    input[tid] = state[tid];
    input[rank + tid] = decode(w1 + size_t(*prev) * stride, tid, Type);
    __syncthreads();
    const int base = blockIdx.x * 32;
    for (int i = warp; i < 96; i += 8) {
        const int group = i / 32, row = i % 32;
        const auto* w = wsp + size_t(group * rank + base + row) * 2 * rank;
        float dot = 0;
        for (int j = lane; j < 2 * rank; j += 32) dot = fmaf(__bfloat162float(w[j]), input[j], dot);
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_down_sync(0xffffffff, dot, d);
        if (!lane) proj[group][row] = dot;
    }
    __syncthreads();
    if (!warp) {
        const int r = base + lane;
        const auto raw = [&](int g) { const int j = g * rank + r; return ctx_h[j] + ctx_f[j] + bias[j] + proj[g][lane]; };
        const float gate = 1.f / (1.f + expf(-raw(0)));
        next[r] = gate * input[r] + (1.f - gate) * tanhf(raw(1));
        latent[r] = tanhf(raw(2));
    }
}

__global__ void expand_bf16(const uint8_t* src, __nv_bfloat16* dst, int n, int type) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(decode(src + (i / 256) * (type == 12 ? 144 : 210), i % 256, type));
}

extern "C" void herd_ds_expand_bf16(const void* src, void* dst, int n, int type, void* stream) {
    expand_bf16<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src), static_cast<__nv_bfloat16*>(dst), n, type);
}

extern "C" void herd_ds_markov_fused(const float* state, const void* w1, const int32_t* prev,
                                    const uint16_t* wsp, const float* ctx_h, const float* ctx_f, const float* bias,
                                    float* next, float* latent, int type, void* stream) {
    const auto* w = static_cast<const uint8_t*>(w1);
    const auto* sp = reinterpret_cast<const __nv_bfloat16*>(wsp);
    auto s = static_cast<cudaStream_t>(stream);
    if (type == 12) markov_fused<12><<<8, 256, 0, s>>>(state, w, prev, sp, ctx_h, ctx_f, bias, next, latent);
    else markov_fused<14><<<8, 256, 0, s>>>(state, w, prev, sp, ctx_h, ctx_f, bias, next, latent);
}

extern "C" void herd_ds_transpose_k(const void* src, float* dst, int rows, int columns, int type, void* stream) {
    transpose_k<<<(rows * columns + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src), dst, rows, columns, type);
}
extern "C" void herd_ds_markov_input(const float* state, const void* weights, const int32_t* prev,
                                     float* out, int type, void* stream) {
    markov_input<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(state, static_cast<const uint8_t*>(weights), prev, out, type);
}
