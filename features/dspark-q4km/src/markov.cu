#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ float decode(const uint8_t* b, int i, int type) {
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
extern "C" void herd_ds_transpose_k(const void* src, float* dst, int rows, int columns, int type, void* stream) {
    transpose_k<<<(rows * columns + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src), dst, rows, columns, type);
}
extern "C" void herd_ds_markov_input(const float* state, const void* weights, const int32_t* prev,
                                     float* out, int type, void* stream) {
    markov_input<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(state, static_cast<const uint8_t*>(weights), prev, out, type);
}
