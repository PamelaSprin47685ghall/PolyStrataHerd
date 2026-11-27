#include "turbo3_gpu.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace herd::turbo3 {
namespace {

// Atomic Engine fa190d7, ggml-turbo-quant.c: 128-element WHT signs.
__device__ __constant__ int8_t s1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
__device__ __constant__ int8_t s2[128] = {
 1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
 1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
 1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
 1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};
// 16-level Lloyd-Max for a unit-variance Gaussian source, scaled by
// 1/sqrt(128) to match the post-WHT component variance.  Computed with a
// 4001-point grid, 60 iterations (MSE 0.00959222, SQNR 20.18 dB).
__device__ __constant__ float centroids[16] = {
    -0.236085253f, -0.176638749f, -0.136559678f, -0.104832337f,
    -0.077886394f, -0.053665824f, -0.031243261f, -0.010162168f,
     0.010470113f,  0.031551077f,  0.053827894f,  0.078026885f,
     0.105005797f,  0.136559678f,  0.176638749f,  0.236085253f
};
__device__ __constant__ float midpoints[15] = {
    -0.206362001f, -0.156599214f, -0.120696007f, -0.091359366f,
    -0.065776109f, -0.042454542f, -0.020702715f,  0.000153972f,
     0.021010595f,  0.042689485f,  0.065927390f,  0.091516341f,
     0.120782738f,  0.156599214f,  0.206362001f
};

struct Block {
    __half norm;
    uint8_t qs[64];   // two 4-bit indices per byte, low nibble first
};
static_assert(sizeof(Block) == 66, "Turbo4 block layout");

__device__ int nearest(float x) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (x < midpoints[mid]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

// One workgroup per 128-element block. Shared memory also keeps the WHT
// independent of the hardware wave size (gfx1030 supports wave32 and wave64).
__device__ void hadamard(float* v, int lane) {
    for (int h = 1; h < 128; h *= 2) {
        const int base = (lane / h) * (2*h) + lane % h;
        if (lane < 64) {
            const float a = v[base], b = v[base+h];
            v[base] = a+b;
            v[base+h] = a-b;
        }
        __syncthreads();
    }
}

__global__ void encode(const float* input, Block* cache, int width, int64_t pos,
                       int rows, const long long* at, int ring) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    int64_t target = (at ? *at : pos) + row;
    if (ring > 0) target = ((target % ring) + ring) % ring;
    if (target < 0) __builtin_trap();
    Block* dst = cache + target * groups + group;
    __shared__ float v[128];
    __shared__ float norm;
    __shared__ uint8_t indices[128];
    const float x = input[row * width + group * 128 + lane];
    v[lane] = x;
    __syncthreads();
    if (lane == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 128; ++i) sum += v[i] * v[i];
        norm = sqrtf(sum);
    }
    __syncthreads();
    const float inv = norm > 1e-10f ? 1.0f / norm : 0.0f;
    v[lane] = v[lane] * inv * s1[lane];
    __syncthreads();
    hadamard(v, lane);
    const int idx = nearest(v[lane] * (0.08838834764831845f * s2[lane]));
    indices[lane] = idx;
    __syncthreads();
    if (lane < 64) {
        const int i = 2*lane;
        dst->qs[lane] = static_cast<uint8_t>((indices[i] & 15) | (indices[i+1] << 4));
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float c = centroids[indices[i]];
            sum += c*c;
        }
        const float recon = sqrtf(sum);
        dst->norm = __float2half(recon > 1e-10f ? norm / recon : norm);
    }
}

__global__ void encode_key(const float* input, unsigned char* cache, int width,
                           int64_t pos, int rows, const long long* at, int ring) {
    const int64_t item = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int groups = width / 32;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    int64_t target = (at ? *at : pos) + row;
    if (ring > 0) target = ((target % ring) + ring) % ring;
    if (target < 0) __builtin_trap();
    const float* src = input + row * width + group * 32;
    unsigned char* dst = cache + target * (width + width / 16);
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src[i]));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    reinterpret_cast<__half*>(dst + width)[group] = __float2half(d);
    int8_t* codes = reinterpret_cast<int8_t*>(dst) + group * 32;
    for (int i = 0; i < 32; ++i)
        codes[i] = static_cast<int8_t>(fminf(fmaxf(rintf(src[i] * inv), -127.0f), 127.0f));
}

__global__ void decode(const Block* cache, float* output, int width, int64_t first, int rows) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    const Block* src = cache + (first + row) * groups + group;
    const int idx = (src->qs[lane / 2] >> (4 * (lane % 2))) & 15;
    __shared__ float v[128];
    v[lane] = centroids[idx] * __half2float(src->norm) * s2[lane];
    __syncthreads();
    hadamard(v, lane);
    output[row * width + group * 128 + lane] = v[lane] * (0.08838834764831845f * s1[lane]);
}

void check_launch() {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "Turbo3 HIP launch failed: %s\n", hipGetErrorString(err));
        std::abort();
    }
}
void check_args(const void* a, const void* b, int width, int rows, int64_t first) {
    if (width <= 0 || width % 128 || rows < 0 || first < 0 || (rows && (!a || !b)) ||
        int64_t(rows) * (width / 128) > 2147483647LL) {
        std::fprintf(stderr, "Turbo3: invalid arguments\n");
        std::abort();
    }
}
} // namespace

void store_key(const float* input, void* cache, int width, int64_t pos, int rows,
               const long long* at, int ring, void* stream) {
    if (width <= 0 || width % 32 || rows < 0 ||
        (!at && ring <= 0 && pos < 0) || (rows && (!input || !cache)) ||
        ring < 0 || (ring > 0 && rows > ring) ||
        int64_t(rows) * (width / 32) > 2147483647LL) {
        std::fprintf(stderr, "Turbo3: invalid key store arguments\n");
        std::abort();
    }
    if (!rows) return;
    const int64_t blocks = int64_t(rows) * (width / 32);
    hipLaunchKernelGGL(encode_key, dim3((blocks + 255) / 256), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream), input,
                       static_cast<unsigned char*>(cache), width, pos, rows, at, ring);
    check_launch();
}

void store(const float* input, void* cache, int width, int64_t pos, int rows,
           const long long* at, int ring, void* stream) {
    check_args(input, cache, width, rows, at || ring > 0 ? 0 : pos);
    if (ring < 0 || (ring > 0 && rows > ring)) {
        std::fprintf(stderr, "Turbo3: invalid ring or overlapping writes\n");
        std::abort();
    }
    if (!rows) return;
    hipLaunchKernelGGL(encode, dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), input,
                       static_cast<Block*>(cache), width, pos, rows, at, ring);
    check_launch();
}

void gather(const void* cache, float* output, int width, int64_t first, int rows, void* stream) {
    check_args(cache, output, width, rows, first);
    if (!rows) return;
    hipLaunchKernelGGL(decode, dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), static_cast<const Block*>(cache),
                       output, width, first, rows);
    check_launch();
}
} // namespace herd::turbo3
