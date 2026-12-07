#include "turbo4_gpu.hpp"

#include <herd_gpu/runtime.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace herd::turbo4 {
namespace {

// Same 128-element WHT signs as turbo3.hip (Atomic Engine fa190d7).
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
// 16-level Lloyd-Max for a unit-variance Gaussian source scaled by 1/sqrt(128)
// to match the post-WHT component variance: 4001-point grid, 60 iterations,
// MSE 0.00959222, SQNR 20.18 dB. Taken verbatim from commit 980f040 so this
// codec stays comparable with that experiment; recomputing would move the bytes.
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
    uint8_t qs[64];
};
static_assert(sizeof(Block) == 66, "Turbo4 block layout");

// Same result as turbo4_reference::index: a linear scan over the 15 boundaries.
__device__ int nearest(float x) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (x < midpoints[mid]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

// One workgroup per 128-element block. Shared memory keeps the WHT independent
// of the hardware wave size (gfx1030 supports wave32 and wave64).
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

// One 128-value block of one row: unit-normalize, rotate, quantize to 4 bits and
// store the least-squares reconstruction scale. store_key() and
// store_key_rows() share this body, so a batched store writes exactly the bytes
// of a per-row store.
//
// The norm and alpha sums stay on lane 0 and keep their left-to-right order on
// purpose: the tests compare a stored block against turbo4_reference::encode4
// with memcmp, so reordering the sum would change the FP16 scale in the last bit
// on rounding ties.
template<bool Refine=false>
__device__ void encode_block(const float* src, Block* dst, int lane) {
    __shared__ __align__(16) float v[128];
    __shared__ float norm;
    __shared__ uint8_t indices[128];
    __shared__ __align__(16) float yq[128];
    v[lane] = src[lane];
    __syncthreads();
    if (lane == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 128; i += 4) {
            const float4 q = *reinterpret_cast<const float4*>(&v[i]);
            sum += q.x * q.x;
            sum += q.y * q.y;
            sum += q.z * q.z;
            sum += q.w * q.w;
        }
        norm = sqrtf(sum);
    }
    __syncthreads();
    const float inv = norm > 1e-10f ? 1.0f / norm : 0.0f;
    v[lane] = v[lane] * inv * s1[lane];
    __syncthreads();
    hadamard(v, lane);
    yq[lane] = v[lane] * (0.08838834764831845f * s2[lane]);
    indices[lane] = uint8_t(nearest(yq[lane]));
    __syncthreads();
    if constexpr (Refine) {
        __shared__ float factor;
        for (int iter=0;iter<3;++iter) {
            if (!lane) {
                float dot=0.f, sum=0.f;
                for (int i=0;i<128;++i) {
                    const float c=centroids[indices[i]];
                    dot=fmaf(yq[i],c,dot); sum=fmaf(c,c,sum);
                }
                factor=dot>0.f && sum>1e-20f ? dot/sum : 1.f;
            }
            __syncthreads();
            indices[lane]=uint8_t(nearest(yq[lane]/factor));
            __syncthreads();
        }
    }
    if (lane < 64) {
        const int i = 2 * lane;
        dst->qs[lane] = uint8_t((indices[i] & 15) | (indices[i + 1] << 4));
    }
    if (lane == 0) {
        float sum = 0.0f, dot = 0.0f;
        for (int i = 0; i < 128; i += 4) {
            const float4 y = *reinterpret_cast<const float4*>(&yq[i]);
            const float c0 = centroids[indices[i]], c1 = centroids[indices[i + 1]];
            const float c2 = centroids[indices[i + 2]], c3 = centroids[indices[i + 3]];
            sum += c0*c0; dot += y.x * c0;
            sum += c1*c1; dot += y.y * c1;
            sum += c2*c2; dot += y.z * c2;
            sum += c3*c3; dot += y.w * c3;
        }
        // Least-squares optimal reconstruction scale: alpha = <y,c>/||c||^2,
        // stored in the norm field; fall back to the L2 scale on degenerate rows.
        dst->norm = __float2half(dot > 0.0f && sum > 1e-20f
                                     ? norm * dot / sum
                                     : (sum > 1e-10f ? norm / sqrtf(sum) : norm));
    }
}

template<bool Refine=false>
__global__ void encode(const float* input, Block* cache, int width, int64_t pos,
                       int rows, const long long* at) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    const int64_t target = (at ? *at : pos) + row;
    if (target < 0) HERD_GPU_TRAP();
    encode_block<Refine>(input + row * width + group * 128,
                 cache + target * groups + group, lane);
}

__global__ void encode_rows(const float* input, Turbo4RowCaches caches, int width,
                            int rows, const long long* at) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    const int64_t target = at[2 * row];
    if (target < 0) HERD_GPU_TRAP();
    encode_block(input + row * width + group * 128,
                 static_cast<Block*>(caches.blocks[row]) + target * groups + group, lane);
}

// The analysis operator T^T: scale by s1, rotate, scale by s2/sqrt(128). Same
// order as the head of encode_block, minus the normalization the stored alpha
// already carries, so a query lands in exactly the frame the keys were stored
// in and the dot product is preserved.
__global__ void analysis(float* x, int width, int rows) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    float* p = x + row * width + group * 128;
    __shared__ __align__(16) float v[128];
    v[lane] = p[lane] * s1[lane];
    __syncthreads();
    hadamard(v, lane);
    p[lane] = v[lane] * (0.08838834764831845f * s2[lane]);
}

__global__ void decode(const Block* cache, float* output, int width, int64_t first,
                       int rows) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    const Block* src = cache + (first + row) * groups + group;
    const int idx = (src->qs[lane / 2] >> (4 * (lane % 2))) & 15;
    __shared__ __align__(16) float v[128];
    v[lane] = centroids[idx] * __half2float(src->norm) * s2[lane];
    __syncthreads();
    hadamard(v, lane);
    output[row * width + group * 128 + lane] = v[lane] * (0.08838834764831845f * s1[lane]);
}

// Per-launch error checks cost a driver round trip on every store, which showed
// up as host stalls between graph replays. Production builds validate arguments
// on the host and let the stream report; test builds keep the immediate check.
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
void check_launch() {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "Turbo4 HIP launch failed: %s\n", hipGetErrorString(err));
        std::abort();
    }
}
#else
inline void check_launch() {}
#endif

void check_args(const void* a, const void* b, int width, int rows, int64_t first) {
    if (width <= 0 || width % 128 || rows < 0 || first < 0 || (rows && (!a || !b)) ||
        int64_t(rows) * (width / 128) > 2147483647LL) {
        std::fprintf(stderr, "Turbo4: invalid arguments\n");
        std::abort();
    }
}
} // namespace

void store_key(const float* input, void* cache, int width, int64_t pos, int rows,
               const long long* at, void* stream) {
    if (width <= 0 || width % 128 || rows < 0 || (!at && pos < 0) ||
        (rows && (!input || !cache)) ||
        int64_t(rows) * (width / 128) > 2147483647LL) {
        std::fprintf(stderr, "Turbo4: invalid key store arguments\n");
        std::abort();
    }
    if (!rows) return;
    hipLaunchKernelGGL((encode<false>), dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), input,
                       static_cast<Block*>(cache), width, pos, rows, at);
    check_launch();
}

void store_key_inkling(const float* input, void* cache, int width, int64_t pos, int rows,
                        const long long* at, void* stream) {
    check_args(input,cache,width,rows,at ? 0 : pos);
    if (!rows) return;
    hipLaunchKernelGGL((encode<true>), dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), input,
                       static_cast<Block*>(cache), width, pos, rows, at);
    check_launch();
}

void store_key_rows(const float* input, const Turbo4RowCaches& caches, int width,
                    int rows, const long long* at, void* stream) {
    if (width <= 0 || width % 128 || rows < 0 || rows > Turbo4RowCaches::kMax ||
        (rows && (!input || !at)) ||
        int64_t(rows) * (width / 128) > 2147483647LL) {
        std::fprintf(stderr, "Turbo4: invalid row store arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!caches.blocks[r]) {
            std::fprintf(stderr, "Turbo4: null row cache\n");
            std::abort();
        }
    }
    if (!rows) return;
    hipLaunchKernelGGL(encode_rows, dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), input, caches, width,
                       rows, at);
    check_launch();
}

void rotate_query(float* x, int width, int rows, void* stream) {
    check_args(x, x, width, rows, 0);
    if (!rows) return;
    hipLaunchKernelGGL(analysis, dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), x, width, rows);
    check_launch();
}

void gather(const void* cache, float* output, int width, int64_t first, int rows,
            void* stream) {
    check_args(cache, output, width, rows, first);
    if (!rows) return;
    hipLaunchKernelGGL(decode, dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       static_cast<const Block*>(cache), output, width, first, rows);
    check_launch();
}

} // namespace herd::turbo4
