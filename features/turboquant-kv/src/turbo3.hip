#include "turbo3_gpu.hpp"

#include <herd_gpu/runtime.hpp>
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
// Atomic Engine fa190d7: Lloyd-Max centroids and decision boundaries.
__device__ __constant__ float centroids[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f,
     0.021663f,  0.066822f,  0.118786f,  0.190207f
};
__device__ __constant__ float midpoints[7] = {
    -0.154496f, -0.092804f, -0.044243f, 0.000000f,
     0.044243f,  0.092804f,  0.154496f
};

struct Block {
    __half norm;
    uint8_t qs[32];
    uint8_t qh[16];
};
static_assert(sizeof(Block) == 50, "Turbo3 block layout");

__device__ int nearest(float x) {
    int lo = 0, hi = 7;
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

// One 128-value block of one row: unit-normalize, rotate, quantize to 3 bits and
// store the least-squares reconstruction scale. store() and store_rows() share
// this body, so a batched store writes exactly the bytes of a per-row store.
//
// The norm and alpha sums stay on lane 0 and keep their left-to-right order on
// purpose: the tests compare a stored block against turbo3_reference::encode
// with memcmp, so reordering the sum would change the FP16 norm in the last bit
// on rounding ties. Parallelising them was measured as worth under 1 ms of a
// 4340 ms prefill, which does not buy back a broken byte contract.
template<bool Refine=false>
__device__ void encode_block(const float* src, Block* dst, int lane) {
    __shared__ __align__(16) float v[128];
    __shared__ float norm;
    __shared__ uint8_t indices[128];
    __shared__ __align__(16) float yq[128];
    v[lane] = src[lane];
    __syncthreads();
    if (lane == 0) {
        // Vector loads only: the accumulation order is unchanged, so the FP16 norm is
        // bit-identical to the reference, but one lane's 128 dependent adds no longer
        // wait on 128 shared-memory latencies (~2.6 us of a 6.9 us encode).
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
    const int idx = nearest(yq[lane]);
    indices[lane] = uint8_t(idx);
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
    if (lane < 32) {
        const int i = 4*lane;
        dst->qs[lane] = (indices[i] & 3) | ((indices[i+1] & 3) << 2) |
                        ((indices[i+2] & 3) << 4) | ((indices[i+3] & 3) << 6);
    }
    if (lane < 16) {
        const int i = 8*lane;
        uint8_t high = 0;
        for (int j = 0; j < 8; ++j) high |= (indices[i+j] >> 2) << j;
        dst->qh[lane] = high;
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
                       int rows, const long long* at, int ring) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    int64_t target = (at ? *at : pos) + row;
    if (ring > 0) target = ((target % ring) + ring) % ring;
    if (target < 0) HERD_GPU_TRAP();
    encode_block<Refine>(input + row * width + group * 128,
                 cache + target * groups + group, lane);
}

// One launch for every row of a batched step: row r lands at at[2 * r] in
// caches.blocks[r], the engine's RowCaches pairing.
__global__ void encode_rows(const float* input, Turbo3RowCaches caches, int width,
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

__global__ void encode_key(const float* input, unsigned char* cache, int width,
                           int64_t pos, int rows, const long long* at, int ring) {
    const int64_t item = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int groups = width / 32;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    int64_t target = (at ? *at : pos) + row;
    if (ring > 0) target = ((target % ring) + ring) % ring;
    if (target < 0) HERD_GPU_TRAP();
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
    const int idx = ((src->qs[lane/4] >> (2*(lane%4))) & 3) |
                    (((src->qh[lane/8] >> (lane%8)) & 1) << 2);
    __shared__ __align__(16) float v[128];
    v[lane] = centroids[idx] * __half2float(src->norm) * s2[lane];
    __syncthreads();
    hadamard(v, lane);
    output[row * width + group * 128 + lane] = v[lane] * (0.08838834764831845f * s1[lane]);
}

// In-place inverse of the forward rotation, applied once to a value that was
// accumulated in the rotated domain. Matches turbo3_reference::wht(x, true) and
// the tail of decode(): scale by s2, rotate, scale by s1/sqrt(128). The s2
// factor belongs to the inverse, so callers accumulate centroid * norm and let
// this pass supply it.
__global__ void inverse_wht(float* x, int width, int rows) {
    const int lane = threadIdx.x;
    const int groups = width / 128;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = item % groups;
    float* p = x + row * width + group * 128;
    __shared__ __align__(16) float v[128];
    v[lane] = p[lane] * s2[lane];
    __syncthreads();
    hadamard(v, lane);
    p[lane] = v[lane] * (0.08838834764831845f * s1[lane]);
}

// Per-launch error checks cost a driver round trip on every store, which showed
// up as host stalls between graph replays. Production builds validate arguments
// on the host and let the stream report; test builds keep the immediate check.
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
void check_launch() {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "Turbo3 HIP launch failed: %s\n", hipGetErrorString(err));
        std::abort();
    }
}
#else
inline void check_launch() {}
#endif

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
    hipLaunchKernelGGL((encode<false>), dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), input,
                       static_cast<Block*>(cache), width, pos, rows, at, ring);
    check_launch();
}

void store_inkling(const float* input, void* cache, int width, int64_t pos, int rows,
                    const long long* at, void* stream) {
    check_args(input, cache, width, rows, at ? 0 : pos);
    if (!rows) return;
    hipLaunchKernelGGL((encode<true>), dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), input,
                       static_cast<Block*>(cache), width, pos, rows, at, 0);
    check_launch();
}

void store_rows(const float* input, const Turbo3RowCaches& caches, int width,
                int rows, const long long* at, void* stream) {
    if (width <= 0 || width % 128 || rows < 0 || rows > Turbo3RowCaches::kMax ||
        (rows && (!input || !at)) ||
        int64_t(rows) * (width / 128) > 2147483647LL) {
        std::fprintf(stderr, "Turbo3: invalid row store arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!caches.blocks[r]) {
            std::fprintf(stderr, "Turbo3: null row cache\n");
            std::abort();
        }
    }
    if (!rows) return;
    hipLaunchKernelGGL(encode_rows, dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), input, caches, width,
                       rows, at);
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

void inverse_wht_rows(float* x, int width, int rows, void* stream) {
    check_args(x, x, width, rows, 0);
    if (!rows) return;
    hipLaunchKernelGGL(inverse_wht, dim3(rows * (width / 128)), dim3(128), 0,
                       reinterpret_cast<hipStream_t>(stream), x, width, rows);
    check_launch();
}

} // namespace herd::turbo3
