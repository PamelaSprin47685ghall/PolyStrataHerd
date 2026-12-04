#pragma once
#include "ink_attention_tile.cuh"
#include <mma.h>

namespace herd::ink_tile {
constexpr int mma_queries = 16, mma_keys = 32;

__device__ __forceinline__ void qk_tile(const __half (&q)[mma_queries][width],
                                        const __half (&k)[mma_keys][width],
                                        float (&dot)[mma_queries][mma_keys], int w) {
    using namespace nvcuda::wmma;
    if (w >= 2) return;
    fragment<accumulator,16,16,16,float> s;
    fill_fragment(s,0.f);
    #pragma unroll
    for (int d = 0; d < width; d += 16) {
        fragment<matrix_a,16,16,16,__half,row_major> x;
        fragment<matrix_b,16,16,16,__half,col_major> y;
        load_matrix_sync(x,&q[0][d],width);
        load_matrix_sync(y,&k[w*16][d],width);
        mma_sync(s,x,y,s);
    }
    store_matrix_sync(&dot[0][w*16],s,mma_keys,mem_row_major);
}

// FP16 operands with FP32 accumulators, matching the native Ampere prefill
// strategy. K stays in its stored coordinate system and V is inverse-rotated
// only once, after all key tiles have contributed to the output.
template<int Layout, int Group, bool Sparse = false>
__global__ void flash_prefill(Compressed<Layout> cache, const float* q, const float* r,
                              const float* bias, const float* sink, const float* gate, float* output,
                              int first, int rows, int heads, int kv_heads, int rel_dim, int extent,
                              const unsigned char* keep = nullptr, int stride = 0) {
    using namespace nvcuda::wmma;
    constexpr int M = mma_queries, N = mma_keys, QR = M / Group;
    const int kh = blockIdx.x, row0 = blockIdx.y * QR;
    const int last = min(rows,row0 + QR) - 1;
    const int t = threadIdx.x, w = t / warp, lane = t % warp;
    __shared__ __align__(32) __half sq[M][width], sk[N][width], sv[N][width], weight[M][N];
    __shared__ __align__(32) float score[M][N], result[M][width];
    __shared__ float maximum[M], sum[M], rescale[M];
    #pragma unroll
    for (int pair = w; pair < M; pair += 4) {
        const int row = row0 + pair / Group;
        const bool valid = pair < QR * Group && row < rows;
        const size_t h = size_t(row) * heads + kh * Group + pair % Group;
        float query[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) query[j] = valid ? q[h*width+lane+j*warp] * 0.08838834764831845f : 0.f;
        if constexpr (Layout >= 2) rotate(query,ink_codec::s1,ink_codec::s2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) sq[pair][lane+j*warp] = __float2half(query[j]);
        if (!lane) { maximum[pair] = valid ? sink[h] : 0.f; sum[pair] = 1.f; }
    }
    for (int j = t; j < M * width; j += threads) result[j / width][j % width] = 0.f;
    for (int base = 0; base <= first + last; base += N) {
        if constexpr (Sparse) {
            if (!keep[(size_t(blockIdx.y)*kv_heads+kh)*stride+base/N]) continue;
        }
        const int count = min(N,first + last - base + 1);
        for (int j = 0; j < N; ++j) {
            float k = 0.f, v = 0.f;
            if (j < count) cache.load(base+j,kv_heads,kh,t,k,v);
            sk[j][t] = __float2half(k); sv[j][t] = __float2half(v);
        }
        __syncthreads();
        qk_tile(sq,sk,score,w);
        __syncthreads();
        #pragma unroll
        for (int pair = w; pair < M; pair += 4) {
            const int row = row0 + pair / Group, distance = first + row - base - lane;
            const bool valid = pair < QR * Group && row < rows && distance >= 0;
            const size_t h = size_t(row) * heads + kh * Group + pair % Group;
            float s = valid ? score[pair][lane] : -CUDART_INF_F;
            if (valid && distance < extent) {
                const float* rr = r + h * rel_dim;
                const float* rb = bias + size_t(distance) * rel_dim;
                for (int d = 0; d < rel_dim; ++d) s = fmaf(rr[d],rb[d],s);
            }
            float m = fmaxf(maximum[pair],s);
            constexpr unsigned mask = 0xffffffffu;
            #pragma unroll
            for (int d = 16; d; d >>= 1) m = fmaxf(m,__shfl_xor_sync(mask,m,d));
            const float old = __expf(maximum[pair]-m), p = __expf(s-m);
            weight[pair][lane] = __float2half(p);
            const float total = warp_sum(p);
            if (!lane) {
                sum[pair] = fmaf(sum[pair],old,total);
                maximum[pair] = m;
                rescale[pair] = old;
            }
        }
        __syncthreads();
        for (int j = t; j < M * width; j += threads) result[j/width][j%width] *= rescale[j/width];
        __syncthreads();
        #pragma unroll
        for (int d = w * 32; d < w * 32 + 32; d += 16) {
            fragment<accumulator,16,16,16,float> a;
            load_matrix_sync(a,&result[0][d],width,mem_row_major);
            #pragma unroll
            for (int j = 0; j < N; j += 16) {
                fragment<matrix_a,16,16,16,__half,row_major> p;
                fragment<matrix_b,16,16,16,__half,row_major> v;
                load_matrix_sync(p,&weight[0][j],N);
                load_matrix_sync(v,&sv[j][d],width);
                mma_sync(a,p,v,a);
            }
            store_matrix_sync(&result[0][d],a,width,mem_row_major);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int pair = w; pair < QR * Group; pair += 4) {
        const int row = row0 + pair / Group;
        if (row >= rows) continue;
        const size_t h = size_t(row) * heads + kh * Group + pair % Group;
        float o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = result[pair][lane+j*warp];
        finish<Layout != 0>(o,sum[pair],gate+h*width,output+h*width);
    }
}
}
