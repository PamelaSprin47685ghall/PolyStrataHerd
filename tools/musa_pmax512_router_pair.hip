// Standalone paired Graph microbenchmark for Campaign 1a + 2A:
//   Pair A (baseline, 3-node):
//     GR_up_v3_vec4_r2 (128x256, 2560B SMEM, 4 bar)
//     -> fast_quant_r2_u32<2048> (rows x 512)
//     -> router_shgate_128cta_r2_kernel<SHGATE_BF16, false> (128x256, 2048B SMEM)
//   Pair B (proto, 2-node):
//     GR_up_pmax512_nobar (128x256, 2560B SMEM, 4 bar, writes partial_amax_u32[2][512] = 4 KiB)
//     -> router_pmax512_inline_kernel<SHGATE_BF16> (128x256, 2048B SMEM, 1x uint4 read, X101 mag, qcx writeback)
//
// Compile on .181 with mcc (MUSA) and inspect ELF resources:
//   mcc -O3 -std=c++17 --offload-arch=mp_21 -x musa tools/musa_pmax512_router_pair.hip -o /tmp/musa_pmax512_router_pair
// Do NOT modify default production kernels until both parity and paired-graph timing gates pass.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__MUSACC__) || defined(__MUSA_ARCH__)
#include <musa_runtime.h>
#define cudaStream_t musaStream_t
#define cudaEvent_t musaEvent_t
#define cudaGraph_t musaGraph_t
#define cudaGraphExec_t musaGraphExec_t
#define cudaError_t musaError_t
#define cudaSuccess musaSuccess
#define cudaStreamCaptureModeGlobal musaStreamCaptureModeGlobal
#define cudaStreamCaptureStatusNone musaStreamCaptureStatusNone
#define cudaMemcpyHostToDevice musaMemcpyHostToDevice
#define cudaMemcpyDeviceToHost musaMemcpyDeviceToHost
#define cudaSetDevice musaSetDevice
#define cudaDeviceSynchronize musaDeviceSynchronize
#define cudaStreamCreate musaStreamCreate
#define cudaStreamDestroy musaStreamDestroy
#define cudaStreamSynchronize musaStreamSynchronize
#define cudaStreamBeginCapture musaStreamBeginCapture
#define cudaStreamEndCapture musaStreamEndCapture
#define cudaGraphInstantiate musaGraphInstantiate
#define cudaGraphLaunch musaGraphLaunch
#define cudaGraphExecDestroy musaGraphExecDestroy
#define cudaGraphDestroy musaGraphDestroy
#define cudaEventCreate musaEventCreate
#define cudaEventDestroy musaEventDestroy
#define cudaEventRecord musaEventRecord
#define cudaEventSynchronize musaEventSynchronize
#define cudaEventElapsedTime musaEventElapsedTime
#define cudaMalloc musaMalloc
#define cudaFree musaFree
#define cudaMallocHost musaMallocHost
#define cudaFreeHost musaFreeHost
#define cudaMemcpy musaMemcpy
#define cudaMemset musaMemset
#define cudaGetErrorString musaGetErrorString
#define cudaGetLastError musaGetLastError
#else
#include <cuda_runtime.h>
#endif

static inline void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FATAL %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

namespace {

constexpr int kHidden = 2048;
constexpr int kHcLr = 256;
constexpr int kDownNPad = 260;
constexpr int kNExpert = 256;
constexpr int kMaxRows = 2;
constexpr int kPmaxElems = kMaxRows * 512; // 1024 uint32 = 4096 B

__device__ __forceinline__ uint32_t x101_mag_bits(float v) {
    const uint32_t bits = __float_as_uint(v) & 0x7fffffffu;
    return bits <= 0x7f800000u ? bits : 0u;
}

__device__ __forceinline__ uint32_t max4_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return max(max(a, b), max(c, d));
}

__device__ __forceinline__ float imma_u8_to_f32_magic(uint32_t b) {
    return __uint_as_float(0x4B000000u | (b & 0xFFu)) - 8388736.0f;
}

__device__ __forceinline__ uint32_t pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ float imma_tree32_sum_f(const float* p) {
    auto g4 = [p](int j) -> float {
        return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
    };
    const float e0 = g4(0) + g4(4);
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float e1 = g4(2) + g4(6);
    const float even = e0 + e1;
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float o0 = g4(1) + g4(5);
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float o1 = g4(3) + g4(7);
    return even + (o0 + o1);
}

__device__ __forceinline__ uint32_t imma_tree32_sum_u(const uint32_t* p) {
    uint32_t s = 0u;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) s += p[i];
    return s;
}

__device__ __forceinline__ uint32_t imma_tree32_max_u(const uint32_t* p) {
    uint32_t m = p[0];
#pragma unroll 1
    for (int i = 1; i < 32; ++i) m = max(m, p[i]);
    return m;
}

__device__ __forceinline__ float imma_block_sum_f_256_smem(float v, float* s256, float* sw8) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = imma_tree32_sum_f(s256 + tid * 32);
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) + ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

__device__ __forceinline__ uint32_t imma_block_sum_u_256_smem(uint32_t v, uint32_t* s256, uint32_t* sw8) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = imma_tree32_sum_u(s256 + tid * 32);
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) + ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

__device__ __forceinline__ void imma_block_pair_max_u_256_smem(
    uint32_t v, uint32_t* s256, uint32_t* sw8, uint32_t& m0, uint32_t& m1) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = imma_tree32_max_u(s256 + tid * 32);
    __syncthreads();
    m0 = max4_u32(sw8[0], sw8[1], sw8[2], sw8[3]);
    m1 = max4_u32(sw8[4], sw8[5], sw8[6], sw8[7]);
}

// ============================================================================
// Baseline (Pair A) node 1: GR_up_v3_vec4_r2 (128x256, 2560 B SMEM, 4 bar)
// ============================================================================
template <bool WRITE_PMAX512>
__global__ void __launch_bounds__(256, 4)
gr_up_v3_vec4_r2_impl(const float* __restrict__ partials,
                      const float* __restrict__ wd_scales,
                      float down_out_scale, int down_n_pad,
                      float* __restrict__ gr_lo,
                      float* __restrict__ out_inj, bool fused_inj,
                      const uint4* __restrict__ w_up,
                      const float* __restrict__ wu_scales,
                      float up_out_scale,
                      const float* __restrict__ gr_xn,
                      float* __restrict__ out_mixed,
                      uint32_t* __restrict__ partial_amax_u32,
                      int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128]; // 2048 B
    __shared__ float s_mix[128];  // 512 B -> total 2560 B
    float* s_lo = reinterpret_cast<float*>(s_lo4);

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
        const float y0 = s0 / (1.0f + __expf(-s0));
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
            y1 = s1 / (1.0f + __expf(-s1));
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    __syncthreads(); // bar 1

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6;
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads(); // bar 2
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads(); // bar 3
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads(); // bar 4 (no 5th barrier in either baseline or pmax512_nobar!)

    if constexpr (!WRITE_PMAX512) {
        if (c == 0 && k4 == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (r < rows) {
                    const float* m4 = &s_mix[(r * 16 + row16) * 4];
                    const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                    const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                    out_mixed[size_t(r) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                }
            }
        }
    } else {
        // 1a: 8 final writers (tid=0..7) handle 2 rows x 4 quads of float4, writing partial_amax_u32 directly.
        if (tid < 8) {
            const int r = tid >> 2;
            const int q = tid & 3;
            const int d0 = b16 * 16 + q * 4;
            if (r < rows) {
                const float4 xv1 = *reinterpret_cast<const float4*>(gr_xn + (size_t(r) * 4u + 1u) * 2048u + size_t(d0));
                const float4 xv3 = *reinterpret_cast<const float4*>(gr_xn + (size_t(r) * 4u + 3u) * 2048u + size_t(d0));
                const float* m_base = &s_mix[(r * 16 + q * 4) * 4];
                float4 om;
                om.x = (fmaf(xv1.x, m_base[0 * 4 + 1], m_base[0 * 4 + 0]) + fmaf(xv3.x, m_base[0 * 4 + 3], m_base[0 * 4 + 2])) * 0.25f;
                om.y = (fmaf(xv1.y, m_base[1 * 4 + 1], m_base[1 * 4 + 0]) + fmaf(xv3.y, m_base[1 * 4 + 3], m_base[1 * 4 + 2])) * 0.25f;
                om.z = (fmaf(xv1.z, m_base[2 * 4 + 1], m_base[2 * 4 + 0]) + fmaf(xv3.z, m_base[2 * 4 + 3], m_base[2 * 4 + 2])) * 0.25f;
                om.w = (fmaf(xv1.w, m_base[3 * 4 + 1], m_base[3 * 4 + 0]) + fmaf(xv3.w, m_base[3 * 4 + 3], m_base[3 * 4 + 2])) * 0.25f;
                *reinterpret_cast<float4*>(out_mixed + size_t(r) * 2048u + size_t(d0)) = om;
                partial_amax_u32[size_t(r) * 512u + size_t(b16) * 4u + size_t(q)] =
                    max4_u32(x101_mag_bits(om.x), x101_mag_bits(om.y),
                             x101_mag_bits(om.z), x101_mag_bits(om.w));
            } else {
                partial_amax_u32[size_t(r) * 512u + size_t(b16) * 4u + size_t(q)] = 0u;
            }
        }
    }
}

// ============================================================================
// Baseline (Pair A) node 2: X101 fast_quant_r2_u32<2048> (rows x 512)
// ============================================================================
template <int N>
__global__ void __launch_bounds__(512, 4)
fast_quant_r2_u32_kernel(const float* __restrict__ x, uint32_t* __restrict__ codes,
                         float* __restrict__ scales, uint32_t* __restrict__ sums) {
    static_assert(N == 2048);
    constexpr int threads = 512;
    constexpr int groups = 16;
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned base = r * (N / 4);
    const unsigned offset = r * (N / 4) + tid;
    alignas(16) __shared__ uint32_t work[threads];
    alignas(16) __shared__ uint32_t maxima[groups];
    alignas(16) __shared__ uint32_t subtotals[groups];

    auto sync = []() {
#if defined(__MUSA_ARCH__)
        __musa_syncthreads_lm();
#else
        __syncthreads();
#endif
    };
    const float4 v = reinterpret_cast<const float4*>(x)[base + tid];
    const uint32_t peak = max4_u32(x101_mag_bits(v.x), x101_mag_bits(v.y),
                                   x101_mag_bits(v.z), x101_mag_bits(v.w));
    work[tid] = peak;
    sync();
    if (tid < groups) {
        uint32_t part = 0u;
#pragma unroll
        for (int j = 0; j < threads / (4 * groups); ++j) {
            const uint32_t* p = work + 4 * (tid + groups * j);
            part = max(part, max4_u32(p[0], p[1], p[2], p[3]));
        }
        maxima[tid] = part;
    }
    sync();
    uint32_t bits = 0u;
#pragma unroll
    for (int i = 0; i < groups; ++i) bits = max(bits, maxima[i]);
    const float amax = __uint_as_float(bits);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t unused = 0u;
    const uint32_t word = amax > 0.0f ? pack4_u8_from_f4(v, inv, unused) : 0x80808080u;
    codes[offset] = word;
    const uint32_t sum = __dp4a(word, 0x01010101u, 0u);
    work[tid] = sum;
    sync();
    if (tid < groups) {
        uint32_t part = 0u;
#pragma unroll
        for (int j = 0; j < threads / (4 * groups); ++j) {
            const uint32_t* p = work + 4 * (tid + groups * j);
            part += (p[0] + p[1]) + (p[2] + p[3]);
        }
        subtotals[tid] = part;
    }
    sync();
    if (tid == 0) {
        uint32_t total = 0u;
#pragma unroll
        for (int i = 0; i < groups; ++i) total += subtotals[i];
        scales[r] = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
        sums[r] = total;
    }
}

// ============================================================================
// Router kernel:
//   USE_PMAX512_INLINE=false -> Pair A node 3 (reads prequant x_u32/x_scales/x_sums)
//   USE_PMAX512_INLINE=true  -> Pair B node 2 (1x uint4 read partial_amax_u32, X101 mag, qcx writeback)
// ============================================================================
template <bool SHGATE_BF16, bool USE_PMAX512_INLINE>
__global__ void __launch_bounds__(256, 4)
router_shgate_128cta_r2_impl(const uint4* __restrict__ w64,
                             const float* __restrict__ w_scales,
                             const uint32_t* __restrict__ w_sums,
                             const void* __restrict__ w_shgate,
                             const float* __restrict__ xn_f32,
                             const uint32_t* __restrict__ partial_amax_u32,
                             uint32_t* __restrict__ x_u32,
                             float* __restrict__ x_scales,
                             uint32_t* __restrict__ x_sums,
                             float* __restrict__ rl_out,
                             float* __restrict__ sg_out,
                             float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;
    const int k32 = tid >> 3;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        struct { uint32_t s256[256]; uint32_t sw8[8]; } su;
        uint32_t sx[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_r2 SMEM must stay <= 2048 B");

    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    uint32_t u0_lo = 0x80808080u, u0_hi = 0x80808080u;
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;

    if constexpr (USE_PMAX512_INLINE) {
        // 1x uint4 load per thread covers all 2 * 512 = 1024 partial_amax_u32 values.
        const uint4 pm = reinterpret_cast<const uint4*>(partial_amax_u32)[tid];
        uint32_t bits0 = 0u, bits1 = 0u;
        imma_block_pair_max_u_256_smem(max4_u32(pm.x, pm.y, pm.z, pm.w),
                                       sm.su.s256, sm.su.sw8, bits0, bits1);
        __syncthreads();

        auto quant_row_pmax = [&](int r, uint32_t bits, uint32_t& u_lo, uint32_t& u_hi, float& xsc_o, uint32_t& xsu_o) {
            const float amax = __uint_as_float(bits);
            xsc_o = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint32_t lsum = 0u;
            if (amax > 0.0f) {
                const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(r) * 2048u);
                const float4 f0 = x4[tid];
                const float4 f1 = x4[256 + tid];
                u_lo = pack4_u8_from_f4(f0, qinv, lsum);
                u_hi = pack4_u8_from_f4(f1, qinv, lsum);
            } else {
                u_lo = 0x80808080u;
                u_hi = 0x80808080u;
                lsum = 8u * 128u;
            }
            xsu_o = imma_block_sum_u_256_smem(lsum, sm.su.s256, sm.su.sw8);
            __syncthreads();
            if (blk == 0 && x_u32) {
                x_u32[size_t(r) * 512u + size_t(tid)] = u_lo;
                x_u32[size_t(r) * 512u + 256u + size_t(tid)] = u_hi;
                if (tid == 0) {
                    x_scales[r] = xsc_o;
                    x_sums[r] = xsu_o;
                }
            }
        };
        quant_row_pmax(0, bits0, u0_lo, u0_hi, xsc0, xsu0);
        if (1 < rows) quant_row_pmax(1, bits1, u1_lo, u1_hi, xsc1, xsu1);
    } else {
        u0_lo = x_u32[tid];
        u0_hi = x_u32[256 + tid];
        xsc0 = x_scales[0];
        xsu0 = x_sums[0];
        if (1 < rows) {
            u1_lo = x_u32[512 + tid];
            u1_hi = x_u32[768 + tid];
            xsc1 = x_scales[1];
            xsu1 = x_sums[1];
        }
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    sm.sx[tid] = u0_lo;
    sm.sx[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.sx + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    sm.sx[tid] = u0_hi;
    sm.sx[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.sx + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    const int e_local = lane8 >> 2;
    const int e_slot = k32 * 4 + k4;
    sm.sx[e_local * 128 + e_slot] = acc0;
    sm.sx[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.sx[base] = (sm.sx[base] + sm.sx[base + 1]) + (sm.sx[base + 2] + sm.sx[base + 3]);
        sm.sx[256 + base] = (sm.sx[256 + base] + sm.sx[256 + base + 1]) + (sm.sx[256 + base + 2] + sm.sx[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.sx[tid * 128 + i * 4];
                d1 += sm.sx[256 + tid * 128 + i * 4];
            }
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                rl_out[size_t(n_expert) + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

struct XorShift32 {
    uint32_t s = 0x12345678u;
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        s = x;
        return x;
    }
    float sym() {
        return (float(int32_t(next() & 0x00ffffffu) - 0x00800000) / float(0x00800000)) * 2.0f;
    }
};

static bool check_u32_exact(const char* label, const uint32_t* a, const uint32_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "MISMATCH %s[%zu]: a=0x%08x b=0x%08x\n", label, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

static bool check_f32_exact(const char* label, const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::fprintf(stderr, "MISMATCH %s[%zu]: a=%.9g(0x%08x) b=%.9g(0x%08x)\n",
                         label, i, a[i], ua, b[i], ub);
            return false;
        }
    }
    return true;
}

struct PinnedHostBuffers {
    static constexpr size_t n_partials = size_t(kMaxRows) * 4u * size_t(kDownNPad);
    static constexpr size_t n_wup = size_t(4 * 32) * size_t(kHcLr >> 6) * 256u;
    static constexpr size_t n_wrouter = size_t(4) * 32u * 4u * 64u * size_t(kHidden >> 6);
    static constexpr size_t n_gr_xn = size_t(kMaxRows) * 4u * size_t(kHidden);
    static constexpr size_t n_out = size_t(kMaxRows) * size_t(kHidden);
    static constexpr size_t n_u32 = size_t(kMaxRows) * 512u;

    float h_partials[n_partials];
    float h_wd_sc[kDownNPad];
    float h_wu_sc[4 * kHidden];
    float h_gr_xn[n_gr_xn];
    uint4 h_wup[n_wup];
    uint4 h_wrouter[n_wrouter];
    float h_wr_sc[kNExpert];
    float h_shgate_f[kHidden];
    uint32_t h_wr_su[kNExpert];
    uint32_t h_shgate_bf16[kHidden / 2];

    float oa[n_out];
    float ob[n_out];
    uint32_t xa[n_u32];
    uint32_t xb[n_u32];
    float sca[kMaxRows];
    float scb[kMaxRows];
    uint32_t sua[kMaxRows];
    uint32_t sub[kMaxRows];
    float rla[kMaxRows * kNExpert];
    float rlb[kMaxRows * kNExpert];
    float sga[kMaxRows];
    float sgb[kMaxRows];
};

static float time_graph_us(cudaGraphExec_t exec, cudaStream_t st, int replays) {
    cudaEvent_t ev0{}, ev1{};
    ck(cudaEventCreate(&ev0), "eventCreate0");
    ck(cudaEventCreate(&ev1), "eventCreate1");
    ck(cudaEventRecord(ev0, st), "eventRecord0");
    for (int i = 0; i < replays; ++i) ck(cudaGraphLaunch(exec, st), "graphLaunch");
    ck(cudaEventRecord(ev1, st), "eventRecord1");
    ck(cudaEventSynchronize(ev1), "eventSync1");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, ev0, ev1), "eventElapsedTime");
    ck(cudaEventDestroy(ev0), "eventDestroy0");
    ck(cudaEventDestroy(ev1), "eventDestroy1");
    return (ms * 1000.0f) / float(replays);
}

} // namespace

int main(int argc, char** argv) {
    const int gpu = (argc > 1) ? std::atoi(argv[1]) : 0;
    const int replays = (argc > 2) ? std::atoi(argv[2]) : 200;
    ck(cudaSetDevice(gpu), "setDevice");
    cudaStream_t st{};
    ck(cudaStreamCreate(&st), "streamCreate");

    // Allocate all H2D/D2H host buffers in pinned memory to avoid pageable userptr find_vma warnings on mtgpu.
    void* raw_host = nullptr;
    ck(cudaMallocHost(&raw_host, sizeof(PinnedHostBuffers)), "mallocHost");
    if (!raw_host) {
        std::fprintf(stderr, "FATAL mallocHost: null pointer\n");
        return 2;
    }
    auto* hb = static_cast<PinnedHostBuffers*>(raw_host);

    XorShift32 rng;
    constexpr size_t n_partials = PinnedHostBuffers::n_partials;
    constexpr size_t n_wup = PinnedHostBuffers::n_wup;
    constexpr size_t n_wrouter = PinnedHostBuffers::n_wrouter;
    constexpr size_t n_gr_xn = PinnedHostBuffers::n_gr_xn;
    constexpr size_t n_out = PinnedHostBuffers::n_out;
    constexpr size_t n_u32 = PinnedHostBuffers::n_u32;

    for (size_t i = 0; i < n_partials; ++i) hb->h_partials[i] = rng.sym();
    for (int i = 0; i < kDownNPad; ++i) hb->h_wd_sc[i] = 0.05f + 0.01f * std::fabs(rng.sym());
    for (int i = 0; i < 4 * kHidden; ++i) hb->h_wu_sc[i] = 0.05f + 0.01f * std::fabs(rng.sym());
    for (size_t i = 0; i < n_wup; ++i) hb->h_wup[i] = make_uint4(rng.next(), rng.next(), rng.next(), rng.next());
    for (size_t i = 0; i < n_wrouter; ++i) hb->h_wrouter[i] = make_uint4(rng.next(), rng.next(), rng.next(), rng.next());
    for (int i = 0; i < kNExpert; ++i) hb->h_wr_sc[i] = 0.01f * (1.0f + std::fabs(rng.sym()));
    for (int i = 0; i < kNExpert; ++i) hb->h_wr_su[i] = 2048u * 128u;
    for (int i = 0; i < kHidden; ++i) hb->h_shgate_f[i] = rng.sym() * 0.1f;
    for (int i = 0; i < kHidden / 2; ++i) {
        uint32_t a = 0u, b = 0u;
        std::memcpy(&a, &hb->h_shgate_f[2 * i], 4);
        std::memcpy(&b, &hb->h_shgate_f[2 * i + 1], 4);
        hb->h_shgate_bf16[i] = (a >> 16) | (b & 0xffff0000u);
    }

    // Device buffers (all pre-allocated before graph capture).
    float *d_partials = nullptr, *d_wd_sc = nullptr, *d_gr_lo = nullptr, *d_out_inj = nullptr;
    uint4 *d_wup = nullptr, *d_wrouter = nullptr;
    float *d_wu_sc = nullptr, *d_gr_xn = nullptr, *d_out_a = nullptr, *d_out_b = nullptr;
    uint32_t *d_pmax = nullptr; // 4096 B pre-allocated
    uint32_t *d_xu32_a = nullptr, *d_xu32_b = nullptr;
    float *d_xsc_a = nullptr, *d_xsc_b = nullptr;
    uint32_t *d_xsu_a = nullptr, *d_xsu_b = nullptr;
    float *d_wr_sc = nullptr, *d_shgate_f = nullptr;
    uint32_t *d_wr_su = nullptr, *d_shgate_bf16 = nullptr;
    float *d_rl_a = nullptr, *d_rl_b = nullptr, *d_sg_a = nullptr, *d_sg_b = nullptr;

    ck(cudaMalloc(&d_partials, n_partials * sizeof(float)), "malloc partials");
    ck(cudaMalloc(&d_wd_sc, kDownNPad * sizeof(float)), "malloc wd_sc");
    ck(cudaMalloc(&d_gr_lo, kMaxRows * kHcLr * sizeof(float)), "malloc gr_lo");
    ck(cudaMalloc(&d_out_inj, kMaxRows * 4 * sizeof(float)), "malloc out_inj");
    ck(cudaMalloc(&d_wup, n_wup * sizeof(uint4)), "malloc wup");
    ck(cudaMalloc(&d_wrouter, n_wrouter * sizeof(uint4)), "malloc wrouter");
    ck(cudaMalloc(&d_wu_sc, 4 * kHidden * sizeof(float)), "malloc wu_sc");
    ck(cudaMalloc(&d_gr_xn, n_gr_xn * sizeof(float)), "malloc gr_xn");
    ck(cudaMalloc(&d_out_a, n_out * sizeof(float)), "malloc out_a");
    ck(cudaMalloc(&d_out_b, n_out * sizeof(float)), "malloc out_b");
    ck(cudaMalloc(&d_pmax, kPmaxElems * sizeof(uint32_t)), "malloc pmax 4KiB");
    ck(cudaMalloc(&d_xu32_a, n_u32 * sizeof(uint32_t)), "malloc xu32_a");
    ck(cudaMalloc(&d_xu32_b, n_u32 * sizeof(uint32_t)), "malloc xu32_b");
    ck(cudaMalloc(&d_xsc_a, kMaxRows * sizeof(float)), "malloc xsc_a");
    ck(cudaMalloc(&d_xsc_b, kMaxRows * sizeof(float)), "malloc xsc_b");
    ck(cudaMalloc(&d_xsu_a, kMaxRows * sizeof(uint32_t)), "malloc xsu_a");
    ck(cudaMalloc(&d_xsu_b, kMaxRows * sizeof(uint32_t)), "malloc xsu_b");
    ck(cudaMalloc(&d_wr_sc, kNExpert * sizeof(float)), "malloc wr_sc");
    ck(cudaMalloc(&d_wr_su, kNExpert * sizeof(uint32_t)), "malloc wr_su");
    ck(cudaMalloc(&d_shgate_f, kHidden * sizeof(float)), "malloc shgate_f");
    ck(cudaMalloc(&d_shgate_bf16, (kHidden / 2) * sizeof(uint32_t)), "malloc shgate_bf16");
    ck(cudaMalloc(&d_rl_a, kMaxRows * kNExpert * sizeof(float)), "malloc rl_a");
    ck(cudaMalloc(&d_rl_b, kMaxRows * kNExpert * sizeof(float)), "malloc rl_b");
    ck(cudaMalloc(&d_sg_a, kMaxRows * sizeof(float)), "malloc sg_a");
    ck(cudaMalloc(&d_sg_b, kMaxRows * sizeof(float)), "malloc sg_b");

    ck(cudaMemcpy(d_partials, hb->h_partials, n_partials * sizeof(float), cudaMemcpyHostToDevice), "cpy partials");
    ck(cudaMemcpy(d_wd_sc, hb->h_wd_sc, kDownNPad * sizeof(float), cudaMemcpyHostToDevice), "cpy wd_sc");
    ck(cudaMemcpy(d_wup, hb->h_wup, n_wup * sizeof(uint4), cudaMemcpyHostToDevice), "cpy wup");
    ck(cudaMemcpy(d_wrouter, hb->h_wrouter, n_wrouter * sizeof(uint4), cudaMemcpyHostToDevice), "cpy wrouter");
    ck(cudaMemcpy(d_wu_sc, hb->h_wu_sc, 4 * kHidden * sizeof(float), cudaMemcpyHostToDevice), "cpy wu_sc");
    ck(cudaMemcpy(d_wr_sc, hb->h_wr_sc, kNExpert * sizeof(float), cudaMemcpyHostToDevice), "cpy wr_sc");
    ck(cudaMemcpy(d_wr_su, hb->h_wr_su, kNExpert * sizeof(uint32_t), cudaMemcpyHostToDevice), "cpy wr_su");
    ck(cudaMemcpy(d_shgate_f, hb->h_shgate_f, kHidden * sizeof(float), cudaMemcpyHostToDevice), "cpy shgate_f");
    ck(cudaMemcpy(d_shgate_bf16, hb->h_shgate_bf16, (kHidden / 2) * sizeof(uint32_t), cudaMemcpyHostToDevice), "cpy shgate_bf16");
    ck(cudaMemset(d_pmax, 0, kPmaxElems * sizeof(uint32_t)), "memset pmax");

    auto run_case = [&](const char* name, int rows, int shgate_bf16, int mode) -> bool {
        // mode: 0=random, 1=all_zero, 2=neg_zero, 3=mixed_nan, 4=all_nan, 5=has_inf
        for (size_t i = 0; i < n_gr_xn; ++i) {
            if (mode == 0) hb->h_gr_xn[i] = rng.sym();
            else if (mode == 1) hb->h_gr_xn[i] = 0.0f;
            else if (mode == 2) hb->h_gr_xn[i] = -0.0f;
            else if (mode == 3) hb->h_gr_xn[i] = (i % 137 == 0) ? NAN : rng.sym();
            else if (mode == 4) hb->h_gr_xn[i] = NAN;
            else hb->h_gr_xn[i] = (i == 37) ? INFINITY : rng.sym();
        }
        ck(cudaMemcpy(d_gr_xn, hb->h_gr_xn, n_gr_xn * sizeof(float), cudaMemcpyHostToDevice), "cpy gr_xn");
        ck(cudaMemset(d_out_a, 0, n_out * sizeof(float)), "zero out_a");
        ck(cudaMemset(d_out_b, 0, n_out * sizeof(float)), "zero out_b");
        ck(cudaMemset(d_rl_a, 0, kMaxRows * kNExpert * sizeof(float)), "zero rl_a");
        ck(cudaMemset(d_rl_b, 0, kMaxRows * kNExpert * sizeof(float)), "zero rl_b");
        ck(cudaMemset(d_sg_a, 0, kMaxRows * sizeof(float)), "zero sg_a");
        ck(cudaMemset(d_sg_b, 0, kMaxRows * sizeof(float)), "zero sg_b");
        ck(cudaMemset(d_pmax, 0xaa, kPmaxElems * sizeof(uint32_t)), "poison pmax"); // detect stale partial_amax

        const void* w_sg = shgate_bf16 ? static_cast<const void*>(d_shgate_bf16) : static_cast<const void*>(d_shgate_f);

        // Pair A: 3-node baseline
        gr_up_v3_vec4_r2_impl<false><<<128, 256, 0, st>>>(
            d_partials, d_wd_sc, 0.02f, kDownNPad, d_gr_lo, d_out_inj, false,
            d_wup, d_wu_sc, 0.02f, d_gr_xn, d_out_a, nullptr, kHcLr, rows);
        fast_quant_r2_u32_kernel<kHidden><<<rows, 512, 0, st>>>(d_out_a, d_xu32_a, d_xsc_a, d_xsu_a);
        if (shgate_bf16) {
            router_shgate_128cta_r2_impl<true, false><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_a, nullptr,
                d_xu32_a, d_xsc_a, d_xsu_a, d_rl_a, d_sg_a, 0.125f, kNExpert, rows);
        } else {
            router_shgate_128cta_r2_impl<false, false><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_a, nullptr,
                d_xu32_a, d_xsc_a, d_xsu_a, d_rl_a, d_sg_a, 0.125f, kNExpert, rows);
        }

        // Pair B: 2-node proto (1a + 2A)
        gr_up_v3_vec4_r2_impl<true><<<128, 256, 0, st>>>(
            d_partials, d_wd_sc, 0.02f, kDownNPad, d_gr_lo, d_out_inj, false,
            d_wup, d_wu_sc, 0.02f, d_gr_xn, d_out_b, d_pmax, kHcLr, rows);
        if (shgate_bf16) {
            router_shgate_128cta_r2_impl<true, true><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_b, d_pmax,
                d_xu32_b, d_xsc_b, d_xsu_b, d_rl_b, d_sg_b, 0.125f, kNExpert, rows);
        } else {
            router_shgate_128cta_r2_impl<false, true><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_b, d_pmax,
                d_xu32_b, d_xsc_b, d_xsu_b, d_rl_b, d_sg_b, 0.125f, kNExpert, rows);
        }
        ck(cudaGetLastError(), "launch pair");
        ck(cudaStreamSynchronize(st), "sync pair");

        const size_t n_row_out = size_t(rows) * size_t(kHidden);
        const size_t n_row_u32 = size_t(rows) * 512u;
        const size_t n_row_sc = size_t(rows);
        const size_t n_row_rl = size_t(rows) * size_t(kNExpert);

        ck(cudaMemcpy(hb->oa, d_out_a, n_row_out * sizeof(float), cudaMemcpyDeviceToHost), "d2h oa");
        ck(cudaMemcpy(hb->ob, d_out_b, n_row_out * sizeof(float), cudaMemcpyDeviceToHost), "d2h ob");
        ck(cudaMemcpy(hb->xa, d_xu32_a, n_row_u32 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "d2h xa");
        ck(cudaMemcpy(hb->xb, d_xu32_b, n_row_u32 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "d2h xb");
        ck(cudaMemcpy(hb->sca, d_xsc_a, n_row_sc * sizeof(float), cudaMemcpyDeviceToHost), "d2h sca");
        ck(cudaMemcpy(hb->scb, d_xsc_b, n_row_sc * sizeof(float), cudaMemcpyDeviceToHost), "d2h scb");
        ck(cudaMemcpy(hb->sua, d_xsu_a, n_row_sc * sizeof(uint32_t), cudaMemcpyDeviceToHost), "d2h sua");
        ck(cudaMemcpy(hb->sub, d_xsu_b, n_row_sc * sizeof(uint32_t), cudaMemcpyDeviceToHost), "d2h sub");
        ck(cudaMemcpy(hb->rla, d_rl_a, n_row_rl * sizeof(float), cudaMemcpyDeviceToHost), "d2h rla");
        ck(cudaMemcpy(hb->rlb, d_rl_b, n_row_rl * sizeof(float), cudaMemcpyDeviceToHost), "d2h rlb");
        ck(cudaMemcpy(hb->sga, d_sg_a, n_row_sc * sizeof(float), cudaMemcpyDeviceToHost), "d2h sga");
        ck(cudaMemcpy(hb->sgb, d_sg_b, n_row_sc * sizeof(float), cudaMemcpyDeviceToHost), "d2h sgb");

        bool ok = check_f32_exact("out_mixed", hb->oa, hb->ob, n_row_out)
               && check_u32_exact("x_u32", hb->xa, hb->xb, n_row_u32)
               && check_f32_exact("x_scales", hb->sca, hb->scb, n_row_sc)
               && check_u32_exact("x_sums", hb->sua, hb->sub, n_row_sc)
               && check_f32_exact("rl_out", hb->rla, hb->rlb, n_row_rl)
               && check_f32_exact("sg_out", hb->sga, hb->sgb, n_row_sc);
        if ((mode == 1 || mode == 2 || mode == 4) && ok) {
            for (size_t i = 0; i < n_row_u32; ++i) ok = ok && (hb->xb[i] == 0x80808080u);
            for (int r = 0; r < rows; ++r) ok = ok && (hb->scb[r] == 0.0f) && (hb->sub[r] == 2048u * 128u);
        }
        std::printf("case=%s rows=%d bf16=%d parity=%s\n", name, rows, shgate_bf16, ok ? "ok" : "FAIL");
        return ok;
    };

    auto cleanup_and_exit = [&](int exit_rc) -> int {
        const cudaError_t drain_err = cudaDeviceSynchronize();
        if (drain_err != cudaSuccess) {
            std::fprintf(stderr, "FATAL cudaDeviceSynchronize drain failed (%s); retaining pinned host buffer until process exit\n",
                         cudaGetErrorString(drain_err));
            return exit_rc ? exit_rc : 2;
        }
        ck(cudaFree(d_partials), "free partials");
        ck(cudaFree(d_wd_sc), "free wd_sc");
        ck(cudaFree(d_gr_lo), "free gr_lo");
        ck(cudaFree(d_out_inj), "free out_inj");
        ck(cudaFree(d_wup), "free wup");
        ck(cudaFree(d_wrouter), "free wrouter");
        ck(cudaFree(d_wu_sc), "free wu_sc");
        ck(cudaFree(d_gr_xn), "free gr_xn");
        ck(cudaFree(d_out_a), "free out_a");
        ck(cudaFree(d_out_b), "free out_b");
        ck(cudaFree(d_pmax), "free pmax");
        ck(cudaFree(d_xu32_a), "free xu32_a");
        ck(cudaFree(d_xu32_b), "free xu32_b");
        ck(cudaFree(d_xsc_a), "free xsc_a");
        ck(cudaFree(d_xsc_b), "free xsc_b");
        ck(cudaFree(d_xsu_a), "free xsu_a");
        ck(cudaFree(d_xsu_b), "free xsu_b");
        ck(cudaFree(d_wr_sc), "free wr_sc");
        ck(cudaFree(d_wr_su), "free wr_su");
        ck(cudaFree(d_shgate_f), "free shgate_f");
        ck(cudaFree(d_shgate_bf16), "free shgate_bf16");
        ck(cudaFree(d_rl_a), "free rl_a");
        ck(cudaFree(d_rl_b), "free rl_b");
        ck(cudaFree(d_sg_a), "free sg_a");
        ck(cudaFree(d_sg_b), "free sg_b");
        ck(cudaFreeHost(hb), "freeHost");
        ck(cudaStreamDestroy(st), "streamDestroy");
        return exit_rc;
    };

    bool all_ok = true;
    const char* names[6] = {"random", "all_zero", "neg_zero", "mixed_nan", "all_nan", "has_inf"};
    for (int r = 1; r <= 2; ++r) {
        for (int bf = 0; bf <= 1; ++bf) {
            for (int m = 0; m < 6; ++m) all_ok = run_case(names[m], r, bf, m) && all_ok;
        }
    }
    if (!all_ok) return cleanup_and_exit(1);

    // Paired Graph timing (rows=2, SHGATE_BF16=0/1), ABBA replay order.
    for (int bf = 0; bf <= 1; ++bf) {
        const void* w_sg = bf ? static_cast<const void*>(d_shgate_bf16) : static_cast<const void*>(d_shgate_f);
        cudaGraph_t ga{}, gb{};
        cudaGraphExec_t ea{}, eb{};

        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "beginA");
        gr_up_v3_vec4_r2_impl<false><<<128, 256, 0, st>>>(
            d_partials, d_wd_sc, 0.02f, kDownNPad, d_gr_lo, d_out_inj, false,
            d_wup, d_wu_sc, 0.02f, d_gr_xn, d_out_a, nullptr, kHcLr, 2);
        fast_quant_r2_u32_kernel<kHidden><<<2, 512, 0, st>>>(d_out_a, d_xu32_a, d_xsc_a, d_xsu_a);
        if (bf) {
            router_shgate_128cta_r2_impl<true, false><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_a, nullptr,
                d_xu32_a, d_xsc_a, d_xsu_a, d_rl_a, d_sg_a, 0.125f, kNExpert, 2);
        } else {
            router_shgate_128cta_r2_impl<false, false><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_a, nullptr,
                d_xu32_a, d_xsc_a, d_xsu_a, d_rl_a, d_sg_a, 0.125f, kNExpert, 2);
        }
        ck(cudaStreamEndCapture(st, &ga), "endA");
        ck(cudaGraphInstantiate(&ea, ga, nullptr, nullptr, 0), "instA");

        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "beginB");
        gr_up_v3_vec4_r2_impl<true><<<128, 256, 0, st>>>(
            d_partials, d_wd_sc, 0.02f, kDownNPad, d_gr_lo, d_out_inj, false,
            d_wup, d_wu_sc, 0.02f, d_gr_xn, d_out_b, d_pmax, kHcLr, 2);
        if (bf) {
            router_shgate_128cta_r2_impl<true, true><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_b, d_pmax,
                d_xu32_b, d_xsc_b, d_xsu_b, d_rl_b, d_sg_b, 0.125f, kNExpert, 2);
        } else {
            router_shgate_128cta_r2_impl<false, true><<<128, 256, 0, st>>>(
                d_wrouter, d_wr_sc, d_wr_su, w_sg, d_out_b, d_pmax,
                d_xu32_b, d_xsc_b, d_xsu_b, d_rl_b, d_sg_b, 0.125f, kNExpert, 2);
        }
        ck(cudaStreamEndCapture(st, &gb), "endB");
        ck(cudaGraphInstantiate(&eb, gb, nullptr, nullptr, 0), "instB");

        // Warmup
        (void)time_graph_us(ea, st, 20);
        (void)time_graph_us(eb, st, 20);
        // ABBA
        const float a0 = time_graph_us(ea, st, replays);
        const float b0 = time_graph_us(eb, st, replays);
        const float b1 = time_graph_us(eb, st, replays);
        const float a1 = time_graph_us(ea, st, replays);
        const float a_avg = 0.5f * (a0 + a1);
        const float b_avg = 0.5f * (b0 + b1);
        std::printf("gpu=%d bf16=%d parity=ok base3_us=%.3f pmax2_us=%.3f saved_us=%.3f\n",
                    gpu, bf, a_avg, b_avg, a_avg - b_avg);

        ck(cudaGraphExecDestroy(ea), "destroyExecA");
        ck(cudaGraphExecDestroy(eb), "destroyExecB");
        ck(cudaGraphDestroy(ga), "destroyGraphA");
        ck(cudaGraphDestroy(gb), "destroyGraphB");
    }

    return cleanup_and_exit(0);
}
