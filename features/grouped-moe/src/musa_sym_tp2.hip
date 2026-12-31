// Wave CDM-10B / Wave R3-A: Symmetric Zero-Host BAR2-Spin TP+EP=2 Runtime & Kernels
// for Dual MTT S80 (mp_21) and Dual ROCm HIP GPUs (gfx1030).
// Included by features/grouped-moe/src/decode.cu under #if defined(__MUSA_BUILD__),
// and compiled as an independent HIP translation unit under STRATA_USE_HIP / __HIP_PLATFORM_AMD__.

#include "musa_sym_tp2.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include "imma_u4_experts.hpp"
#include <herd/env.hpp>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <cuda_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "herd_rocm_compat.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

namespace herd::grouped_moe {

#include "musa_sym_tp2_part1.cuh"
#include "musa_sym_tp2_part2.cuh"
                                     void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !w_local.base || !w_local.is_u3 || !x_local || !scratch || !stream) {
        return false;
    }
    if (rows < 1 || rows > 16 || w_local.n_in != 2048) return false;

    const int local_eff = vocab.active_rows_for(rank, eff_vocab);
    if (local_eff < 1 || local_eff > w_local.n_out) return false;

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;
    int blocks = 0;
    if (!imma_u3_lmhead_block_reduce_launch(w_local, x_local, rows, local_eff, out_scale,
                                            scratch, scratch_bytes, stream,
                                            &d_bmax, &d_bidx, &d_bsum, &blocks)) {
        return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int peer = 1 - rank;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 1 && rows <= kSymTp2PerRowMaxRows && rt.lm_done_cnt[rank] != nullptr) {
        sym_tp2_lmhead_reduce_bar2_merge_perrow_kernel<<<unsigned(rows), 256u, 0, st>>>(
            d_bmax, d_bidx, d_bsum, blocks, rows, rank,
            vocab.half_draft, vocab.seg_b_start0, vocab.seg_b_start1,
            rt.lm_inbox[peer][0], rt.lm_inbox[peer][1],
            rt.lm_inbox[rank][0], rt.lm_inbox[rank][1],
            rt.lm_flag[peer][0], rt.lm_flag[peer][1],
            rt.lm_flag[rank][0], rt.lm_flag[rank][1],
            rt.lm_seq[rank], rt.lm_done_cnt[rank], static_cast<U3LikeliestOut*>(out_likeliest));
        return true;
    }
#endif
    sym_tp2_lmhead_reduce_bar2_merge_kernel<<<1u, 256u, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, rows, rank,
        vocab.half_draft, vocab.seg_b_start0, vocab.seg_b_start1,
        rt.lm_inbox[peer][0], rt.lm_inbox[peer][1],
        rt.lm_inbox[rank][0], rt.lm_inbox[rank][1],
        rt.lm_flag[peer][0], rt.lm_flag[peer][1],
        rt.lm_flag[rank][0], rt.lm_flag[rank][1],
        rt.lm_seq[rank], static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

namespace {

__global__ void __launch_bounds__(256, 4)
sym_tp2_broadcast_hc_rows_kernel(const float4* __restrict__ cur_in,
                                 float4* __restrict__ r_out,
                                 int streams, int n_embd4) {
    const int r = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const float4* src = cur_in + size_t(r) * size_t(n_embd4);
    float4* dst = r_out + (size_t(r) * size_t(streams) + size_t(h)) * size_t(n_embd4);
    for (int d = int(threadIdx.x); d < n_embd4; d += 256) {
        dst[d] = src[d];
    }
}

__device__ __forceinline__ float sym_tp2_block_sum_256(float v, float* part) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = 0.0f;
    if (warp == 0) {
        s = (lane < 8) ? part[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    return part[0];
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_mtp_eh_concat_ptrs_kernel(const float* __restrict__ e, SymMtpHPtrs h_ptrs,
                                  const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                                  float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const float* er = e + size_t(t) * size_t(n_embd);
    const float* hr = h_ptrs.p[t] + size_t(c) * size_t(n_embd);
    const float* wh = w_hnorm + size_t(c) * size_t(n_embd);
    float* dst = eh_in + (size_t(t) * size_t(hc) + size_t(c)) * size_t(2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float sum_e = sym_tp2_block_sum_256(sse, part);
    __syncthreads(); // WAR barrier before reusing part[8] for ssh!
    const float sum_h = sym_tp2_block_sum_256(ssh, part);
    const float inv_e = rsqrtf(sum_e / float(n_embd) + eps);
    const float inv_h = rsqrtf(sum_h / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

// Wave R14-A: 2D grid (ctas_per_op, count) batched D2D raw float copy (0 B LDS, 0 flat ops).
// Uses 128-bit float4 vectorization when both dst/src are 16B-aligned, exact scalar tail for
// (n_floats & 3), and safe scalar fallback when either pointer is unaligned.
__global__ void __launch_bounds__(256, 4)
sym_tp2_batched_copy_f32_ptrs_kernel(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                     size_t n_floats) {
    const int op = int(blockIdx.y);
    const size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
    using GFloat = float __attribute__((address_space(1)));
    using GCFloat = const float __attribute__((address_space(1)));
    using GFloat4 = float4 __attribute__((address_space(1)));
    using GCFloat4 = const float4 __attribute__((address_space(1)));
    GFloat* __restrict__ dst = (GFloat*)(dsts.p[op]);
    GCFloat* __restrict__ src = (GCFloat*)(srcs.p[op]);
#else
    float* __restrict__ dst = dsts.p[op];
    const float* __restrict__ src = srcs.p[op];
#endif
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(dsts.p[op]) | reinterpret_cast<uintptr_t>(srcs.p[op])) & 15u) == 0u);
    if (aligned16) {
        const size_t n_vec4 = n_floats >> 2;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
        GFloat4* __restrict__ dst4 = reinterpret_cast<GFloat4*>(dst);
        GCFloat4* __restrict__ src4 = reinterpret_cast<GCFloat4*>(src);
#else
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
#endif
        for (size_t i = tid; i < n_vec4; i += stride) {
            dst4[i] = src4[i];
        }
        const size_t tail_base = n_vec4 << 2;
        for (size_t i = tail_base + tid; i < n_floats; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = tid; i < n_floats; i += stride) {
            dst[i] = src[i];
        }
    }
}

// Wave R15-A: Shared DRY 0-ULP device helper fusing 2048-dim RMSNorm + unsigned-offset grouped
// S8 quant directly onto register-resident contiguous 8-col/thread stream values (f0=2*tid, f1=2*tid+1).
// Total LDS: 512*4 + 16*4 + 8*4 + 8*4 = 2,176 B (<= 2,560 B, 4 CTA/CU on gfx1030).
template <int G>
__device__ __forceinline__ void sym_tp2_gr_prep_stream_s8(
    float4 f0, float4 f1,
    const float* __restrict__ w_norm_ks,
    float* __restrict__ gr_xn_stream,
    uint32_t* __restrict__ seg_u32_row,
    float* __restrict__ seg_sc_out,
    float* __restrict__ seg_gsum_row,
    int32_t* __restrict__ seg_xsum_out,
    float* s_red_f, float* s_wrms, float* s_wmax, int* s_wsum,
    int tid, float eps) {
    static_assert(G == 64 || G == 128);
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    s_red_f[tid * 2] = ss0;
    s_red_f[tid * 2 + 1] = ss1;
    __syncthreads();
    if (tid < 8) {
        auto tree32 = [](const float* p) -> float {
            const float u0 = (p[0] + p[16]) + (p[8]  + p[24]);
            const float u1 = (p[1] + p[17]) + (p[9]  + p[25]);
            const float u2 = (p[2] + p[18]) + (p[10] + p[26]);
            const float u3 = (p[3] + p[19]) + (p[11] + p[27]);
            const float u4 = (p[4] + p[20]) + (p[12] + p[28]);
            const float u5 = (p[5] + p[21]) + (p[13] + p[29]);
            const float u6 = (p[6] + p[22]) + (p[14] + p[30]);
            const float u7 = (p[7] + p[23]) + (p[15] + p[31]);
            return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
        };
        s_wrms[tid] = tree32(s_red_f + tid * 32);
        s_wrms[8 + tid] = tree32(s_red_f + 256 + tid * 32);
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

    const float4* __restrict__ wn4 = reinterpret_cast<const float4*>(w_norm_ks);
    float4* __restrict__ xn4 = reinterpret_cast<float4*>(gr_xn_stream);
    {
        const float4 w0 = wn4[tid * 2];
        f0 = make_float4((f0.x * inv) * w0.x, (f0.y * inv) * w0.y,
                         (f0.z * inv) * w0.z, (f0.w * inv) * w0.w);
        xn4[tid * 2] = f0;
    }
    {
        const float4 w1 = wn4[tid * 2 + 1];
        f1 = make_float4((f1.x * inv) * w1.x, (f1.y * inv) * w1.y,
                         (f1.z * inv) * w1.z, (f1.w * inv) * w1.w);
        xn4[tid * 2 + 1] = f1;
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    am = fmaxf(am, __shfl_xor(am, 16, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    float amax = s_wmax[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, s_wmax[i]);

    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qsum = 0;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        auto pack4 = [&](float4 fv) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(fv.x * qinv)));
            const int q1 = max(-127, min(127, __float2int_rn(fv.y * qinv)));
            const int q2 = max(-127, min(127, __float2int_rn(fv.z * qinv)));
            const int q3 = max(-127, min(127, __float2int_rn(fv.w * qinv)));
            qsum += (q0 + q1) + (q2 + q3);
            return uint32_t(q0 + 128)
                 | (uint32_t(q1 + 128) << 8)
                 | (uint32_t(q2 + 128) << 16)
                 | (uint32_t(q3 + 128) << 24);
        };
        v_lo = pack4(f0);
        v_hi = pack4(f1);
    }
    seg_u32_row[tid * 2] = v_lo;
    seg_u32_row[tid * 2 + 1] = v_hi;

    int gs = qsum;
    gs += __shfl_xor(gs, 1, 32);
    gs += __shfl_xor(gs, 2, 32);
    gs += __shfl_xor(gs, 4, 32);
    if constexpr (G == 64) {
        if ((tid & 7) == 0) seg_gsum_row[tid >> 3] = float(gs) * 0.25f;
        gs += __shfl_xor(gs, 8, 32);
    } else {
        gs += __shfl_xor(gs, 8, 32);
        if ((tid & 15) == 0) seg_gsum_row[tid >> 4] = float(gs) * 0.25f;
    }
    gs += __shfl_xor(gs, 16, 32);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = gs;
    __syncthreads();
    if (tid == 0) {
        int seg_tot = s_wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) seg_tot += s_wsum[i];
        *seg_xsum_out = seg_tot;
        *seg_sc_out = xsc;
    }
}

// Wave R15-A Kernel A: Per-Row FP16 Attn AllReduce + Inplace Residual Update + 4-Stream GR-Prep.
// Grid: (rows, 1), Block: 256 (n_embd == 2048, hc == 4). Eliminates 40x gr_prep + 5 MiB ao_ writeback.
template <int G>
__global__ void __launch_bounds__(256, 2)
sym_tp2_allreduce_perrow_fp16_gr_prep_kernel(float* __restrict__ r_io,
                                             const float* __restrict__ block_out,
                                             const float* __restrict__ prev_inj,
                                             const float* __restrict__ w_norm,
                                             float* __restrict__ gr_xn,
                                             uint32_t* __restrict__ seg_u32,
                                             float* __restrict__ seg_sc,
                                             float* __restrict__ seg_gsum,
                                             int32_t* __restrict__ seg_xsum,
                                             float* __restrict__ peer_inbox0,
                                             float* __restrict__ peer_inbox1,
                                             const float* __restrict__ local_inbox0,
                                             const float* __restrict__ local_inbox1,
                                             volatile uint32_t* peer_flag0,
                                             volatile uint32_t* peer_flag1,
                                             volatile uint32_t* local_flag0,
                                             volatile uint32_t* local_flag1,
                                             uint32_t* __restrict__ local_seq,
                                             uint32_t* __restrict__ local_done_cnt,
                                             int rows, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* __restrict__ bo4 = reinterpret_cast<const float4*>(block_out);

    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const float4 a0 = bo4[idx8 * 2u];
    const float4 a1 = bo4[idx8 * 2u + 1u];
    dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0, a1);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    float4 b0, b1;
    sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
    const float4 tot0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
    const float4 tot1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);

    const float* __restrict__ inj_row = prev_inj + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float gw = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid * 2];
        const float4 r1 = r4[tid * 2 + 1];
        const float4 f0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y),
                                      fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        const float4 f1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y),
                                      fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[tid * 2] = f0;
        r4[tid * 2 + 1] = f1;

        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            f0, f1,
            w_norm + size_t(ks) * 2048u,
            gr_xn + stream_off,
            seg_u32 + seg_idx * 512u,
            seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }

    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

// Wave R15-A Kernel B: Per-Row MoE Combine (skips eid<0) + FP16 AR + GR Write + Next-Layer 4-Stream GR-Prep.
// Grid: (rows, 1), Block: 256 (n_embd == 2048, hc == 4). Eliminates 40x gr_prep + 20 MiB r_io re-read.
// HIP __launch_bounds__(256, 12) requests >=12 waves/EU on gfx1030 wave32, capping VGPR at 62 (0 spills).
template <int G>
__global__ void __launch_bounds__(256, 12)
sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel(
    float* __restrict__ r_io,
    const float* __restrict__ fo_partial,
    const float* __restrict__ sg,
    const float* __restrict__ d_buf,
    const float* __restrict__ wts,
    const int32_t* __restrict__ ids,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ gr_xn,
    uint32_t* __restrict__ seg_u32,
    float* __restrict__ seg_sc,
    float* __restrict__ seg_gsum,
    int32_t* __restrict__ seg_xsum,
    float* __restrict__ peer_inbox0,
    float* __restrict__ peer_inbox1,
    const float* __restrict__ local_inbox0,
    const float* __restrict__ local_inbox1,
    volatile uint32_t* peer_flag0,
    volatile uint32_t* peer_flag1,
    volatile uint32_t* local_flag0,
    volatile uint32_t* local_flag1,
    uint32_t* __restrict__ local_seq,
    uint32_t* __restrict__ local_done_cnt,
    int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);

    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);

    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    const size_t row_off4 = size_t(row) * 512u;
    const size_t j4_0 = size_t(tid) * 2u;
    const size_t j4_1 = j4_0 + 1u;
    const float4 fp0 = fo4[row_off4 + j4_0];
    const float4 fp1 = fo4[row_off4 + j4_1];
    float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
    float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;

    const int32_t* __restrict__ row_ids = ids + size_t(row) * size_t(n_used);
    const float* __restrict__ row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * 512u;
            const float4 dv0 = d4[base4 + j4_0];
            const float4 dv1 = d4[base4 + j4_1];
            a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y);
            a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
            a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y);
            a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
        }
    }
    const float4 out0 = make_float4(a0x, a0y, a0z, a0w);
    const float4 out1 = make_float4(a1x, a1y, a1z, a1w);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(out0, out1);
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    float4 b0, b1;
    sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
    const float4 tot0 = make_float4(out0.x + b0.x, out0.y + b0.y, out0.z + b0.z, out0.w + b0.w);
    const float4 tot1 = make_float4(out1.x + b1.x, out1.y + b1.y, out1.z + b1.z, out1.w + b1.w);

    const float* __restrict__ inj_row = inject + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float g = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* __restrict__ r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 c0 = r4[tid * 2];
        const float4 c1 = r4[tid * 2 + 1];
        const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                       fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
        const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                       fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
        r4[tid * 2] = nv0;
        r4[tid * 2 + 1] = nv1;

        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            nv0, nv1,
            w_norm + size_t(ks) * 2048u,
            gr_xn + stream_off,
            seg_u32 + seg_idx * 512u,
            seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }

    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

} // namespace

bool sym_tp2_broadcast_hc_rows(const float* cur_in, float* r_out,
                               int tot_rows, int streams, int n_embd,
                               void* stream) noexcept {
    if (!cur_in || !r_out || !stream || tot_rows <= 0 || streams <= 0 || n_embd <= 0 || (n_embd & 3) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(cur_in) | reinterpret_cast<uintptr_t>(r_out)) & 15u) != 0u) {
        return false;
    }
    sym_tp2_broadcast_hc_rows_kernel<<<dim3(unsigned(tot_rows), unsigned(streams)), 256u, 0,
                                       static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(cur_in),
        reinterpret_cast<float4*>(r_out),
        streams, n_embd >> 2);
    return true;
}

bool sym_tp2_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs h_ptrs,
                                const float* w_enorm, const float* w_hnorm,
                                float* eh_in, int n_embd, int hc, int m, float eps,
                                void* stream) noexcept {
    if (!e || !w_enorm || !w_hnorm || !eh_in || !stream || n_embd <= 0 || hc <= 0 || m < 1 || m > 8) {
        return false;
    }
    for (int k = 0; k < m; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    sym_tp2_mtp_eh_concat_ptrs_kernel<<<unsigned(m * hc), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        e, h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return true;
}

bool sym_tp2_batched_copy_f32_ptrs(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                   size_t n_floats, int count, void* stream) noexcept {
    if (count < 1 || count > 8 || !stream) return false;
    for (int k = 0; k < count; ++k) {
        if (!dsts.p[k] || !srcs.p[k]) return false;
    }
    if (n_floats == 0u) return true;
    const size_t n_vec4 = (n_floats + 3u) >> 2;
    size_t ctas_per_op = (n_vec4 + 1023u) >> 10;
    if (ctas_per_op < 1u) ctas_per_op = 1u;
    if (ctas_per_op > 64u) ctas_per_op = 64u;
    sym_tp2_batched_copy_f32_ptrs_kernel<<<dim3(unsigned(ctas_per_op), unsigned(count)), 256u, 0,
                                           static_cast<cudaStream_t>(stream)>>>(
        dsts, srcs, n_floats);
    return true;
}

bool sym_tp2_rocm_ar_gr_prep_ready(int rows) noexcept {
    return rows >= 1 && rows <= kSymTp2PerRowMaxRows &&
           rows <= kSymTp2CombMaxRows && size_t(rows) * 2048u <= kSymTp2ArElems;
}

bool sym_tp2_allreduce_gr_prep_f32(int rank, float* r_io, const float* block_out,
                                   const float* prev_inj, const float* w_norm,
                                   float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                   float* seg_gsum, int32_t* seg_xsum,
                                   int n_embd, int hc, int rows, int group_size,
                                   float eps, void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !r_io || !block_out || !prev_inj || !w_norm || !gr_xn ||
        !seg_u32 || !seg_sc || !seg_gsum || !seg_xsum || !stream ||
        n_embd != 2048 || hc != 4 || (group_size != 64 && group_size != 128)) {
        return false;
    }
    if (rows < 1 || rows > kSymTp2PerRowMaxRows ||
        !rt.ar_done_cnt[rank] || size_t(rows) * 2048u > kSymTp2ArElems) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(block_out) |
          reinterpret_cast<uintptr_t>(w_norm) | reinterpret_cast<uintptr_t>(gr_xn) |
          reinterpret_cast<uintptr_t>(seg_u32)) & 15u) != 0u) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (group_size == 64) {
        sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
            r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
    } else {
        sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
            r_io, block_out, prev_inj, w_norm, gr_xn, seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], rt.ar_done_cnt[rank], rows, eps);
    }
    return true;
}

bool sym_tp2_moe_combine_ar_gr_prep(int rank, float* r_io, const float* fo_partial,
                                    const float* sg, const float* d_buf,
                                    const float* wts, const int32_t* ids,
                                    const float* inject, const float* w_norm,
                                    float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                    float* seg_gsum, int32_t* seg_xsum,
                                    int n_embd, int n_used, int hc, int rows,
                                    int group_size, float eps, void* stream) noexcept {
    auto& rt = sym_tp2_rt();
    if (!rt.ready.load(std::memory_order_acquire) || (rank != 0 && rank != 1) ||
        !r_io || !fo_partial || !sg || !d_buf || !wts || !ids || !inject ||
        !w_norm || !gr_xn || !seg_u32 || !seg_sc || !seg_gsum || !seg_xsum || !stream ||
        n_embd != 2048 || n_used < 1 || hc != 4 || (group_size != 64 && group_size != 128)) {
        return false;
    }
    if (rows < 1 || rows > kSymTp2PerRowMaxRows || rows > kSymTp2CombMaxRows ||
        !rt.ar_done_cnt[rank] || size_t(rows) * 2048u > kSymTp2ArElems) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_partial) |
          reinterpret_cast<uintptr_t>(d_buf) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn) | reinterpret_cast<uintptr_t>(seg_u32)) & 15u) != 0u) {
        return false;
    }
    const int peer = 1 - rank;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (group_size == 64) {
        sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<64><<<unsigned(rows), 256u, 0, st>>>(
            r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
    } else {
        sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<128><<<unsigned(rows), 256u, 0, st>>>(
            r_io, fo_partial, sg, d_buf, wts, ids, inject, w_norm, gr_xn,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
            rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
            rt.ar_flag[peer][0], rt.ar_flag[peer][1],
            rt.ar_flag[rank][0], rt.ar_flag[rank][1],
            rt.ar_seq[rank], rt.ar_done_cnt[rank], n_used, rows, eps);
    }
    return true;
}

#endif // defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
