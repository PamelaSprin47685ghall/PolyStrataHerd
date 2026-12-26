// Isolated ROCm gfx1030 production TU for direct-VRAM mutual-push TP3 Tik-Tok
// (PP all-80 40A+40M and Decode R4 40A+38M). Physically separate from the
// baseline 4 production .hip.o files so all 988 baseline kernels have 0-drift.

#include "rocm_tp3_direct_vram_protocol.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace herd::grouped_moe::tp3_dv {

namespace {

__device__ __forceinline__ uint64_t dv_wall_clock64() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint32_t dv_load_flag_acq(const uint32_t* p) noexcept {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void dv_store_flag_rel(uint32_t* p, uint32_t v) noexcept {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint4 dv_ld_uncached_u4(const uint4* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
    uint4 out;
    asm volatile("global_load_dwordx4 %0, %1, off glc dlc\n"
                 "s_waitcnt vmcnt(0)\n"
                 : "=v"(out)
                 : "v"(p)
                 : "memory");
    return out;
#else
    const volatile uint4* vp = p;
    uint4 out;
    out.x = vp->x;
    out.y = vp->y;
    out.z = vp->z;
    out.w = vp->w;
    return out;
#endif
}

__device__ __forceinline__ uint4 dv_pack_f4x2_to_h8(float4 a, float4 b) noexcept {
    union Half2Bits {
        __half2 h;
        uint32_t u;
    };
    const Half2Bits h0{__float22half2_rn(make_float2(a.x, a.y))};
    const Half2Bits h1{__float22half2_rn(make_float2(a.z, a.w))};
    const Half2Bits h2{__float22half2_rn(make_float2(b.x, b.y))};
    const Half2Bits h3{__float22half2_rn(make_float2(b.z, b.w))};
    uint4 out;
    out.x = h0.u;
    out.y = h1.u;
    out.z = h2.u;
    out.w = h3.u;
    return out;
}

__device__ __forceinline__ void dv_unpack_h8_to_f4x2(uint4 v, float4& a, float4& b) noexcept {
    union Half2Bits {
        uint32_t u;
        __half2 h;
    };
    const Half2Bits h0{v.x};
    const Half2Bits h1{v.y};
    const Half2Bits h2{v.z};
    const Half2Bits h3{v.w};
    const float2 f0 = __half22float2(h0.h);
    const float2 f1 = __half22float2(h1.h);
    const float2 f2 = __half22float2(h2.h);
    const float2 f3 = __half22float2(h3.h);
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ float4 dv_ordered_sum3_f4(int rank, float4 m, float4 a, float4 b) noexcept {
    return make_float4(ordered_sum3_f32(rank, m.x, a.x, b.x),
                       ordered_sum3_f32(rank, m.y, a.y, b.y),
                       ordered_sum3_f32(rank, m.z, a.z, b.z),
                       ordered_sum3_f32(rank, m.w, a.w, b.w));
}

__device__ __forceinline__ uint32_t dv_await_pair(const FlagLine* fa, const FlagLine* fb,
                                                  uint32_t expected, uint64_t limit) noexcept {
    const uint64_t start = dv_wall_clock64();
    for (;;) {
        const uint32_t xa = dv_load_flag_acq(&fa->value);
        const uint32_t xb = dv_load_flag_acq(&fb->value);
        const uint64_t elapsed = dv_wall_clock64() - start;
        const PollStatus sa = poll_flag(xa, expected, elapsed, limit);
        const PollStatus sb = poll_flag(xb, expected, elapsed, limit);
        if (sa == PollStatus::kMatch && sb == PollStatus::kMatch) return 0u;
        const uint32_t code = (sa == PollStatus::kTimeout ? 1u : sa == PollStatus::kAhead ? 2u : 0u) |
                              (sb == PollStatus::kTimeout ? 4u : sb == PollStatus::kAhead ? 8u : 0u);
        if (code != 0u) return code;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(1);
#endif
    }
}

__device__ __forceinline__ uint32_t dv_quant_f4_to_u8x4(float4 v, float inv_scale, uint32_t& qsum) noexcept {
    auto q1 = [&](float x) -> uint32_t {
        int q = __float2int_rn(x * inv_scale) + 128;
        q = q < 0 ? 0 : (q > 255 ? 255 : q);
        qsum += static_cast<uint32_t>(q);
        return static_cast<uint32_t>(q);
    };
    return q1(v.x) | (q1(v.y) << 8) | (q1(v.z) << 16) | (q1(v.w) << 24);
}

// Low-VGPR / low-LDS fused GR residual write + RMS norm + optional 8192-elem U8 quant.
__device__ __forceinline__ void dv_pp_gr_norm_row(int row, int tid,
                                                  float4 tot0, float4 tot1,
                                                  float* __restrict__ r_io,
                                                  const float* __restrict__ prev_inject,
                                                  const float* __restrict__ w_norm,
                                                  float* __restrict__ gr_xn,
                                                  float rms_eps,
                                                  uint32_t* __restrict__ qx_u32,
                                                  float* __restrict__ qx_scale,
                                                  uint32_t* __restrict__ qx_sum,
                                                  float* __restrict__ s_red,
                                                  uint32_t* __restrict__ s_qsum) noexcept {
    const size_t row_hc_f4 = static_cast<size_t>(row) * static_cast<size_t>(kHc) * 512u;
    float4* r4 = reinterpret_cast<float4*>(r_io) + row_hc_f4;
    float4* xn4 = reinterpret_cast<float4*>(gr_xn) + row_hc_f4;
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm);
    const float* inj = prev_inject + static_cast<size_t>(row) * static_cast<size_t>(kHc);

    float ss = 0.0f;
    #pragma unroll
    for (int s = 0; s < kHc; ++s) {
        const float g = inj[s];
        const size_t idx0 = static_cast<size_t>(s) * 512u + static_cast<size_t>(2 * tid);
        float4 v0 = r4[idx0];
        float4 v1 = r4[idx0 + 1u];
        v0.x = fmaf(g, tot0.x, v0.x);
        v0.y = fmaf(g, tot0.y, v0.y);
        v0.z = fmaf(g, tot0.z, v0.z);
        v0.w = fmaf(g, tot0.w, v0.w);
        v1.x = fmaf(g, tot1.x, v1.x);
        v1.y = fmaf(g, tot1.y, v1.y);
        v1.z = fmaf(g, tot1.z, v1.z);
        v1.w = fmaf(g, tot1.w, v1.w);
        r4[idx0] = v0;
        r4[idx0 + 1u] = v1;
        ss = fmaf(v0.x, v0.x, ss);
        ss = fmaf(v0.y, v0.y, ss);
        ss = fmaf(v0.z, v0.z, ss);
        ss = fmaf(v0.w, v0.w, ss);
        ss = fmaf(v1.x, v1.x, ss);
        ss = fmaf(v1.y, v1.y, ss);
        ss = fmaf(v1.z, v1.z, ss);
        ss = fmaf(v1.w, v1.w, ss);
    }

    s_red[tid] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] * (1.0f / static_cast<float>(kHc * kDim)) + rms_eps);
    __syncthreads();

    const bool do_quant = (qx_u32 != nullptr && qx_scale != nullptr && qx_sum != nullptr);
    float amax = 0.0f;
    #pragma unroll
    for (int s = 0; s < kHc; ++s) {
        const size_t idx0 = static_cast<size_t>(s) * 512u + static_cast<size_t>(2 * tid);
        const float4 w0 = wn4[2 * tid];
        const float4 w1 = wn4[2 * tid + 1];
        float4 v0 = r4[idx0];
        float4 v1 = r4[idx0 + 1u];
        v0.x *= inv_rms * w0.x;
        v0.y *= inv_rms * w0.y;
        v0.z *= inv_rms * w0.z;
        v0.w *= inv_rms * w0.w;
        v1.x *= inv_rms * w1.x;
        v1.y *= inv_rms * w1.y;
        v1.z *= inv_rms * w1.z;
        v1.w *= inv_rms * w1.w;
        xn4[idx0] = v0;
        xn4[idx0 + 1u] = v1;
        if (do_quant) {
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
    }

    if (do_quant) {
        s_red[tid] = amax;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
            __syncthreads();
        }
        const float row_max = s_red[0];
        const float scale = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
        uint32_t local_qsum = 0u;
        uint32_t* q_row = qx_u32 + static_cast<size_t>(row) * 2048u;
        #pragma unroll
        for (int s = 0; s < kHc; ++s) {
            const size_t idx0 = static_cast<size_t>(s) * 512u + static_cast<size_t>(2 * tid);
            const float4 v0 = xn4[idx0];
            const float4 v1 = xn4[idx0 + 1u];
            q_row[idx0] = dv_quant_f4_to_u8x4(v0, inv_scale, local_qsum);
            q_row[idx0 + 1u] = dv_quant_f4_to_u8x4(v1, inv_scale, local_qsum);
        }
        s_qsum[tid] = local_qsum;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_qsum[tid] += s_qsum[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            qx_scale[row] = scale;
            qx_sum[row] = s_qsum[0];
        }
        __syncthreads();
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Device Views
// ---------------------------------------------------------------------------

struct PpView {
    PpMailboxLayout* mine;
    PpMailboxLayout* in_a;
    PpMailboxLayout* in_b;
    PpMailboxLayout* out_a;
    PpMailboxLayout* out_b;
};

struct R4View {
    R4MailboxLayout* mine;
    R4MailboxLayout* in_a;
    R4MailboxLayout* in_b;
    R4MailboxLayout* out_a;
    R4MailboxLayout* out_b;
};

// ---------------------------------------------------------------------------
// PP 40A Direct-VRAM Push & Wait+GR_Norm Kernels (16 x 256T, fixed 64-row stripes)
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_pp_push_a_fp16_kernel(int rank,
                             const float* __restrict__ ao_in,
                             int rows,
                             PpView view,
                             PpRing* __restrict__ ring,
                             int stage,
                             int req_idx,
                             uint64_t timeout_ticks) {
    (void)rank;
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const Step op = req_idx == 0 ? Step::kPush0 : Step::kPush1;

    __shared__ uint32_t s_ticket;
    if (tid == 0) {
        uint32_t seq = ring->begin(stage, lane, op);
        if (seq != 0u) {
            const int b = bank_of(seq);
            const uint32_t err = dv_await_pair(&view.in_a->flags.ack[b][req_idx][lane],
                                               &view.in_b->flags.ack[b][req_idx][lane],
                                               prior_seq(seq), timeout_ticks);
            if (err != 0u) {
                ring->retire(stage, lane, op, seq, err);
                seq = 0u;
            }
        }
        s_ticket = seq;
    }
    __syncthreads();
    const uint32_t seq = s_ticket;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int lo = pp_stripe_begin(lane);
    const int hi = pp_stripe_end(lane, rows);
    const float4* ao4 = reinterpret_cast<const float4*>(ao_in);
    uint4* dst_m = reinterpret_cast<uint4*>(view.mine->data_u32[b][req_idx]);
    uint4* dst_a = reinterpret_cast<uint4*>(view.out_a->data_u32[b][req_idx]);
    uint4* dst_b = reinterpret_cast<uint4*>(view.out_b->data_u32[b][req_idx]);

    for (int row = lo; row < hi; ++row) {
        const int idx = row * kThreads + tid;
        const float4 v0 = ao4[2 * idx];
        const float4 v1 = ao4[2 * idx + 1];
        const uint4 pk = dv_pack_f4x2_to_h8(v0, v1);
        dst_m[idx] = pk;
        dst_a[idx] = pk;
        dst_b[idx] = pk;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ready[b][req_idx][lane].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ready[b][req_idx][lane].value, seq);
        ring->retire(stage, lane, op, seq, 0u);
    }
}

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_pp_wait_a_gr_norm_fp16_kernel(int rank,
                                     float* __restrict__ r_io,
                                     const float* __restrict__ prev_inject,
                                     const float* __restrict__ w_norm,
                                     float* __restrict__ gr_xn,
                                     int rows,
                                     float rms_eps,
                                     uint32_t* __restrict__ qx_u32,
                                     float* __restrict__ qx_scale,
                                     uint32_t* __restrict__ qx_sum,
                                     PpView view,
                                     PpRing* __restrict__ ring,
                                     int stage,
                                     int req_idx,
                                     uint64_t timeout_ticks) {
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const Step op = req_idx == 0 ? Step::kWait0 : Step::kWait1;

    __shared__ uint32_t s_ticket;
    __shared__ float s_red[kThreads];
    __shared__ uint32_t s_qsum[kThreads];

    if (tid == 0) {
        uint32_t seq = ring->begin(stage, lane, op);
        if (seq != 0u) {
            const int b = bank_of(seq);
            const uint32_t err = dv_await_pair(&view.in_a->flags.ready[b][req_idx][lane],
                                               &view.in_b->flags.ready[b][req_idx][lane],
                                               seq, timeout_ticks);
            if (err != 0u) {
                ring->retire(stage, lane, op, seq, err);
                seq = 0u;
            }
        }
        s_ticket = seq;
    }
    __syncthreads();
    const uint32_t seq = s_ticket;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int lo = pp_stripe_begin(lane);
    const int hi = pp_stripe_end(lane, rows);
    const uint4* src_m = reinterpret_cast<const uint4*>(view.mine->data_u32[b][req_idx]);
    const uint4* src_a = reinterpret_cast<const uint4*>(view.in_a->data_u32[b][req_idx]);
    const uint4* src_b = reinterpret_cast<const uint4*>(view.in_b->data_u32[b][req_idx]);

    for (int row = lo; row < hi; ++row) {
        const int idx = row * kThreads + tid;
        float4 m0, m1, a0, a1, b0, b1;
        dv_unpack_h8_to_f4x2(src_m[idx], m0, m1);
        dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(src_a + idx), a0, a1);
        dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(src_b + idx), b0, b1);
        const float4 tot0 = dv_ordered_sum3_f4(rank, m0, a0, b0);
        const float4 tot1 = dv_ordered_sum3_f4(rank, m1, a1, b1);
        dv_pp_gr_norm_row(row, tid, tot0, tot1, r_io, prev_inject, w_norm, gr_xn,
                          rms_eps, qx_u32, qx_scale, qx_sum, s_red, s_qsum);
    }

    __syncthreads();
    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ack[b][req_idx][lane].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ack[b][req_idx][lane].value, seq);
        ring->retire(stage, lane, op, seq, 0u);
    }
}

// ---------------------------------------------------------------------------
// PP 40M Direct-VRAM Push & Wait Kernels (M1..38 GR_norm + M0/M39 fo_-only)
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_pp_push_m_fp16_kernel(int rank,
                             const float* __restrict__ fo_in,
                             const float* __restrict__ dx_in,
                             const int32_t* __restrict__ ids_in,
                             const float* __restrict__ wts_in,
                             int n_used,
                             int rows,
                             PpView view,
                             PpRing* __restrict__ ring,
                             int stage,
                             int req_idx,
                             uint64_t timeout_ticks) {
    (void)rank;
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const Step op = req_idx == 0 ? Step::kPush0 : Step::kPush1;

    __shared__ uint32_t s_ticket;
    if (tid == 0) {
        uint32_t seq = ring->begin(stage, lane, op);
        if (seq != 0u) {
            const int b = bank_of(seq);
            const uint32_t err = dv_await_pair(&view.in_a->flags.ack[b][req_idx][lane],
                                               &view.in_b->flags.ack[b][req_idx][lane],
                                               prior_seq(seq), timeout_ticks);
            if (err != 0u) {
                ring->retire(stage, lane, op, seq, err);
                seq = 0u;
            }
        }
        s_ticket = seq;
    }
    __syncthreads();
    const uint32_t seq = s_ticket;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int lo = pp_stripe_begin(lane);
    const int hi = pp_stripe_end(lane, rows);
    const float4* fo4 = reinterpret_cast<const float4*>(fo_in);
    const float4* d4 = reinterpret_cast<const float4*>(dx_in);
    uint4* dst_m = reinterpret_cast<uint4*>(view.mine->data_u32[b][req_idx]);
    uint4* dst_a = reinterpret_cast<uint4*>(view.out_a->data_u32[b][req_idx]);
    uint4* dst_b = reinterpret_cast<uint4*>(view.out_b->data_u32[b][req_idx]);

    for (int row = lo; row < hi; ++row) {
        const int idx = row * kThreads + tid;
        float4 acc0 = fo4[2 * idx];
        float4 acc1 = fo4[2 * idx + 1];
        const int id_base = row * n_used;
        for (int u = 0; u < n_used; ++u) {
            // Skip negative expert slots so poisoned/NaN inactive slots never contaminate sum.
            if (ids_in[id_base + u] < 0) continue;
            const float w = wts_in[id_base + u];
            const size_t d_idx = static_cast<size_t>(id_base + u) * 512u + static_cast<size_t>(2 * tid);
            const float4 x0 = d4[d_idx];
            const float4 x1 = d4[d_idx + 1u];
            acc0.x = fmaf(w, x0.x, acc0.x);
            acc0.y = fmaf(w, x0.y, acc0.y);
            acc0.z = fmaf(w, x0.z, acc0.z);
            acc0.w = fmaf(w, x0.w, acc0.w);
            acc1.x = fmaf(w, x1.x, acc1.x);
            acc1.y = fmaf(w, x1.y, acc1.y);
            acc1.z = fmaf(w, x1.z, acc1.z);
            acc1.w = fmaf(w, x1.w, acc1.w);
        }
        const uint4 pk = dv_pack_f4x2_to_h8(acc0, acc1);
        dst_m[idx] = pk;
        dst_a[idx] = pk;
        dst_b[idx] = pk;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ready[b][req_idx][lane].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ready[b][req_idx][lane].value, seq);
        ring->retire(stage, lane, op, seq, 0u);
    }
}

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_pp_wait_m_gr_norm_fp16_kernel(int rank,
                                     float* __restrict__ r_io,
                                     const float* __restrict__ prev_inject,
                                     const float* __restrict__ w_norm,
                                     float* __restrict__ gr_xn,
                                     int rows,
                                     float rms_eps,
                                     uint32_t* __restrict__ qx_u32,
                                     float* __restrict__ qx_scale,
                                     uint32_t* __restrict__ qx_sum,
                                     PpView view,
                                     PpRing* __restrict__ ring,
                                     int stage,
                                     int req_idx,
                                     uint64_t timeout_ticks) {
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const Step op = req_idx == 0 ? Step::kWait0 : Step::kWait1;

    __shared__ uint32_t s_ticket;
    __shared__ float s_red[kThreads];
    __shared__ uint32_t s_qsum[kThreads];

    if (tid == 0) {
        uint32_t seq = ring->begin(stage, lane, op);
        if (seq != 0u) {
            const int b = bank_of(seq);
            const uint32_t err = dv_await_pair(&view.in_a->flags.ready[b][req_idx][lane],
                                               &view.in_b->flags.ready[b][req_idx][lane],
                                               seq, timeout_ticks);
            if (err != 0u) {
                ring->retire(stage, lane, op, seq, err);
                seq = 0u;
            }
        }
        s_ticket = seq;
    }
    __syncthreads();
    const uint32_t seq = s_ticket;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int lo = pp_stripe_begin(lane);
    const int hi = pp_stripe_end(lane, rows);
    const uint4* src_m = reinterpret_cast<const uint4*>(view.mine->data_u32[b][req_idx]);
    const uint4* src_a = reinterpret_cast<const uint4*>(view.in_a->data_u32[b][req_idx]);
    const uint4* src_b = reinterpret_cast<const uint4*>(view.in_b->data_u32[b][req_idx]);

    for (int row = lo; row < hi; ++row) {
        const int idx = row * kThreads + tid;
        float4 m0, m1, a0, a1, b0, b1;
        dv_unpack_h8_to_f4x2(src_m[idx], m0, m1);
        dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(src_a + idx), a0, a1);
        dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(src_b + idx), b0, b1);
        const float4 tot0 = dv_ordered_sum3_f4(rank, m0, a0, b0);
        const float4 tot1 = dv_ordered_sum3_f4(rank, m1, a1, b1);
        dv_pp_gr_norm_row(row, tid, tot0, tot1, r_io, prev_inject, w_norm, gr_xn,
                          rms_eps, qx_u32, qx_scale, qx_sum, s_red, s_qsum);
    }

    __syncthreads();
    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ack[b][req_idx][lane].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ack[b][req_idx][lane].value, seq);
        ring->retire(stage, lane, op, seq, 0u);
    }
}

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_pp_wait_m_fo_only_fp16_kernel(int rank,
                                     float* __restrict__ fo_out,
                                     int rows,
                                     PpView view,
                                     PpRing* __restrict__ ring,
                                     int stage,
                                     int req_idx,
                                     uint64_t timeout_ticks) {
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const Step op = req_idx == 0 ? Step::kWait0 : Step::kWait1;

    __shared__ uint32_t s_ticket;
    if (tid == 0) {
        uint32_t seq = ring->begin(stage, lane, op);
        if (seq != 0u) {
            const int b = bank_of(seq);
            const uint32_t err = dv_await_pair(&view.in_a->flags.ready[b][req_idx][lane],
                                               &view.in_b->flags.ready[b][req_idx][lane],
                                               seq, timeout_ticks);
            if (err != 0u) {
                ring->retire(stage, lane, op, seq, err);
                seq = 0u;
            }
        }
        s_ticket = seq;
    }
    __syncthreads();
    const uint32_t seq = s_ticket;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int lo = pp_stripe_begin(lane);
    const int hi = pp_stripe_end(lane, rows);
    const uint4* src_m = reinterpret_cast<const uint4*>(view.mine->data_u32[b][req_idx]);
    const uint4* src_a = reinterpret_cast<const uint4*>(view.in_a->data_u32[b][req_idx]);
    const uint4* src_b = reinterpret_cast<const uint4*>(view.in_b->data_u32[b][req_idx]);
    float4* out4 = reinterpret_cast<float4*>(fo_out);

    for (int row = lo; row < hi; ++row) {
        const int idx = row * kThreads + tid;
        float4 m0, m1, a0, a1, b0, b1;
        dv_unpack_h8_to_f4x2(src_m[idx], m0, m1);
        dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(src_a + idx), a0, a1);
        dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(src_b + idx), b0, b1);
        out4[2 * idx] = dv_ordered_sum3_f4(rank, m0, a0, b0);
        out4[2 * idx + 1] = dv_ordered_sum3_f4(rank, m1, a1, b1);
    }

    __syncthreads();
    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ack[b][req_idx][lane].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ack[b][req_idx][lane].value, seq);
        ring->retire(stage, lane, op, seq, 0u);
    }
}

// ---------------------------------------------------------------------------
// Decode R4 Direct-VRAM Kernels:
//   (1) 0-extra-launch 1-step direct-VRAM control (4 x 256T)
//   (2) 30L GDN strict cross-slot A-Tik-Tok push_a / wait_a (2 x 256T)
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_r4_direct_single_fp16_kernel(int rank,
                                    float* __restrict__ buf_inout,
                                    R4View view,
                                    uint32_t* __restrict__ seq_arr,
                                    uint32_t* __restrict__ err_arr,
                                    uint64_t timeout_ticks) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_err;
    if (tid == 0) {
        uint32_t prev_err = err_arr[row];
        uint32_t seq = prev_err == 0u ? (seq_arr[row] + 1u) : 0u;
        uint32_t err = prev_err;
        if (seq != 0u) {
            const int b = bank_of(seq);
            err = dv_await_pair(&view.in_a->flags.ack[b][row],
                                &view.in_b->flags.ack[b][row],
                                prior_seq(seq), timeout_ticks);
            if (err != 0u) {
                err_arr[row] = err;
                seq = 0u;
            }
        }
        s_seq = seq;
        s_err = err;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int idx = row * kThreads + tid;
    float4* io4 = reinterpret_cast<float4*>(buf_inout);
    const float4 v0 = io4[2 * idx];
    const float4 v1 = io4[2 * idx + 1];
    const uint4 pk = dv_pack_f4x2_to_h8(v0, v1);

    uint4* m_slot = reinterpret_cast<uint4*>(view.mine->data_u32[b]) + row * kThreads;
    uint4* oa_slot = reinterpret_cast<uint4*>(view.out_a->data_u32[b]) + row * kThreads;
    uint4* ob_slot = reinterpret_cast<uint4*>(view.out_b->data_u32[b]) + row * kThreads;
    m_slot[tid] = pk;
    oa_slot[tid] = pk;
    ob_slot[tid] = pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ready[b][row].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ready[b][row].value, seq);
        const uint32_t err = dv_await_pair(&view.in_a->flags.ready[b][row],
                                           &view.in_b->flags.ready[b][row],
                                           seq, timeout_ticks);
        if (err != 0u) err_arr[row] = err;
        s_err = err;
    }
    __syncthreads();
    if (s_err != 0u) return;

    const uint4* ia_slot = reinterpret_cast<const uint4*>(view.in_a->data_u32[b]) + row * kThreads;
    const uint4* ib_slot = reinterpret_cast<const uint4*>(view.in_b->data_u32[b]) + row * kThreads;
    float4 m0, m1, a0, a1, b0, b1;
    dv_unpack_h8_to_f4x2(m_slot[tid], m0, m1);
    dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(ia_slot + tid), a0, a1);
    dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(ib_slot + tid), b0, b1);
    io4[2 * idx] = dv_ordered_sum3_f4(rank, m0, a0, b0);
    io4[2 * idx + 1] = dv_ordered_sum3_f4(rank, m1, a1, b1);

    __syncthreads();
    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ack[b][row].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ack[b][row].value, seq);
        seq_arr[row] = seq;
    }
}

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_r4_push_a_fp16_kernel(int rank,
                             const float* __restrict__ ao_in,
                             R4View view,
                             R4Ring* __restrict__ ring,
                             int stage,
                             int slot_idx,
                             uint64_t timeout_ticks) {
    (void)rank;
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = slot_idx * kR4SlotRows + lane;
    const Step op = slot_idx == 0 ? Step::kPush0 : Step::kPush1;

    __shared__ uint32_t s_ticket;
    if (tid == 0) {
        uint32_t seq = ring->begin(stage, lane, op);
        if (seq != 0u) {
            const int b = bank_of(seq);
            const uint32_t err = dv_await_pair(&view.in_a->flags.ack[b][row],
                                               &view.in_b->flags.ack[b][row],
                                               prior_seq(seq), timeout_ticks);
            if (err != 0u) {
                ring->retire(stage, lane, op, seq, err);
                seq = 0u;
            }
        }
        s_ticket = seq;
    }
    __syncthreads();
    const uint32_t seq = s_ticket;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int idx = row * kThreads + tid;
    const float4* ao4 = reinterpret_cast<const float4*>(ao_in);
    const uint4 pk = dv_pack_f4x2_to_h8(ao4[2 * idx], ao4[2 * idx + 1]);

    uint4* m_slot = reinterpret_cast<uint4*>(view.mine->data_u32[b]) + row * kThreads;
    uint4* oa_slot = reinterpret_cast<uint4*>(view.out_a->data_u32[b]) + row * kThreads;
    uint4* ob_slot = reinterpret_cast<uint4*>(view.out_b->data_u32[b]) + row * kThreads;
    m_slot[tid] = pk;
    oa_slot[tid] = pk;
    ob_slot[tid] = pk;
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ready[b][row].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ready[b][row].value, seq);
        ring->retire(stage, lane, op, seq, 0u);
    }
}

extern "C" __global__ void __launch_bounds__(kThreads)
tp3_dv_r4_wait_a_fp16_kernel(int rank,
                             float* __restrict__ ao_out,
                             R4View view,
                             R4Ring* __restrict__ ring,
                             int stage,
                             int slot_idx,
                             uint64_t timeout_ticks) {
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = slot_idx * kR4SlotRows + lane;
    const Step op = slot_idx == 0 ? Step::kWait0 : Step::kWait1;

    __shared__ uint32_t s_ticket;
    if (tid == 0) {
        uint32_t seq = ring->begin(stage, lane, op);
        if (seq != 0u) {
            const int b = bank_of(seq);
            const uint32_t err = dv_await_pair(&view.in_a->flags.ready[b][row],
                                               &view.in_b->flags.ready[b][row],
                                               seq, timeout_ticks);
            if (err != 0u) {
                ring->retire(stage, lane, op, seq, err);
                seq = 0u;
            }
        }
        s_ticket = seq;
    }
    __syncthreads();
    const uint32_t seq = s_ticket;
    if (seq == 0u) return;

    const int b = bank_of(seq);
    const int idx = row * kThreads + tid;
    const uint4* m_slot = reinterpret_cast<const uint4*>(view.mine->data_u32[b]) + row * kThreads;
    const uint4* ia_slot = reinterpret_cast<const uint4*>(view.in_a->data_u32[b]) + row * kThreads;
    const uint4* ib_slot = reinterpret_cast<const uint4*>(view.in_b->data_u32[b]) + row * kThreads;
    float4 m0, m1, a0, a1, b0, b1;
    dv_unpack_h8_to_f4x2(m_slot[tid], m0, m1);
    dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(ia_slot + tid), a0, a1);
    dv_unpack_h8_to_f4x2(dv_ld_uncached_u4(ib_slot + tid), b0, b1);

    float4* out4 = reinterpret_cast<float4*>(ao_out);
    out4[2 * idx] = dv_ordered_sum3_f4(rank, m0, a0, b0);
    out4[2 * idx + 1] = dv_ordered_sum3_f4(rank, m1, a1, b1);

    __syncthreads();
    if (tid == 0) {
        dv_store_flag_rel(&view.out_a->flags.ack[b][row].value, seq);
        dv_store_flag_rel(&view.out_b->flags.ack[b][row].value, seq);
        ring->retire(stage, lane, op, seq, 0u);
    }
}

// ---------------------------------------------------------------------------
// Host Runtime: Strict P2P (No Silent Fallback, Borrowed Edges Preserved)
// ---------------------------------------------------------------------------

struct DirectVramRuntime {
    bool initialized = false;
    PeerEdgeState peers{};
    PpMailboxLayout* pp_box[kWorld][kWorld]{};   // [dst][src]
    PpRing* pp_ring[kWorld]{};
    R4MailboxLayout* r4_box[2][kWorld][kWorld]{};  // [domain: 0=A, 1=M][dst][src]
    R4Ring* r4_ring[2][kWorld]{};
    uint32_t* r4_single_seq[2][kWorld]{};
    uint32_t* r4_single_err[2][kWorld]{};
};

namespace {

DirectVramRuntime& dv_rt() noexcept {
    static DirectVramRuntime rt;
    return rt;
}

bool verify_device_alloc(int dev, void* ptr, size_t min_bytes) noexcept {
    if (!ptr) return false;
    hipPointerAttribute_t attr{};
    if (hipPointerGetAttributes(&attr, ptr) != hipSuccess) return false;
    hipDeviceptr_t base{};
    size_t range_bytes = 0;
    if (hipMemGetAddressRange(&base, &range_bytes, reinterpret_cast<hipDeviceptr_t>(ptr)) != hipSuccess) {
        return false;
    }
    return attr.type == hipMemoryTypeDevice && !attr.isManaged && attr.device == dev &&
           attr.devicePointer == ptr && reinterpret_cast<uintptr_t>(ptr) == reinterpret_cast<uintptr_t>(base) &&
           range_bytes >= min_bytes;
}

template <typename T>
bool alloc_uncached_zeroed(int dev, T** out) noexcept {
    *out = nullptr;
    if (hipSetDevice(dev) != hipSuccess) return false;
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, sizeof(T), hipDeviceMallocUncached) != hipSuccess || !p) {
        (void)hipGetLastError();
        return false;
    }
    if (!verify_device_alloc(dev, p, sizeof(T)) || hipMemset(p, 0, sizeof(T)) != hipSuccess) {
        (void)hipFree(p);
        (void)hipGetLastError();
        return false;
    }
    *out = static_cast<T*>(p);
    return true;
}

}  // namespace

void direct_vram_teardown() noexcept {
    DirectVramRuntime& rt = dv_rt();
    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);

    for (int dst = 0; dst < kWorld; ++dst) {
        if (hipSetDevice(dst) != hipSuccess) continue;
        for (int src = 0; src < kWorld; ++src) {
            if (rt.pp_box[dst][src]) {
                (void)hipFree(rt.pp_box[dst][src]);
                rt.pp_box[dst][src] = nullptr;
            }
            for (int dom = 0; dom < 2; ++dom) {
                if (rt.r4_box[dom][dst][src]) {
                    (void)hipFree(rt.r4_box[dom][dst][src]);
                    rt.r4_box[dom][dst][src] = nullptr;
                }
            }
        }
        if (rt.pp_ring[dst]) {
            (void)hipFree(rt.pp_ring[dst]);
            rt.pp_ring[dst] = nullptr;
        }
        for (int dom = 0; dom < 2; ++dom) {
            if (rt.r4_ring[dom][dst]) {
                (void)hipFree(rt.r4_ring[dom][dst]);
                rt.r4_ring[dom][dst] = nullptr;
            }
            if (rt.r4_single_seq[dom][dst]) {
                (void)hipFree(rt.r4_single_seq[dom][dst]);
                rt.r4_single_seq[dom][dst] = nullptr;
            }
            if (rt.r4_single_err[dom][dst]) {
                (void)hipFree(rt.r4_single_err[dom][dst]);
                rt.r4_single_err[dom][dst] = nullptr;
            }
        }
    }

    bool disable_mask[kWorld][kWorld]{};
    (void)collect_teardown_disable_edges(rt.peers, disable_mask);
    for (int src = 0; src < kWorld; ++src) {
        if (hipSetDevice(src) != hipSuccess) continue;
        for (int dst = 0; dst < kWorld; ++dst) {
            if (disable_mask[src][dst]) {
                (void)hipDeviceDisablePeerAccess(dst);
            }
        }
    }
    (void)hipGetLastError();
    rt.peers = PeerEdgeState{};
    rt.initialized = false;
    if (have_prev) (void)hipSetDevice(prev_dev);
}

bool direct_vram_init_strict() noexcept {
    if (!any_direct_mode_enabled_from_env()) return false;
    DirectVramRuntime& rt = dv_rt();
    if (rt.initialized) return true;

    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);

    int can_access[kWorld][kWorld]{};
    PeerEnableOutcome outcomes[kWorld][kWorld]{};
    for (int src = 0; src < kWorld; ++src) {
        for (int dst = 0; dst < kWorld; ++dst) {
            outcomes[src][dst] = PeerEnableOutcome::kFailed;
            if (src == dst) continue;
            int can = 0;
            if (hipDeviceCanAccessPeer(&can, src, dst) == hipSuccess) {
                can_access[src][dst] = can;
            } else {
                (void)hipGetLastError();
                can_access[src][dst] = 0;
            }
        }
    }
    for (int src = 0; src < kWorld; ++src) {
        if (hipSetDevice(src) != hipSuccess) {
            (void)hipGetLastError();
            break;
        }
        for (int dst = 0; dst < kWorld; ++dst) {
            if (src == dst || can_access[src][dst] != 1) continue;
            const hipError_t pe = hipDeviceEnablePeerAccess(dst, 0);
            if (pe == hipSuccess) {
                outcomes[src][dst] = PeerEnableOutcome::kEnabledNow;
            } else if (pe == hipErrorPeerAccessAlreadyEnabled) {
                (void)hipGetLastError();
                outcomes[src][dst] = PeerEnableOutcome::kAlreadyEnabled;
            } else {
                (void)hipGetLastError();
                outcomes[src][dst] = PeerEnableOutcome::kFailed;
            }
        }
    }

    if (!init_peer_edges_strict(can_access, outcomes, rt.peers)) {
        std::fprintf(stderr,
                     "[herd-tp3-dv] ERROR: strict P2P peer-mesh check failed; "
                     "refusing silent Coherent-Host fallback\n");
        direct_vram_teardown();
        if (have_prev) (void)hipSetDevice(prev_dev);
        return false;
    }

    bool alloc_ok = true;
    const bool need_pp = (pp_direct_mode_from_env() != PpDirectMode::kOff);
    const bool need_r4 = (r4_direct_mode_from_env() != R4DirectMode::kOff);

    for (int dst = 0; dst < kWorld && alloc_ok; ++dst) {
        if (need_pp) {
            alloc_ok = alloc_uncached_zeroed(dst, &rt.pp_ring[dst]);
            for (int src = 0; src < kWorld && alloc_ok; ++src) {
                alloc_ok = alloc_uncached_zeroed(dst, &rt.pp_box[dst][src]);
            }
        }
        if (need_r4 && alloc_ok) {
            for (int dom = 0; dom < 2 && alloc_ok; ++dom) {
                alloc_ok = alloc_uncached_zeroed(dst, &rt.r4_ring[dom][dst]);
                if (alloc_ok) {
                    void* ps = nullptr;
                    void* pe = nullptr;
                    if (hipSetDevice(dst) != hipSuccess ||
                        hipMalloc(&ps, size_t(kR4Rows) * sizeof(uint32_t)) != hipSuccess ||
                        hipMalloc(&pe, size_t(kR4Rows) * sizeof(uint32_t)) != hipSuccess ||
                        hipMemset(ps, 0, size_t(kR4Rows) * sizeof(uint32_t)) != hipSuccess ||
                        hipMemset(pe, 0, size_t(kR4Rows) * sizeof(uint32_t)) != hipSuccess) {
                        if (ps) (void)hipFree(ps);
                        if (pe) (void)hipFree(pe);
                        alloc_ok = false;
                    } else {
                        rt.r4_single_seq[dom][dst] = static_cast<uint32_t*>(ps);
                        rt.r4_single_err[dom][dst] = static_cast<uint32_t*>(pe);
                    }
                }
                for (int src = 0; src < kWorld && alloc_ok; ++src) {
                    alloc_ok = alloc_uncached_zeroed(dst, &rt.r4_box[dom][dst][src]);
                }
            }
        }
    }

    if (!alloc_ok) {
        std::fprintf(stderr,
                     "[herd-tp3-dv] ERROR: uncached direct-VRAM mailbox allocation failed; "
                     "refusing silent Coherent-Host fallback\n");
        direct_vram_teardown();
        if (have_prev) (void)hipSetDevice(prev_dev);
        return false;
    }

    rt.initialized = true;
    if (have_prev) (void)hipSetDevice(prev_dev);
    return true;
}

bool direct_vram_launch_pp_push_a(int rank, const float* ao_in, int rows,
                                  int stage, int req_idx, void* stream) noexcept {
    if (pp_direct_mode_from_env() != PpDirectMode::kAll80) return false;
    DirectVramRuntime& rt = dv_rt();
    if (!rt.initialized || rank < 0 || rank >= kWorld || !ao_in || !stream ||
        !pp_valid_rows(rows) || req_idx < 0 || req_idx > 1) {
        return false;
    }
    const int pa = (rank + 1) % kWorld;
    const int pb = (rank + 2) % kWorld;
    const PpView view{rt.pp_box[rank][rank], rt.pp_box[rank][pa], rt.pp_box[rank][pb],
                      rt.pp_box[pa][rank], rt.pp_box[pb][rank]};
    tp3_dv_pp_push_a_fp16_kernel<<<dim3(kPpStripes), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
        rank, ao_in, rows, view, rt.pp_ring[rank], stage, req_idx, kDefaultTimeoutTicks);
    return hipGetLastError() == hipSuccess;
}

bool direct_vram_launch_pp_wait_a_gr_norm(int rank, float* r_io, const float* prev_inject,
                                          const float* w_norm, float* gr_xn, int rows, float rms_eps,
                                          uint32_t* qx_u32, float* qx_scale, uint32_t* qx_sum,
                                          int stage, int req_idx, void* stream) noexcept {
    if (pp_direct_mode_from_env() != PpDirectMode::kAll80) return false;
    DirectVramRuntime& rt = dv_rt();
    if (!rt.initialized || rank < 0 || rank >= kWorld || !r_io || !prev_inject || !w_norm ||
        !gr_xn || !stream || !pp_valid_rows(rows) || req_idx < 0 || req_idx > 1) {
        return false;
    }
    const int pa = (rank + 1) % kWorld;
    const int pb = (rank + 2) % kWorld;
    const PpView view{rt.pp_box[rank][rank], rt.pp_box[rank][pa], rt.pp_box[rank][pb],
                      rt.pp_box[pa][rank], rt.pp_box[pb][rank]};
    tp3_dv_pp_wait_a_gr_norm_fp16_kernel<<<dim3(kPpStripes), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
        rank, r_io, prev_inject, w_norm, gr_xn, rows, rms_eps, qx_u32, qx_scale, qx_sum,
        view, rt.pp_ring[rank], stage, req_idx, kDefaultTimeoutTicks);
    return hipGetLastError() == hipSuccess;
}

bool direct_vram_launch_pp_push_m(int rank, const float* fo_in, const float* dx_in,
                                  const int32_t* ids_in, const float* wts_in, int n_used, int rows,
                                  int stage, int req_idx, void* stream) noexcept {
    if (pp_direct_mode_from_env() == PpDirectMode::kOff) return false;
    DirectVramRuntime& rt = dv_rt();
    if (!rt.initialized || rank < 0 || rank >= kWorld || !fo_in || !dx_in || !ids_in || !wts_in ||
        !stream || n_used < 1 || !pp_valid_rows(rows) || req_idx < 0 || req_idx > 1) {
        return false;
    }
    const int pa = (rank + 1) % kWorld;
    const int pb = (rank + 2) % kWorld;
    const PpView view{rt.pp_box[rank][rank], rt.pp_box[rank][pa], rt.pp_box[rank][pb],
                      rt.pp_box[pa][rank], rt.pp_box[pb][rank]};
    tp3_dv_pp_push_m_fp16_kernel<<<dim3(kPpStripes), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
        rank, fo_in, dx_in, ids_in, wts_in, n_used, rows, view, rt.pp_ring[rank],
        stage, req_idx, kDefaultTimeoutTicks);
    return hipGetLastError() == hipSuccess;
}

bool direct_vram_launch_pp_wait_m(int rank, int layer, float* fo_out, float* r_io,
                                  const float* prev_inject, const float* w_norm, float* gr_xn,
                                  int rows, float rms_eps,
                                  uint32_t* qx_u32, float* qx_scale, uint32_t* qx_sum,
                                  int stage, int req_idx, void* stream) noexcept {
    if (pp_direct_mode_from_env() == PpDirectMode::kOff) return false;
    DirectVramRuntime& rt = dv_rt();
    if (!rt.initialized || rank < 0 || rank >= kWorld || !stream || !pp_valid_rows(rows) ||
        req_idx < 0 || req_idx > 1) {
        return false;
    }
    const int pa = (rank + 1) % kWorld;
    const int pb = (rank + 2) % kWorld;
    const PpView view{rt.pp_box[rank][rank], rt.pp_box[rank][pa], rt.pp_box[rank][pb],
                      rt.pp_box[pa][rank], rt.pp_box[pb][rank]};
    if (pp_consumer_kind(ReductionDomain::kMoe, layer) == ConsumerKind::kFoOnly) {
        if (!fo_out) return false;
        tp3_dv_pp_wait_m_fo_only_fp16_kernel<<<dim3(kPpStripes), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
            rank, fo_out, rows, view, rt.pp_ring[rank], stage, req_idx, kDefaultTimeoutTicks);
    } else {
        if (!r_io || !prev_inject || !w_norm || !gr_xn) return false;
        tp3_dv_pp_wait_m_gr_norm_fp16_kernel<<<dim3(kPpStripes), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
            rank, r_io, prev_inject, w_norm, gr_xn, rows, rms_eps, qx_u32, qx_scale, qx_sum,
            view, rt.pp_ring[rank], stage, req_idx, kDefaultTimeoutTicks);
    }
    return hipGetLastError() == hipSuccess;
}

bool direct_vram_launch_r4_single(int rank, ReductionDomain domain, float* buf_inout, void* stream) noexcept {
    if (r4_direct_mode_from_env() == R4DirectMode::kOff) return false;
    DirectVramRuntime& rt = dv_rt();
    const int dom = domain == ReductionDomain::kAttn ? 0 : 1;
    if (!rt.initialized || rank < 0 || rank >= kWorld || !buf_inout || !stream) return false;
    const int pa = (rank + 1) % kWorld;
    const int pb = (rank + 2) % kWorld;
    const R4View view{rt.r4_box[dom][rank][rank], rt.r4_box[dom][rank][pa], rt.r4_box[dom][rank][pb],
                      rt.r4_box[dom][pa][rank], rt.r4_box[dom][pb][rank]};
    tp3_dv_r4_direct_single_fp16_kernel<<<dim3(kR4Rows), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
        rank, buf_inout, view, rt.r4_single_seq[dom][rank], rt.r4_single_err[dom][rank], kDefaultTimeoutTicks);
    return hipGetLastError() == hipSuccess;
}

bool direct_vram_launch_r4_push_a(int rank, const float* ao_in, int stage, int slot_idx, void* stream) noexcept {
    if (r4_direct_mode_from_env() != R4DirectMode::kM38AndGdnSplitAAndQsaDirect) return false;
    DirectVramRuntime& rt = dv_rt();
    if (!rt.initialized || rank < 0 || rank >= kWorld || !ao_in || !stream ||
        slot_idx < 0 || slot_idx > 1) {
        return false;
    }
    const int pa = (rank + 1) % kWorld;
    const int pb = (rank + 2) % kWorld;
    const R4View view{rt.r4_box[0][rank][rank], rt.r4_box[0][rank][pa], rt.r4_box[0][rank][pb],
                      rt.r4_box[0][pa][rank], rt.r4_box[0][pb][rank]};
    tp3_dv_r4_push_a_fp16_kernel<<<dim3(kR4Lanes), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
        rank, ao_in, view, rt.r4_ring[0][rank], stage, slot_idx, kDefaultTimeoutTicks);
    return hipGetLastError() == hipSuccess;
}

bool direct_vram_launch_r4_wait_a(int rank, float* ao_out, int stage, int slot_idx, void* stream) noexcept {
    if (r4_direct_mode_from_env() != R4DirectMode::kM38AndGdnSplitAAndQsaDirect) return false;
    DirectVramRuntime& rt = dv_rt();
    if (!rt.initialized || rank < 0 || rank >= kWorld || !ao_out || !stream ||
        slot_idx < 0 || slot_idx > 1) {
        return false;
    }
    const int pa = (rank + 1) % kWorld;
    const int pb = (rank + 2) % kWorld;
    const R4View view{rt.r4_box[0][rank][rank], rt.r4_box[0][rank][pa], rt.r4_box[0][rank][pb],
                      rt.r4_box[0][pa][rank], rt.r4_box[0][pb][rank]};
    tp3_dv_r4_wait_a_fp16_kernel<<<dim3(kR4Lanes), dim3(kThreads), 0, static_cast<hipStream_t>(stream)>>>(
        rank, ao_out, view, rt.r4_ring[0][rank], stage, slot_idx, kDefaultTimeoutTicks);
    return hipGetLastError() == hipSuccess;
}

}  // namespace herd::grouped_moe::tp3_dv
