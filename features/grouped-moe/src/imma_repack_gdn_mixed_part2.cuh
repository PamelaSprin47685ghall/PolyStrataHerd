__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048(u4_3, b3, sc3, ws3, y3, no3, os3, blk, sx, x_scale, x_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048(u4_3, b3, sc3, ws3, y3, no3, os3, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb3) < nb4) {
        exec_c64_fw256_tile_2048(u4_4, b4, sc4, ws4, y4, no4, os4, blk, sx, x_scale, x_sum);
    }
}

// Wave L1A: 32-CTA SK8 (n_b8 = (n_expert + 7) >> 3; 32 CTAs = 1.00 full wave for 256 experts!)
// 256T inline-quant Router + piggybacked sh_gate_inp on CTA 0 + 2-deep software prefetch for rows==1, n_in==2048.
// Eliminates the 17th-CTA tail wave and saturates all 32 MPs while writing CompactX(xn_) from blk==0!
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_r1_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    // Piggyback the 1-row sh_gate dot product onto CTA 0 so total grid is strictly n_b8 = (n_expert + 7) >> 3.
    if (blk == 0) {
        float sg_acc = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        if constexpr (SHGATE_BF16) {
            // 256 threads x 8 BF16 (1 uint4) = 2048 elements in 1 coalesced step!
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            sg_acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, sg_acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 w0 = w4[tid], w1 = w4[256 + tid];
            const float4 a0 = x4[tid], a1 = x4[256 + tid];
            sg_acc = fmaf(w0.x, a0.x, sg_acc); sg_acc = fmaf(w0.y, a0.y, sg_acc);
            sg_acc = fmaf(w0.z, a0.z, sg_acc); sg_acc = fmaf(w0.w, a0.w, sg_acc);
            sg_acc = fmaf(w1.x, a1.x, sg_acc); sg_acc = fmaf(w1.y, a1.y, sg_acc);
            sg_acc = fmaf(w1.z, a1.z, sg_acc); sg_acc = fmaf(w1.w, a1.w, sg_acc);
        }
        __shared__ float sf[8];
        const float tot = imma_block_sum_f_256_shfl(sg_acc, sf);
        if (tid == 0) sg_out[0] = tot;
        __syncthreads();
    }

    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sx, x_scale, x_sum);

    if (blk == 0 && xn_u32_out) {
        xn_u32_out[tid] = sx[tid];
        xn_u32_out[256 + tid] = sx[256 + tid];
        if (tid == 0) {
            xn_sc_out[0] = x_scale;
            xn_su_out[0] = x_sum;
        }
    }

    // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t* xp = sx + kt * 16 + k4;
        acc = __dp4a(wv.x, xp[0],  acc);
        acc = __dp4a(wv.y, xp[4],  acc);
        acc = __dp4a(wv.z, xp[8],  acc);
        acc = __dp4a(wv.w, xp[12], acc);
        wv = wv_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __shared__ unsigned int sr[64];
    if (k4 == 0) sr[k_sub * 8 + (lane32 >> 2)] = acc;
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const uint32_t dot_u = sr[tid] + sr[8 + tid] + sr[16 + tid] + sr[24 + tid]
                                 + sr[32 + tid] + sr[40 + tid] + sr[48 + tid] + sr[56 + tid];
            const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u);
            rl_out[mr] = float(d) * (w_scales[mr] * router_scale * x_scale);
        }
    }
}

// Wave K + Wave M2 (O-20a) + Wave M4-F2 (reg48 & SMEM union <= 2,112 B):
// 64-CTA BALANCED FULL-WAVE (32 SK8 2-deep Router [with sh_gate piggybacked on CTA 0]
// + 32 U4 SK4 2-deep Shared_Gate+Up+SwiGLU = 16 rows/CTA) 256T inline-quant fused kernel for rows == 1, n_in == 2048,
// sh_n_ff == 512. Strictly 64 CTAs = 2.00 full waves on 32-MP MTT S80, AND shrinks downstream MoE_GU from 144 CTAs
// to 128 CTAs (4.0 full waves). Single __shared__ union (2,048 B + 64 B helper = 2,112 B <= 3 KiB S80 cliff) +
// pre-offset wgp/wup/xp pointers + fixed 4-step loop + epilogue coord re-derivation -> <= 48 VGPR, 0 B LMEM, 0 atomic.
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_shgu_inline_r1_kernel(const uint4* __restrict__ w64,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const void* __restrict__ w_shgate,
                                            const uint8_t* __restrict__ sh_gate_base,
                                            size_t sh_g_sc_off, size_t sh_g_su_off,
                                            const uint8_t* __restrict__ sh_up_base,
                                            size_t sh_u_sc_off, size_t sh_u_su_off,
                                            const float* __restrict__ xn_f32,
                                            uint32_t* __restrict__ xn_u32_out,
                                            float* __restrict__ xn_sc_out,
                                            uint32_t* __restrict__ xn_su_out,
                                            float* __restrict__ rl_out,
                                            float* __restrict__ sg_out,
                                            float* __restrict__ sh_h_out,
                                            uint32_t* __restrict__ moe_slot_bar,
                                            float router_scale, float sh_g_scale, float sh_u_scale,
                                            float sh_clamp, int n_expert) {
    __shared__ union {
        uint32_t sx[512];
        float sf[8];
        unsigned int sr[64];
        struct {
            unsigned int sp_g[64];
            unsigned int sp_u[64];
        } sp;
    } sm;

    const int blk = int(blockIdx.x);
    const int n_b8 = (n_expert + 7) >> 3; // 32 CTAs for n_expert == 256
    const int tid = int(threadIdx.x);

    // Piggyback the 1-row sh_gate dot product onto CTA 0 (~0.3 us, 256 threads x 8 FMA) so total grid is
    // strictly 64 CTAs (32 SK8 Router + 32 SK4 Shared_GU = 2.00 full waves on 32-MP MTT S80!).
    if (blk == 0) {
        float acc = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            {
                const float4 w0 = w4[tid], a0 = x4[tid];
                acc = fmaf(w0.x, a0.x, acc); acc = fmaf(w0.y, a0.y, acc);
                acc = fmaf(w0.z, a0.z, acc); acc = fmaf(w0.w, a0.w, acc);
            }
            {
                const float4 w1 = w4[256 + tid], a1 = x4[256 + tid];
                acc = fmaf(w1.x, a1.x, acc); acc = fmaf(w1.y, a1.y, acc);
                acc = fmaf(w1.z, a1.z, acc); acc = fmaf(w1.w, a1.w, acc);
            }
        }
        const float tot = imma_block_sum_f_256_shfl(acc, sm.sf);
        if (tid == 0) sg_out[0] = tot;
        // Convergent WAR barrier: sf -> sx role transition in sm union!
        __syncthreads();
    }

    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sm.sx, x_scale, x_sum);

    if (blk < n_b8) {
        if (blk == 0 && xn_u32_out) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = sm.sx[256 + tid];
            if (tid == 0) {
                xn_sc_out[0] = x_scale;
                xn_su_out[0] = x_sum;
            }
        }
        if (blk == 0 && moe_slot_bar && tid < 16) {
            moe_slot_bar[tid * 16] = 0u;
        }
        // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
        const int b64 = blk >> 3;
        const int sub16 = (blk >> 1) & 3;
        const int sub8 = blk & 1;
        const int lane32 = tid & 31;
        const int k_sub = tid >> 5;
        const int k4 = tid & 3;
        const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
        unsigned int acc = 0u;
        uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
        for (int kt = k_sub; kt < 32; kt += 8) {
            const uint4 wv_nxt = (kt + 8 < 32)
                ? wp[size_t(kt + 8) * 256u]
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp = sm.sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
            wv = wv_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sr!
        __syncthreads();
        if (k4 == 0) sm.sr[k_sub * 8 + (lane32 >> 2)] = acc;
        __syncthreads();
        if (tid < 8) {
            const int mr = blk * 8 + tid;
            if (mr < n_expert) {
                const uint32_t dot_u = sm.sr[tid] + sm.sr[8 + tid] + sm.sr[16 + tid] + sm.sr[24 + tid]
                                     + sm.sr[32 + tid] + sm.sr[40 + tid] + sm.sr[48 + tid] + sm.sr[56 + tid];
                const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u);
                rl_out[mr] = float(d) * (w_scales[mr] * router_scale * x_scale);
            }
        }
        return;
    }

    // Shared Expert Gate + Up + SwiGLU (32 CTAs x 16 rows/CTA = 512 rows, Contig64 U4 SK4 + 0-VGPR ping-pong 2-deep!)
    // Pre-offset wgp/wup/xp pointers eliminate live w_base/o/kt_beg/kt_end across the 4-tile K-loop (<= 48 VGPR!).
    const uint4* wgp;
    const uint4* wup;
    const uint32_t* xp;
    {
        const int b16 = blk - n_b8; // 0..31
        if (b16 >= 32) return;
        const int k_sub = tid >> 6;         // 0..3 (Split-K=4: 4 tiles each out of 16)
        const int lane64 = tid & 63;        // 16 rows x 4 k4
        const size_t w_off = (size_t(b16 >> 2) * 16u + size_t(k_sub) * 4u) * 256u
                           + size_t(b16 & 3) * 64u + size_t(lane64);
        wgp = reinterpret_cast<const uint4*>(sh_gate_base) + w_off;
        wup = reinterpret_cast<const uint4*>(sh_up_base) + w_off;
        xp = sm.sx + k_sub * 128 + (lane64 & 3);
    }

    unsigned int ag = 0u, au = 0u;
    uint4 g = wgp[0];
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const uint4 u = wup[0];
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
        wup += 256u;
        xp += 32;
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sp!
    __syncthreads();
    {
        const int ep_k_sub = int(threadIdx.x >> 6);
        const int ep_lane64 = int(threadIdx.x & 63);
        if ((ep_lane64 & 3) == 0) {
            sm.sp.sp_g[ep_k_sub * 16 + (ep_lane64 >> 2)] = ag;
            sm.sp.sp_u[ep_k_sub * 16 + (ep_lane64 >> 2)] = au;
        }
    }
    __syncthreads();
    if (int(threadIdx.x) < 16) {
        const int ep_t = int(threadIdx.x);
        const int ep_b16 = static_cast<int>(blockIdx.x - ((n_expert + 7) >> 3));
        const int row = ep_b16 * 16 + ep_t;
        const uint32_t dg = sm.sp.sp_g[ep_t] + sm.sp.sp_g[16 + ep_t]
                          + sm.sp.sp_g[32 + ep_t] + sm.sp.sp_g[48 + ep_t];
        const uint32_t du = sm.sp.sp_u[ep_t] + sm.sp.sp_u[16 + ep_t]
                          + sm.sp.sp_u[32 + ep_t] + sm.sp.sp_u[48 + ep_t];
        const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        float gv = float(sg_i) * (wg_sc[row] * sh_g_scale * x_scale);
        float uv = float(su_i) * (wu_sc[row] * sh_u_scale * x_scale);
        if (sh_clamp > 0.0f) {
            gv = fminf(gv, sh_clamp);
            uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp);
        }
        sh_h_out[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// Wave F4: Single-matrix inline 8 KiB FP32 quant + Full-Width 256T U8 decode for rows==1, n_in==2048
// (eliminates remaining 10x idx_k_proj + 1x ple fast_quant_compact_u8 launches!).
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_r1_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int logical_n_out, float out_scale) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);
    exec_c64_fw256_tile_2048(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                             int(blockIdx.x), sx, x_scale, x_sum);
}

// ============================================================================
// 2i. Wave F5: Multi-Row (R in {2, 4}) Inline-Quant Mixed U4+U8, Router+sh_gate,
//     & Single-Matrix U8 K=2048 Kernels (B=4/B=8 Roofline: 0 LMEM, 357/356 nodes!)
// ============================================================================
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_to_sx(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0,
                                float& xsc1, uint32_t& xsu1,
                                float& xsc2, uint32_t& xsu2,
                                float& xsc3, uint32_t& xsu3) {
    static_assert(R == 2 || R == 4);
    inline_quant_fp32_2048_to_sx(x, sx, xsc0, xsu0);
    __syncthreads();
    const int r1 = (1 < rows) ? 1 : 0;
    inline_quant_fp32_2048_to_sx(x + size_t(r1) * 2048u, sx + 512, xsc1, xsu1);
    if constexpr (R == 4) {
        __syncthreads();
        const int r2 = (2 < rows) ? 2 : 0;
        inline_quant_fp32_2048_to_sx(x + size_t(r2) * 2048u, sx + 1024, xsc2, xsu2);
        __syncthreads();
        const int r3 = (3 < rows) ? 3 : 0;
        inline_quant_fp32_2048_to_sx(x + size_t(r3) * 2048u, sx + 1536, xsc3, xsu3);
    }
    __syncthreads();
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                            float* y, int logical_n_out, float out_scale, int b64, int rows,
                            uint32_t* sx,
                            float xsc0, uint32_t xsu0, float xsc1, uint32_t xsu1,
                            float xsc2, uint32_t xsu2, float xsc3, uint32_t xsu3) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);             acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[512 + ko_off], acc1);       acc1 = __dp4a(hi, sx[512 + ko_off + 4], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(lo, sx[1024 + ko_off], acc2);  acc2 = __dp4a(hi, sx[1024 + ko_off + 4], acc2);
                acc3 = __dp4a(lo, sx[1536 + ko_off], acc3);  acc3 = __dp4a(hi, sx[1536 + ko_off + 4], acc3);
            }
        };
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32; // 2048 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;

            const uint32_t* xp0 = sx + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);

            const uint32_t* xp1 = sx + 512 + ko;
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);

            if constexpr (R == 4) {
                const uint32_t* xp2 = sx + 1024 + ko;
                acc2 = __dp4a(w_cur.x, xp2[0],  acc2); acc2 = __dp4a(w_cur.y, xp2[4],  acc2);
                acc2 = __dp4a(w_cur.z, xp2[8],  acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);

                const uint32_t* xp3 = sx + 1536 + ko;
                acc3 = __dp4a(w_cur.x, xp3[0],  acc3); acc3 = __dp4a(w_cur.y, xp3[4],  acc3);
                acc3 = __dp4a(w_cur.z, xp3[8],  acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
            }
            w_cur = w_nxt;
        }
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred reuse, 0 end barriers!).
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            // Wave M7-A: Sink w_sc/w_su metadata pointers into epilogue (zero K-loop live-range!).
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                int32_t sd;
                if (is_u4) {
                    sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                }
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if constexpr (R == 4) {
                if (2 < rows) emit(acc2, xsu2, xsc2, 2);
                if (3 < rows) emit(acc3, xsu3, xsc3, 3);
            }
        }
    }
}

// Wave M4-B + Wave M7-A: Zero-reload 2-Pass K-Half tile executor for R==2 using ONLY sx[512]
// (2,112 B total SMEM <= 3 KiB cliff!) + #pragma unroll 1 + per-word unpack + sunk epilogue -> <= 48 VGPR!
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r2_2pass(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q0_hi,
                                  float xsc1, uint32_t xsu1, uint32_t q1_hi) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);       acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[256 + ko_off], acc1); acc1 = __dp4a(hi, sx[256 + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 8; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = (kt - 8) * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
            w_cur = w_nxt;
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 16; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = (kt - 16) * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
        }
    }
}

// Wave M9-A2: Zero-reload 4-Pass K-Quarter quantizer for up to 4 rows using ONLY sx[512] (2,048 B)
// + rbuf (32 B) = 2,080 B static SMEM (ELF <= 2,612 B <= 3,072 B S80 4-Cluster SMEM cliff)!
// Bijective K-Quarter register staging (0 local stack arrays, 0 LMEM, 0-ULP exact):
//   Pass 0 (K[0..511]):    tid < 128 writes v_lo directly into sx[ri*128 + tid]
//   Pass 1 (K[512..1023]): tid >= 128 parks v_lo in q_a{ri}, swaps into sx[ri*128 + (tid-128)]
//   Pass 2 (K[1024..1535]):tid < 128 parks v_hi in q_a{ri}, swaps into sx[ri*128 + tid]
//   Pass 3 (K[1536..2047]):tid >= 128 parks v_hi in q_b{ri}, swaps into sx[ri*128 + (tid-128)]
__device__ __forceinline__ void
inline_quant_fp32_2048_r4_qtr0(const float* __restrict__ x, int rows, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    // Wave X7-A (CF-06b): Sole audited hot caller is 32-CTA contention-free router_shgate_inline_rN.
    // Replacing 9-barrier/row half_smem (36 barriers + 8x 4T serial trees!) with shfl_xor + double-buffered
    // s_wsum[16] drops 36 -> <=8 barriers (96 B SMEM <= 128 B; total R==4 SMEM <= 2,400 B << 3,072 B).
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16];

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            const float row_amax = imma_block_max_256_shfl(am, s_wmax);
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u;
            uint32_t v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                sx[ri * 128 + tid] = v_lo;
                r_qa = v_hi;
            } else {
                r_qa = v_lo;
                r_qb = v_hi;
            }
            r_su = imma_block_sum_u_256_shfl(lsum, s_wsum + ((ri & 1) << 3));
        } else if (tid < 128) {
            sx[ri * 128 + tid] = 0x80808080u;
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else              { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
    }
    if (rows < 4) __syncthreads(); // CTA-uniform RAW barrier for tail 0x80808080u fills when rows < 4.
}

// Wave M9-A2: Zero-reload 4-Pass K-Quarter tile executor for R==4 using ONLY sx[512]
// (2,080 B total SMEM <= 3 KiB S80 4-Cluster cliff!) + #pragma unroll 1 + per-word unpack
// + 2-deep prefetch + sunk epilogue -> 0 LMEM, 0-ULP exact!
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r4_4pass(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q_a0, uint32_t q_b0,
                                  float xsc1, uint32_t xsu1, uint32_t q_a1, uint32_t q_b1,
                                  float xsc2, uint32_t xsu2, uint32_t q_a2, uint32_t q_b2,
                                  float xsc3, uint32_t xsu3, uint32_t q_a3, uint32_t q_b3) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_a0;
                sx[1 * 128 + lt] = q_a1;
                sx[2 * 128 + lt] = q_a2;
                sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_a0;
                sx[1 * 128 + tid] = q_a1;
                sx[2 * 128 + tid] = q_a2;
                sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_b0;
                sx[1 * 128 + lt] = q_b1;
                sx[2 * 128 + lt] = q_b2;
                sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        constexpr int k_qtr = 4; // 512 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off],       acc0); acc0 = __dp4a(hi, sx[ko_off + 4],       acc0);
            acc1 = __dp4a(lo, sx[128 + ko_off], acc1); acc1 = __dp4a(hi, sx[128 + ko_off + 4], acc1);
            acc2 = __dp4a(lo, sx[256 + ko_off], acc2); acc2 = __dp4a(hi, sx[256 + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sx[384 + ko_off], acc3); acc3 = __dp4a(hi, sx[384 + ko_off + 4], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const int kt_nxt = p * k_qtr + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128)
                    ? wp[size_t(kt_nxt) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        constexpr int k64 = 32;  // 2048 / 64
        constexpr int k_qtr = 8; // 512 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[ko_off],       acc0);
            acc1 = __dp4a(ww, sx[128 + ko_off], acc1);
            acc2 = __dp4a(ww, sx[256 + ko_off], acc2);
            acc3 = __dp4a(ww, sx[384 + ko_off], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const int kt_nxt = p * k_qtr + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64)
                    ? wp[size_t(kt_nxt) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            // Sink w_sc/w_su metadata pointers into epilogue (zero K-loop live-range!).
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if (2 < rows) emit(acc2, xsu2, xsc2, 2);
            if (3 < rows) emit(acc3, xsu3, xsc3, 3);
        }
    }
}

// Wave X10-B2: 0-shuffle inline FP32(2048)->Compact-U8 quantizers & 2-Pass/4-Pass tile executors
// for 86-92 CTA mixed4/mixed5 kernels (eliminates CF-06 cluster mutex without touching legacy
// r2_half0/r4_qtr0 used by 32-CTA contention-free router_shgate_inline_rN; SMEM 2,080 B << 3 KiB).
__device__ __forceinline__ void
inline_quant_fp32_2048_0shfl_r2(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    uint32_t q0_lo = 0x80808080u, q1_lo = 0x80808080u;
    q0_hi = 0x80808080u; q1_hi = 0x80808080u;
    xsc0 = 0.0f; xsc1 = 0.0f;
    xsu0 = 2048u * 128u; xsu1 = 2048u * 128u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            sx[tid] = __float_as_uint(am);
            __syncthreads();
            if (tid < 8) {
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) m = fmaxf(m, __uint_as_float(sx[tid * 32 + j]));
                sx[256 + tid] = __float_as_uint(m);
            }
            __syncthreads();
            const float row_amax = fmaxf(
                fmaxf(fmaxf(__uint_as_float(sx[256]), __uint_as_float(sx[257])),
                      fmaxf(__uint_as_float(sx[258]), __uint_as_float(sx[259]))),
                fmaxf(fmaxf(__uint_as_float(sx[260]), __uint_as_float(sx[261])),
                      fmaxf(__uint_as_float(sx[262]), __uint_as_float(sx[263]))));
            const float r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                const float inv = 127.0f / row_amax;
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            sx[tid] = lsum;
            __syncthreads();
            if (tid < 8) {
                uint32_t su = 0u;
#pragma unroll
                for (int j = 0; j < 32; ++j) su += sx[tid * 32 + j];
                sx[256 + tid] = su;
            }
            __syncthreads();
            const uint32_t r_su = ((sx[256] + sx[257]) + (sx[258] + sx[259]))
                                + ((sx[260] + sx[261]) + (sx[262] + sx[263]));
            if (ri == 0) { xsc0 = r_sc; xsu0 = r_su; q0_lo = v_lo; q0_hi = v_hi; }
            else         { xsc1 = r_sc; xsu1 = r_su; q1_lo = v_lo; q1_hi = v_hi; }
            __syncthreads();
        }
    }
    sx[tid] = q0_lo;
    sx[256 + tid] = q1_lo;
    __syncthreads();
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_0shfl_r2(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q0_hi,
                                  float xsc1, uint32_t xsu1, uint32_t q1_hi) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);       acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[256 + ko_off], acc1); acc1 = __dp4a(hi, sx[256 + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 8; kt < k128; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = (kt - 8) * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(wv.x, xp0[0],  acc0); acc1 = __dp4a(wv.x, xp1[0],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.y, xp0[4],  acc0); acc1 = __dp4a(wv.y, xp1[4],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.z, xp0[8],  acc0); acc1 = __dp4a(wv.z, xp1[8],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.w, xp0[12], acc0); acc1 = __dp4a(wv.w, xp1[12], acc1);
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 16; kt < k64; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = (kt - 16) * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(wv.x, xp0[0],  acc0); acc1 = __dp4a(wv.x, xp1[0],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.y, xp0[4],  acc0); acc1 = __dp4a(wv.y, xp1[4],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.z, xp0[8],  acc0); acc1 = __dp4a(wv.z, xp1[8],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.w, xp0[12], acc0); acc1 = __dp4a(wv.w, xp1[12], acc1);
        }
    }

    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reduction.
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
        }
    }
}

__device__ __forceinline__ void
inline_quant_fp32_2048_0shfl_r4(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                                float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                                float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                                float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    uint32_t q0_0 = 0x80808080u, q1_0 = 0x80808080u, q2_0 = 0x80808080u, q3_0 = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 2048u * 128u, r_q0 = 0x80808080u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            sx[tid] = __float_as_uint(am);
            __syncthreads();
            if (tid < 8) {
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) m = fmaxf(m, __uint_as_float(sx[tid * 32 + j]));
                sx[256 + tid] = __float_as_uint(m);
            }
            __syncthreads();
            const float row_amax = fmaxf(
                fmaxf(fmaxf(__uint_as_float(sx[256]), __uint_as_float(sx[257])),
                      fmaxf(__uint_as_float(sx[258]), __uint_as_float(sx[259]))),
                fmaxf(fmaxf(__uint_as_float(sx[260]), __uint_as_float(sx[261])),
                      fmaxf(__uint_as_float(sx[262]), __uint_as_float(sx[263]))));
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                const float inv = 127.0f / row_amax;
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                r_q0 = v_lo;
                r_qa = v_hi;
            } else {
                r_qa = v_lo;
                r_qb = v_hi;
            }
            sx[tid] = lsum;
            __syncthreads();
            if (tid < 8) {
                uint32_t su = 0u;
#pragma unroll
                for (int j = 0; j < 32; ++j) su += sx[tid * 32 + j];
                sx[256 + tid] = su;
            }
            __syncthreads();
            r_su = ((sx[256] + sx[257]) + (sx[258] + sx[259]))
                 + ((sx[260] + sx[261]) + (sx[262] + sx[263]));
            __syncthreads();
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q0_0 = r_q0; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q1_0 = r_q0; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q2_0 = r_q0; q_a2 = r_qa; q_b2 = r_qb; }
        else              { xsc3 = r_sc; xsu3 = r_su; q3_0 = r_q0; q_a3 = r_qa; q_b3 = r_qb; }
    }
    if (tid < 128) {
        sx[0 * 128 + tid] = q0_0;
        sx[1 * 128 + tid] = q1_0;
        sx[2 * 128 + tid] = q2_0;
        sx[3 * 128 + tid] = q3_0;
    }
    __syncthreads();
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_0shfl_r4(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q_a0, uint32_t q_b0,
                                  float xsc1, uint32_t xsu1, uint32_t q_a1, uint32_t q_b1,
                                  float xsc2, uint32_t xsu2, uint32_t q_a2, uint32_t q_b2,
                                  float xsc3, uint32_t xsu3, uint32_t q_a3, uint32_t q_b3) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    auto swap_quarter = [&](int p) {
        __syncthreads();
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_a0; sx[1 * 128 + lt] = q_a1;
                sx[2 * 128 + lt] = q_a2; sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_a0; sx[1 * 128 + tid] = q_a1;
                sx[2 * 128 + tid] = q_a2; sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_b0; sx[1 * 128 + lt] = q_b1;
                sx[2 * 128 + lt] = q_b2; sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads();
    };

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_qtr = 4;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off],       acc0); acc0 = __dp4a(hi, sx[ko_off + 4],       acc0);
            acc1 = __dp4a(lo, sx[128 + ko_off], acc1); acc1 = __dp4a(hi, sx[128 + ko_off + 4], acc1);
            acc2 = __dp4a(lo, sx[256 + ko_off], acc2); acc2 = __dp4a(hi, sx[256 + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sx[384 + ko_off], acc3); acc3 = __dp4a(hi, sx[384 + ko_off + 4], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const uint4 wv = wp[size_t(p * k_qtr + kt) * 256u];
                const int ko = kt * 32 + k4;
                dp_word(wv.x, ko + 0);
                asm volatile("" ::: "memory");
                dp_word(wv.y, ko + 8);
                asm volatile("" ::: "memory");
                dp_word(wv.z, ko + 16);
                asm volatile("" ::: "memory");
                dp_word(wv.w, ko + 24);
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_qtr = 8;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[ko_off],       acc0);
            acc1 = __dp4a(ww, sx[128 + ko_off], acc1);
            acc2 = __dp4a(ww, sx[256 + ko_off], acc2);
            acc3 = __dp4a(ww, sx[384 + ko_off], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const uint4 wv = wp[size_t(p * k_qtr + kt) * 256u];
                const int ko = kt * 16 + k4;
                dp_u8_word(wv.x, ko + 0);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.y, ko + 4);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.z, ko + 8);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.w, ko + 12);
            }
            if (p < 3) swap_quarter(p);
        }
    }

    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sx);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if (2 < rows) emit(acc2, xsu2, xsc2, 2);
            if (3 < rows) emit(acc3, xsu3, xsc3, 3);
        }
    }
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                     float* y, int logical_n_out, float out_scale, int b64, int rows,
                                     uint32_t* sx,
                                     const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
#else
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
#endif
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    const int rem = min(R, rows - row_base);
    x_u32    += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums   += row_base;
    y        += size_t(row_base) * size_t(logical_n_out);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R17-C + R19-B2a2 + R20-2B (HIP-only): 1-pass LDS across R in {2, 4, 8, 16} (4/8/16/32 KiB, 0 swap barriers).
    constexpr int kStride = 512;
    constexpr int kPasses = 1;
#else
    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);
#endif

    auto load_chunk = [&](int p) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        (void)p;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const bool inb = (ri < rem);
            const uint32_t* src = inb ? (x_u32 + size_t(ri) * 512u) : nullptr;
            sx[ri * 512 + tid]       = inb ? src[tid]       : 0x80808080u;
            sx[ri * 512 + 256 + tid] = inb ? src[256 + tid] : 0x80808080u;
        }
#else
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sx[tid]       = (0 < rem) ? x_u32[size_t(off)]        : 0x80808080u;
            sx[256 + tid] = (1 < rem) ? x_u32[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 3 || R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * 128 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sx[(ri + 2) * 128 + wi] = (ri + 2 < rem) ? x_u32[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sx[ri * 64 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sx[(ri + 4) * 64 + wi] = (ri + 4 < rem) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
#endif
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses; // 4 for R=4, 2 for R=8 (MUSA); 16 for HIP 1-pass
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u4_1 = [&](int r, uint32_t lo, uint32_t hi, int ko_off) {
            acc[r] = __dp4a(lo, sx[r * kStride + ko_off],     acc[r]);
            acc[r] = __dp4a(hi, sx[r * kStride + ko_off + 4], acc[r]);
        };
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            if constexpr (R == 16) {
                // Wave R20-2B: 4-row scheduling slices keep R=16 <= 64 VGPR (0 spill) on gfx1030.
                auto dp_u4_4 = [&](int r0) {
                    dp_u4_1(r0 + 0, lo, hi, ko_off);
                    dp_u4_1(r0 + 1, lo, hi, ko_off);
                    dp_u4_1(r0 + 2, lo, hi, ko_off);
                    dp_u4_1(r0 + 3, lo, hi, ko_off);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                };
                dp_u4_4(0);
                dp_u4_4(4);
                dp_u4_4(8);
                dp_u4_4(12);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_u4_1(r, lo, hi, ko_off);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses; // 8 for R=4, 4 for R=8 (MUSA); 32 for HIP 1-pass
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_1 = [&](int r, uint32_t ww, int ko_off) {
            acc[r] = __dp4a(ww, sx[r * kStride + ko_off], acc[r]);
        };
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            if constexpr (R == 16) {
                auto dp_u8_4 = [&](int r0) {
                    dp_u8_1(r0 + 0, ww, ko_off);
                    dp_u8_1(r0 + 1, ww, ko_off);
                    dp_u8_1(r0 + 2, ww, ko_off);
                    dp_u8_1(r0 + 3, ww, ko_off);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                };
                dp_u8_4(0);
                dp_u8_4(4);
                dp_u8_4(8);
                dp_u8_4(12);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_u8_1(r, ww, ko_off);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

#if !defined(__HIP_DEVICE_COMPILE__)
    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reductions.
#endif
#pragma unroll
    for (int r = 0; r + 1 < R; r += 2) {
        imma_reduce4_u32_pair_smem(acc[r], acc[r + 1], sx);
    }
    if constexpr (R % 2 == 1) {
        imma_reduce4_u32_smem(acc[R - 1], sx);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, int r) {
                if (r < rem) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = is_u4
                        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                    y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[r]);
                }
            };
#pragma unroll
            for (int r = 0; r < R; ++r) emit(acc[r], r);
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone R=2 device helper consuming 16-way x_part_sums[rows][16] in epilogue
// (0-ULP, 0 extra main-loop VGPR, keeps consumer <= 44V without touching default exec_c64_fw256_tile_2048_prequant_rN).
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_pxsum_r2(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                           float* y, int logical_n_out, float out_scale, int b64, int rows,
                                           uint32_t* sx,
                                           const uint32_t* x_u32, const float* x_scales,
                                           const uint32_t* x_part_sums) {
    const int row_base = int(blockIdx.y) * 2;
    if (row_base >= rows) return;
    const int rem = min(2, rows - row_base);
    x_u32       += size_t(row_base) * 512u;
    x_scales    += row_base;
    x_part_sums += size_t(row_base) * 16u;
    y           += size_t(row_base) * size_t(logical_n_out);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    constexpr int kStride = 256;
    constexpr int kPasses = 2;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sx[tid]       = (0 < rem) ? x_u32[size_t(off)]        : 0x80808080u;
        sx[256 + tid] = (1 < rem) ? x_u32[512u + size_t(off)] : 0x80808080u;
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[0 * kStride + ko_off],     acc0);
            acc0 = __dp4a(hi, sx[0 * kStride + ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[1 * kStride + ko_off],     acc1);
            acc1 = __dp4a(hi, sx[1 * kStride + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sx[1 * kStride + ko_off], acc1);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

#if !defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);

    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, int r) {
                if (r < rem) {
                    uint32_t xsu = 0u;
                    const uint32_t* xp = x_part_sums + size_t(r) * 16u;
#pragma unroll
                    for (int i = 0; i < 16; ++i) xsu += xp[i];
                    const int32_t sd = is_u4
                        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                    y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[r]);
                }
            };
            emit(acc0, 0);
            emit(acc1, 1);
        }
    }
}

// Wave CDM-9C2: 193-CTA (nb_wqkv + 1) prequantized GDN wqkv_gate(U4) + beta_alpha(U8) + 0-ULP non-fmaf
// Wave CDM-9E (E1): Strict config switch for 193-CTA prequantized 2-row GDN O-07 fusion (<= 48 VGPR).
static inline bool imma_musa_gdn_prequant_r2_enabled() noexcept {
    return true;
}

// Wave CDM-10A-2: Strict config switch for 193-CTA inline 2-pass streaming 2048 FP32->U8 GDN conv_r2.
// Opt-in default-OFF ("0"): S80 A/B showed 193x redundant quant broadcast (-0.32% b2_288 / -0.18% b2_1280 vs 2-CTA prequant).
static inline bool imma_musa_gdn_inline_r2_enabled() noexcept {
    return false;
}

// Wave X10-B2: Fail-closed toggle for 192-CTA 0-shfl SFU inline-quant GDN conv kernels.
// 0 = off (prequant), 1 = R==2 only, 2 = R==2 and seqs4 R<=4 (seqs4 R>4 stays prequant); invalid aborts.
static inline int imma_musa_gdn_inline_0shfl_mode() noexcept {
    return 0;
}

// Wave X99: Fail-closed opt-in toggle for the partial-amax consumer-self-quant GDN conv R2 path.
// Default OFF: unset/""/"0" -> false, "1" -> true, any other value aborts (refuse to guess).
inline bool imma_musa_gdn_inline_pmax_r2_enabled() noexcept {
    return false;
}

// Wave X99: Fail-closed opt-in toggle for SMEM pre-reduction of 16-way x_part_sums in GDN R2.
// Default OFF: unset/""/"0" -> false, "1" -> true, any other value aborts (refuse to guess).
inline bool imma_musa_gdn_pxsum_smem_reduce_r2_enabled() noexcept {
    return false;
}

// Wave X112: Fail-closed opt-in toggle for T94 B3 GDN prequant_conv 1-pass 4KB union SMEM R2 path (0-ULP).
inline bool imma_musa_gdn_prequant_1pass_4k_r2_enabled() noexcept {
    return false;
}

// Wave X112: T94 B3 ba0 1-pass 4KB union SMEM R2 kernel (4 barriers, 25V, 0-ULP).
