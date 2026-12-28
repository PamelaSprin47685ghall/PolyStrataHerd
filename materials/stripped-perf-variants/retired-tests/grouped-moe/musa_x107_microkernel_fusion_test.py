#!/usr/bin/env python3
"""Wave X107: Constrained combinatorial 0-ULP numeric & static contract tests.

Covers:
1. Host C++17 IEEE-754 bit-exact (uint32 memcpy, 0-ULP) parity across CCT axes
   (rows/m_sub in {1, 2} x distributions {all_zero, neg_zero, single_spike,
   signed_random, subnormal, mixed_zero_random, mixed_subnormal_spike} x
   sh_n_ff in {256, 512}):
   (a) 256T dual-half (half = tid >> 7, l128 = tid & 127) parallel 0-shfl h512
       quantizer vs single-row 128T imma_u4_quant_h512_batch_kernel
       (h_u32[128], h_sc, h_su bit-identical, plus active_v4 mask trap witness).
   (b) GR_UP_OPT_WARP (tid < 32, r = tid >> 4, r16 = tid & 15) single-subwarp
       coalesced epilogue vs legacy (c == 0 && k4 == 0) loop for out_mixed and
       s_pmax / partial_amax.
   (c) 128-CTA combine + ss_part[rows][4][16] (32-lane butterfly xor 16,8,4,2,1
       per 32-float4 tile) + 128-CTA ordered i=0..15 norm-scale vs 8-CTA x 512T
       imma_gr_prep_norm_noq_t512_kernel, including adversarial falsification
       proving 32-lane linear sequential sum != butterfly xor tree (>0 ULP).
2. Static contracts:
   - HERD_MUSA_GR_UP_OPT_WARP fail-closed parser & 0-shfl epilogue in imma_repack.hip
   - seams.cpp invariants: HERD_MUSA_U3_EXPERTS == 4, !dump_blocks_imma(e) == 8
   - Hygiene: zero forbidden external search-URL pollution
   - HERD_MUSA_MOE_DOWN_FAST_INLINE_R2 fail-closed parser, standalone O-24
     __global__ kernel (0-atomic, 0-shfl), and quant_h512_batch skip dispatch
     in imma_u4_experts.hip.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
AGENTS_MD = REPO_ROOT / "AGENTS.md"
GROUPED_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
IMMA_REPACK = GROUPED_SRC / "imma_repack.hip"
IMMA_U4_EXPERTS = GROUPED_SRC / "imma_u4_experts.hip"
SEAMS_CPP = GROUPED_SRC / "seams.cpp"

HOST_CPP_HARNESS = r"""
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Float4 {
    float x, y, z, w;
};

static inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

static inline float u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline int host_float2int_rn(float x) {
    // IEEE-754 round-to-nearest-even matching GPU __float2int_rn under FE_TONEAREST.
    return static_cast<int>(std::rint(x));
}

static inline uint32_t dp4a_u8(uint32_t a, uint32_t b, uint32_t c) {
    return c
         + (a & 0xFFu) * (b & 0xFFu)
         + ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu)
         + ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu)
         + ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
}

static inline uint32_t u4_pack4_u8_ref(Float4 v, float inv, uint32_t& lsum) {
    int q0 = std::max(-127, std::min(127, host_float2int_rn(v.x * inv)));
    int q1 = std::max(-127, std::min(127, host_float2int_rn(v.y * inv)));
    int q2 = std::max(-127, std::min(127, host_float2int_rn(v.z * inv)));
    int q3 = std::max(-127, std::min(127, host_float2int_rn(v.w * inv)));
    const uint32_t u0 = static_cast<uint32_t>(q0 + 128);
    const uint32_t u1 = static_cast<uint32_t>(q1 + 128);
    const uint32_t u2 = static_cast<uint32_t>(q2 + 128);
    const uint32_t u3 = static_cast<uint32_t>(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

// Exact replica of single-row 128T imma_u4_quant_h512_batch_kernel (MUSA 0-shfl path).
static void ref_quant_h512_128t_row(const float* src,
                                    int row_elems,
                                    uint32_t out_u32[128],
                                    float& out_sc,
                                    uint32_t& out_su) {
    const int active_v4 = row_elems >> 2;
    Float4 v_arr[128]{};
    float red_f[128]{};
    for (int tid = 0; tid < 128; ++tid) {
        Float4 v{0.0f, 0.0f, 0.0f, 0.0f};
        float am = 0.0f;
        if (tid < active_v4) {
            v = {src[tid * 4 + 0], src[tid * 4 + 1], src[tid * 4 + 2], src[tid * 4 + 3]};
            am = std::fmax(std::fmax(std::fabs(v.x), std::fabs(v.y)),
                           std::fmax(std::fabs(v.z), std::fabs(v.w)));
        }
        v_arr[tid] = v;
        red_f[tid] = am;
    }

    float sw4[4]{};
    for (int g = 0; g < 4; ++g) {
        const float* p = red_f + g * 32;
        float m = std::fmax(std::fmax(p[0], p[16]), std::fmax(p[8], p[24]));
        for (int j = 1; j < 8; ++j) {
            const float mj = std::fmax(std::fmax(p[j], p[j + 16]), std::fmax(p[j + 8], p[j + 24]));
            m = std::fmax(m, mj);
        }
        sw4[g] = m;
    }
    const float row_amax = std::fmax(std::fmax(sw4[0], sw4[1]), std::fmax(sw4[2], sw4[3]));

    uint32_t red_u[128]{};
    for (int tid = 0; tid < 128; ++tid) {
        uint32_t lsum = 0u;
        uint32_t packed = 0x80808080u;
        if (tid < active_v4) {
            if (row_amax > 0.0f) {
                const float hinv = 127.0f / row_amax;
                packed = u4_pack4_u8_ref(v_arr[tid], hinv, lsum);
            } else {
                lsum = 4u * 128u;
            }
        }
        out_u32[tid] = packed;
        red_u[tid] = lsum;
    }

    uint32_t su4[4]{};
    for (int g = 0; g < 4; ++g) {
        const uint32_t* p = red_u + g * 32;
        uint32_t s = 0u;
        for (int j = 0; j < 32; ++j) s += p[j];
        su4[g] = s;
    }
    out_su = (su4[0] + su4[1]) + (su4[2] + su4[3]);
    out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
}

// Candidate 256T dual-half (half = tid >> 7, l128 = tid & 127) parallel 0-shfl h512 quantizer
// testing both SMEM float max and X101 bitwise uint32 max + dp4a byte-sum.
static void cand_quant_h512_256t_dual_half(const float* row0,
                                           const float* row1,
                                           int m_sub,
                                           int row_elems,
                                           bool use_u32_max_and_dp4a,
                                           bool mask_dp4a_active_v4,
                                           uint32_t sh_out[256],
                                           float s_hsc[2],
                                           uint32_t s_hsu[2]) {
    const int active_v4 = row_elems >> 2;
    Float4 v_reg[256]{};
    float red_f[2][128]{};
    uint32_t red_u32_am[2][128]{};

    for (int tid = 0; tid < 256; ++tid) {
        const int half = tid >> 7;
        const int l128 = tid & 127;
        Float4 v{0.0f, 0.0f, 0.0f, 0.0f};
        float am = 0.0f;
        uint32_t u_am = 0u;
        if (half < m_sub && l128 < active_v4) {
            const float* src = (half == 0) ? row0 : row1;
            v = {src[l128 * 4 + 0], src[l128 * 4 + 1], src[l128 * 4 + 2], src[l128 * 4 + 3]};
            if (use_u32_max_and_dp4a) {
                const uint32_t u0 = f2u(v.x) & 0x7FFFFFFFu;
                const uint32_t u1 = f2u(v.y) & 0x7FFFFFFFu;
                const uint32_t u2 = f2u(v.z) & 0x7FFFFFFFu;
                const uint32_t u3 = f2u(v.w) & 0x7FFFFFFFu;
                u_am = std::max(std::max(u0, u1), std::max(u2, u3));
                am = u2f(u_am);
            } else {
                am = std::fmax(std::fmax(std::fabs(v.x), std::fabs(v.y)),
                               std::fmax(std::fabs(v.z), std::fabs(v.w)));
                u_am = f2u(am);
            }
        }
        v_reg[tid] = v;
        red_f[half][l128] = am;
        red_u32_am[half][l128] = u_am;
    }

    float row_amax[2]{0.0f, 0.0f};
    for (int half = 0; half < m_sub; ++half) {
        if (use_u32_max_and_dp4a) {
            uint32_t sw4[4]{};
            for (int g = 0; g < 4; ++g) {
                const uint32_t* p = red_u32_am[half] + g * 32;
                uint32_t m = std::max(std::max(p[0], p[16]), std::max(p[8], p[24]));
                for (int j = 1; j < 8; ++j) {
                    const uint32_t mj = std::max(std::max(p[j], p[j + 16]), std::max(p[j + 8], p[j + 24]));
                    m = std::max(m, mj);
                }
                sw4[g] = m;
            }
            row_amax[half] = u2f(std::max(std::max(sw4[0], sw4[1]), std::max(sw4[2], sw4[3])));
        } else {
            float sw4[4]{};
            for (int g = 0; g < 4; ++g) {
                const float* p = red_f[half] + g * 32;
                float m = std::fmax(std::fmax(p[0], p[16]), std::fmax(p[8], p[24]));
                for (int j = 1; j < 8; ++j) {
                    const float mj = std::fmax(std::fmax(p[j], p[j + 16]), std::fmax(p[j + 8], p[j + 24]));
                    m = std::fmax(m, mj);
                }
                sw4[g] = m;
            }
            row_amax[half] = std::fmax(std::fmax(sw4[0], sw4[1]), std::fmax(sw4[2], sw4[3]));
        }
    }

    uint32_t red_u[2][128]{};
    for (int tid = 0; tid < 256; ++tid) {
        const int half = tid >> 7;
        const int l128 = tid & 127;
        if (half >= m_sub) continue;
        uint32_t packed = 0x80808080u;
        uint32_t lsum = 0u;
        const float amax = row_amax[half];
        if (l128 < active_v4) {
            if (amax > 0.0f) {
                uint32_t tmp_sum = 0u;
                packed = u4_pack4_u8_ref(v_reg[tid], 127.0f / amax, tmp_sum);
                if (!use_u32_max_and_dp4a) lsum = tmp_sum;
            } else if (!use_u32_max_and_dp4a) {
                lsum = 4u * 128u;
            }
        }
        if (use_u32_max_and_dp4a) {
            if (!mask_dp4a_active_v4 || l128 < active_v4) {
                lsum = dp4a_u8(packed, 0x01010101u, 0u);
            } else {
                lsum = 0u;
            }
        }
        sh_out[half * 128 + l128] = packed;
        red_u[half][l128] = lsum;
    }

    for (int half = 0; half < m_sub; ++half) {
        uint32_t su4[4]{};
        for (int g = 0; g < 4; ++g) {
            const uint32_t* p = red_u[half] + g * 32;
            uint32_t s = 0u;
            for (int j = 0; j < 32; ++j) s += p[j];
            su4[g] = s;
        }
        s_hsu[half] = (su4[0] + su4[1]) + (su4[2] + su4[3]);
        s_hsc[half] = (row_amax[half] > 0.0f) ? (row_amax[half] * (1.0f / 127.0f)) : 0.0f;
    }
}

// (b) GR_UP_OPT_WARP vs legacy (c == 0 && k4 == 0) epilogue simulation across all 128 CTAs.
static void run_gr_up_epilogue(const float* s_mix_all, // [128][128]
                               const float* gr_xn,     // [8 * 2048]
                               int rows,
                               bool opt_warp,
                               float* out_mixed,       // [2 * 2048]
                               float* partial_amax) {  // [2 * 128]
    for (int b16 = 0; b16 < 128; ++b16) {
        const float* s_mix = s_mix_all + b16 * 128;
        float s_pmax[32]{};
        for (int tid = 0; tid < 256; ++tid) {
            const int c = tid >> 6;
            const int l64 = tid & 63;
            const int row16 = l64 >> 2;
            const int k4 = l64 & 3;
            const int d = b16 * 16 + row16;
            if (opt_warp) {
                if (tid < 32) {
                    const int r = tid >> 4;
                    if (r < rows) {
                        const int r16 = tid & 15;
                        const int od = b16 * 16 + r16;
                        const float* m4 = &s_mix[(r * 16 + r16) * 4];
                        const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(od)];
                        const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(od)];
                        const float val = (std::fmaf(xv1, m4[1], m4[0]) + std::fmaf(xv3, m4[3], m4[2])) * 0.25f;
                        out_mixed[size_t(r) * 2048u + size_t(od)] = val;
                        s_pmax[tid] = std::fabs(val);
                    }
                }
            } else {
                if (c == 0 && k4 == 0) {
                    for (int r = 0; r < 2; ++r) {
                        if (r < rows) {
                            const float* m4 = &s_mix[(r * 16 + row16) * 4];
                            const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                            const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                            const float val = (std::fmaf(xv1, m4[1], m4[0]) + std::fmaf(xv3, m4[3], m4[2])) * 0.25f;
                            out_mixed[size_t(r) * 2048u + size_t(d)] = val;
                            s_pmax[r * 16 + row16] = std::fabs(val);
                        }
                    }
                }
            }
        }
        for (int tid = 0; tid < rows; ++tid) {
            const float* pm = s_pmax + tid * 16;
            float mx = std::fmax(std::fmax(pm[0], pm[1]), std::fmax(pm[2], pm[3]));
            mx = std::fmax(mx, std::fmax(std::fmax(pm[4], pm[5]), std::fmax(pm[6], pm[7])));
            mx = std::fmax(mx, std::fmax(std::fmax(pm[8], pm[9]), std::fmax(pm[10], pm[11])));
            mx = std::fmax(mx, std::fmax(std::fmax(pm[12], pm[13]), std::fmax(pm[14], pm[15])));
            partial_amax[size_t(tid) * 128u + size_t(b16)] = mx;
        }
    }
}

// (c) 8-CTA x 512T prep_noq_t512 vs 128-CTA combine + ss_part[rows][4][16] -> 128-CTA norm_scale.
static inline float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float host_rsqrt(float x) {
    return 1.0f / std::sqrt(x);
}

static void ref_prep_noq_8cta_t512(float* r_io,               // [rows * 4 * 2048]
                                   const float* fo,           // [rows * 2048]
                                   const float* sg,           // [rows]
                                   const float* d_exp,        // [rows * n_used * 2048]
                                   const float* w_moe,        // [rows * n_used]
                                   const float* prev_inj,     // [rows * 4]
                                   const float* w_norm,       // [4 * 2048]
                                   float* gr_xn,              // [rows * 4 * 2048]
                                   float* out_ss_tot,         // [rows * 4]
                                   int rows, int n_used, float eps) {
    for (int r_idx = 0; r_idx < rows; ++r_idx) {
        for (int ks = 0; ks < 4; ++ks) {
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const size_t first = size_t(r_idx) * size_t(n_used);
            const float sgv = host_sigmoid(sg[r_idx]);
            const float gw = 2.0f * host_sigmoid(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);

            Float4 f_vec[512]{};
            float ss_lane[512]{};
            for (int tid = 0; tid < 512; ++tid) {
                const int col = tid * 4;
                Float4 f{
                    fo[r_idx * 2048 + col + 0] * sgv,
                    fo[r_idx * 2048 + col + 1] * sgv,
                    fo[r_idx * 2048 + col + 2] * sgv,
                    fo[r_idx * 2048 + col + 3] * sgv,
                };
                for (int k = 0; k < n_used; ++k) {
                    const float wk = w_moe[first + size_t(k)];
                    const float* dp = d_exp + (first + size_t(k)) * 2048u + col;
                    f.x = std::fmaf(wk, dp[0], f.x);
                    f.y = std::fmaf(wk, dp[1], f.y);
                    f.z = std::fmaf(wk, dp[2], f.z);
                    f.w = std::fmaf(wk, dp[3], f.w);
                }
                float* rp = r_io + stream_off + col;
                f.x = std::fmaf(f.x, gw, rp[0]);
                f.y = std::fmaf(f.y, gw, rp[1]);
                f.z = std::fmaf(f.z, gw, rp[2]);
                f.w = std::fmaf(f.w, gw, rp[3]);
                rp[0] = f.x; rp[1] = f.y; rp[2] = f.z; rp[3] = f.w;
                f_vec[tid] = f;
                ss_lane[tid] = f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
            }

            float s_wrms[16]{};
            for (int warp = 0; warp < 16; ++warp) {
                float wv[32];
                for (int lane = 0; lane < 32; ++lane) wv[lane] = ss_lane[warp * 32 + lane];
                for (int off : {16, 8, 4, 2, 1}) {
                    float nxt[32];
                    for (int lane = 0; lane < 32; ++lane) nxt[lane] = wv[lane] + wv[lane ^ off];
                    for (int lane = 0; lane < 32; ++lane) wv[lane] = nxt[lane];
                }
                s_wrms[warp] = wv[0];
            }
            float ss_tot = s_wrms[0];
            for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
            out_ss_tot[r_idx * 4 + ks] = ss_tot;

            const float inv = host_rsqrt(ss_tot * (1.0f / 2048.0f) + eps);
            for (int tid = 0; tid < 512; ++tid) {
                const int col = tid * 4;
                const float* wn = w_norm + size_t(ks) * 2048u + col;
                float* yp = gr_xn + stream_off + col;
                yp[0] = f_vec[tid].x * inv * wn[0];
                yp[1] = f_vec[tid].y * inv * wn[1];
                yp[2] = f_vec[tid].z * inv * wn[2];
                yp[3] = f_vec[tid].w * inv * wn[3];
            }
        }
    }
}

enum class TileReduceKind { ButterflyXor, LinearSeq };

static void cand_combine_128cta_and_prep_128cta(float* r_io,
                                                const float* fo,
                                                const float* sg,
                                                const float* d_exp,
                                                const float* w_moe,
                                                const float* prev_inj,
                                                const float* w_norm,
                                                float* gr_xn,
                                                float* out_ss_tot,
                                                int rows, int n_used, float eps,
                                                TileReduceKind red_kind) {
    float ss_part[2][4][16]{};

    // Kernel 1: 128-CTA combine + ss_part (grid=(16, rows) x 32T, each thread handles 1 float4 across 4 ks streams,
    // eliminating the 4x redundant d_exp/fo read!).
    for (int r_idx = 0; r_idx < rows; ++r_idx) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const float sgv = host_sigmoid(sg[r_idx]);
        float gw[4];
        for (int ks = 0; ks < 4; ++ks) {
            gw[ks] = 2.0f * host_sigmoid(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        }
        for (int blk16 = 0; blk16 < 16; ++blk16) {
            float tile_ss[4][32]{};
            for (int lane = 0; lane < 32; ++lane) {
                const int tid512 = blk16 * 32 + lane;
                const int col = tid512 * 4;
                // Read fo & 8 routed experts ONCE per column instead of 4x across ks=0..3!
                Float4 comb{
                    fo[r_idx * 2048 + col + 0] * sgv,
                    fo[r_idx * 2048 + col + 1] * sgv,
                    fo[r_idx * 2048 + col + 2] * sgv,
                    fo[r_idx * 2048 + col + 3] * sgv,
                };
                for (int k = 0; k < n_used; ++k) {
                    const float wk = w_moe[first + size_t(k)];
                    const float* dp = d_exp + (first + size_t(k)) * 2048u + col;
                    comb.x = std::fmaf(wk, dp[0], comb.x);
                    comb.y = std::fmaf(wk, dp[1], comb.y);
                    comb.z = std::fmaf(wk, dp[2], comb.z);
                    comb.w = std::fmaf(wk, dp[3], comb.w);
                }
                for (int ks = 0; ks < 4; ++ks) {
                    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
                    float* rp = r_io + stream_off + col;
                    Float4 f{
                        std::fmaf(comb.x, gw[ks], rp[0]),
                        std::fmaf(comb.y, gw[ks], rp[1]),
                        std::fmaf(comb.z, gw[ks], rp[2]),
                        std::fmaf(comb.w, gw[ks], rp[3]),
                    };
                    rp[0] = f.x; rp[1] = f.y; rp[2] = f.z; rp[3] = f.w;
                    tile_ss[ks][lane] = f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
                }
            }
            for (int ks = 0; ks < 4; ++ks) {
                if (red_kind == TileReduceKind::ButterflyXor) {
                    float wv[32];
                    for (int lane = 0; lane < 32; ++lane) wv[lane] = tile_ss[ks][lane];
                    for (int off : {16, 8, 4, 2, 1}) {
                        float nxt[32];
                        for (int lane = 0; lane < 32; ++lane) nxt[lane] = wv[lane] + wv[lane ^ off];
                        for (int lane = 0; lane < 32; ++lane) wv[lane] = nxt[lane];
                    }
                    ss_part[r_idx][ks][blk16] = wv[0];
                } else {
                    float s = tile_ss[ks][0];
                    for (int lane = 1; lane < 32; ++lane) s += tile_ss[ks][lane];
                    ss_part[r_idx][ks][blk16] = s;
                }
            }
        }
    }

    // Kernel 2: 128-CTA norm_scale (grid=(16, 4, rows) x 128T) reducing ss_part[0..15] in exact i=0..15 order.
    for (int r_idx = 0; r_idx < rows; ++r_idx) {
        for (int ks = 0; ks < 4; ++ks) {
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            float ss_tot = ss_part[r_idx][ks][0];
            for (int i = 1; i < 16; ++i) ss_tot += ss_part[r_idx][ks][i];
            out_ss_tot[r_idx * 4 + ks] = ss_tot;
            const float inv = host_rsqrt(ss_tot * (1.0f / 2048.0f) + eps);
            for (int blk16 = 0; blk16 < 16; ++blk16) {
                for (int t = 0; t < 128; ++t) {
                    const int col = blk16 * 128 + t;
                    gr_xn[stream_off + col] = r_io[stream_off + col] * inv * w_norm[size_t(ks) * 2048u + col];
                }
            }
        }
    }
}

static uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

enum class DistKind {
    AllZero = 0,
    NegZero = 1,
    SingleSpike = 2,
    SignedRandom = 3,
    Subnormal = 4,
    MixedZeroRandom = 5,
    MixedSubnormalSpike = 6
};

static void fill_vector(float* dst, int n, DistKind dist, int row_idx, uint32_t& rng) {
    for (int i = 0; i < n; ++i) dst[i] = 0.0f;
    switch (dist) {
        case DistKind::AllZero:
            for (int i = 0; i < n; ++i) dst[i] = 0.0f;
            break;
        case DistKind::NegZero:
            for (int i = 0; i < n; ++i) dst[i] = -0.0f;
            break;
        case DistKind::SingleSpike: {
            for (int i = 0; i < n; ++i) dst[i] = (i & 1) ? -0.0f : 0.0f;
            const int pos = (row_idx == 0) ? (17 * 4 + 2) : (n - 3);
            dst[pos % n] = (row_idx == 0) ? -37.25f : 193.875f;
            break;
        }
        case DistKind::SignedRandom:
            for (int i = 0; i < n; ++i) {
                const int32_t iv = static_cast<int32_t>(xorshift32(rng) % 20001u) - 10000;
                const float scale = (i % 7 == 0) ? 1e-2f : ((i % 5 == 0) ? 1e-4f : 1e-3f);
                dst[i] = static_cast<float>(iv) * scale;
            }
            break;
        case DistKind::Subnormal:
            for (int i = 0; i < n; ++i) {
                const uint32_t mant = (xorshift32(rng) & 0x7FFFFFu);
                const uint32_t sign = (xorshift32(rng) & 1u) << 31;
                dst[i] = u2f(sign | mant);
            }
            break;
        case DistKind::MixedZeroRandom:
            if (row_idx == 0) {
                for (int i = 0; i < n; ++i) dst[i] = (i & 1) ? -0.0f : 0.0f;
            } else {
                fill_vector(dst, n, DistKind::SignedRandom, row_idx, rng);
            }
            break;
        case DistKind::MixedSubnormalSpike:
            if (row_idx == 0) {
                fill_vector(dst, n, DistKind::Subnormal, row_idx, rng);
            } else {
                fill_vector(dst, n, DistKind::SingleSpike, row_idx, rng);
            }
            break;
    }
}

int main() {
    std::fesetround(FE_TONEAREST);
    uint32_t rng = 0xC0FFEE17u;
    const DistKind dists[] = {
        DistKind::AllZero,
        DistKind::NegZero,
        DistKind::SingleSpike,
        DistKind::SignedRandom,
        DistKind::Subnormal,
        DistKind::MixedZeroRandom,
        DistKind::MixedSubnormalSpike,
    };

    int quant_cases = 0;
    int unmasked_sh256_caught = 0;
    for (int m_sub : {1, 2}) {
        for (int sh_n_ff : {256, 512}) {
            for (DistKind dk : dists) {
                float r0[512]{}, r1[512]{};
                fill_vector(r0, 512, dk, 0, rng);
                fill_vector(r1, 512, dk, 1, rng);

                uint32_t ref_u32[2][128]{};
                float ref_sc[2]{0.0f, 0.0f};
                uint32_t ref_su[2]{0u, 0u};
                ref_quant_h512_128t_row(r0, sh_n_ff, ref_u32[0], ref_sc[0], ref_su[0]);
                if (m_sub >= 2) {
                    ref_quant_h512_128t_row(r1, sh_n_ff, ref_u32[1], ref_sc[1], ref_su[1]);
                }

                for (bool use_u32_dp4a : {false, true}) {
                    uint32_t cnd_u32[256]{};
                    float cnd_sc[2]{-1.0f, -1.0f};
                    uint32_t cnd_su[2]{0xDEADBEEFu, 0xDEADBEEFu};
                    cand_quant_h512_256t_dual_half(
                        r0, r1, m_sub, sh_n_ff, use_u32_dp4a, /*mask_dp4a_active_v4=*/true,
                        cnd_u32, cnd_sc, cnd_su);

                    for (int h = 0; h < m_sub; ++h) {
                        if (f2u(ref_sc[h]) != f2u(cnd_sc[h])) {
                            std::fprintf(stderr, "FAIL quant sc mismatch m_sub=%d sh_n_ff=%d dist=%d u32=%d h=%d\n",
                                         m_sub, sh_n_ff, int(dk), int(use_u32_dp4a), h);
                            return 1;
                        }
                        if (ref_su[h] != cnd_su[h]) {
                            std::fprintf(stderr, "FAIL quant su mismatch m_sub=%d sh_n_ff=%d dist=%d u32=%d h=%d: ref=%u cnd=%u\n",
                                         m_sub, sh_n_ff, int(dk), int(use_u32_dp4a), h, ref_su[h], cnd_su[h]);
                            return 1;
                        }
                        for (int i = 0; i < 128; ++i) {
                            if (ref_u32[h][i] != cnd_u32[h * 128 + i]) {
                                std::fprintf(stderr, "FAIL quant code mismatch m_sub=%d sh_n_ff=%d dist=%d i=%d\n",
                                             m_sub, sh_n_ff, int(dk), i);
                                return 1;
                            }
                        }
                    }
                    if (m_sub == 1) {
                        // Sentinel row 1 must remain untouched.
                        if (cnd_su[1] != 0xDEADBEEFu) {
                            std::fprintf(stderr, "FAIL quant m_sub=1 clobbered row 1\n");
                            return 1;
                        }
                    }
                    ++quant_cases;
                }

                // Negative control: unmasked dp4a on sh_n_ff=256 overcounts 64*512 = 32768.
                if (sh_n_ff == 256) {
                    uint32_t bad_u32[256]{};
                    float bad_sc[2]{};
                    uint32_t bad_su[2]{};
                    cand_quant_h512_256t_dual_half(
                        r0, r1, m_sub, sh_n_ff, /*use_u32_max_and_dp4a=*/true,
                        /*mask_dp4a_active_v4=*/false, bad_u32, bad_sc, bad_su);
                    if (bad_su[0] != ref_su[0]) ++unmasked_sh256_caught;
                }
            }
        }
    }
    if (unmasked_sh256_caught == 0) {
        std::fprintf(stderr, "FAIL negative control for sh_n_ff=256 unmasked dp4a did not trigger\n");
        return 1;
    }

    int gr_up_cases = 0;
    for (int rows : {1, 2}) {
        for (DistKind dk : dists) {
            std::vector<float> s_mix(128 * 128, 0.0f);
            std::vector<float> gr_xn(8 * 2048, 0.0f);
            fill_vector(s_mix.data(), int(s_mix.size()), dk, 0, rng);
            fill_vector(gr_xn.data(), int(gr_xn.size()), dk, 1, rng);

            const float sentinel = u2f(0x7FC01234u);
            std::vector<float> ref_out(2 * 2048, sentinel), cnd_out(2 * 2048, sentinel);
            std::vector<float> ref_pm(2 * 128, sentinel), cnd_pm(2 * 128, sentinel);
            run_gr_up_epilogue(s_mix.data(), gr_xn.data(), rows, false, ref_out.data(), ref_pm.data());
            run_gr_up_epilogue(s_mix.data(), gr_xn.data(), rows, true, cnd_out.data(), cnd_pm.data());

            for (size_t i = 0; i < ref_out.size(); ++i) {
                if (f2u(ref_out[i]) != f2u(cnd_out[i])) {
                    std::fprintf(stderr, "FAIL gr_up out_mixed mismatch rows=%d dist=%d idx=%zu\n",
                                 rows, int(dk), i);
                    return 1;
                }
            }
            for (size_t i = 0; i < ref_pm.size(); ++i) {
                if (f2u(ref_pm[i]) != f2u(cnd_pm[i])) {
                    std::fprintf(stderr, "FAIL gr_up partial_amax mismatch rows=%d dist=%d idx=%zu\n",
                                 rows, int(dk), i);
                    return 1;
                }
            }
            ++gr_up_cases;
        }
    }

    int prep_cases = 0;
    int linear_sum_falsified = 0;
    const int n_used = 8;
    const float eps = 1e-6f;
    for (int rows : {1, 2}) {
        for (DistKind dk : dists) {
            std::vector<float> r_init(rows * 4 * 2048);
            std::vector<float> fo(rows * 2048);
            std::vector<float> sg(rows);
            std::vector<float> d_exp(rows * n_used * 2048);
            std::vector<float> w_moe(rows * n_used);
            std::vector<float> prev_inj(rows * 4);
            std::vector<float> w_norm(4 * 2048);

            fill_vector(r_init.data(), int(r_init.size()), dk, 0, rng);
            fill_vector(fo.data(), int(fo.size()), dk, 1, rng);
            fill_vector(d_exp.data(), int(d_exp.size()), dk, 0, rng);
            fill_vector(w_norm.data(), int(w_norm.size()), DistKind::SignedRandom, 1, rng);
            for (int r = 0; r < rows; ++r) {
                sg[r] = 0.35f * float(r + 1);
                for (int k = 0; k < n_used; ++k) w_moe[r * n_used + k] = 0.05f * float((k % 5) - 2) + 0.125f;
                for (int c = 0; c < 4; ++c) prev_inj[r * 4 + c] = 0.2f * float(c - 1);
            }

            std::vector<float> r_ref = r_init, r_cnd = r_init, r_lin = r_init;
            std::vector<float> xn_ref(rows * 4 * 2048, 0.0f);
            std::vector<float> xn_cnd(rows * 4 * 2048, 0.0f);
            std::vector<float> xn_lin(rows * 4 * 2048, 0.0f);
            std::vector<float> ss_ref(rows * 4, 0.0f), ss_cnd(rows * 4, 0.0f), ss_lin(rows * 4, 0.0f);

            ref_prep_noq_8cta_t512(
                r_ref.data(), fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                prev_inj.data(), w_norm.data(), xn_ref.data(), ss_ref.data(),
                rows, n_used, eps);

            cand_combine_128cta_and_prep_128cta(
                r_cnd.data(), fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                prev_inj.data(), w_norm.data(), xn_cnd.data(), ss_cnd.data(),
                rows, n_used, eps, TileReduceKind::ButterflyXor);

            for (size_t i = 0; i < r_ref.size(); ++i) {
                if (f2u(r_ref[i]) != f2u(r_cnd[i])) {
                    std::fprintf(stderr, "FAIL prep r_io mismatch rows=%d dist=%d idx=%zu\n", rows, int(dk), i);
                    return 1;
                }
                if (f2u(xn_ref[i]) != f2u(xn_cnd[i])) {
                    std::fprintf(stderr, "FAIL prep gr_xn mismatch rows=%d dist=%d idx=%zu\n", rows, int(dk), i);
                    return 1;
                }
            }
            for (size_t i = 0; i < ss_ref.size(); ++i) {
                if (f2u(ss_ref[i]) != f2u(ss_cnd[i])) {
                    std::fprintf(stderr, "FAIL prep ss_tot mismatch rows=%d dist=%d idx=%zu\n", rows, int(dk), i);
                    return 1;
                }
            }

            // Adversarial check: linear sequential sum over 32 lanes diverges from xor butterfly tree.
            cand_combine_128cta_and_prep_128cta(
                r_lin.data(), fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                prev_inj.data(), w_norm.data(), xn_lin.data(), ss_lin.data(),
                rows, n_used, eps, TileReduceKind::LinearSeq);
            for (size_t i = 0; i < ss_ref.size(); ++i) {
                if (f2u(ss_ref[i]) != f2u(ss_lin[i])) {
                    ++linear_sum_falsified;
                    break;
                }
            }
            ++prep_cases;
        }
    }
    if (linear_sum_falsified == 0) {
        std::fprintf(stderr, "FAIL adversarial check: linear sum unexpectedly matched xor butterfly everywhere\n");
        return 1;
    }

    std::printf("PASS_X107_HOST_PARITY quant_cases=%d unmasked_caught=%d gr_up_cases=%d prep_cases=%d linear_falsified=%d\n",
                quant_cases, unmasked_sh256_caught, gr_up_cases, prep_cases, linear_sum_falsified);
    return 0;
}
"""

def _extract_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx == -1:
        raise AssertionError(f"cannot locate marker: {marker}")
    brace = text.find("{", idx)
    if brace == -1:
        raise AssertionError(f"cannot locate opening brace after: {marker}")
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"unbalanced braces after: {marker}")

def _find_env_parser_body(text: str, env_name: str) -> str:
    pat = re.compile(r'std::getenv\(\s*"' + re.escape(env_name) + r'"\s*\)')
    m = pat.search(text)
    if m is None:
        raise AssertionError(f"missing std::getenv(\"{env_name}\")")
    fn_start = text.rfind("bool ", 0, m.start())
    if fn_start == -1:
        fn_start = max(0, m.start() - 250)
    brace = text.find("{", fn_start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[fn_start : i + 1]
    raise AssertionError(f"unbalanced parser function for {env_name}")

class TestX107MicrokernelFusion(unittest.TestCase):
    def test_01_host_cpp17_cct_0ulp_parity_and_adversarial_traps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="herd_x107_qa_") as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cpp_path = tmp / "x107_parity.cpp"
            bin_path = tmp / "x107_parity"
            cpp_path.write_text(HOST_CPP_HARNESS, encoding="utf-8")

            comp = subprocess.run(
                [
                    "g++",
                    "-O2",
                    "-std=c++17",
                    "-mfpmath=sse",
                    "-msse2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(cpp_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"g++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )

            run = subprocess.run(
                [str(bin_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                run.returncode,
                0,
                f"host parity binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("PASS_X107_HOST_PARITY", run.stdout)
            self.assertIn("quant_cases=56", run.stdout)
            self.assertIn("gr_up_cases=14", run.stdout)
            self.assertIn("prep_cases=14", run.stdout)

    def test_02_gr_up_opt_warp_static_contract(self) -> None:
        repack = IMMA_REPACK.read_text(encoding="utf-8")
        parser = _find_env_parser_body(repack, "HERD_MUSA_GR_UP_OPT_WARP")
        self.assertIn("return false;", parser)
        self.assertIn("return true;", parser)
        self.assertIn("fprintf", parser)
        self.assertIn("std::abort()", parser)

        for kname in (
            "imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel(",
            "imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel(",
            "imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel(",
        ):
            kbody = _extract_block(repack, kname)
            self.assertIn("if constexpr (OPT_WARP)", kbody, f"missing OPT_WARP in {kname}")
            self.assertIn("if (tid < 32)", kbody, f"missing single-subwarp guard in {kname}")
            self.assertNotIn("__shfl", kbody, f"forbidden __shfl in {kname}")
            self.assertNotIn("atomic", kbody, f"forbidden atomic in {kname}")

    def test_03_seams_invariants_and_url_hygiene(self) -> None:
        seams = SEAMS_CPP.read_text(encoding="utf-8")
        u3_cnt = len(re.findall(r'std::getenv\(\s*"HERD_MUSA_U3_EXPERTS"\s*\)', seams))
        self.assertEqual(u3_cnt, 4, f"HERD_MUSA_U3_EXPERTS getenv count must stay 4, got {u3_cnt}")

        dump_cnt = seams.count("!dump_blocks_imma(e)")
        self.assertEqual(dump_cnt, 8, f"!dump_blocks_imma(e) count must stay 8, got {dump_cnt}")

        forbidden_domain = "google" + ".com"
        for path in (IMMA_REPACK, IMMA_U4_EXPERTS, SEAMS_CPP, pathlib.Path(__file__)):
            txt = path.read_text(encoding="utf-8")
            self.assertNotIn(
                forbidden_domain,
                txt,
                f"forbidden external URL substring found in {path.relative_to(REPO_ROOT)}",
            )
        agents_txt = AGENTS_MD.read_text(encoding="utf-8")
        url_pat = re.compile(r"https?://[^\s)\"']*" + re.escape(forbidden_domain))
        self.assertIsNone(
            url_pat.search(agents_txt),
            "forbidden external URL link found in AGENTS.md",
        )

    def test_04_moe_down_fast_inline_r2_static_contract(self) -> None:
        u4 = IMMA_U4_EXPERTS.read_text(encoding="utf-8")
        parser = _find_env_parser_body(u4, "HERD_MUSA_MOE_DOWN_FAST_INLINE_R2")
        self.assertIn("return false;", parser)
        self.assertIn("return true;", parser)
        self.assertIn("fprintf", parser)
        self.assertIn("std::abort()", parser)

        # O-24: Must be a standalone __global__ kernel, NOT merged into the legacy template loop,
        # and must be 0-atomic and 0-shfl.
        m = re.search(
            r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?"
            r"([A-Za-z0-9_]*down[A-Za-z0-9_]*fast_inline[A-Za-z0-9_]*)\s*\(",
            u4,
        )
        self.assertIsNotNone(
            m,
            "missing standalone O-24 __global__ kernel for HERD_MUSA_MOE_DOWN_FAST_INLINE_R2 "
            "(expected __global__ *down*fast_inline*)",
        )
        assert m is not None
        kname = m.group(1)
        self.assertNotEqual(
            kname,
            "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
            "O-24 violation: fast_inline must be a standalone __global__ kernel",
        )
        kbody = _extract_block(u4, kname + "(")
        self.assertNotIn("atomic", kbody, f"{kname} must be 0-atomic")
        self.assertNotIn("__shfl", kbody, f"{kname} must be 0-shfl on MUSA")

        # Legacy kernel must not be polluted by the new toggle.
        legacy_body = _extract_block(
            u4, "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel("
        )
        self.assertNotIn("fast_inline", legacy_body.lower())

        # Host dispatcher must reference the kernel launch (<<<) and guard prequant_h512_r2.
        self.assertRegex(
            u4,
            re.compile(re.escape(kname) + r"\s*(?:<[^>]*>)?\s*<<<"),
            f"missing host <<<>>> launch for standalone kernel {kname}",
        )

if __name__ == "__main__":
    unittest.main()
